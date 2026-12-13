"""Optional local Dither Pie MCP server. No desktop or network listener."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager, redirect_stdout
from copy import deepcopy
from io import BytesIO
import json
import logging
import ntpath
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory
from threading import Event, Lock
from typing import Any, Literal
from uuid import uuid4

from PIL import Image
from pydantic import BaseModel, ConfigDict, Field
from mcp.server.fastmcp import FastMCP, Image as Preview

from ditherpie.clip_export import Clip
from ditherpie.comparison import sheet
from ditherpie.dither_cli import process_single_image, process_single_video
from ditherpie.dithering_lib import DitherMode, ImageDitherer
from ditherpie.pixelization import NeuralPixelizer
from ditherpie.processing_config import ConfigValidationError
from ditherpie.recipes import normalize, starters
from ditherpie.render_engine import generate_palette
from ditherpie.utils import hex_to_rgb, load_palettes_from_file, publish_new, rgb_to_hex
from ditherpie.video_processor import VideoProcessor
from ui.modern.library import LIBRARY_PALETTES

STILLS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
VIDEOS = {".mp4", ".mov", ".mkv", ".webm", ".avi", ".gif"}
EXPORT = {".png", ".webp", ".tif", ".tiff"}


class Settings(BaseModel):
    """Optional overrides. Without a preset use Bayer, 16 generated colors and no resizing."""

    model_config = ConfigDict(extra="forbid")
    preset: str | None = None
    algorithm: str | None = None
    parameters: dict | None = None
    palette: str | None = Field(None, description="Named palette from list_palettes")
    colors: list[str] | None = Field(
        None, min_length=1, max_length=256, description="Hex RGB swatches"
    )
    num_colors: int | None = Field(
        None, ge=1, le=256, description="Generate a new palette per input"
    )
    gamma: bool | None = None
    pixelization: Literal["none", "regular", "neural"] | None = None
    edge: int | None = Field(
        None, ge=2, le=8192, description="Short edge in pixels, enables pixelization"
    )
    scale: int | None = Field(None, ge=1, le=64)


try:
    reserved = ntpath.isreserved
except AttributeError:  # Python < 3.13
    from pathlib import PureWindowsPath

    def reserved(name):
        return PureWindowsPath(name).is_reserved()


def filename(name):
    if (
        not name
        or name.endswith((" ", "."))
        or re.search(r'[<>:"/\\|?*\x00-\x1f]', name)
        or reserved(name)
    ):
        raise ValueError(
            "Expected a plain filename without directories or reserved characters."
        )
    return name


def preview(image):
    image.thumbnail((1280, 1280), Image.Resampling.NEAREST)
    data = BytesIO()
    image.save(data, format="PNG")
    return Preview(data=data.getvalue(), format="png")


def check_size(size, recipe):
    w, h = size
    pix, resize = recipe["pixelization"], recipe["final_resize"]
    if pix["enabled"]:
        w, h = NeuralPixelizer._compute_even_dimensions(w, h, pix["max_size"])
    scale = resize["multiplier"] if resize["enabled"] else 1
    if pix["enabled"] and pix["method"] == "neural" and w * h * 16 > 40_000_000:
        raise ValueError("Neural model input too large. Reduce edge.")
    if w * h * scale**2 > 40_000_000 or max(w, h) * scale > 32768:
        raise ValueError("Output too large. Reduce edge or scale.")


class Studio:
    def __init__(self, inputs, outputs, settings):
        self.inputs = inputs.resolve(strict=True)
        if not self.inputs.is_dir():
            raise ValueError("Input must be a directory.")
        outputs.mkdir(parents=True, exist_ok=True)
        self.outputs = outputs.resolve(strict=True)
        self.settings = settings
        self.pool = ThreadPoolExecutor(max_workers=1)
        self.lock = Lock()
        self.jobs = {}
        self.stop = Event()

    def close(self):
        self.stop.set()
        self.pool.shutdown(wait=True, cancel_futures=True)

    def source(self, name, allowed=STILLS):
        path = self.inputs / filename(name)
        if (
            path.suffix.lower() not in allowed
            or not path.is_file()
            or path.resolve().parent != self.inputs
        ):
            raise ValueError(f"Unavailable or unsupported input: {name}")
        return path.resolve()

    def target(self, name, allowed=EXPORT):
        path = self.outputs / filename(name)
        if path.suffix.lower() not in allowed:
            raise ValueError(f"Choose one of {sorted(allowed)}")
        if path.exists() or path.is_symlink():
            raise FileExistsError(f"Output already exists: {name}")
        return path

    def list_inputs(self) -> dict[str, Any]:
        """List supported media in the input folder, without descending into subfolders."""
        paths = [
            p
            for p in self.inputs.iterdir()
            if p.is_file() and p.resolve().parent == self.inputs
        ]
        return {
            "images": sorted(p.name for p in paths if p.suffix.lower() in STILLS),
            "videos": sorted(p.name for p in paths if p.suffix.lower() in VIDEOS),
        }

    def list_algorithms(self) -> dict[str, Any]:
        """Return algorithm IDs and their adjustable parameters, defaults and ranges."""
        return {
            mode.value: ImageDitherer.get_mode_parameters(mode) or {}
            for mode in DitherMode
        }

    def list_palettes(self) -> dict[str, Any]:
        """List bundled and desktop palettes with reusable RGB hex colors."""
        palettes = {
            n: [rgb_to_hex(c) for c in colors] for n, _, colors in LIBRARY_PALETTES
        }
        for item in load_palettes_from_file(self.settings / "palette.json"):
            palettes[item["name"]] = item["colors"]
        return palettes

    def list_presets(self) -> dict[str, Any]:
        """Return preset names and recipes, including desktop presets and MCP exports."""
        presets = starters()
        config = self.settings / "config.json"
        if config.is_file():
            for name, data in (
                json.loads(config.read_text(encoding="utf8")).get("presets", {}).items()
            ):
                presets[name] = normalize(data)
        for path in self.outputs.glob("*.recipe.json"):
            if path.is_file() and not path.is_symlink():
                try:
                    data = json.loads(path.read_text(encoding="utf8"))
                    presets["export:" + path.name.removesuffix(".recipe.json")] = (
                        normalize(data)
                    )
                except (
                    OSError,
                    ValueError,
                    ConfigValidationError,
                    TypeError,
                    KeyError,
                ) as error:
                    logging.warning("Ignoring invalid recipe %s: %s", path.name, error)
        return presets

    def recipe(self, settings):
        s = settings or Settings()
        if s.preset:
            job = self.list_presets()[s.preset]
        else:
            job = normalize(
                dict(
                    recipe_version=1,
                    pixelization={},
                    dithering={},
                    palette={},
                    final_resize={},
                )
            )
        pix, d, pal = job["pixelization"], job["dithering"], job["palette"]
        if s.algorithm is not None and s.algorithm != d["mode"]:
            d.update(mode=s.algorithm, parameters={})
        if s.parameters is not None:
            d["parameters"].update(s.parameters)
        if sum(v is not None for v in (s.palette, s.colors, s.num_colors)) > 1:
            raise ValueError("Choose only one of palette, colors or num_colors.")
        if s.colors or s.palette is not None:
            colors = s.colors or self.list_palettes()[s.palette]
            if not all(re.fullmatch(r"#?[0-9a-fA-F]{6}", c) for c in colors):
                raise ValueError("Expected hex colors such as #00ffaa.")
            pal.update(
                source="embedded",
                colors=[list(hex_to_rgb(c)) for c in colors],
                num_colors=len(colors),
            )
        elif s.num_colors:
            if pal["source"] == "embedded":
                pal.pop("colors")
                pal["source"] = "median_cut"
            pal["num_colors"] = s.num_colors
        if s.gamma is not None:
            pal["use_gamma"] = s.gamma
        if s.pixelization is not None:
            pix.update(
                enabled=s.pixelization != "none",
                method="neural" if s.pixelization == "neural" else "regular",
            )
        if s.edge:
            if s.pixelization == "none":
                raise ValueError("edge requires pixelization.")
            pix.update(enabled=True, max_size=s.edge)
        if s.scale:
            job["final_resize"] = dict(enabled=s.scale > 1, multiplier=s.scale)
        return normalize(job)

    def save_preset(self, name: str, settings: Settings) -> dict[str, Any]:
        """Save a new portable recipe in the output folder. Import it in desktop Processing presets."""
        target = self.target(filename(name) + ".recipe.json", {".json"})
        recipe = self.recipe(settings)
        with TemporaryDirectory(dir=self.outputs) as temp:
            staged = Path(temp) / "recipe.json"
            staged.write_text(json.dumps(recipe, indent=2), encoding="utf8")
            publish_new(staged, target)
        return {"preset": "export:" + name, "file": target.name}

    def extract_palette(
        self,
        source: str,
        count: int = 16,
        method: Literal["Median Cut", "K-means"] = "Median Cut",
    ) -> dict[str, Any]:
        """Extract a shared palette. Pass the returned colors into settings.colors for consistent results."""
        if not 1 <= count <= 256:
            raise ValueError("Choose 1 to 256 colors.")
        with Image.open(self.source(source)) as image:
            return {
                "colors": [
                    rgb_to_hex(c)
                    for c in generate_palette(image.convert("RGBA"), method, count)
                ]
            }

    @staticmethod
    def render(source, target, recipe):
        with Image.open(source) as im:
            check_size(im.size, recipe)
        if not process_single_image(
            dict(recipe, input=str(source), output=str(target)), batch=True
        ):
            raise ValueError(f"Failed to process {source.name}")

    def process_image(
        self, source: str, settings: Settings | None = None, output: str | None = None
    ):
        """Return a PNG preview. Only save full resolution if output is a new PNG, WebP or TIFF filename."""
        recipe = self.recipe(settings)
        with TemporaryDirectory(dir=self.outputs) as temp:
            target = (
                self.target(output)
                if output is not None
                else Path(temp) / "preview.png"
            )
            self.render(self.source(source), target, recipe)
            with Image.open(target) as image:
                return [
                    f"{output or 'Preview'} ({image.width} × {image.height})",
                    preview(image),
                ]

    def compare_variations(self, source: str, variations: list[Settings]):
        """Preview 2–6 recipes as one labeled contact sheet. Creates no permanent files."""
        if not 2 <= len(variations) <= 6:
            raise ValueError("Provide 2 to 6 variations.")
        path = self.source(source)
        items = []
        with TemporaryDirectory(dir=self.outputs) as temp:
            for i, settings in enumerate(variations, 1):
                recipe = self.recipe(settings)
                target = Path(temp) / f"{i}.png"
                self.render(path, target, recipe)
                with Image.open(target) as im:
                    im.thumbnail((400, 360), Image.Resampling.NEAREST)
                    label = settings.preset or recipe["dithering"]["mode"]
                    items.append((f"{i}. {label}", im.copy()))
        return preview(
            sheet(items, width=420, height=400, columns=2 if len(items) in (2, 4) else 3)
        )

    def submit(self, work):
        with self.lock:
            if any(job["state"] == "running" for job in self.jobs.values()):
                raise ValueError("Wait for the current job or cancel it first.")
            if len(self.jobs) >= 50:
                self.jobs.pop(next(iter(self.jobs)))
            key = uuid4().hex
            job = self.jobs[key] = dict(
                job_id=key, state="running", progress=0, outputs=[], errors=[]
            )
            self.stop.clear()

        def run():
            try:
                work(job)
            except Exception as error:
                with self.lock:
                    job["errors"].append(str(error))
            finally:
                with self.lock:
                    if self.stop.is_set() and job["progress"] < 1:
                        job["state"] = "cancelled"
                    else:
                        job["state"] = "failed" if job["errors"] else "completed"

        self.pool.submit(run)
        return {"job_id": key}

    def get_job_status(self, job_id: str) -> dict[str, Any]:
        """Report state, fractional progress, completed files and errors for a batch or video."""
        with self.lock:
            return deepcopy(self.jobs[job_id])

    def cancel_job(self, job_id: str) -> dict[str, Any]:
        """Request cancellation at the next video progress update or between images. Keep finished files."""
        with self.lock:
            job = self.jobs[job_id]
            if job["state"] == "running":
                self.stop.set()
            return {
                "job_id": job_id,
                "cancellation_requested": job["state"] == "running",
            }

    def process_batch(
        self,
        sources: list[str],
        settings: Settings | None = None,
        suffix: str = "_dithered",
        format: Literal["png", "webp", "tiff"] = "png",
    ) -> dict[str, Any]:
        """Queue selected stills with one recipe. Use list_inputs first. Poll get_job_status."""
        if not sources or len(sources) > 1000:
            raise ValueError("Select 1 to 1000 files.")
        recipe = self.recipe(settings)
        paths = [self.source(name) for name in sources]
        targets = [self.target(f"{p.stem}{suffix}.{format}") for p in paths]
        if len({p.name.casefold() for p in targets}) != len(paths):
            raise ValueError("Duplicate batch output names.")

        def work(job):
            for i, (source, target) in enumerate(zip(paths, targets), 1):
                if self.stop.is_set():
                    return
                try:
                    self.render(source, target, recipe)
                except Exception as error:
                    with self.lock:
                        job["errors"].append(f"{source.name}: {error}")
                else:
                    with self.lock:
                        job["outputs"].append(target.name)
                with self.lock:
                    job["progress"] = i / len(paths)

        return self.submit(work)

    def process_video(
        self,
        source: str,
        output: str,
        settings: Settings | None = None,
        start: float = 0,
        end: float | None = None,
    ) -> dict[str, Any]:
        """Queue an MP4 or MKV export. Optional start and end are seconds. Poll get_job_status."""
        path = self.source(source, VIDEOS)
        target = self.target(output, {".mp4", ".mkv"})
        recipe = self.recipe(settings)
        clip = Clip(start=start, end=end)

        def work(job):
            def progress(fraction, message):
                if self.stop.is_set():
                    raise InterruptedError("Cancelled")
                with self.lock:
                    job.update(progress=min(0.99, fraction), message=message)

            info = VideoProcessor().get_video_info(str(path))
            check_size((info["width"], info["height"]), recipe)
            with TemporaryDirectory(dir=self.outputs) as temp:
                staged = Path(temp) / target.name
                config = dict(
                    recipe, input=str(path), output=str(staged), clip=vars(clip)
                )
                ok = process_single_video(config, progress=progress)
                if self.stop.is_set():
                    return
                if not ok:
                    raise ValueError(
                        job.get(
                            "message",
                            "Video processing failed. Check FFmpeg and input.",
                        )
                    )
                publish_new(staged, target)
                with self.lock:
                    job["outputs"].append(target.name)
                    job["progress"] = 1

        return self.submit(work)


def serve(studio):
    @asynccontextmanager
    async def lifespan(server):
        # The SDK has already opened its stdio streams. Keep library prints off the wire.
        with redirect_stdout(sys.stderr):
            try:
                yield {}
            finally:
                studio.close()

    server = FastMCP(
        "Dither Pie",
        lifespan=lifespan,
        log_level="WARNING",
        instructions=(
            "Use list_inputs to select local media. Input and output names are filenames only. "
            "Preview before exporting. Poll batch and video jobs until finished."
        ),
    )
    for tool in (
        studio.list_inputs,
        studio.list_presets,
        studio.list_algorithms,
        studio.list_palettes,
        studio.save_preset,
        studio.extract_palette,
        studio.process_image,
        studio.compare_variations,
        studio.process_batch,
        studio.process_video,
        studio.get_job_status,
        studio.cancel_job,
    ):
        server.add_tool(tool)
    server.run(transport="stdio")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument(
        "--settings-dir",
        type=Path,
        default=Path.cwd(),
        help="Desktop config.json and palette.json directory (default: working directory)",
    )
    args = parser.parse_args()
    serve(Studio(args.input_dir, args.output_dir, args.settings_dir))


if __name__ == "__main__":
    main()
