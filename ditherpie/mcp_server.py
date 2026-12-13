"""Optional local Dither Pie MCP server. No desktop or network listener."""

import argparse
import json
import logging
import ntpath
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager, redirect_stdout
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, Lock
from typing import Any, Literal
from uuid import uuid4

from mcp.server.fastmcp import FastMCP
from PIL import Image
from pydantic import BaseModel, ConfigDict, Field

from ditherpie.clip_export import Clip
from ditherpie.comparison import sheet
from ditherpie.dithering_lib import DitherMode, ImageDitherer
from ditherpie.mcp_media import (
    ANIMATIONS,
    EXPORT,
    PALETTES,
    STILLS,
    VIDEOS,
    Pipeline,
    SnapOptions,
    open_still,
    preview,
    rgb,
    sampled_indices,
    save,
    snap_info,
    view,
)
from ditherpie.mcp_tools import ExtraTools
from ditherpie.processing_config import ConfigValidationError
from ditherpie.recipes import normalize, starters
from ditherpie.render_engine import generate_palette
from ditherpie.utils import hex_to_rgb, load_palettes_from_file, publish_new, rgb_to_hex
from ditherpie.video_processor import VideoProcessor
from ditherpie.video_snapper import read_clip_frame
from ui.modern.library import LIBRARY_PALETTES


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
    pixelization: Literal["none", "regular", "neural", "snapper"] | None = None
    edge: int | None = Field(
        None, ge=2, le=8192, description="Short edge in pixels, enables pixelization"
    )
    snapper: SnapOptions | None = Field(
        None,
        description="Enable Snapper with automatic or manual options. By default snap only.",
    )
    dither: bool | None = Field(
        None,
        description="False bypasses palette reduction entirely, unlike algorithm none.",
    )
    generator: Literal["median_cut", "kmeans", "uniform"] | None = None
    size: tuple[int, int] | None = Field(
        None, description="Exact final [width,height] for stills instead of scale."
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


class Studio(ExtraTools):
    def __init__(
        self,
        inputs,
        outputs,
        settings,
        *,
        allow_downloads=False,
        allow_library_writes=False,
    ):
        self.allow_downloads = allow_downloads
        self.allow_library_writes = allow_library_writes
        self.history = {}
        self.cache = TemporaryDirectory(prefix="dither_history_")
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
        self.cache.cleanup()

    def source(self, name, allowed=STILLS):
        folder = self.inputs
        if name.startswith("history:"):
            if name not in self.history or ".png" not in allowed:
                raise ValueError("Unknown or expired history ID.")
            return Path(self.cache.name) / (name.split(":")[1] + ".png")
        if name.startswith("output:"):
            folder = self.outputs
            name = name[7:]
        path = folder / filename(name)
        if (
            path.suffix.lower() not in allowed
            or not path.is_file()
            or path.resolve().parent != folder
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
            "palette_files": sorted(
                p.name for p in paths if p.suffix.lower() in PALETTES
            ),
            "outputs": sorted(
                "output:" + p.name
                for p in self.outputs.iterdir()
                if p.is_file()
                and p.resolve().parent == self.outputs
                and p.suffix.lower() in STILLS | VIDEOS | PALETTES | ANIMATIONS
            ),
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
        for path in self.outputs.glob("*.mcp.json"):
            if path.is_file() and not path.is_symlink():
                try:
                    data = json.loads(path.read_text(encoding="utf8"))
                    base = normalize(data["base"])
                    options = Settings.model_validate(data["options"])
                    if options.preset:
                        raise ValueError("Nested preset reference")
                    presets["mcp:" + path.name.removesuffix(".mcp.json")] = self.recipe(
                        options, base
                    )
                except (
                    ValueError,
                    ConfigValidationError,
                    TypeError,
                    KeyError,
                    OSError,
                ) as error:
                    logging.warning(
                        "Ignoring invalid settings %s: %s", path.name, error
                    )
        return presets

    def recipe(self, settings, base=None):
        s = settings or Settings()
        if base is not None:
            job = base
        elif s.preset:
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
        snap = job.pop("snapper", None)
        size = job.pop("size", None)
        enabled = d["enabled"]
        d["enabled"] = True
        if s.generator:
            if s.palette is not None or s.colors:
                raise ValueError("Choose a generated or fixed palette.")
            pal.pop("colors", None)
            pal["source"] = s.generator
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
            snap = None
            pix.update(
                enabled=s.pixelization in ("regular", "neural"),
                method="neural" if s.pixelization == "neural" else "regular",
            )
        if s.snapper or s.pixelization == "snapper":
            if s.pixelization not in (None, "snapper"):
                raise ValueError(
                    "Cannot combine Snapper with another pixelization method."
                )
            options = s.snapper or SnapOptions()
            if options.colors:
                rgb(options.colors)
            snap = options.model_dump()
            pix["enabled"] = False
            enabled = bool(
                s.preset or s.palette or s.colors or s.generator or s.num_colors
            )
        if s.edge:
            if s.pixelization == "none" or snap:
                raise ValueError(
                    "Use snapper.pixel_size for Snapper, edge for regular or neural."
                )
            pix.update(enabled=True, max_size=s.edge)
        if s.size:
            if s.scale:
                raise ValueError("Choose size or scale.")
            from ditherpie.mcp_media import check_size

            check_size(s.size)
            size = s.size
            job["final_resize"] = dict(enabled=False, multiplier=1)
        if s.scale:
            size = None
            job["final_resize"] = dict(enabled=s.scale > 1, multiplier=s.scale)
        job = normalize(job)
        if snap:
            job["snapper"] = snap
        if size:
            job["size"] = size
        job["dithering"]["enabled"] = (
            s.dither if s.dither is not None else (enabled or s.algorithm is not None)
        )
        return job

    def save_preset(self, name: str, settings: Settings) -> dict[str, Any]:
        """Save a desktop recipe or, for Snapper, exact size or disabled dithering, reusable MCP settings."""
        recipe = self.recipe(settings)
        prefix = "export:"
        extension = ".recipe.json"
        if (
            "snapper" in recipe
            or "size" in recipe
            or not recipe["dithering"]["enabled"]
        ):
            prefix = "mcp:"
            extension = ".mcp.json"
            options = dict(
                snapper=recipe.pop("snapper", None),
                size=recipe.pop("size", None),
                dither=recipe["dithering"]["enabled"],
            )
            recipe["dithering"]["enabled"] = True
            recipe = dict(base=normalize(recipe), options=options)
        target = self.target(filename(name) + extension, {".json"})
        with TemporaryDirectory(dir=self.outputs) as temp:
            staged = Path(temp) / "recipe.json"
            staged.write_text(json.dumps(recipe, indent=2), encoding="utf8")
            publish_new(staged, target)
        return {"preset": prefix + name, "file": target.name}

    def extract_palette(
        self,
        source: str,
        count: int = 16,
        method: Literal["Median Cut", "K-means", "Uniform"] = "Median Cut",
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
        image = open_still(source)
        save(Pipeline(recipe, image.size).still(image), target)

    def result(self, image, source, output, settings, details=None):
        if output is not None:
            save(image, self.target(output))
        key = uuid4().hex
        path = Path(self.cache.name) / (key + ".png")
        image.save(path)
        name = "history:" + key
        self.history[name] = dict(
            source=source,
            output=output,
            width=image.width,
            height=image.height,
            settings=settings,
        )
        while len(self.history) > 24 or (
            len(self.history) > 1
            and sum(p.stat().st_size for p in Path(self.cache.name).iterdir())
            > 192 << 20
        ):
            old = next(iter(self.history))
            self.source(old).unlink()
            del self.history[old]
        return [
            json.dumps(
                dict(
                    history=name,
                    output=output,
                    width=image.width,
                    height=image.height,
                    snapper=details,
                )
            ),
            preview(image),
        ]

    def process_image(
        self, source: str, settings: Settings | None = None, output: str | None = None
    ):
        """Return a preview and history ID. Without settings history IDs restore exact pixels.
        Supply output to save. Use dither=false to skip palette reduction."""
        if source.startswith("history:") and settings is None:
            settings = Settings(dither=False)
        image = open_still(self.source(source))
        pipeline = Pipeline(self.recipe(settings), image.size)
        result = pipeline.still(image)
        return self.result(
            result,
            source,
            output,
            (settings or Settings()).model_dump(exclude_none=True),
            snap_info(pipeline.snap_result) if pipeline.snap_result else None,
        )

    def preview_image(
        self,
        source: str,
        settings: Settings | None = None,
        region: tuple[int, int, int, int] | None = None,
        zoom: int = 1,
        tiles: int = 1,
        outline: bool = False,
        before_after: bool = False,
    ):
        """No settings shows original. Crop [x,y,width,height] in result pixels, zoom 1–64, tile 1/2/3/5.
        Compare uses the same region on a nearest-resized original. Never saves the tiled or cropped view."""
        original = open_still(self.source(source))
        image = (
            Pipeline(self.recipe(settings), original.size).still(original)
            if settings
            else original
        )
        result = view(image, region, zoom, tiles, outline)
        if before_after:
            before = original.resize(image.size, Image.Resampling.NEAREST)
            return [
                preview(view(before, region, zoom, tiles, outline)),
                preview(result),
            ]
        return preview(result)

    def compare_variations(
        self,
        source: str,
        variations: list[Settings],
        frame: int = 0,
        tiles: int = 1,
        region: tuple[int, int, int, int] | None = None,
        output: str | None = None,
    ):
        """Compare 2–6 settings on a still or video frame, including manual Snapper trials. Optionally save the sheet."""
        if not 2 <= len(variations) <= 6:
            raise ValueError("Provide 2 to 6 variations.")
        path = self.source(source, STILLS | VIDEOS)
        video = path if path.suffix.lower() in VIDEOS else None
        if video:
            info = VideoProcessor().get_video_info(str(path))
            sampled_indices(info, 1, [frame])
            original = read_clip_frame(path, info, frame)
        else:
            original = open_still(path)
        items = []
        for i, settings in enumerate(variations, 1):
            recipe = self.recipe(settings)
            pipeline = Pipeline(recipe, original.size, video)
            image = (
                pipeline.frame(original, frame) if video else pipeline.still(original)
            )
            label = settings.preset or recipe["dithering"]["mode"]
            if pipeline.snap_result or pipeline.plan:
                snap = pipeline.snap_result or pipeline.plan
                label = f"{snap.pixel_size:g}px {image.width}x{image.height} {len(snap.palette)} colors"
            items.append((f"{i}. {label}", view(image, region, tiles=tiles)))
        result = sheet(items, 420, 400, 2 if len(items) in (2, 4) else 3)
        if output:
            save(result, self.target(output))
        return preview(result)

    def preview_video(
        self,
        source: str,
        settings: Settings | None = None,
        count: int = 6,
        indices: list[int] | None = None,
        tiles: int = 1,
        region: tuple[int, int, int, int] | None = None,
        output: str | None = None,
    ):
        """Return 1–12 original or processed frames by zero-based index or evenly spaced across a clip.
        Supply output to save a single frame or the contact sheet. Uses the export grid and palette."""
        path = self.source(source, VIDEOS)
        info = VideoProcessor().get_video_info(str(path))
        selected = sampled_indices(info, count, indices)
        pipeline = (
            Pipeline(self.recipe(settings), (info["width"], info["height"]), path)
            if settings
            else None
        )
        items = []
        for index in selected:
            im = read_clip_frame(path, info, index)
            if pipeline:
                im = pipeline.frame(im, index)
            if len(selected) == 1 and output:
                save(im, self.target(output))
            items.append((f"Frame {index}", view(im, region, tiles=tiles)))
        if len(items) == 1:
            return preview(items[0][1])
        result = sheet(items, width=400, height=300)
        if output:
            save(result, self.target(output))
        return preview(result)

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
        codec: str = "libx264",
        quality: int = 18,
    ) -> dict[str, Any]:
        """Queue MP4/MKV, WebP, APNG, .frames or GIF from GIF. Start/end in seconds. Codec and quality apply to MP4/MKV."""
        path = self.source(source, VIDEOS)
        target = self.target(output, {".mp4", ".mkv"} | ANIMATIONS)
        if target.suffix.lower() == ".gif" and path.suffix.lower() != ".gif":
            raise ValueError("GIF export requires a GIF input.")
        if target.suffix.lower() in ANIMATIONS and (
            codec != "libx264" or quality != 18
        ):
            raise ValueError("Codec and quality apply only to MP4 or MKV.")
        recipe = self.recipe(settings)
        clip = Clip(start=start, end=end, codec=codec, quality=quality)

        def work(job):
            def progress(fraction, message):
                if self.stop.is_set():
                    raise InterruptedError("Cancelled")
                with self.lock:
                    job.update(progress=min(0.99, fraction), message=message)

            info = VideoProcessor().get_video_info(str(path))
            pipeline = Pipeline(
                recipe,
                (info["width"], info["height"]),
                path,
                lambda f, m: progress(0.1 * f, m),
            )
            with TemporaryDirectory(dir=self.outputs) as temp:
                staged = Path(temp) / target.name
                ok = pipeline.export(
                    path, staged, clip, lambda f, m: progress(0.1 + 0.9 * f, m)
                )
                if self.stop.is_set():
                    return
                if not ok:
                    raise ValueError(
                        job.get(
                            "message",
                            "Video processing failed. Check FFmpeg and input.",
                        )
                    )
                if staged.is_dir():
                    target.mkdir()
                    for item in staged.iterdir():
                        publish_new(item, target / item.name)
                else:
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
            "Use list_inputs to select local media. Use plain filenames, output:filename or history IDs for inputs. For manual Snapper use snapper.pixel_size. "
            "Preview before exporting. Poll batch and video jobs until finished."
        ),
    )
    for tool in (
        studio.inspect_media,
        studio.analyze_snapper,
        studio.preview_image,
        studio.preview_video,
        studio.compare_results,
        studio.edit_pixels,
        studio.list_history,
        studio.shared_palette,
        studio.import_palette,
        studio.export_palette,
        studio.save_palette,
        studio.palette_usage,
        studio.merge_palette,
        studio.diagnostics,
        studio.download_models,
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
    parser.add_argument(
        "--allow-model-downloads",
        action="store_true",
        help="Enable explicit verified model downloads",
    )
    parser.add_argument(
        "--allow-library-writes",
        action="store_true",
        help="Allow adding new desktop palettes",
    )
    args = parser.parse_args()
    serve(
        Studio(
            args.input_dir,
            args.output_dir,
            args.settings_dir,
            allow_downloads=args.allow_model_downloads,
            allow_library_writes=args.allow_library_writes,
        )
    )


if __name__ == "__main__":
    main()
