"""MCP tools for inspection, palette editing, pixel retouching and diagnostics."""

import json
import shutil
from importlib import metadata
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Literal

import numpy as np
from PIL import Image, ImageDraw
from pydantic import BaseModel, ConfigDict, Field

from ditherpie.clip_export import available_encoders
from ditherpie.color_tools import coordinates, load_colors, save_colors, usage
from ditherpie.comparison import sheet
from ditherpie.mcp_media import (
    PALETTES,
    STILLS,
    VIDEOS,
    SnapOptions,
    open_still,
    preview,
    rgb,
    sampled_indices,
    snap_info,
    view,
)
from ditherpie.render_engine import generate_palette
from ditherpie.utils import PaletteManager, publish_new, rgb_to_hex
from ditherpie.video_processor import VideoProcessor
from ditherpie.video_snapper import read_clip_frame
from models import download, verify_models


class Edit(BaseModel):
    model_config = ConfigDict(extra="forbid")
    operation: Literal["replace", "fill", "paint", "offset"]
    x: int = 0
    y: int = 0
    color: str | None = None
    match: str | None = Field(
        None, description="Source hex for replace, otherwise sample x,y."
    )
    tolerance: int = Field(0, ge=0, le=255)


class ExtraTools:
    def inspect_media(self, source: str) -> dict[str, Any]:
        """Inspect dimensions, duration, frame count, FPS and available transparency information."""
        path = self.source(source, STILLS | VIDEOS)
        if path.suffix.lower() in VIDEOS:
            info = VideoProcessor().get_video_info(str(path))
            info.pop("durations", None)
            return info
        with Image.open(path) as im:
            from ditherpie.utils import has_actual_transparency

            return dict(
                width=im.width,
                height=im.height,
                mode=im.mode,
                format=im.format,
                frame_count=getattr(im, "n_frames", 1),
                has_alpha=has_actual_transparency(im),
            )

    def analyze_snapper(
        self,
        source: str,
        snapper: SnapOptions | None = None,
        frame: int = 0,
        include_grid: bool = False,
    ):
        """Inspect the detected or manual grid, ordered palette, warnings and native-resolution preview."""
        path = self.source(source, STILLS | VIDEOS)
        opts = snapper or SnapOptions()
        if path.suffix.lower() in VIDEOS:
            info = VideoProcessor().get_video_info(str(path))
            sampled_indices(info, 1, [frame])
            result = opts.video(path).preview(read_clip_frame(path, info, frame))
        else:
            result = opts.still(open_still(path))
        details = snap_info(result)
        if include_grid:
            details.update(
                columns=list(map(int, result.columns)), rows=list(map(int, result.rows))
            )
        return [json.dumps(details), preview(result.image)]

    def list_history(self) -> dict[str, Any]:
        """Recent session images. Use the history: IDs as source, including for exports and comparisons."""
        return {k: v for k, v in self.history.items()}

    def compare_results(
        self,
        sources: list[str],
        region: tuple[int, int, int, int] | None = None,
        tiles: int = 1,
        output: str | None = None,
    ):
        """Compare 2–6 originals, history IDs or output: filenames, optionally saving the sheet."""
        if not 2 <= len(sources) <= 6:
            raise ValueError("Choose two to six images.")
        items = []
        for name in sources:
            image = view(open_still(self.source(name)), region, tiles=tiles)
            items.append((name, image))
        result = sheet(items, 420, 400, 2 if len(items) in (2, 4) else 3)
        if output:
            from ditherpie.mcp_media import save

            save(result, self.target(output))
        return preview(result)

    def edit_pixels(self, source: str, edits: list[Edit], output: str | None = None):
        """Apply ordered edits. Replace matches RGB globally, fill is connected, paint sets one pixel.
        Offset moves the image by signed x,y with transparent padding. Use history IDs to branch."""
        if not 1 <= len(edits) <= 1024:
            raise ValueError("Provide 1–1024 edits.")
        image = open_still(self.source(source)).convert("RGBA")
        for edit in edits:
            pos = edit.x, edit.y
            if edit.operation == "offset":
                if abs(edit.x) >= image.width or abs(edit.y) >= image.height:
                    raise ValueError("Offset outside image.")
                shifted = Image.new("RGBA", image.size)
                shifted.paste(image, pos)
                image = shifted
                continue
            if (
                not (0 <= edit.x < image.width and 0 <= edit.y < image.height)
                or not edit.color
            ):
                raise ValueError("Choose coordinates inside the image and a hex color.")
            color = rgb([edit.color])[0]
            if edit.operation == "paint":
                image.putpixel(pos, (*color, 255))
            elif edit.operation == "fill":
                ImageDraw.floodfill(image, pos, (*color, 255), thresh=edit.tolerance)
            else:
                old = rgb([edit.match])[0] if edit.match else image.getpixel(pos)[:3]
                for y in range(0, image.height, 128):
                    block = np.array(
                        image.crop((0, y, image.width, min(y + 128, image.height)))
                    )
                    match = (
                        np.max(
                            np.abs(
                                block[:, :, :3].astype(np.int16)
                                - np.asarray(old, dtype=np.int16)
                            ),
                            axis=2,
                        )
                        <= edit.tolerance
                    )
                    block[match, :3] = color
                    image.paste(Image.fromarray(block), (0, y))
        return self.result(
            image, source, output, {"edits": [e.model_dump() for e in edits]}
        )

    def import_palette(self, source: str) -> dict[str, Any]:
        """Load colors from HEX, GPL, ACT, or a one-row/column PNG."""
        return {
            "colors": [
                rgb_to_hex(c) for c in load_colors(self.source(source, PALETTES))
            ]
        }

    def export_palette(self, colors: list[str], output: str) -> dict[str, Any]:
        """Write a new HEX, GPL, ACT or single-row PNG palette."""
        target = self.target(output, PALETTES)
        with TemporaryDirectory(dir=self.outputs) as tmp:
            path = Path(tmp) / target.name
            save_colors(path, rgb(colors))
            publish_new(path, target)
        return {"output": output}

    def save_palette(self, name: str, colors: list[str]) -> dict[str, Any]:
        """Add a new named palette to desktop palette.json. Requires --allow-library-writes."""
        if not self.allow_library_writes:
            raise ValueError(
                "Library writes are disabled. Export a palette file instead or start with --allow-library-writes."
            )
        if not name.strip() or name.casefold() in {
            n.casefold() for n in self.list_palettes()
        }:
            raise ValueError("Choose a new palette name.")
        values = [rgb_to_hex(c) for c in rgb(colors)]
        PaletteManager(self.settings / "palette.json").add_palette(name, values)
        return {"name": name, "colors": values}

    def palette_usage(
        self, source: str, colors: list[str], frame: int = 0
    ) -> dict[str, Any]:
        """Nearest RGB color usage as percentages of visible pixels, in swatch order."""
        path = self.source(source, STILLS | VIDEOS)
        if path.suffix.lower() in VIDEOS:
            info = VideoProcessor().get_video_info(str(path))
            sampled_indices(info, 1, [frame])
            image = read_clip_frame(path, info, frame)
        else:
            image = open_still(path)
        return {"colors": colors, "percentages": usage(image, rgb(colors)).tolist()}

    def merge_palette(
        self,
        colors: list[str],
        threshold: float = 0.035,
        pinned: list[str] | None = None,
    ) -> dict[str, Any]:
        """Merge swatches within an OKLab distance, preserving pinned colors first."""
        if not 0 <= threshold <= 1:
            raise ValueError("Threshold must be between 0 and 1.")
        keep = list(dict.fromkeys(rgb(pinned))) if pinned else []
        for c in rgb(colors):
            if all(
                np.linalg.norm(coordinates(c) - coordinates(k)) > threshold
                for k in keep
            ):
                keep.append(c)
        if len(keep) > 256:
            raise ValueError("Merged palette exceeds 256 colors.")
        return {"colors": [rgb_to_hex(c) for c in keep]}

    def shared_palette(
        self,
        sources: list[str],
        count: int = 16,
        method: Literal["Median Cut", "K-means", "Uniform"] = "Median Cut",
        pinned: list[str] | None = None,
        samples: int = 12,
    ) -> dict[str, Any]:
        """Generate one palette from stills or evenly spaced video frames. Pinned hex swatches come first."""
        if not 1 <= len(sources) <= 256 or not 1 <= count <= 256:
            raise ValueError("Provide 1–256 sources and a count of 1–256.")
        keep = list(dict.fromkeys(rgb(pinned))) if pinned else []
        if len(keep) > count:
            raise ValueError("Increase count to fit all pinned swatches.")
        paths = []
        for source in sources:
            path = self.source(source, STILLS | VIDEOS)
            if path.suffix.lower() in VIDEOS:
                info = VideoProcessor().get_video_info(str(path))
                paths.extend((path, info, i) for i in sampled_indices(info, samples))
            else:
                paths.append((path, None, None))
        if len(paths) > 512:
            raise ValueError("Limit to 512 samples in total.")
        strip = Image.new("RGBA", (160, 90 * len(paths)))
        for i, (path, info, index) in enumerate(paths):
            image = read_clip_frame(path, info, index) if info else open_still(path)
            image.thumbnail((160, 90))
            strip.paste(image, (0, 90 * i))
        colors = list(
            dict.fromkeys(keep + list(generate_palette(strip, method, count)))
        )[:count]
        return {"colors": [rgb_to_hex(c) for c in colors], "samples": len(paths)}

    def diagnostics(self, probe_encoders: bool = False) -> dict[str, Any]:
        """Check dependencies, model verification and accelerator availability. Optionally test video encoders."""
        missing = verify_models.missing_models()
        result = dict(
            missing_models=missing,
            download_bytes=sum(verify_models.SIZES[n] for n in missing),
            downloads_enabled=self.allow_downloads,
            library_writes=self.allow_library_writes,
            ffmpeg=bool(shutil.which("ffmpeg")),
            ffprobe=bool(shutil.which("ffprobe")),
            packages={},
        )
        for name in (
            "mcp",
            "Pillow",
            "numpy",
            "scipy",
            "PyWavelets",
            "scikit-learn",
            "torch",
            "torchvision",
            "numba",
        ):
            try:
                result["packages"][name] = metadata.version(name)
            except metadata.PackageNotFoundError:
                result["packages"][name] = None
        try:
            download.check_runtime()
            import torch

            result.update(
                cuda=[
                    torch.cuda.get_device_name(i)
                    for i in range(torch.cuda.device_count())
                ],
                mps=torch.backends.mps.is_available(),
            )
        except Exception as exc:
            result["runtime_error"] = str(exc)
        if probe_encoders:
            result["encoders"] = list(available_encoders())
        return result

    def download_models(self, confirm: bool = False) -> dict[str, Any]:
        """Only after explicit user consent, install missing verified neural weights. Requires --allow-model-downloads."""
        if not self.allow_downloads or not confirm:
            raise ValueError(
                "Requires --allow-model-downloads and explicit confirmation. Check diagnostics first."
            )

        def work(job):
            download.check_runtime()
            names = verify_models.missing_models()
            if names:
                sizes = verify_models.SIZES

                def progress(name, done, total):
                    before = sum(sizes[n] for n in names[: names.index(name)])
                    with self.lock:
                        job.update(
                            progress=(before + done) / sum(sizes[n] for n in names),
                            message=name,
                        )

                download.download(
                    names, verify_models.destination(), progress, self.stop
                )
            if not self.stop.is_set():
                with self.lock:
                    job.update(progress=1, outputs=names)

        return self.submit(work)
