"""Headless preview and export operations using the desktop processing engines."""

import re
from io import BytesIO
from typing import Literal

from mcp.server.fastmcp import Image as Preview
from PIL import Image, ImageDraw
from pydantic import BaseModel, ConfigDict, Field

from ditherpie.dither_cli import setup_palette_from_config
from ditherpie.pixel_snapper import SnapSettings, apply_snap_palette, snap_pixels
from ditherpie.pixelization import NeuralPixelizer, pixelize_regular
from ditherpie.recipes import request_for
from ditherpie.utils import (
    check_save_format,
    has_actual_transparency,
    hex_to_rgb,
    rgb_to_hex,
    save_image_atomic,
)
from ditherpie.video_processor import VideoProcessor, _process_frame_image
from ditherpie.video_snapper import analyze_video_snap, read_clip_frame

STILLS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
VIDEOS = {".mp4", ".mov", ".mkv", ".webm", ".avi", ".gif", ".flv", ".wmv"}
EXPORT = STILLS
ANIMATIONS = {".gif", ".webp", ".apng", ".frames"}
PALETTES = {".png", ".hex", ".act", ".gpl"}


def rgb(colors):
    if not 1 <= len(colors) <= 256 or not all(
        re.fullmatch(r"#?[0-9a-fA-F]{6}", c) for c in colors
    ):
        raise ValueError("Expected 1–256 hex RGB swatches such as #00ffaa.")
    return [hex_to_rgb(c) for c in colors]


class SnapOptions(BaseModel):
    """Omit pixel_size for automatic detection. Replace edits clusters in order, custom remaps colors."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    pixel_size: float | None = Field(None, ge=1)
    num_colors: int | None = Field(None, ge=1, le=256)
    quantizer: Literal["median_cut", "kmeans", "octree"] = "median_cut"
    colors: list[str] | None = Field(None, min_length=1, max_length=256)
    palette_mode: Literal["replace", "custom"] = "custom"

    def options(self):
        return SnapSettings(self.num_colors, self.quantizer, self.pixel_size)

    def still(self, image):
        result = snap_pixels(image, self.options())
        if self.colors:
            return apply_snap_palette(
                image, result, rgb(self.colors), custom=self.palette_mode == "custom"
            )
        return result

    def video(self, path, progress=None):
        plan = analyze_video_snap(str(path), self.options(), progress)
        if self.colors:
            return plan.with_palette(
                rgb(self.colors), custom=self.palette_mode == "custom"
            )
        return plan


def snap_info(result):
    return dict(
        pixel_size=float(result.pixel_size),
        automatic=result.automatic,
        width=result.image.width,
        height=result.image.height,
        colors=[rgb_to_hex(c) for c in result.palette],
        warning=result.warning,
        color_note=result.color_note,
    )


def check_size(size, scale=1):
    w, h = size
    if min(size) < 1 or w * h * scale**2 > 40_000_000 or max(w, h) * scale > 32768:
        raise ValueError("Invalid or excessive size. Reduce edge or scale.")


def preview(image):
    image.thumbnail((1280, 1280), Image.Resampling.NEAREST)
    data = BytesIO()
    image.save(data, format="PNG")
    return Preview(data=data.getvalue(), format="png")


def view(image, region=None, zoom=1, tiles=1, outline=False):
    """Crop logical pixels before magnification. Bound tiled previews to the transport size."""
    if region is not None:
        x, y, w, h = region
        if (
            x < 0
            or y < 0
            or min(w, h) < 1
            or x + w > image.width
            or y + h > image.height
        ):
            raise ValueError("Region [x, y, width, height] must be inside the image.")
        image = image.crop((x, y, x + w, y + h))
    if not 1 <= zoom <= 64 or tiles not in (1, 2, 3, 5):
        raise ValueError("Use zoom 1–64 and tiles 1, 2, 3 or 5.")
    factor = min(zoom, 1280 / (tiles * max(image.size)))
    w, h = (max(1, round(v * factor)) for v in image.size)
    image = image.resize((w, h), Image.Resampling.NEAREST)
    if tiles == 1:
        return image
    result = Image.new(image.mode, (tiles * w, tiles * h))
    for i in range(tiles):
        for j in range(tiles):
            result.paste(image, (i * w, j * h))
    if outline:
        n = (tiles - 1) // 2
        ImageDraw.Draw(result).rectangle(
            (w * n, h * n, w * (n + 1) - 1, h * (n + 1) - 1), outline="#ff4081"
        )
    return result


def save(image, path):
    problem = check_save_format(image, path)
    if problem:
        raise ValueError(problem)
    if path.suffix.lower() in (".bmp", ".jpg", ".jpeg"):
        image = image.convert("RGB")
    options = {"lossless": True} if path.suffix.lower() == ".webp" else {}
    save_image_atomic(image, path, overwrite=False, **options)


def open_still(path):
    with Image.open(path) as im:
        if getattr(im, "n_frames", 1) > 1:
            raise ValueError("Use a video tool for animated sources.")
        check_size(im.size)
        return im.convert("RGBA" if has_actual_transparency(im) else "RGB")


def sampled_indices(info, count, indices=None):
    total = info["frame_count"]
    if indices is not None:
        if not 1 <= len(indices) <= 12 or any(
            i < 0 or (total and i >= total) for i in indices
        ):
            raise ValueError("Choose 1–12 zero-based indices within the video.")
        return indices
    if not total or not 1 <= count <= 12:
        raise ValueError(
            "Provide explicit frame indices or a sample count from 1 to 12."
        )
    n = min(count, total)
    return [round(i * (total - 1) / max(1, n - 1)) for i in range(n)]


class Pipeline:
    """Prepare one source, locking Snapper and the dither palette across video frames."""

    def __init__(self, recipe, size, video=None, progress=None):
        self.recipe = recipe
        pix, resize = recipe["pixelization"], recipe["final_resize"]
        self.method = pix["method"] if pix["enabled"] else None
        self.edge = pix["max_size"]
        self.scale = resize["multiplier"] if resize["enabled"] else 1
        self.plan = self.ditherer = self.snap_result = None
        self.snapper = SnapOptions(**recipe["snapper"]) if "snapper" in recipe else None
        self.size = recipe.get("size")
        check_size(size)
        if self.size:
            if video:
                raise ValueError(
                    "Exact output size is for stills. Use edge and scale on videos."
                )
            check_size(self.size)
        if self.snapper:
            if video:
                self.method = "snapper"
                self.plan = self.snapper.video(video, progress)
                check_size(self.plan.output_size, self.scale)
        else:
            if self.method:
                size = NeuralPixelizer._compute_even_dimensions(*size, self.edge)
                if self.method == "neural":
                    check_size(size, 4)
            check_size(size, self.scale)
        if video and recipe["dithering"]["enabled"]:
            info = VideoProcessor().get_video_info(str(video))
            self.lock_palette(self.prepare(read_clip_frame(video, info)))

    def prepare(self, image):
        if self.plan:
            return self.plan.render(image)
        if self.snapper:
            self.snap_result = self.snapper.still(image)
            check_size(self.snap_result.image.size, self.scale)
            return self.snap_result.image
        if self.method == "regular":
            return pixelize_regular(image, self.edge)
        if self.method == "neural":
            if has_actual_transparency(image):
                raise ValueError("Neural pixelization requires opaque input.")
            return NeuralPixelizer().pixelize(image.convert("RGB"), self.edge)
        return image

    def lock_palette(self, image):
        colors, _ = setup_palette_from_config(self.recipe["palette"], image)
        self.ditherer = request_for(self.recipe).ditherer(colors)

    def still(self, image):
        image = self.prepare(image)
        if self.recipe["dithering"]["enabled"]:
            self.lock_palette(image)
            image = self.ditherer.apply_dithering(image)
        if self.size or self.scale != 1:
            size = self.size or (image.width * self.scale, image.height * self.scale)
            image = image.resize(size, Image.Resampling.NEAREST)
        return image

    def frame(self, image, index):
        if self.ditherer:
            self.ditherer.frame_index = index
        return _process_frame_image(
            image,
            self.ditherer,
            self.method,
            self.edge,
            self.scale if self.scale > 1 else None,
            snapper_plan=self.plan,
            animation=True,
        )

    def export(self, path, target, clip, progress):
        return VideoProcessor(progress_callback=progress).process_video_streaming(
            str(path),
            str(target),
            self.ditherer,
            pixelize_func=(self.method, self.edge) if self.method else None,
            final_resize_multiplier=self.scale if self.scale > 1 else None,
            snapper_plan=self.plan,
            clip=clip,
        )
