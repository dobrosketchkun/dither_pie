"""Canvas viewer: zoom, pan, transparency checkerboard, before/after split."""

from __future__ import annotations

import math
import tkinter as tk
from typing import Callable, Optional

from PIL import Image, ImageTk

from . import theme as T
from .tiling import outline_tile, repeat_region
from ui.preview_jobs import LatestPreviewJob


class Pyramid:
    """Downsample on demand on the single viewer worker."""
    def __init__(self):
        self.base = None
        self.levels = []

    def tile(self, image, box, size):
        if image is not self.base:
            self.base = image
            self.levels = []
        level = image
        depth = 0
        while (box[2]-box[0]) * level.width / image.width >= 3 * size[0] and min(level.size) >= 4:
            if depth == len(self.levels):
                self.levels.append(level.reduce(2))
            level = self.levels[depth]
            depth += 1
        scale = (level.width/image.width, level.height/image.height)
        region = tuple(value * scale[i%2] for i, value in enumerate(box))
        return level.resize(size, Image.Resampling.LANCZOS, box=region)


class ImageCanvas(tk.Canvas):
    """Shows one image, or two split by a draggable handle.

    Only the visible part of the source is ever resampled, so zooming deep
    into a large image stays cheap.
    """

    def __init__(self, master, on_zoom_change: Callable = None, on_open=None, **kw):
        super().__init__(master, highlightthickness=0, bd=0,
                         bg=T.res(T.c("canvas")), **kw)
        self.image_a: Optional[Image.Image] = None
        self.image_b: Optional[Image.Image] = None
        self.compare = False
        self.split = 0.5
        self.show_pixel_grid = True
        self.repeats = 1
        self.tile_guide = False

        self.zoom = 1.0
        self._zoom_reference_width = None
        self.off_x = 0.0
        self.off_y = 0.0

        self._on_open = on_open
        self._photo = None
        self._drag = None
        self._split_drag = False
        self._on_zoom_change = on_zoom_change
        self._checker_cache = None
        self._redraw_id = None
        self._aligned_compare = None
        self._tiles = LatestPreviewJob()
        self._tile_poll = None
        self._levels = Pyramid(), Pyramid()
        self.bind('<Button-3>', self.inspect)

        self.bind("<Configure>", lambda e: self.redraw())
        self.bind("<ButtonPress-1>", self._press)
        self.bind("<B1-Motion>", self._motion)
        self.bind("<ButtonRelease-1>", self._release)
        self.bind("<MouseWheel>", self._wheel)
        self.bind("<Double-Button-1>", lambda e: self.fit())
        self.bind("<Motion>", self._hover)

    # -- public ----------------------------------------------------------

    def set_image(self, img: Optional[Image.Image], fit=True):
        previous = self.image_a
        if img is not None and (fit or self._zoom_reference_width is None):
            self._zoom_reference_width = img.width
        if not fit and previous is not None and img is not None:
            # Keep the same scene footprint when alternating resolutions.
            self.zoom *= previous.width / img.width
        if img is not previous:
            self._levels = Pyramid(), Pyramid()
        self.image_a = img
        if fit and img is not None:
            self.fit()
        else:
            self.redraw()
            self._emit_zoom()

    def set_compare_image(self, img: Optional[Image.Image]):
        self.image_b = img
        self._aligned_compare = None
        self.redraw()

    def set_compare(self, on: bool):
        self.compare = on and self.image_b is not None
        self.redraw()

    def set_tiling(self, repeats, guide):
        changed = repeats != self.repeats
        self.repeats, self.tile_guide = repeats, guide
        if changed:
            self.fit()
        else:
            self.redraw()

    def fit(self):
        img = self.image_a
        if img is None:
            return
        vw, vh = max(1, self.winfo_width()), max(1, self.winfo_height())
        if vw < 60 or vh < 60:
            # Called before the first <Configure>; retry once laid out.
            self.after(60, self.fit)
            return
        # Keep the edges of the repeat clear of both floating toolbars.
        vertical_pad = 112 if self.repeats > 1 else 48
        z = min((vw - 48) / img.width, (vh - vertical_pad) / img.height) / self.repeats
        minimum = 1 / max(img.size) if self.repeats > 1 else 0.02
        self.zoom = max(minimum, min(z, 24.0))
        self.off_x = self.off_y = 0.0
        self.redraw()
        self._emit_zoom()

    def inspect(self, event):
        """Center the exact source pixel under the pointer at 1:1."""
        if self.image_a is None:
            return
        x, y, w, h = self.geometry_of_image()
        self.off_x = self.image_a.width * self.repeats * (0.5 - (event.x-x)/w)
        self.off_y = self.image_a.height * self.repeats * (0.5 - (event.y-y)/h)
        self.zoom = 1
        self.redraw()
        self._emit_zoom()

    def actual_size(self):
        if self.image_a is None:
            return
        self.zoom = 1.0
        self.off_x = self.off_y = 0.0
        self.redraw()
        self._emit_zoom()

    def zoom_by(self, factor: float):
        if self.image_a is None:
            return
        self.zoom = self._bounded_zoom(self.zoom * factor)
        self.redraw()
        self._emit_zoom()

    def _bounded_zoom(self, value):
        scale = (self._zoom_reference_width or self.image_a.width) / self.image_a.width
        minimum = 1 / max(self.image_a.size) if self.repeats > 1 else 0.02 * scale
        return max(minimum, min(64.0 * scale, value))

    # -- painting --------------------------------------------------------

    def _emit_zoom(self):
        if self._on_zoom_change:
            self._on_zoom_change(self.zoom)

    def _checker(self, w, h):
        """Transparency backdrop, cached per size and appearance mode."""
        key = (w, h, T.is_dark())
        if self._checker_cache and self._checker_cache[0] == key:
            return self._checker_cache[1]
        cell = 8
        light = (52, 57, 66) if T.is_dark() else (222, 226, 232)
        dark = (40, 44, 52) if T.is_dark() else (200, 205, 213)
        tile = Image.new("RGB", (cell * 2, cell * 2), light)
        for x, y in ((0, 0), (cell, cell)):
            tile.paste(dark, (x, y, x + cell, y + cell))
        # Grow by doubling rather than thousands of Python-level tile pastes.
        bg = tile
        while bg.width < w or bg.height < h:
            grown = Image.new('RGB', (min(w, bg.width * 2), min(h, bg.height * 2)))
            for y in (0, bg.height):
                for x in (0, bg.width):
                    grown.paste(bg, (x, y))
            bg = grown
        bg = bg.crop((0, 0, w, h))
        self._checker_cache = (key, bg)
        return bg

    def geometry_of_image(self):
        """Top-left of the drawn image in canvas coordinates, plus its size."""
        img = self.image_a
        if img is None:
            return None
        vw, vh = max(1, self.winfo_width()), max(1, self.winfo_height())
        dw, dh = img.width * self.zoom, img.height * self.zoom
        if self.repeats > 1:
            dw = max(1, round(dw)) * self.repeats
            dh = max(1, round(dh)) * self.repeats
        ox = (vw - dw) / 2 + self.off_x
        oy = (vh - dh) / 2 + self.off_y
        return ox, oy, dw, dh

    def redraw(self):
        self._tiles.invalidate()
        # Coalesce motion/configure bursts to one frame per ~16 ms.
        if self._redraw_id is None:
            self._redraw_id = self.after(16, self._render)

    def destroy(self):
        if self._redraw_id is not None:
            self.after_cancel(self._redraw_id)
            self._redraw_id = None
        self._tiles.close()
        if self._tile_poll:
            self.after_cancel(self._tile_poll)
        super().destroy()

    def _poll_tiles(self):
        self._tile_poll = None
        self._tiles.poll()
        if self._tiles.busy:
            self._tile_poll = self.after(16, self._poll_tiles)

    def _render(self):
        self._redraw_id = None
        self.configure(bg=T.res(T.c("canvas")))
        img = self.image_a
        if img is None:
            self.delete("all")
            self._draw_empty()
            return

        vw, vh = max(1, self.winfo_width()), max(1, self.winfo_height())
        ox, oy, dw, dh = self.geometry_of_image()

        repeats = self.repeats
        if repeats > 1:
            ox, oy = round(ox), round(oy)
            period = dw // repeats, dh // repeats
            left, top = max(0, -ox), max(0, -oy)
            right, bottom = min(dw, vw-ox), min(dh, vh-oy)
            tw, th = right-left, bottom-top
            if tw <= 0 or th <= 0:
                self.delete("all")
                return
            tx, ty = ox + left, oy + top
        else:
            # Visible window in source pixels.
            sx0 = max(0.0, (0 - ox) / self.zoom)
            sy0 = max(0.0, (0 - oy) / self.zoom)
            sx1 = min(float(img.width), (vw - ox) / self.zoom)
            sy1 = min(float(img.height), (vh - oy) / self.zoom)
            if sx1 <= sx0 or sy1 <= sy0:
                self.delete("all")
                return

            cx0, cy0 = int(math.floor(sx0)), int(math.floor(sy0))
            cx1, cy1 = int(math.ceil(sx1)), int(math.ceil(sy1))
            tw = max(1, int(round((cx1 - cx0) * self.zoom)))
            th = max(1, int(round((cy1 - cy0) * self.zoom)))
            tx, ty = ox + cx0 * self.zoom, oy + cy0 * self.zoom

        other = self.image_b if self.compare else None
        split = self.split
        levels = self._levels
        size = (tw, th)

        def render():
            def sample(source, pyramid):
                if repeats > 1:
                    return repeat_region(source, period, (left, top, right, bottom), pyramid)
                region = (cx0 * source.width / img.width, cy0 * source.height / img.height,
                          cx1 * source.width / img.width, cy1 * source.height / img.height)
                if tw >= region[2]-region[0]:
                    return source.resize(size, Image.Resampling.NEAREST, box=region)
                return pyramid.tile(source, region, size) if heavy else source.resize(
                    size, Image.Resampling.LANCZOS, box=region)

            tile = sample(img, levels[0])
            if other is not None:
                before = sample(other, levels[1])
                if 'RGBA' in (tile.mode, before.mode):
                    tile, before = tile.convert('RGBA'), before.convert('RGBA')
                local = max(0, min(tw, round(int(vw*split) - tx)))
                if local:
                    tile.paste(before.crop((0, 0, local, th)), (0, 0))
            return tile

        def draw(tile):
            self.delete("all")
            if tile.mode in ("RGBA", "LA", "P"):
                tile = tile.convert("RGBA")
                bg = self._checker(tw, th).copy()
                bg.paste(tile, (0, 0), tile)
                tile = bg

            self._photo = ImageTk.PhotoImage(tile)
            self.create_image(tx, ty, image=self._photo, anchor="nw")

            self._draw_border(ox, oy, dw, dh)
            if self.show_pixel_grid and self.zoom >= 10:
                if repeats > 1:
                    px, py = period[0] / img.width, period[1] / img.height
                    self._draw_pixel_grid(ox, oy, int(left/px), int(top/py),
                                          math.ceil(right/px), math.ceil(bottom/py), px, py)
                else:
                    self._draw_pixel_grid(ox, oy, cx0, cy0, cx1, cy1, self.zoom, self.zoom)
            if repeats > 1 and self.tile_guide:
                outline_tile(self, (ox, oy), period, repeats)
            if self.compare and self.image_b is not None:
                self._draw_split(vw, vh)

        heavy = any(src is not None and src.width * src.height > 2_000_000
                    and src.width > dw / repeats for src in (img, other))
        if heavy:
            self._tiles.submit(render, draw, lambda error: self.report_error(error))
            if not self._tile_poll:
                self._tile_poll = self.after(16, self._poll_tiles)
        else:
            draw(render())

    def report_error(self, error):
        self.winfo_toplevel().report_callback_exception(type(error), error, error.__traceback__)

    def _draw_border(self, ox, oy, dw, dh):
        col = T.mix(T.res(T.c("canvas")), "#FFFFFF" if T.is_dark() else "#000000", 0.16)
        self.create_rectangle(ox - 1, oy - 1, ox + dw, oy + dh,
                              outline=col, width=1)

    def _draw_pixel_grid(self, ox, oy, cx0, cy0, cx1, cy1, px, py):
        col = T.mix(T.res(T.c("canvas")), "#FFFFFF" if T.is_dark() else "#000000", 0.22)
        for i in range(cx0, cx1 + 1):
            x = ox + i * px
            self.create_line(x, oy + cy0 * py, x, oy + cy1 * py,
                             fill=col)
        for j in range(cy0, cy1 + 1):
            y = oy + j * py
            self.create_line(ox + cx0 * px, y, ox + cx1 * px, y,
                             fill=col)

    def _draw_split(self, vw, vh):
        ox, oy, dw, dh = self.geometry_of_image()
        x = vw * self.split
        # Keep the divider inside the image so it reads as a wipe over the
        # picture rather than a line across the whole workspace.
        top = max(0, min(vh, oy))
        bottom = max(0, min(vh, oy + dh))
        acc = T.res(T.accent())
        self.create_line(x, top, x, bottom, fill=acc, width=2, tags="split")
        cy = (top + bottom) / 2
        self.create_oval(x - 15, cy - 15, x + 15, cy + 15, fill=acc,
                         outline="", tags="split")
        self.create_text(x, cy, text="↔", fill=T.res(T.accent_on()),
                         font=(T.FONTS["_raw_ui"], 12, "bold"), tags="split")
        label_y = min(vh - 14, bottom + 10)
        self.create_text(max(10, ox), label_y, anchor="nw", text="BEFORE",
                         fill=T.res(T.c("faint")),
                         font=(T.FONTS["_raw_ui"], 9, "bold"))
        self.create_text(min(vw - 10, ox + dw), label_y, anchor="ne",
                         text="AFTER", fill=T.res(T.c("faint")),
                         font=(T.FONTS["_raw_ui"], 9, "bold"))

    def _draw_empty(self):
        cx, cy = self.winfo_width() // 2, self.winfo_height() // 2
        bg, ink = T.res(T.c('canvas')), T.res(T.c('text'))
        # Whole pixel steps keep the sun and shaded slopes crisp.
        rows = (
            '                              ',
            '                    oooo      ',
            '                   oooooo     ',
            '           #       oooooo     ',
            '          .##      oooooo     ',
            '    .    . ###  .   oooo   .  ',
            '        . .####          +    ',
            '  .    . .+#####   .    +++  .',
            '      . .++######      ++.++  ',
            '   + . .+.+#######  . ++.++++ ',
            '  +++ .+.++########  ++.++++++',
            ' +++.+.++++#########++.+++++++',
            '+++.++.++++##########++++#####',
            '##.++.+++++##########+########',
            '#####++++++###################',
            '#########++###################',
        )
        palette = {' ': bg, '.': T.mix(bg, ink, .27), '+': T.mix(bg, ink, .56),
                   '#': ink, 'o': T.res(T.accent())}
        rgb = {k: tuple(bytes.fromhex(v[1:])) for k, v in palette.items()}
        icon = Image.new('RGB', (30, 16))
        icon.putdata([rgb[c] for row in rows for c in row])
        self._photo = ImageTk.PhotoImage(icon.resize((180, 96), Image.Resampling.NEAREST), master=self)
        self.create_image(cx, cy - 82, image=self._photo, tags='landscape')
        family = T.FONTS['_raw_ui']
        self.create_text(cx, cy, text='Drop an image or video here', fill=ink,
                         font=(family, -21, 'bold'), tags='empty-title')
        self.create_text(cx, cy + 30, text='Or press Ctrl+V to paste an image',
                         fill=T.mix(bg, ink, .72), font=(family, -14), tags='empty-hint')
        for x, action, label, fill, text in (
                (cx - 78, 'image', 'Open image', ink, bg),
                (cx + 78, 'video', 'Open video', T.res(T.c('card')), ink)):
            tag = 'open-' + action
            T.round_rect(self, x - 72, cy + 59, x + 72, cy + 101, 8, fill=fill, outline='', tags=tag)
            self.create_text(x, cy + 80, text=label, fill=text, font=(family, -14, 'bold'), tags=tag)

    def _empty_action(self, event):
        for action in ('image', 'video'):
            box = self.bbox('open-' + action)
            if box and box[0] <= event.x <= box[2] and box[1] <= event.y <= box[3]:
                return action
        return None

    # -- interaction -----------------------------------------------------

    def _near_split(self, x, y) -> bool:
        if not (self.compare and self.image_b is not None):
            return False
        return abs(x - self.winfo_width() * self.split) <= 14

    def _hover(self, e):
        if self.image_a is None and self._empty_action(e):
            self.configure(cursor="hand2")
        elif self._near_split(e.x, e.y):
            self.configure(cursor="sb_h_double_arrow")
        elif self.image_a is not None:
            self.configure(cursor="fleur")
        else:
            self.configure(cursor="")

    def _press(self, e):
        if self.image_a is None:
            action = self._empty_action(e)
            if action and self._on_open:
                self._on_open(action)
            return
        if self._near_split(e.x, e.y):
            self._split_drag = True
            return
        self._drag = (e.x, e.y, self.off_x, self.off_y)

    def _motion(self, e):
        if self._split_drag:
            self.split = max(0.02, min(0.98, e.x / max(1, self.winfo_width())))
            self.redraw()
            return
        if self._drag and self.image_a is not None:
            x0, y0, ox, oy = self._drag
            self.off_x = ox + (e.x - x0)
            self.off_y = oy + (e.y - y0)
            self.redraw()

    def _release(self, _e):
        self._drag = None
        self._split_drag = False

    def _wheel(self, e):
        if self.image_a is None:
            return
        # Keep the point under the cursor anchored while zooming.
        ox, oy, w, h = self.geometry_of_image()
        sx, sy = (e.x - ox) / w, (e.y - oy) / h
        factor = 1.15 if e.delta > 0 else 1 / 1.15
        self.zoom = self._bounded_zoom(self.zoom * factor)
        vw, vh = max(1, self.winfo_width()), max(1, self.winfo_height())
        _, _, dw, dh = self.geometry_of_image()
        self.off_x = e.x - sx * dw - (vw - dw) / 2
        self.off_y = e.y - sy * dh - (vh - dh) / 2
        self.redraw()
        self._emit_zoom()
