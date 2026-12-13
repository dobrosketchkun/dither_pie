"""Texture preview controls and viewport-only repeat rendering."""

import tkinter as tk

import customtkinter as ctk
from PIL import Image

from . import theme as T
from .widgets import Btn, IconBtn, Tooltip


class TileControl(ctk.CTkFrame):
    def __init__(self, master, command):
        super().__init__(master, fg_color='transparent')
        self.command = command
        self.count = tk.IntVar(self, 3)
        self.guide = tk.BooleanVar(self, False)
        self.enabled = False
        self.button = Btn(self, 'Tile', width=49, height=32, command=self.toggle)
        self.button.pack(side='left')
        Tooltip(self.button, 'Tile preview (T)')
        self.options = IconBtn(
            self, 'chev_d', self.popup, size=26, glyph=11, tooltip='Tile layout and outline'
        )
        self.options.pack(side='left')
        self.menu = tk.Menu(self, tearoff=False)
        for n in (2, 3, 5):
            self.menu.add_radiobutton(
                label=f'{n} × {n}', variable=self.count, value=n, command=self.enable
            )
        self.menu.add_separator()
        self.menu.add_checkbutton(label='Outline one tile', variable=self.guide, command=self.enable)

    def popup(self):
        self.menu.tk_popup(self.winfo_rootx(), self.winfo_rooty() + self.winfo_height())

    def toggle(self):
        if self.winfo_ismapped():
            self.set_enabled(not self.enabled)

    def enable(self):
        self.set_enabled(True)

    def set_enabled(self, enabled):
        self.enabled = enabled
        n = self.count.get()
        self.button.configure(
            text=f'{n}×{n}' if enabled else 'Tile',
            fg_color=T.accent_soft() if enabled else T.c('card_alt'),
            text_color=T.accent_text() if enabled else T.c('text'),
        )
        self.command(n if enabled else 1, self.guide.get())


def repeat_region(source, period, bounds, pyramid=None):
    """Render a clipped rectangle in display pixels, sharing identical repeats.

    All copies have the same integer period. Exact shared edges avoid gaps
    and alternating tile widths at non-integer magnifications.
    """
    w, h = period
    left, top, right, bottom = bounds
    pieces = {}
    result = None
    for y in range(top // h * h, bottom, h):
        for x in range(left // w * w, right, w):
            x0, y0 = max(left, x), max(top, y)
            x1, y1 = min(right, x + w), min(bottom, y + h)
            key = x0 - x, y0 - y, x1 - x, y1 - y
            if key not in pieces:
                box = tuple(
                    v * length / step for v, length, step in zip(key, source.size * 2, period * 2)
                )
                size = x1 - x0, y1 - y0
                if pyramid is not None and source.width > w:
                    piece = pyramid.tile(source, box, size)
                else:
                    piece = source.resize(size, Image.Resampling.NEAREST, box=box)
                if piece.mode in ('P', 'LA'):
                    piece = piece.convert('RGBA')
                pieces[key] = piece
            piece = pieces[key]
            if piece.size == (right - left, bottom - top):
                return piece
            if result is None:
                result = Image.new(piece.mode, (right - left, bottom - top))
            result.paste(piece, (x0 - left, y0 - top))
    return result


def outline_tile(canvas, origin, period, count):
    index = (count - 1) // 2
    w, h = period
    x, y = origin[0] + index * w, origin[1] + index * h
    canvas.create_rectangle(x, y, x + w, y + h, outline='black', tags='tile-guide')
    canvas.create_rectangle(x, y, x + w, y + h, outline='white', dash=(4, 4), tags='tile-guide')
