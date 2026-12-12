"""Edit a working copy of any palette, including generated palettes."""

from colorsys import rgb_to_hsv
from tkinter import colorchooser, filedialog, simpledialog
import customtkinter as ctk
import numpy as np
from ditherpie.color_tools import load_colors, save_colors, usage, coordinates
from ditherpie.recipes import EMBEDDED
from ditherpie.render_engine import generate_palette
from ui.preview_jobs import LatestPreviewJob
from .modal import Dialog
from .widgets import Btn, Label


class Swatches(Dialog):
    def __init__(self, app):
        super().__init__(app, 'Palette studio', size=(780, 590), resizable=True)
        self.source = app.pixelized_image or app.current_image
        self.colors = [tuple(map(int, c)) for c in (app._selected_palette_colors() or [])]
        self.pinned = set()
        self.jobs = LatestPreviewJob()
        self.body.grid_rowconfigure(1, weight=1)
        toolbar = ctk.CTkFrame(self.body, fg_color='transparent')
        toolbar.grid(row=0, column=0, sticky='ew', pady=6)
        self.sorter = ctk.CTkOptionMenu(
            toolbar, values=['Hue', 'Brightness', 'Saturation', 'Usage'], command=self.sort
        )
        self.sorter.pack(side='left')
        for title, action in [
            ('Add', self.add),
            ('Merge', self.merge),
            ('Regenerate', self.regenerate),
            ('Import', self.load),
            ('Export', self.save),
        ]:
            Btn(toolbar, title, command=lambda f=action: self.run(f), width=100).pack(
                side='left', padx=4
            )
        self.gridbox = ctk.CTkScrollableFrame(self.body)
        self.gridbox.grid(row=1, column=0, sticky='nsew')
        self.status = Label(self.footer, 'Pin colors before regenerating.', 'small', wraplength=360)
        self.status.grid(row=0, column=0, sticky='w')
        self.add_actions(
            Btn(self.footer, 'Cancel', command=self.close),
            Btn(self.footer, 'Use and lock colors', command=self.apply, variant='primary'),
        )
        self.stats = {}
        self.refresh()
        if not self.colors and self.source:
            name, count, source = app.palette_var.get(), int(app.colors_entry.get()), self.source

            def ready(colors):
                self.colors = [tuple(map(int, c)) for c in colors]
                self.refresh()

            self.jobs.submit(lambda: generate_palette(source, name, count), ready, self.error)
        self.timer = self.after(60, self.poll)

    def poll(self):
        self.jobs.poll()
        self.timer = self.after(60, self.poll)

    def close(self):
        self.after_cancel(self.timer)
        self.jobs.close()
        super().close()

    def run(self, action):
        try:
            action()
        except Exception as error:
            self.status.configure(text=str(error))

    def refresh(self):
        self.jobs.invalidate()
        self.stats = {}
        self.draw()
        colors, source = list(self.colors), self.source
        if colors and source:

            def done(values):
                self.stats = dict(zip(colors, values))
                for color, label in self.labels:
                    label.configure(text=f'{self.stats[color]:.1f}%')

            self.jobs.submit(lambda: usage(source, colors), done, self.error)

    def error(self, error):
        self.status.configure(text=str(error))

    def draw(self):
        for child in self.gridbox.winfo_children():
            child.destroy()
        self.labels = []
        for i, color in enumerate(self.colors):
            frame = ctk.CTkFrame(self.gridbox)
            frame.grid(row=i // 3, column=i % 3, padx=4, pady=4)
            text = '#' + bytes(color).hex()
            ctk.CTkButton(
                frame,
                text=text,
                width=78,
                fg_color=text,
                hover=False,
                text_color='white' if np.dot(color, [0.299, 0.587, 0.114]) < 140 else 'black',
                command=lambda index=i: self.edit(index),
            ).pack(side='left')
            label = Label(frame, f'{self.stats.get(color, 0):.1f}%', 'small', width=48)
            self.labels.append((color, label))
            label.pack(side='left')
            pin = ctk.CTkCheckBox(
                frame,
                text='Pin',
                width=50,
                checkbox_width=16,
                checkbox_height=16,
                command=lambda c=color: self.pinned.symmetric_difference_update([c]),
            )
            pin.pack(side='left')
            if color in self.pinned:
                pin.select()
            Btn(frame, '×', width=28, command=lambda n=i: self.remove(n)).pack(side='left')

    def edit(self, i):
        old = self.colors[i]
        rgb, _ = colorchooser.askcolor('#' + bytes(old).hex(), parent=self)
        if rgb:
            self.pinned.discard(old)
            self.colors[i] = tuple(map(int, rgb))
            self.refresh()

    def remove(self, i):
        if len(self.colors) > 1:
            self.pinned.discard(self.colors.pop(i))
            self.refresh()

    def add(self):
        rgb, _ = colorchooser.askcolor(parent=self)
        if rgb and len(self.colors) < 256:
            self.colors.append(tuple(map(int, rgb)))
            self.refresh()

    def sort(self, name):
        def key(color):
            h, s, v = rgb_to_hsv(*(x / 255 for x in color))
            return {'Hue': h, 'Saturation': -s, 'Brightness': -v, 'Usage': -self.stats.get(color, 0)}[
                name
            ]

        self.colors.sort(key=key)
        self.draw()

    def merge(self):
        threshold = simpledialog.askfloat(
            'Merge', 'Maximum OKLab distance', initialvalue=0.035, minvalue=0, maxvalue=1, parent=self
        )
        if threshold is None:
            return
        keep = [c for c in self.colors if c in self.pinned]
        for c in self.colors:
            if c not in keep and all(
                np.linalg.norm(coordinates(c) - coordinates(k)) > threshold for k in keep
            ):
                keep.append(c)
        self.colors = keep
        self.refresh()

    def regenerate(self):
        if self.source is None:
            return
        keep = [c for c in self.colors if c in self.pinned]
        n = max(len(keep), int(self.master.colors_entry.get()))
        source = self.source

        def done(colors):
            self.colors = list(dict.fromkeys(keep + list(colors)))[:n]
            self.refresh()

        self.jobs.submit(lambda: generate_palette(source, 'Median Cut', n), done, self.error)

    def load(self):
        path = filedialog.askopenfilename(
            parent=self, filetypes=[('Palettes', '*.hex *.png *.gpl *.act')]
        )
        if path:
            self.colors = load_colors(path)
            self.pinned.clear()
            self.refresh()

    def save(self):
        if self.colors:
            path = filedialog.asksaveasfilename(
                parent=self,
                defaultextension='.hex',
                filetypes=[(f.upper(), '*.' + f) for f in ('hex', 'gpl', 'act', 'png')],
            )
            if path:
                save_colors(path, self.colors)

    def apply(self):
        if self.colors:
            self.master._embedded = tuple(self.colors)
            self.master._refresh_palettes()
            self.master.palette_var.set(EMBEDDED)
            self.close()
