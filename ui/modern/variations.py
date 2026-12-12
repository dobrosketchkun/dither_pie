"""Session-only preview history. Entries share immutable source revisions."""

from dataclasses import dataclass
from math import ceil
from tkinter import filedialog
from PIL import Image, ImageDraw, ImageOps
import customtkinter as ctk

from ditherpie.utils import save_image_atomic
from .modal import Dialog
from .widgets import Btn, Label


@dataclass
class Revision:
    original: Image.Image
    pixelized: Image.Image | None
    request: object
    result: tuple
    settings: dict
    method: str | None
    spec: tuple | None
    plan: object
    path: str | None
    video: dict | None

    @property
    def source(self):
        return self.pixelized or self.original


class History:
    def __init__(self, budget=192 << 20):
        self.entries = []
        self.budget = budget

    def find(self, source, request):
        return next(
            (v.result for v in self.entries if v.source is source and v.request == request), None
        )

    def add(self, item):
        self.entries = [item] + [
            v
            for v in self.entries
            if not (
                v.source is item.source and v.request == item.request and v.settings == item.settings
            )
        ]
        seen = set()
        total = 0
        for i, v in enumerate(self.entries):
            for image in (v.original, v.source, v.result[0]):
                if id(image) not in seen:
                    seen.add(id(image))
                    total += image.width * image.height * 4
            if total > self.budget or i >= 24:
                del self.entries[i:]
                break


def sheet(items, width=320, height=224, columns=3):
    cols = min(len(items), columns)
    out = Image.new('RGB', (cols * width, ceil(len(items) / cols) * height), '#202329')
    draw = ImageDraw.Draw(out)
    for i, (name, image) in enumerate(items):
        tile = ImageOps.contain(image, (width - 16, height - 36), Image.Resampling.NEAREST)
        x, y = (i % cols) * width, (i // cols) * height
        out.paste(
            tile,
            (x + (width - tile.width) // 2, y + 8),
            tile.getchannel('A') if 'A' in tile.getbands() else None,
        )
        draw.text((x + 10, y + height - 23), name, fill='white')
    return out


class Comparison(Dialog):
    def __init__(self, parent, title):
        super().__init__(parent, title, size=(800, 620), resizable=True)
        self.body.grid_rowconfigure(0, weight=1)
        self.samples = ctk.CTkScrollableFrame(self.body, fg_color='transparent')
        self.samples.grid(row=0, column=0, sticky='nsew')
        self._images, self.items, self.picks = [], {}, {}
        for col in range(3):
            self.samples.grid_columnconfigure(col, weight=1)
        self.status = Label(self.footer, 'Select versions to compare', 'small', wraplength=250)
        self.status.grid(row=0, column=0, sticky='w')
        self.add_actions(
            Btn(self.footer, 'Compare', command=self.compare),
            Btn(self.footer, 'Save sheet', command=self.save_sheet),
        )

    def add_tile(self, index, name, image, action, favorite=False):
        self.items[name] = image
        thumb = ImageOps.contain(image, (190, 120), Image.Resampling.NEAREST)
        photo = ctk.CTkImage(light_image=thumb, dark_image=thumb, size=thumb.size)
        self._images.append(photo)
        frame = ctk.CTkFrame(self.samples, fg_color='transparent')
        frame.grid(row=index // 3, column=index % 3, padx=4, pady=6, sticky='ew')
        Btn(frame, name, image=photo, compound='top', height=155, command=action).pack(fill='x')
        pick = ctk.CTkCheckBox(
            frame,
            text='Favorite' if favorite else 'Select',
            command=self.changed,
            checkbox_width=17,
            checkbox_height=17,
        )
        pick.pack(pady=4)
        self.picks[name] = pick
        if favorite and name in self.master.config.get('favorites', default=[]):
            pick.select()

    def changed(self):
        pass

    def selection(self):
        return [(n, img) for n, img in self.items.items() if self.picks[n].get()] or list(
            self.items.items()
        )

    def compare(self):
        items = self.selection()
        if not items:
            return
        dialog = Dialog(self, 'Side by side', size=(940, 670), resizable=True)
        dialog.body.grid_rowconfigure(0, weight=1)
        scroll = ctk.CTkScrollableFrame(dialog.body)
        scroll.grid(sticky='nsew')
        for i, (name, image) in enumerate(items):
            tile = ImageOps.contain(image, (410, 300), Image.Resampling.NEAREST)
            ctk.CTkLabel(
                scroll, text=name, compound='top', image=ctk.CTkImage(tile, size=tile.size)
            ).grid(row=i // 2, column=i % 2, padx=6, pady=8)

    def save_sheet(self):
        items = self.selection()
        if not items:
            return
        path = filedialog.asksaveasfilename(
            parent=self, defaultextension='.png', initialfile='comparison.png'
        )
        if path:
            try:
                save_image_atomic(sheet(items), path)
                self.status.configure(text='Sheet saved')
            except (OSError, ValueError) as error:
                self.status.configure(text=str(error))


class Versions(Comparison):
    def __init__(self, app):
        super().__init__(app, 'History · choose a thumbnail to restore')
        self.rows = {}
        for i, item in enumerate(app.history.entries):
            name = f'{len(app.history.entries) - i} · {item.request.mode} · {len(item.result[1])}c'
            self.rows[name] = item
            self.add_tile(i, name, item.result[0], lambda v=item: self.restore(v))
        if not self.rows:
            self.status.configure(text='Generate a preview to begin.')
        Btn(self.footer, 'Save images', command=self.export).grid(row=0, column=3, padx=6)

    def export(self):
        from pathlib import Path

        folder = filedialog.askdirectory(parent=self)
        if folder:
            for name, image in self.selection():
                path = Path(folder) / f'variation-{name.split()[0]}-{self.rows[name].request.mode}.png'
                try:
                    from tempfile import TemporaryDirectory
                    import os

                    with TemporaryDirectory(dir=folder) as tmp:
                        staged = Path(tmp) / path.name
                        image.save(staged, 'PNG')
                        os.link(staged, path)
                except OSError as error:
                    self.status.configure(text=str(error))
                    return
            self.status.configure(text='Images saved')

    def restore(self, v):
        app = self.master
        self.close()
        app._image_jobs.invalidate()
        app._image_busy = False
        app._cancel_image_status()
        app._source_loaded(v.original, v.path, v.video)
        app._reset_processing(v.pixelized, v.method, spec=v.spec, plan=v.plan)
        app._set_recipe_controls(v.settings)
        app.dithered_image, app.last_palette = v.result
        app._rendered_request = v.request
        app._preview_dirty = False
        app.show_view('Dithered')
        app._update_resize_preview()
        app._refresh_capabilities()
        app.set_status('History restored')
