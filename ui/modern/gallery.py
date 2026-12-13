"""Inspect algorithms at a shared magnification and position."""

from dataclasses import replace
from functools import lru_cache
from pathlib import Path
import tkinter as tk
from tkinter import filedialog

import customtkinter as ctk
from PIL import Image, ImageTk

from ditherpie.dithering_lib import DitherMode
from ditherpie.render_engine import generate_palette
from ui.preview_jobs import LatestPreviewJob
from ditherpie.utils import save_image_atomic
from . import theme as T, winchrome
from .modal import Dialog
from .tiling import TileControl, outline_tile, repeat_region
from ditherpie.comparison import sheet
from .widgets import Btn, Label, Segmented, make_menu


@lru_cache(maxsize=1)
def gallery_images():
    images = []
    for mode in DitherMode:
        path = Path(__file__).parent / 'assets' / 'gallery' / (mode.value + '.png')
        with Image.open(path) as sample:
            images.append((mode.value, sample.copy()))
    return images


def title(name):
    return {'none': 'Nearest color', 'IGN': 'Interleaved gradient noise'}.get(
        name, name.replace('_', ' ').capitalize()
    )


def viewport(size, area, zoom, center):
    """Return a bounded source box and its display rectangle in canvas pixels."""
    ratio = min(area[0] / size[0], area[1] / size[1]) * zoom
    box, extent, origin = [], [], []
    for length, available, middle in zip(size, area, center):
        visible = min(length, available / ratio)
        start = max(0, min(length - visible, middle * length - visible / 2))
        box.append((start, min(length, start + visible)))
        extent.append(max(1, round(visible * ratio)))
        origin.append((available - extent[-1]) // 2)
    return (box[0][0], box[1][0], box[0][1], box[1][1]), tuple(extent), tuple(origin)


def draft_source(source):
    if max(source.size) <= 320:
        return source
    from PIL import ImageOps
    return ImageOps.contain(source, (320, 320))


class Pane:
    def __init__(self, gallery, index):
        self.gallery = gallery
        self.index = index
        self.frame = ctk.CTkFrame(gallery.stage, fg_color=T.c('card'))
        self.frame.grid_columnconfigure(0, weight=1)
        self.frame.grid_rowconfigure(1, weight=1)
        self.menu = make_menu(self.frame, list(gallery.titles), command=self.select, width=110)
        self.menu.grid(row=0, column=0, sticky='ew', padx=6, pady=6)
        self.pick = ctk.CTkCheckBox(
            self.frame,
            text='Favorite',
            width=83,
            checkbox_width=16,
            checkbox_height=16,
            command=self.favorite,
        )
        self.pick.grid(row=0, column=1, padx=5)
        Btn(
            self.frame,
            'Apply',
            variant='primary',
            width=70,
            height=32,
            command=lambda: gallery._choose(self.name),
        ).grid(row=0, column=2, padx=6)
        self.canvas = tk.Canvas(
            self.frame,
            width=1,
            height=1,
            highlightthickness=0,
            bg=T.res(T.c('canvas')),
            cursor='crosshair',
        )
        self.canvas.grid(row=1, column=0, columnspan=3, sticky='nsew', padx=5, pady=(0, 5))
        self.canvas.bind('<Configure>', lambda _: gallery.redraw())
        self.canvas.bind('<ButtonPress-1>', self.press)
        self.canvas.bind('<B1-Motion>', self.pan)
        self.canvas.bind('<Double-Button-1>', lambda _: gallery.fit())
        for event in ('<MouseWheel>', '<Button-4>', '<Button-5>'):
            self.canvas.bind(event, self.wheel)
        self.canvas.bind('<ButtonRelease-1>', self.release)
        self.name = self.photo = self.drag = self.image = None

    def select(self, name):
        self.gallery.visible[self.index] = self.gallery.titles[name]
        self.gallery.refresh()

    def favorite(self):
        self.gallery.favorite(self.name, self.pick.get())

    def set(self, name):
        self.name = name
        self.menu.configure(
            values=[
                title(n)
                for n in self.gallery.names
                if not self.gallery.only.get() or n in self.gallery.favorites
            ]
        )
        self.menu.set(title(name))
        if name in self.gallery.favorites:
            self.pick.select()
        else:
            self.pick.deselect()

    def draw(self):
        g = self.gallery
        area = self.canvas.winfo_width(), self.canvas.winfo_height()
        if min(area) < 2:
            return
        self.canvas.delete('all')
        self.image = g.detail.get(self.name) if g.native.get() else g.items.get(self.name)
        if self.image is None:
            self.photo = None
            self.canvas.create_text(
                area[0] // 2,
                area[1] // 2,
                fill=T.res(T.c('dim')),
                text=g.errors.get(self.name, 'Rendering…'),
                width=max(1, area[0] - 32),
            )
            return
        if g.repeats == 1:
            box, size, origin = viewport(self.image.size, area, g.zoom, g.center)
            tile = self.image.resize(size, Image.Resampling.NEAREST, box=box)
        else:
            period = tuple(max(1, round(d * g.zoom / g.repeats)) for d in self.dimensions())
            # In Fit, rounding a tile up can clip the last repeat by a pixel or two.
            if g.zoom == 1 and not g.pixel_scale:
                period = tuple(max(1, min(p, limit // g.repeats)) for p, limit in zip(period, area))
            width, height = (p * g.repeats for p in period)
            size = min(area[0], width), min(area[1], height)
            origin = (area[0] - size[0]) // 2, (area[1] - size[1]) // 2
            left = max(0, min(width-size[0], round(g.center[0]*width - size[0]/2)))
            top = max(0, min(height-size[1], round(g.center[1]*height - size[1]/2)))
            tile = repeat_region(self.image, period, (left, top, left+size[0], top+size[1]))
        self.photo = ImageTk.PhotoImage(tile, master=self.canvas)
        self.canvas.create_image(*origin, anchor='nw', image=self.photo)
        if g.repeats > 1 and g.tile_guide:
            outline_tile(self.canvas, (origin[0]-left, origin[1]-top), period, g.repeats)

    def dimensions(self):
        w, h = self.image.size
        scale = min(self.canvas.winfo_width() / w, self.canvas.winfo_height() / h)
        return w * scale, h * scale

    def press(self, event):
        if self.image:
            self.drag = (event.x, event.y, self.gallery.center)
            self.canvas.configure(cursor='fleur')

    def release(self, _):
        self.drag = None
        self.canvas.configure(cursor='crosshair')

    def pan(self, event):
        if self.drag and self.image:
            x, y, (cx, cy) = self.drag
            w, h = self.dimensions()
            z = self.gallery.zoom
            self.gallery.move(cx + (x - event.x) / (w * z), cy + (y - event.y) / (h * z), self)

    def wheel(self, event):
        if self.image:
            w, h = self.dimensions()
            anchor = (
                (event.x - self.canvas.winfo_width() / 2) / w,
                (event.y - self.canvas.winfo_height() / 2) / h,
            )
            self.gallery.magnify(1.25 if event.num == 4 or event.delta > 0 else 0.8, self, anchor)
        return 'break'


class ModeGallery(Dialog):
    def __init__(self, app):
        super().__init__(app, 'Dithering algorithms', size=(1120, 790), resizable=True,
                         staged=True, maximizable=True)
        self.app = app
        self.minsize(760, 490)
        self.area = winchrome.work_area(app) or (
            0,
            0,
            self.winfo_screenwidth(),
            self.winfo_screenheight(),
        )
        scale = app._get_window_scaling()
        self.geometry(
            '%dx%d'
            % (min(1580, int(self.area[2] * 0.92 / scale)), min(1040, int(self.area[3] * 0.91 / scale)))
        )
        self.source = app.pixelized_image or app.current_image
        self.names = [mode.value for mode in DitherMode]
        self.titles = {title(n): n for n in self.names}
        self.favorites = set(app.config.get('favorites', default=[])).intersection(self.names)
        self.visible = self.names[:2]
        self.zoom, self.center = 1.0, (0.5, 0.5)
        self.pixel_scale = False
        self.repeats, self.tile_guide = 1, False
        self.jobs = LatestPreviewJob()
        self.timer = self.paint = None
        self.items, self.detail, self.errors = {}, {}, {}
        self.small = None
        if self.source is None:
            self.items.update(gallery_images())
        else:
            app._commit_numbers()
            self.request = app._request_snapshot()
            self.params = {k: dict(v) for k, v in app.dither_parameters.items()}

        self.body.grid_rowconfigure(1, weight=1)
        toolbar = ctk.CTkFrame(self.body, fg_color='transparent')
        toolbar.grid(row=0, column=0, sticky='ew', pady=(0, 8))
        self.layout = Segmented(
            toolbar, ['1', '2', '4'], value='2', seg_width=36, command=lambda _: self.page(0)
        )
        self.layout.pack(side='left')
        self.only = ctk.CTkCheckBox(
            toolbar,
            text='Favorites only',
            width=112,
            checkbox_width=16,
            checkbox_height=16,
            command=self.filter,
        )
        self.only.pack(side='left', padx=10)
        self.native = ctk.CTkCheckBox(
            toolbar,
            text='Full resolution',
            width=120,
            checkbox_width=16,
            checkbox_height=16,
            command=self.resolution,
        )
        self.native.pack(side='left')
        self.tile_control = TileControl(toolbar, self.set_tiling)
        self.tile_control.pack(side='left', padx=4)
        self.bind('<Key-t>', lambda _: self.tile_control.toggle())
        if self.source is None:
            self.native.configure(state='disabled')
        Btn(toolbar, 'Fit', width=50, command=self.fit).pack(side='right')
        Btn(toolbar, '1:1', width=46, command=self.actual_size).pack(side='right', padx=(4, 0))
        Btn(toolbar, '+', width=36, command=lambda: self.magnify(1.25)).pack(side='right', padx=4)
        self.level = Label(toolbar, '1×', 'strong', width=58)
        self.level.pack(side='right')
        Btn(toolbar, '−', width=36, command=lambda: self.magnify(0.8)).pack(side='right', padx=4)
        self.stage = ctk.CTkFrame(self.body, fg_color='transparent')
        self.stage.grid(row=1, column=0, sticky='nsew')
        self.panes = []
        self.opening = True
        self.status = Label(self.footer, '', 'small', justify='left', wraplength=340)
        self.status.grid(row=0, column=0, sticky='w')
        self.counter = Label(self.footer, '', 'strong', width=85)
        self.save = Btn(self.footer, 'Save sheet', width=100, command=self.save_sheet)
        self.add_actions(
            Btn(self.footer, 'Previous', width=88, command=lambda: self.page(-1)),
            self.counter,
            Btn(self.footer, 'Next', width=88, command=lambda: self.page(1)),
            self.save,
        )
        self.bind('<Left>', lambda _: self.page(-1))
        self.bind('<Right>', lambda _: self.page(1))
        self.bind('<Key-f>', lambda _: self.fit())
        self.page(0)
        self._show_staged()
        self.opening = False
        self.schedule()

    def selection(self):
        results = self.detail if self.native.get() else self.items
        return [(n, results[n]) for n in self.sheet_names() if n in results]

    def sheet_names(self):
        if self.native.get():
            return list(dict.fromkeys(self.visible))
        return [n for n in self.names if not self.favorites or n in self.favorites]

    def save_sheet(self):
        if self.app._export_jobs.busy:
            self.status.configure(text="An export is already in progress")
            return
        path = filedialog.asksaveasfilename(
            parent=self, defaultextension='.png', initialfile='comparison.png'
        )
        if not path:
            return
        # Render missing drafts only for an explicit sheet export. The app
        # owns the write so closing this dialog cannot interrupt the file.
        items = dict(self.selection())
        names = self.sheet_names()
        source = self.source
        request = getattr(self, 'request', None)
        params = getattr(self, 'params', {})
        small = self.small

        def compute():
            if len(items) < len(names):
                colors = request.palette or generate_palette(source, request.palette_name, request.count)
                sample = small or draft_source(source)
                for name in names:
                    if name not in items:
                        mode = replace(request, mode=name, parameters=params.get(name, {}), palette=colors)
                        items[name] = mode.render(sample)[0]
            save_image_atomic(sheet([(name, items[name]) for name in names]), path)

        self.status.configure(text='Saving sheet in background…')
        def report(message):
            if self.winfo_exists():
                self.status.configure(text=message)
        self.app._export_image(path, compute, report)

    def filter(self):
        if not self.favorites:
            self.only.deselect()
        self.page(0)

    def favorite(self, name, on):
        if on:
            self.favorites.add(name)
        else:
            self.favorites.discard(name)
        self.app.config.set('favorites', value=[n for n in self.names if n in self.favorites])
        if self.only.get():
            self.filter()
        else:
            self.refresh()

    def resolution(self):
        self.errors.clear()
        if not self.native.get() and self.pixel_scale:
            self.fit()
        self.refresh()

    def page(self, step):
        pool = [n for n in self.names if not self.only.get() or n in self.favorites]
        count = int(self.layout.get())
        first = pool.index(self.visible[0]) if self.visible[0] in pool else 0
        pages = (len(pool) + count - 1) // count
        start = ((first // count + step) % pages) * count
        self.visible = pool[start : start + count]
        self.refresh()

    def refresh(self):
        count = len(self.visible)
        self.only.configure(state='normal' if self.favorites else 'disabled')
        for i in range(2):
            self.stage.grid_columnconfigure(
                i, weight=int(i == 0 or count > 1), uniform='cols' if i == 0 or count > 1 else ''
            )
            self.stage.grid_rowconfigure(
                i, weight=int(i == 0 or count > 2), uniform='rows' if i == 0 or count > 2 else ''
            )
        while len(self.panes) < count:
            self.panes.append(Pane(self, len(self.panes)))
        for i, pane in enumerate(self.panes):
            if i >= count:
                pane.frame.grid_remove()
                pane.photo = pane.image = None
                continue
            pane.set(self.visible[i])
            pane.frame.grid(row=i // 2, column=i % 2, sticky='nsew', padx=4, pady=4)
        self.detail = {k: v for k, v in self.detail.items() if k in self.visible and self.native.get()}
        if self.native.get() and self.small is self.source:
            self.detail.update({n: self.items[n] for n in self.visible if n in self.items})
        self.counter.configure(
            text=' · '.join(str(self.names.index(n) + 1) for n in self.visible)
            + ' / '
            + str(len(self.names))
        )
        self.redraw()
        if not self.opening:
            self.schedule()

    def redraw(self):
        if self.paint is None:
            self.paint = self.after(16, self.draw)

    def draw(self):
        self.paint = None
        if self.pixel_scale:
            pane = self.panes[0]
            image = self.source or self.items[pane.name]
            self.zoom = self.repeats * max(
                image.width / pane.canvas.winfo_width(), image.height / pane.canvas.winfo_height()
            )
        for pane in self.panes[: len(self.visible)]:
            pane.draw()

    def move(self, x, y, pane):
        w, h = pane.dimensions()

        def bound(pos, available, length):
            edge = min(0.5, available / (2 * length * self.zoom))
            return max(edge, min(1 - edge, pos))

        self.center = (bound(x, pane.canvas.winfo_width(), w), bound(y, pane.canvas.winfo_height(), h))
        self.redraw()

    def magnify(self, factor, pane=None, anchor=(0.0, 0.0)):
        old = self.zoom
        self.pixel_scale = False
        self.zoom = 1.0 if not factor else min(max(32.0, old), max(min(1.0, old), old * factor))
        self.level.configure(text=f'{self.zoom:.2f}'.rstrip('0').rstrip('.') + '×')
        pane = pane or next((p for p in self.panes if p.image), None)
        if pane:
            delta = 1 / old - 1 / self.zoom
            self.move(self.center[0] + delta * anchor[0], self.center[1] + delta * anchor[1], pane)

    def set_tiling(self, repeats, guide):
        if repeats != self.repeats:
            self.repeats = repeats
            self.fit()
        self.tile_guide = guide
        self.redraw()

    def actual_size(self):
        if self.source is not None:
            self.native.select()
            self.resolution()
        self.pixel_scale = True
        self.level.configure(text='1:1')
        self.redraw()

    def fit(self):
        self.center = (0.5, 0.5)
        self.magnify(0)

    def _poll(self):
        self.timer = None
        if self.source is not (self.app.pixelized_image or self.app.current_image):
            self.close()
            return
        self.jobs.poll()
        if self.jobs.busy and self.timer is None:
            self.timer = self.after(25, self._poll)

    def schedule(self):
        ready = len(self.selection()) == len(self.sheet_names())
        self.save.configure(state='normal' if ready or not self.native.get() else 'disabled')
        if self.source is None:
            self.status.configure(text='Samples · wheel to zoom, drag to pan')
            return
        native = bool(self.native.get())
        store = self.detail if native else self.items
        # Offscreen diffusion modes can monopolize Python for seconds.
        name = next((n for n in self.visible if n not in store and n not in self.errors), None)
        label = 'Full resolution' if native else 'Drafts'
        self.status.configure(
            text=f'{label} · wheel to zoom, drag to pan'
            + (f'\nRendering {title(name)}…' if name else '')
        )
        if not name or self.jobs.busy:
            return
        request = replace(self.request, mode=name, parameters=self.params.get(name, {}))
        source, small = self.source, self.small

        def compute():
            colors = request.palette or generate_palette(source, request.palette_name, request.count)
            sample = source if native else small or draft_source(source)
            result = replace(request, palette=colors).render(source if native else sample)[0]
            return sample, colors, result

        def done(value):
            sample, colors, result = value
            self.request = replace(self.request, palette=colors)
            if not native:
                self.small = sample
                self.items[name] = result
            if name in self.visible and self.native.get() and (native or sample is self.source):
                self.detail[name] = result
            if name in self.visible:
                self.redraw()
            self.schedule()

        def failed(error):
            self.errors[name] = str(error)
            self.redraw()
            self.schedule()

        self.jobs.submit(compute, done, failed)
        if self.timer is None:
            self.timer = self.after(25, self._poll)

    def _choose(self, name):
        self.app.dither_mode.set(name)
        self.app._on_dither_mode_changed(name)
        self.close()

    def close(self):
        for token in (self.timer, self.paint):
            if token:
                self.after_cancel(token)
        self.jobs.close()
        super().close()
