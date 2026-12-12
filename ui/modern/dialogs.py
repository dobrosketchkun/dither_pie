"""Searchable actions and an algorithm gallery rendered by the real library."""
from functools import lru_cache
from pathlib import Path
import tkinter as tk

import customtkinter as ctk
from PIL import Image

from dithering_lib import DitherMode
from .variations import Comparison, Versions
from ui.preview_jobs import LatestPreviewJob
from dataclasses import replace
from . import theme as T, winchrome
from .widgets import Btn, Label, make_entry


class Modal(winchrome.StableTitlebar, ctk.CTkToplevel):
    def __init__(self, app, title, size):
        super().__init__(app)
        self.title(title)
        self.geometry(size)
        self.configure(fg_color=T.c('bg'))
        self.transient(app)
        self.protocol('WM_DELETE_WINDOW', self.close)
        self.bind('<Escape>', lambda _: self.close())

    def show(self):
        self.wait_visibility()
        self.grab_set()

    def close(self):
        self.grab_release()
        self.destroy()


@lru_cache(maxsize=1)
def gallery_images():
    images = []
    for mode in DitherMode:
        path = Path(__file__).parent / 'assets' / 'gallery' / (mode.value + '.png')
        with Image.open(path) as sample:
            images.append((mode.value, sample.copy()))
    return images


class ModeGallery(Comparison):
    def __init__(self, app):
        super().__init__(app, 'Dithering algorithms')
        self.app = app
        self.jobs = LatestPreviewJob()
        self.timer = None
        self.source = app.pixelized_image or app.current_image
        if self.source is None:
            for i, (name, image) in enumerate(gallery_images()):
                self.add_tile(i, name, image, lambda n=name: self._choose(n), True)
            self.status.configure(text='Sample artwork')
            return
        app._commit_numbers()
        self.request = app._request_snapshot()
        self.params = {k: dict(v) for k, v in app.dither_parameters.items()}
        self.modes = list(DitherMode)
        self._next()
        self._poll()

    def changed(self):
        pending = [name for name in self.app.config.get('favorites', default=[]) if name not in self.picks]
        self.app.config.set('favorites', value=pending + [n for n, choice in self.picks.items() if choice.get()])

    def _poll(self):
        self.timer = None
        self.jobs.poll()
        if self.jobs.busy:
            self.timer = self.after(25, self._poll)

    def _next(self):
        if self.source is not (self.app.pixelized_image or self.app.current_image):
            self.close()
            return
        if not self.modes:
            self.status.configure(text='Drafts · click a mode to apply')
            return
        name = self.modes.pop(0).value
        self.status.configure(text=f'Rendering {name}…')
        request = replace(self.request, mode=name, parameters=self.params.get(name, {}))
        source = self.source
        small = getattr(self, 'small', None)
        def compute():
            from PIL import ImageOps
            from render_engine import generate_palette
            colors = request.palette or generate_palette(source, request.palette_name, request.count)
            sample = small or source
            if small is None and (source.width > 160 or source.height > 112):
                sample = ImageOps.contain(source, (160, 112))
            return sample, colors, replace(request, palette=colors).render(sample)[0]

        def done(value):
            self.small, colors, image = value
            self.request = replace(self.request, palette=colors)
            self.add_tile(len(self.items), name, image, lambda: self._choose(name), True)
            self._next()

        def failed(error):
            self.app.set_status(f'{name}: {error}', 'warn')
            self._next()
        self.jobs.submit(compute, done, failed)

    def close(self):
        if self.timer:
            self.after_cancel(self.timer)
        self.jobs.close()
        super().close()

    def _choose(self, name):
        self.app.dither_mode.set(name)
        self.app._on_dither_mode_changed(name)
        self.close()

class CommandPalette(Modal):
    def __init__(self, app):
        super().__init__(app, 'Commands', '500x480')
        self.commands = [
            ('Edit or lock colors', app.open_swatches),
            ('Processing history', lambda: Versions(app)), ('Algorithm gallery', lambda: ModeGallery(app)),
            ('Processing presets', app.open_presets),
            ('Open image', app.load_image), ('Open video', app.load_video),
            ('Paste image', app.paste_image), ('Copy active image', app.copy_image),
            ('Random video frame', app.load_random_frame), ('Pixelize', app._on_pixelize_regular),
            ('Neural pixelize', app._on_pixelize_neural), ('Pixelization editor', app._on_pixelization_editor),
            ('Pixel Snapper', app._on_pixel_snapper),
            ('Update preview', app._on_apply_dithering), ('Save image', app.save_image),
            ('Process video', app._apply_to_video_workflow), ('Fit image', app.image_viewer.fit),
            ('Before / after', app.toggle_compare), ('Preferences', app.open_settings)]
        self.entry = make_entry(self, placeholder='Search commands')
        self.entry.pack(fill='x', padx=16, pady=16)
        self.body = ctk.CTkScrollableFrame(self, fg_color='transparent')
        self.body.pack(fill='both', expand=True, padx=12, pady=(0, 12))
        self.entry.bind('<KeyRelease>', lambda _: self._filter())
        self.entry.bind('<Return>', self._first)
        self._filter()
        self.show()
        self.entry.focus_set()

    def _filter(self):
        query = self.entry.get().lower()
        self.filtered = [(name, action) for name, action in self.commands if query in name.lower()]
        for child in self.body.winfo_children():
            child.destroy()
        for name, action in self.filtered:
            Btn(self.body, name, command=lambda f=action: self._run(f)).pack(fill='x', pady=3)

    def _run(self, action):
        self.close()
        action()

    def _first(self, _event=None):
        if self.filtered:
            self._run(self.filtered[0][1])
        return 'break'
