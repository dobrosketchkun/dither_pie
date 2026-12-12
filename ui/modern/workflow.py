"""Desktop actions for portable recipes and presets."""

from pathlib import Path
from tkinter import filedialog, simpledialog
import json
import customtkinter as ctk

from json_store import write_json_atomic
from recipes import normalize, recipe, request_for, starters
from pixelization import NeuralPixelizer, pixelize_regular
from utils import has_actual_transparency
from .modal import Dialog
from .widgets import Btn, Label


class Workflow:
    def open_presets(self):
        Presets(self)

    def current_recipe(self):
        self._commit_numbers()
        if self.pixelized_image and not self._pixelize_spec:
            raise ValueError(
                'Manual edits and Snapper results need a flattened input. '
                'Copy the pixelized view and paste it first.'
            )
        scale = int(self.resize_multiplier_entry.get()) if self.final_resize_var.get() else 1
        return recipe(self._request_snapshot(), self._pixelize_spec, scale)

    def _set_recipe_controls(self, job):
        req = request_for(job)
        pix, resize = job['pixelization'], job['final_resize']
        for entry, value in (
            (self.max_size_entry, pix['max_size']),
            (self.colors_entry, req.count),
            (self.resize_multiplier_entry, resize['multiplier']),
        ):
            field = next(item for item in self._numbers if item.entry is entry)
            field.var.set(value)
            field._sync_entry()
        self.final_resize_var.set(resize['enabled'])
        self.gamma_var.set(req.gamma)
        self.dither_parameters[req.mode] = dict(req.parameters)
        self.dither_mode.set(req.mode)
        self._build_parameters()
        self._update_dither_settings_button_state()
        self._embedded = req.palette
        self.palette_var.set(req.palette_name)
        self._cancel_preview()
        self._refresh_palettes()
        self._update_resize_preview()

    def apply_recipe(self, data):
        job = normalize(data)
        source = self.current_image
        if source is None:
            raise ValueError('Open an image or video before applying a preset.')
        pix = job['pixelization']
        spec = (pix['method'], pix['max_size']) if pix['enabled'] else None

        if spec and spec[0] == 'neural' and self.source_has_alpha:
            raise ValueError('Neural pixelization requires opaque input.')

        def compute():
            if not spec:
                return None
            if spec[0] == 'regular':
                return pixelize_regular(source, spec[1])
            if has_actual_transparency(source):
                raise ValueError('Neural pixelization requires opaque input.')
            return NeuralPixelizer().pixelize(source, spec[1])

        def ready(image):
            self._reset_processing(image, spec[0] if spec else None, spec=spec)
            self._set_recipe_controls(job)
            self.show_view('Pixelized' if image else 'Original')
            self._on_apply_dithering()

        self._begin_image_job(compute, ready, 'Applying preset…')


class Presets(Dialog):
    def __init__(self, app):
        super().__init__(app, 'Processing presets', size=(630, 535), resizable=True)
        self.app = app
        self.builtins = starters()
        self.saved = dict(app.config.get('presets', default={}))
        self.body.grid_rowconfigure(1, weight=1)
        self.menu = ctk.CTkOptionMenu(self.body, values=list(self.builtins), command=self.describe)
        self.menu.grid(sticky='ew')
        self.description = Label(self.body, '', 'body', justify='left', wraplength=480)
        self.description.grid(row=1, column=0, sticky='w')
        self.status = Label(self.body, '', 'small', wraplength=540)
        self.status.grid(row=2, column=0, sticky='w')
        for i, (title, action) in enumerate(
            [
                ('Save current settings as…', self.save),
                ('Rename saved preset', self.rename),
                ('Import recipe…', self.load),
                ('Export selected recipe…', self.export),
            ]
        ):
            Btn(self.body, title, command=lambda f=action: self.run(f)).grid(
                row=i + 3, column=0, sticky='ew', pady=3
            )
        self.add_actions(
            Btn(self.footer, 'Close', command=self.close),
            Btn(self.footer, 'Apply', variant='primary', command=lambda: self.run(self.apply)),
        )
        self.refresh(next(iter(self.builtins)))

    def run(self, action):
        try:
            action()
        except Exception as error:
            self.status.configure(text=str(error))

    def refresh(self, name):
        self.options = {**self.builtins, **self.saved}
        self.menu.configure(values=list(self.options))
        self.menu.set(name)
        self.run(lambda: self.describe(name))

    def describe(self, name):
        job = normalize(self.options[name])
        req = request_for(job)
        pix = job['pixelization']
        size = f'{pix["method"]} · {pix["max_size"]} px' if pix['enabled'] else 'Original size'
        self.description.configure(text=f'{size}\n{req.mode} · {req.count} colors\n{req.palette_name}')
        self.status.configure(text='')

    def store(self, job, old=None, suggested=''):
        job = normalize(job)
        name = simpledialog.askstring('Save preset', 'Name', initialvalue=old or suggested, parent=self)
        if not name:
            return
        name = name.strip()
        if not name or (name in self.options and name != old):
            raise ValueError('Choose a unique preset name.')
        updated = dict(self.saved)
        if old:
            del updated[old]
        updated[name] = job
        self.app.config.set('presets', value=updated)
        try:
            self.app.config.save()
        except OSError:
            self.app.config.set('presets', value=self.saved)
            raise
        self.saved = updated
        self.refresh(name)

    def save(self):
        self.store(self.app.current_recipe())

    def rename(self):
        old = self.menu.get()
        if old not in self.saved:
            raise ValueError('Apply a starting preset and save your own copy first.')
        self.store(self.saved[old], old)

    def load(self):
        path = filedialog.askopenfilename(parent=self, filetypes=[('Recipe', '*.json')])
        if path:
            self.store(json.loads(Path(path).read_text(encoding='utf-8')), suggested=Path(path).stem)

    def export(self):
        path = filedialog.asksaveasfilename(
            parent=self, defaultextension='.json', initialfile=self.menu.get() + '.json'
        )
        if path:
            write_json_atomic(path, normalize(self.options[self.menu.get()]))
            self.status.configure(text='Recipe exported')

    def apply(self):
        self.app.apply_recipe(self.options[self.menu.get()])
        self.close()
