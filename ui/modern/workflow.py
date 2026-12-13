"""Desktop actions for portable recipes and presets."""

from pathlib import Path
from tkinter import filedialog, simpledialog
import json
import tkinter as tk

import customtkinter as ctk
from PIL import Image, ImageTk

from ditherpie.json_store import write_json_atomic
from ditherpie.recipes import normalize, recipe, request_for, starters
from ditherpie.pixelization import NeuralPixelizer, pixelize_regular
from ditherpie.utils import has_actual_transparency
from ui.preview_jobs import LatestPreviewJob
from . import theme as T
from .gallery import title
from .model_setup import ensure_models
from .modal import Dialog
from .widgets import Btn, Label


def recipe_summary(job):
    req = request_for(job)
    pix, resize = job['pixelization'], job['final_resize']
    size = (
        f'{pix["method"].capitalize()} · {pix["max_size"]} px' if pix['enabled'] else 'Original size'
    )
    mode = title(req.mode)
    if 'size' in req.parameters:
        mode += ' · ' + str(req.parameters['size']).replace('x', '×')
    palette = 'Embedded' if req.palette else req.palette_name
    count = len(req.palette) if req.palette else req.count
    colors = f'{palette} · {count} colors' + (' · Gamma on' if req.gamma else '')
    scale = resize['multiplier'] if resize['enabled'] else 1
    return size, mode, colors, f'{scale}×'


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

        if spec and spec[0] == 'neural' and not ensure_models(self):
            return False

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
        return True


class Presets(Dialog):
    def __init__(self, app):
        super().__init__(app, 'Processing presets', size=(740, 488), resizable=True, staged=True)
        self.minsize(680, 466)
        self.app = app
        self.builtins = starters()
        self.saved = dict(app.config.get('presets', default={}))
        self.jobs = LatestPreviewJob()
        self.timer = None
        self.result = None
        self.buttons = {}
        self.body.grid_columnconfigure(0, weight=0)
        self.body.grid_columnconfigure(1, weight=1)
        self.body.grid_rowconfigure(0, weight=1)
        self.library = ctk.CTkScrollableFrame(
            self.body,
            width=202,
            fg_color=T.c('card'),
            scrollbar_button_color=T.c('border'),
            scrollbar_button_hover_color=T.c('dim'),
        )
        self.library.grid(row=0, column=0, sticky='ns', padx=(0, 12))
        self.library.grid_columnconfigure(0, weight=1)

        details = ctk.CTkFrame(self.body, fg_color=T.c('card'))
        details.grid(row=0, column=1, sticky='nsew')
        details.grid_columnconfigure(0, weight=1)
        details.grid_rowconfigure(1, weight=1)
        self.heading = Label(details, '', 'h1', anchor='w', width=1)
        self.heading.grid(row=0, column=0, sticky='ew', padx=14, pady=(8, 6))
        self.rename_btn = Btn(
            details,
            'Rename…',
            variant='subtle',
            width=80,
            height=28,
            command=lambda: self.run(self.rename),
        )
        self.rename_btn.grid(row=0, column=1, padx=(0, 8), pady=(8, 6))
        self.preview = tk.Canvas(
            details, width=1, height=1, highlightthickness=0, bg=T.res(T.c('card_alt'))
        )
        self.preview.grid(row=1, column=0, columnspan=2, sticky='nsew', padx=14)
        self.preview.bind('<Configure>', self.draw)
        info = ctk.CTkFrame(details, fg_color='transparent')
        info.grid(row=2, column=0, columnspan=2, sticky='ew', padx=14, pady=8)
        info.grid_columnconfigure(1, weight=1)
        self.values = []
        for row, label in enumerate(('Pixelization', 'Dithering', 'Palette', 'Output scale')):
            Label(info, label, color=T.c('dim'), height=24).grid(row=row, column=0, sticky='w')
            value = Label(info, '', 'strong', height=24)
            value.grid(row=row, column=1, sticky='e')
            self.values.append(value)

        self.status = Label(self.body, '', 'small', T.c('dim'), wraplength=620, height=20)
        self.status.grid(row=1, column=0, columnspan=2, sticky='w', pady=(5, 0))
        tools = ctk.CTkFrame(self.footer, fg_color='transparent')
        tools.grid(row=0, column=0, sticky='w')
        for label, action in [
            ('Save current settings…', self.save),
            ('Import…', self.load),
            ('Export…', self.export),
        ]:
            Btn(
                tools,
                label,
                width=160 if action == self.save else 84,
                command=lambda f=action: self.run(f),
            ).pack(side='left', padx=(0, 6))
        self.apply_btn = Btn(
            self.footer,
            'Apply preset',
            variant='primary',
            width=120,
            command=lambda: self.run(self.apply),
        )
        self.batch_btn = Btn(self.footer, 'Batch…', width=85, command=self.batch)
        self.add_actions(
            Btn(self.footer, 'Close', variant='subtle', width=60, command=self.close),
            self.batch_btn, self.apply_btn
        )
        self.refresh(next(iter(self.builtins)))
        self._show_staged()

    def run(self, action):
        try:
            action()
        except Exception as error:
            self.status.configure(text=str(error))

    def refresh(self, name):
        self.options = {**self.builtins, **self.saved}
        for widget in self.library.winfo_children():
            widget.destroy()
        self.buttons.clear()
        row = 0
        for group, names in [('SAVED', reversed(self.saved)), ('BUILT-IN', self.builtins)]:
            if group == 'SAVED' and not self.saved:
                continue
            Label(self.library, group, 'eyebrow', T.c('dim')).grid(
                row=row, column=0, sticky='w', padx=14, pady=(6, 2)
            )
            row += 1
            for key in names:
                button = Btn(
                    self.library,
                    key,
                    variant='subtle',
                    width=1,
                    height=38,
                    anchor='w',
                    border_spacing=10,
                    command=lambda k=key: self.select(k),
                )
                button.grid(row=row, column=0, sticky='ew', padx=5, pady=1)
                self.buttons[key] = button
                row += 1
        self.select(name)
        self.library.update_idletasks()
        self.library._parent_canvas.yview_moveto(0 if name in self.saved else 1)

    def select(self, name):
        self.selected = name
        for key, button in self.buttons.items():
            selected = key == name
            button.configure(
                fg_color=T.accent_soft() if selected else 'transparent',
                hover_color=T.accent_soft_hi() if selected else T.c('card_hi'),
                text_color=T.accent_text() if selected else T.c('text'),
            )
        self.heading.configure(text=name if len(name) <= 32 else name[:29] + '…')
        if name in self.saved:
            self.rename_btn.grid()
        else:
            self.rename_btn.grid_remove()
        self.jobs.invalidate()
        self.result = None
        self.draw()
        self.apply_btn.configure(state='disabled')
        for value in self.values:
            value.configure(text='—')
        self.run(lambda: self.describe(name))

    def describe(self, name):
        job = normalize(self.options[name])
        req = request_for(job)
        for label, text in zip(self.values, recipe_summary(job)):
            label.configure(text=text)
        source = self.app.current_image
        if source is not None:
            self.apply_btn.configure(state='normal')
        self.status.configure(
            text='Dithering preview · scaled down'
            if source is not None
            else 'Sample preview · Choose Batch to process files or open an image to apply.'
        )

        def compute():
            if source is None:
                path = Path(__file__).resolve().parents[2] / 'models' / 'reference.png'
                with Image.open(path) as sample:
                    image = sample.convert('RGB')
            else:
                image = source
            factor = min(224 / image.width, 180 / image.height, 1)
            size = max(1, round(image.width * factor)), max(1, round(image.height * factor))
            draft = image.resize(size, Image.Resampling.BICUBIC) if factor < 1 else image
            return req.render(draft)

        def ready(result):
            self.result = result
            self.draw()

        self.jobs.submit(
            compute, ready, lambda exc: self.status.configure(text=f'Preview unavailable · {exc}')
        )
        if self.timer is None:
            self.timer = self.after(25, self.poll)

    def poll(self):
        self.jobs.poll()
        self.timer = self.after(25, self.poll) if self.jobs.busy else None

    def draw(self, event=None):
        canvas = self.preview
        canvas.delete('all')
        w, h = canvas.winfo_width(), canvas.winfo_height() - 22
        if self.result is None or min(w, h) < 1:
            return
        image, colors = self.result
        factor = min(w / image.width, h / image.height)
        size = max(1, round(image.width * factor)), max(1, round(image.height * factor))
        self.photo = ImageTk.PhotoImage(image.resize(size, Image.Resampling.NEAREST), master=canvas)
        canvas.create_image(w // 2, h // 2, image=self.photo)
        canvas.create_rectangle(0, h, w, h + 6, fill=T.res(T.c('card')), outline='')
        for i, color in enumerate(colors):
            canvas.create_rectangle(
                i * w / len(colors),
                h + 6,
                (i + 1) * w / len(colors),
                h + 22,
                fill='#%02x%02x%02x' % tuple(color),
                outline='',
            )

    def close(self):
        if self.timer is not None:
            self.after_cancel(self.timer)
        self.jobs.close()
        super().close()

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
        old = self.selected
        if old not in self.saved:
            raise ValueError('Apply a starting preset and save your own copy first.')
        self.store(self.saved[old], old)

    def load(self):
        path = filedialog.askopenfilename(parent=self, filetypes=[('Recipe', '*.json')])
        if path:
            self.store(json.loads(Path(path).read_text(encoding='utf-8')), suggested=Path(path).stem)

    def export(self):
        path = filedialog.asksaveasfilename(
            parent=self, defaultextension='.json', initialfile=self.selected + '.json'
        )
        if path:
            write_json_atomic(path, normalize(self.options[self.selected]))
            self.status.configure(text='Recipe exported')

    def batch(self):
        self.close()
        self.app.open_batch(self.selected)

    def apply(self):
        if self.app.apply_recipe(self.options[self.selected]):
            self.close()
