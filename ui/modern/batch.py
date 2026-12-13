"""Review a still-image batch before running the same pipeline as the CLI."""

from pathlib import Path
from queue import SimpleQueue
from threading import Event
import tkinter as tk
from tkinter import filedialog

import customtkinter as ctk

from ditherpie.recipes import normalize, starters
from ui.preview_jobs import LatestPreviewJob
from . import theme as T
from .modal import Dialog
from .model_setup import ensure_models
from .widgets import Btn, Card, Label, make_entry, make_menu
from .workflow import recipe_summary


STILLS = ('.png', '.bmp', '.jpeg', '.jpg', '.webp', '.tif', '.tiff')
FORMATS = {'PNG': '.png', 'WebP · lossless': '.webp', 'TIFF': '.tiff'}
CURRENT = 'Current settings'


def folder_images(folder):
    return sorted(
        (p for p in Path(folder).iterdir() if p.suffix.lower() in STILLS and p.is_file()),
        key=lambda p: p.name.casefold(),
    )


def plan(paths, folder, suffix, extension='.png'):
    if not suffix.strip() or any(c in suffix for c in '/\\:*?"<>|'):
        raise ValueError('Choose a valid filename suffix.')
    if extension not in FORMATS.values():
        raise ValueError('Choose an output format.')
    if not Path(folder).is_dir():
        raise ValueError('Choose an existing output folder.')
    reserved = {Path(path).resolve() for path in paths}
    jobs = []
    for path in paths:
        out = Path(folder) / (Path(path).stem + suffix + extension)
        resolved = out.resolve()
        if out.exists() or out.is_symlink():
            raise ValueError(f'{out.name} already exists. Change the suffix or folder.')
        if resolved in reserved:
            raise ValueError(
                f'Conflicting filename {out.name}. Remove a duplicate or rename the source.'
            )
        reserved.add(resolved)
        jobs.append((path, out))
    return jobs


def process(jobs, recipe, stop, log):
    from ditherpie.dither_cli import process_single_image
    from ditherpie.processing_config import validate_config

    failures = []
    for index, (source, target) in enumerate(jobs):
        if stop.is_set():
            return f'Stopped after {index} of {len(jobs)}', failures, index
        log.put((index, f'Processing {index + 1} of {len(jobs)} · {Path(source).name}'))
        try:
            job = validate_config(
                dict(recipe, input=str(source), output=str(target)), Path.cwd() / 'job.json'
            )
            if target.exists() or not process_single_image(job, batch=True):
                raise ValueError('Destination exists or processing failed')
        except Exception as error:
            failures.append((index, str(error)))
    return f'Finished {len(jobs)} of {len(jobs)}', failures, len(jobs)


class Batch(Dialog):
    def __init__(self, app, preset=None):
        super().__init__(app, 'Batch images', size=(910, 590), resizable=True, staged=True)
        self.minsize(820, 550)
        self.stop = Event()
        self.jobs = LatestPreviewJob()
        self.log = SimpleQueue()
        self.paths = []
        self.folder = None
        self.recipe = None
        self.controls = []
        self.body.grid_rowconfigure(0, weight=1)
        self.body.grid_rowconfigure(1, weight=1)
        self._inputs()
        self._settings(app, preset)
        self._destination()
        self.status = Label(self.footer, '', 'body', anchor='w', justify='left', wraplength=470)
        self.status.grid(row=0, column=0, sticky='w')
        self.close_btn = Btn(self.footer, 'Close', width=85, variant='subtle', command=self.close)
        self.start_btn = Btn(self.footer, 'Start batch', variant='primary', command=self.start)
        self.add_actions(self.close_btn, self.start_btn)
        self.progress = ctk.CTkProgressBar(self.body, height=6, progress_color=T.accent())
        self.progress.grid(row=2, column=0, columnspan=2, sticky='ew', pady=(12, 0))
        self.review()
        self._show_staged()
        self.token = self.after(80, self.poll)

    def _inputs(self):
        card = Card(self.body, 'Input images', 'folder')
        card.grid(row=0, column=0, rowspan=2, sticky='nsew', padx=(0, 12))
        b = card.body
        b.grid_rowconfigure(1, weight=1)
        bar = ctk.CTkFrame(b, fg_color='transparent')
        bar.grid(row=0, column=0, sticky='ew')
        for text, action in [('Add files…', self.add_files), ('Add folder…', self.add_folder)]:
            button = Btn(bar, text, width=112, command=action)
            button.pack(side='left', padx=(0, 6))
            self.controls.append(button)
        self.count = Label(bar, '0 images', 'strong')
        self.count.pack(side='right')
        box = ctk.CTkFrame(b, fg_color=T.c('card_alt'))
        box.grid(row=1, column=0, sticky='nsew', pady=(10, 6))
        self.files = tk.Listbox(
            box,
            width=1,
            height=4,
            selectmode='extended',
            exportselection=False,
            font=T.f('body'),
            highlightthickness=0,
            borderwidth=0,
            bg=T.res(T.c('card_alt')),
            fg=T.res(T.c('text')),
            selectbackground=T.res(T.accent_soft()),
            selectforeground=T.res(T.accent_text()),
        )
        scrollbar = ctk.CTkScrollbar(box, command=self.files.yview)
        scrollbar.pack(side='right', fill='y')
        self.files.configure(yscrollcommand=scrollbar.set)
        self.files.pack(fill='both', expand=True, padx=(8, 0), pady=8)
        self.empty = Label(
            box,
            'Add still images or choose a folder.\nSubfolders are excluded.',
            color=T.c('dim'),
            justify='center',
        )
        self.empty.place(relx=0.5, rely=0.5, anchor='center')
        self.files.bind('<<ListboxSelect>>', lambda _: self.show_file())
        self.files.bind('<Delete>', lambda _: self.remove() if not self.jobs.busy else None)
        self.detail = Label(
            b, '', 'small', T.c('dim'), anchor='w', width=1, height=34, wraplength=360, justify='left'
        )
        self.detail.grid(row=2, column=0, sticky='ew')
        actions = ctk.CTkFrame(b, fg_color='transparent')
        actions.grid(row=3, column=0, sticky='ew')
        for text, action in [('Remove selected', self.remove), ('Clear', lambda: self.set_paths([]))]:
            button = Btn(actions, text, variant='subtle', width=105, command=action)
            button.pack(side='left', padx=(0, 8))
            self.controls.append(button)

    def _settings(self, app, preset):
        card = Card(self.body, 'Processing preset', 'palette', width=350)
        card.grid(row=0, column=1, sticky='nsew')
        b = card.body
        builtins = starters()
        saved = app.config.get('presets', default={})
        self.options = {CURRENT: None}
        for group, presets in [('Saved', saved), ('Built-in', builtins)]:
            self.options.update({f'{group} · {name}': data for name, data in presets.items()})
        self.choice = make_menu(b, list(self.options), command=lambda _: self.review(), width=330)
        self.choice.configure(dynamic_resizing=False)
        self.choice.grid(row=0, column=0, columnspan=2, sticky='ew', pady=(0, 6))
        self.controls.append(self.choice)
        if preset is None:
            self.choice.set(CURRENT)
        else:
            group = 'Saved' if preset in saved else 'Built-in'
            self.choice.set(f'{group} · {preset}')
        self.values = []
        for i, name in enumerate(('Pixelization', 'Dithering', 'Palette', 'Output scale'), 1):
            Label(b, name, color=T.c('dim'), height=25).grid(row=i, column=0, sticky='w')
            value = Label(b, '', 'strong', height=25, wraplength=225, justify='right')
            value.grid(row=i, column=1, sticky='e')
            self.values.append(value)

    def _destination(self):
        card = Card(self.body, 'Output', 'save')
        card.grid(row=1, column=1, sticky='nsew', pady=(12, 0))
        b = card.body
        b.grid_columnconfigure(1, weight=1)
        self.browse = Btn(b, 'Choose output folder…', width=330, command=self.choose_destination)
        self.browse.grid(row=0, column=0, columnspan=2, sticky='ew')
        self.location = Label(
            b,
            'Existing files are never overwritten.',
            'small',
            T.c('dim'),
            width=1,
            anchor='w',
            wraplength=330,
            justify='left',
        )
        self.location.grid(row=1, column=0, columnspan=2, sticky='ew')
        Label(b, 'Filename suffix', color=T.c('dim')).grid(row=2, column=0, sticky='w')
        Label(b, 'Format', color=T.c('dim')).grid(row=2, column=1, sticky='w', padx=(8, 0))
        self.suffix_text = tk.StringVar(self, '_dithered')
        self.suffix = make_entry(b, width=155, textvariable=self.suffix_text)
        self.suffix.grid(row=3, column=0, sticky='ew')
        self.suffix_text.trace_add('write', lambda *_: self.review())
        self.format = make_menu(b, list(FORMATS), width=155, command=lambda _: self.review())
        self.format.grid(row=3, column=1, sticky='ew', padx=(8, 0))
        self.controls.extend((self.browse, self.format, self.suffix))
        self.example = Label(b, '', 'small', T.c('dim'), width=1, anchor='w')
        self.example.grid(row=4, column=0, columnspan=2, sticky='ew', pady=(5, 0))

    def add_files(self):
        paths = filedialog.askopenfilenames(
            parent=self, filetypes=[('Still images', ' '.join('*' + s for s in STILLS))]
        )
        if paths:
            self.set_paths(self.paths + [Path(p) for p in paths])

    def add_folder(self):
        folder = filedialog.askdirectory(parent=self, title='Add images from folder')
        if not folder:
            return
        self.stop.clear()
        self.busy('Reading folder…')

        def added(paths):
            self.idle()
            if self.stop.is_set():
                self.status.configure(text='Folder scan cancelled.')
            elif paths:
                self.set_paths(self.paths + paths)
            else:
                self.status.configure(text='No supported still images in that folder.')

        self.jobs.submit(lambda: folder_images(folder), added, self.failed)

    def choose_destination(self):
        folder = filedialog.askdirectory(parent=self, title='Choose output folder')
        if folder:
            self.folder = Path(folder)
            self.location.configure(
                text=str(self.folder) if len(str(self.folder)) < 80 else '…' + str(self.folder)[-78:]
            )
            self.browse.configure(text='Change output folder…')
            self.review()

    def remove(self):
        selected = set(self.files.curselection())
        if selected:
            self.set_paths([p for i, p in enumerate(self.paths) if i not in selected])

    def set_paths(self, paths):
        self.paths = list(dict.fromkeys(paths))
        self.files.delete(0, 'end')
        if self.paths:
            self.empty.place_forget()
            self.files.insert('end', *(p.name for p in self.paths))
        else:
            self.empty.place(relx=0.5, rely=0.5, anchor='center')
        self.count.configure(text=f'{len(self.paths)} image' + ('' if len(self.paths) == 1 else 's'))
        self.review()

    def show_file(self):
        selected = self.files.curselection()
        text = ''
        if selected:
            i = selected[0]
            text = self.failures.get(i, str(self.paths[i]))
        self.detail.configure(text=text if len(text) <= 110 else text[:45] + '…' + text[-62:])

    def review(self):
        if self.jobs.busy:
            return
        for i in getattr(self, 'failures', {}):
            if i < len(self.paths):
                self.files.itemconfigure(i, foreground=T.res(T.c('text')))
        self.failures = {}
        self.show_file()
        self.progress.set(0)
        self.progress.grid_remove()
        stem = self.paths[0].stem if self.paths else 'image'
        example = f'{stem}{self.suffix.get()}{FORMATS[self.format.get()]}'
        self.example.configure(
            text=example if len(example) <= 42 else example[:15] + '…' + example[-24:]
        )
        self.recipe = None
        try:
            name = self.choice.get()
            recipe = self.master.current_recipe() if name == CURRENT else normalize(self.options[name])
            summary = recipe_summary(recipe)
            self.recipe = recipe
            if not self.paths:
                status = 'Add images to begin.'
            elif not self.folder:
                status = 'Choose an output folder.'
            elif not self.suffix.get().strip():
                status = 'Enter a filename suffix.'
            else:
                status = ''
        except Exception as error:
            summary = ['—'] * len(self.values)
            status = str(error)
        for label, text in zip(self.values, summary):
            label.configure(text=text)
        self.status.configure(
            text=status or 'Ready. Existing files will be protected.', text_color=T.c('text')
        )
        self.start_btn.configure(
            state='disabled' if status else 'normal',
            fg_color=T.c('card_alt') if status else T.c('solid'),
        )

    def busy(self, text):
        for control in self.controls:
            control.configure(state='disabled')
        self.status.configure(text=text, text_color=T.c('text'))
        self.close_btn.configure(text='Stop', command=self.request_stop)
        self.start_btn.configure(state='disabled')

    def request_stop(self):
        self.stop.set()
        self.status.configure(text='Stopping after the current operation…')
        self.close_btn.configure(state='disabled')

    def idle(self):
        # Discard any progress queued just before the worker returned.
        self.log = SimpleQueue()
        for control in self.controls:
            control.configure(state='normal')
        self.close_btn.configure(text='Close', command=self.close, state='normal')
        self.review()

    def start(self):
        if self.jobs.busy:
            return
        self.review()
        if self.start_btn.cget('state') == 'disabled':
            return
        recipe = self.recipe
        paths, folder = self.paths.copy(), self.folder
        suffix, extension = self.suffix.get(), FORMATS[self.format.get()]
        stop, log = self.stop, self.log
        stop.clear()
        self.busy('Checking output names…')
        self.progress.grid()

        def checked(jobs):
            pix = recipe['pixelization']
            if stop.is_set() or (
                pix['enabled'] and pix['method'] == 'neural' and not ensure_models(self)
            ):
                self.idle()
                self.status.configure(text='Batch cancelled.')
                return
            self.jobs.submit(lambda: process(jobs, recipe, stop, log), self.done, self.failed)

        self.jobs.submit(lambda: plan(paths, folder, suffix, extension), checked, self.failed)

    def done(self, result):
        status, failures, completed = result
        self.idle()
        self.progress.grid()
        self.progress.set(completed / len(self.paths))
        self.failures = dict(failures)
        if failures:
            for i in self.failures:
                self.files.itemconfigure(i, foreground=T.res(T.c('err')))
            self.files.selection_clear(0, 'end')
            self.files.selection_set(failures[0][0])
            self.files.see(failures[0][0])
            self.show_file()
            status += f' · {len(failures)} failed. Select a red row for details.'
        self.status.configure(text=status, text_color=T.c('err') if failures else T.c('text'))

    def failed(self, error):
        self.idle()
        self.status.configure(text=str(error), text_color=T.c('err'))

    def poll(self):
        latest = None
        while not self.log.empty():
            latest = self.log.get()
        if latest and not self.stop.is_set():
            index, message = latest
            self.status.configure(text=message)
            self.progress.set(index / len(self.paths))
        self.jobs.poll()
        self.token = self.after(80, self.poll)

    def close(self):
        if self.jobs.busy:
            self.request_stop()
            return
        self.after_cancel(self.token)
        self.jobs.close()
        super().close()
