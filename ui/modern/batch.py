"""Still image batches reuse the same CLI processor as a single recipe."""

from pathlib import Path
from queue import SimpleQueue
from threading import Event
from tkinter import filedialog
import customtkinter as ctk
from ui.preview_jobs import LatestPreviewJob
from .model_setup import ensure_models
from .modal import Dialog
from .widgets import Btn, Label


def plan(paths, folder, suffix):
    if not suffix or any(c in suffix for c in '/\\:*?"<>|'):
        raise ValueError('Choose a valid filename suffix.')
    reserved = {Path(path).resolve() for path in paths}
    jobs = []
    for path in paths:
        out = Path(folder) / (Path(path).stem + suffix + '.png')
        if out.exists() or out.resolve() in reserved:
            raise ValueError(f'Output collision at {out.name}. Change the suffix or folder.')
        reserved.add(out.resolve())
        jobs.append((path, out))
    return jobs


def process(jobs, recipe, stop, log):
    from ditherpie.dither_cli import process_single_image
    from ditherpie.processing_config import validate_config

    failures = []
    for index, (source, target) in enumerate(jobs, 1):
        if stop.is_set():
            return 'Cancelled after %d files' % (index - 1), failures
        log.put(f'{index}/{len(jobs)}  {Path(source).name} → {target.name}')
        try:
            job = validate_config(
                dict(recipe, input=str(source), output=str(target)), Path.cwd() / 'job.json'
            )
            if target.exists() or not process_single_image(job):
                raise ValueError('Destination exists or processing failed')
        except Exception as error:
            failures.append(f'{Path(source).name} · {error}')
    return f'Finished {len(jobs)} files', failures


class Batch(Dialog):
    def __init__(self, app):
        super().__init__(app, 'Batch · current processing settings', size=(640, 480), resizable=True)
        self.stop = Event()
        self.jobs = LatestPreviewJob()
        self.log = SimpleQueue()
        self.body.grid_rowconfigure(2, weight=1)
        Label(self.body, 'Output suffix · PNG', 'small').grid(row=0, column=0, sticky='w')
        self.suffix = ctk.CTkEntry(self.body)
        self.suffix.grid(row=1, column=0, sticky='ew')
        self.suffix.insert(0, '_dithered')
        self.output = ctk.CTkTextbox(self.body)
        self.output.grid(row=2, column=0, sticky='nsew', pady=8)
        self.add_actions(
            Btn(self.footer, 'Stop after current', command=self.stop.set),
            Btn(self.footer, 'Choose images…', command=self.start),
        )
        self.token = self.after(100, self.poll)

    def start(self):
        if self.jobs.busy:
            return
        paths = filedialog.askopenfilenames(
            parent=self, filetypes=[('Stills', '*.png *.bmp *.jpeg *.jpg *.webp *.tif *.tiff')]
        )
        folder = paths and filedialog.askdirectory(parent=self)
        if not folder:
            return
        try:
            recipe = self.master.current_recipe()
            jobs = plan(paths, folder, self.suffix.get())
        except Exception as error:
            self.log.put(str(error))
            return
        pix = recipe['pixelization']
        if pix['enabled'] and pix['method'] == 'neural' and not ensure_models(self):
            return
        self.stop.clear()
        stop, log = self.stop, self.log

        def done(result):
            status, failures = result
            log.put(f'{status} · {len(failures)} failures')
            for line in failures:
                log.put(line)

        self.jobs.submit(lambda: process(jobs, recipe, stop, log), done, lambda e: log.put(str(e)))

    def poll(self):
        self.jobs.poll()
        while not self.log.empty():
            self.output.insert('end', self.log.get() + '\n')
            self.output.see('end')
        self.token = self.after(100, self.poll)

    def close(self):
        if self.jobs.busy:
            self.stop.set()
            self.log.put('Waiting for current image…')
            return
        self.after_cancel(self.token)
        self.jobs.close()
        super().close()
