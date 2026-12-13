"""Modal neural setup. All imports of PyTorch, hashing and I/O run off the Tk thread."""

import os
from queue import SimpleQueue
import subprocess
import sys
from threading import Event
from time import monotonic

import customtkinter as ctk

from ditherpie.pixelization import NeuralPixelizer
from models import download as weights
from models.verify_models import SIZES, destination, verified_path
from ui.preview_jobs import LatestPreviewJob
from .modal import Dialog
from .widgets import Btn, Label


def ensure_models(parent, manage=False):
    if not manage and NeuralPixelizer.is_loaded():
        return True
    owner = parent.grab_current()
    dialog = ModelSetup(owner or parent, manage)
    parent.wait_window(dialog)
    if owner is not None and owner.winfo_exists():
        owner.grab_set()
    return dialog.ready


def inspect_models():
    weights.check_runtime()
    installed, missing = {}, []
    for name in SIZES:
        try:
            installed[name] = verified_path(name)
        except (FileNotFoundError, ValueError):
            missing.append(name)
    folder = destination() if missing else next(iter(installed.values())).parent
    return installed, missing, folder


class ModelSetup(Dialog):
    def __init__(self, parent, manage=False):
        super().__init__(parent, 'Neural pixelization models', size=(560, 270), staged=True)
        self.manage = manage
        self.ready = False
        self.stop = Event()
        self.jobs = LatestPreviewJob()
        self.updates = SimpleQueue()
        self.timer = None
        self.folder = None
        self.heading = Label(self.body, '', 'h1')
        self.heading.grid(row=0, column=0, sticky='w')
        self.detail = Label(self.body, '', wraplength=510, justify='left')
        self.detail.grid(row=1, column=0, sticky='w', pady=7)
        self.progress = ctk.CTkProgressBar(self.body, height=7)
        self.progress.grid(row=2, column=0, sticky='ew', pady=6)
        self.info = Label(self.body, '', 'small', wraplength=500, justify='left')
        self.info.grid(row=3, column=0, sticky='w')
        self.open_btn = Btn(self.footer, 'Open folder', width=100, command=self.open_folder)
        self.open_btn.grid(row=0, column=0, sticky='w')
        self.cancel = Btn(self.footer, 'Cancel', width=90, command=self.close)
        self.action = Btn(self.footer, '', variant='primary', width=170)
        self.add_actions(self.cancel, self.action)
        self.check()
        self._show_staged()
        self.timer = self.after(70, self.poll)

    def check(self):
        self.action.grid_remove()
        self.open_btn.configure(state='disabled')
        self.heading.configure(text='Checking neural pixelization…')
        self.detail.configure(
            text='Loading PyTorch and checking local files. The first check may take a moment.'
        )
        self.progress.grid()
        self.progress.configure(mode='indeterminate')
        self.progress.start()
        self.info.configure(text='')
        self.progress.set(0)
        self.jobs.submit(inspect_models, self.checked, self.failed)

    def checked(self, result):
        installed, self.missing, self.folder = result
        self.progress.stop()
        self.progress.configure(mode='determinate')
        self.open_btn.configure(state='normal')
        if not self.missing:
            self.ready = True
            if not self.manage:
                self.close()
                return
            self.heading.configure(text='Both models verified')
            self.detail.configure(text='\n'.join(str(path) for path in installed.values()))
            self.info.configure(text=f'{sum(SIZES.values()) / 1e6:.1f} MB installed · SHA-256 verified')
            self.progress.set(1)
            self.cancel.configure(text='Done')
            return
        self.progress.grid_remove()
        size = sum(SIZES[name] for name in self.missing)
        self.heading.configure(text=f'Download {size / 1e6:.1f} MB from Hugging Face?')
        self.detail.configure(
            text='Dither Pie will save and verify these files for future use.\n'
            + '   ·   '.join(self.missing)
        )
        self.info.configure(text=f'Save to {self.folder}')
        self.action.configure(
            text='Download' if self.manage else 'Download and continue', command=self.start
        )
        self.action.grid()

    def start(self):
        self.action.grid_remove()
        self.progress.grid()
        self.heading.configure(text='Downloading neural models…')
        self.detail.configure(text='Connecting to Hugging Face…')
        self.info.configure(text='')
        self.progress.set(0)
        updates, names, folder, stop = self.updates, self.missing, self.folder, self.stop

        def transfer():
            started = monotonic()
            offsets = {}

            def report(name, received, total):
                offsets.setdefault(name, received)
                elapsed = monotonic() - started
                size = sum(SIZES[n] for n in names[: names.index(name)]) + received
                speed = (size - sum(offsets.values())) / max(0.01, elapsed)
                updates.put((name, received, total, speed))

            weights.download(names, folder, report, stop)

        self.jobs.submit(transfer, lambda _: self.check(), self.failed)

    def poll(self):
        self.timer = None
        latest = None
        while not self.updates.empty():
            latest = self.updates.get()
        if latest and not self.stop.is_set():
            name, done, total, speed = latest
            self.progress.set(done / total)
            self.detail.configure(text=f'{name}   ·   {done / 1e6:.1f} / {total / 1e6:.1f} MB')
            if done == total:
                self.info.configure(text='Verifying SHA-256…')
            elif speed > 0:
                self.info.configure(
                    text=f'{speed / 1e6:.1f} MB/s   ·   {(total - done) / speed:.0f} s left for this file'
                )
        self.jobs.poll()
        if self.winfo_exists():
            if self.stop.is_set() and not self.jobs.busy:
                self.close()
            else:
                self.timer = self.after(70, self.poll)

    def failed(self, error):
        self.progress.stop()
        self.progress.grid_remove()
        self.heading.configure(text='Model setup failed')
        self.detail.configure(text=str(error)[:280])
        self.info.configure(text='')
        self.action.configure(text='Retry', command=self.check)
        self.action.grid()

    def open_folder(self):
        try:
            if sys.platform == 'win32':
                os.startfile(self.folder)
            else:
                subprocess.Popen(['open' if sys.platform == 'darwin' else 'xdg-open', str(self.folder)])
        except OSError as error:
            self.info.configure(text=str(error))

    def close(self):
        if self.jobs.busy:
            self.stop.set()
            self.jobs.invalidate()
            self.cancel.configure(state='disabled')
            self.heading.configure(text='Cancelling…')
            return
        if self.timer is not None:
            self.after_cancel(self.timer)
        self.progress.stop()
        self.jobs.close()
        super().close()
