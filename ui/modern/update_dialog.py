"""Downloads a newer release and restarts into it. Packaged releases only."""

from queue import SimpleQueue
from threading import Event
from time import monotonic
import webbrowser

import customtkinter as ctk

from ditherpie import updates
from ui.preview_jobs import LatestPreviewJob
from .modal import Dialog
from .widgets import Btn, Label


class UpdateDialog(Dialog):
    def __init__(self, app, tag):
        super().__init__(app, 'Update Dither Pie', 'download', size=(520, 260), staged=True)
        self.app, self.tag = app, tag
        self.stop = Event()
        self.jobs = LatestPreviewJob()
        self.reports = SimpleQueue()
        self.heading = Label(self.body, f'Update {updates.current()} to {tag}?', 'h1')
        self.heading.grid(row=0, column=0, sticky='w')
        self.detail = Label(self.body, '', wraplength=470, justify='left')
        self.detail.grid(row=1, column=0, sticky='w', pady=7)
        self.progress = ctk.CTkProgressBar(self.body, height=7)
        self.progress.grid(row=2, column=0, sticky='ew', pady=6)
        self.info = Label(self.body, '', 'small', wraplength=470, justify='left')
        self.info.grid(row=3, column=0, sticky='w')
        self.cancel = Btn(self.footer, 'Cancel', width=90, command=self.close)
        self.page = Btn(self.footer, 'Open downloads page', width=170, command=self.open_page)
        self.action = Btn(self.footer, '', variant='primary', width=190)
        self.add_actions(self.cancel, self.page, self.action)
        self.offer()
        self._show_staged()
        self.timer = self.after(70, self.poll)

    def offer(self):
        self.progress.grid_remove()
        self.detail.configure(
            text=f'Update here: downloads {updates.download_size() / 1e6:.0f} MB, checks it and restarts '
            'Dither Pie. Your settings, palettes, neural models and PyTorch are kept.')
        self.info.configure(text='Or open the downloads page on GitHub and update by hand.')
        self.action.configure(text='Update here', command=self.start)
        self.action.grid()

    def open_page(self):
        webbrowser.open(updates.PAGE)
        if not self.jobs.busy:
            self.close()

    def start(self):
        self.action.grid_remove()
        self.page.grid_remove()
        self.progress.grid()
        self.progress.set(0)
        self.heading.configure(text=f'Downloading {self.tag}…')
        self.detail.configure(text='Connecting…')
        self.info.configure(text='')
        reports, stop = self.reports, self.stop

        def transfer():
            started = monotonic()
            first = []

            def report(name, received, total):
                first.append(received)
                reports.put((received, total, (received - first[0]) / max(.01, monotonic() - started)))

            updates.download(report, stop)

        self.jobs.submit(transfer, lambda _: self.downloaded(), self.failed)

    def downloaded(self):
        self.progress.grid_remove()
        self.heading.configure(text=f'{self.tag} is ready')
        self.detail.configure(text='Restart Dither Pie to finish. Save your work first. '
                              'It reopens by itself; the first start takes a little longer than usual.')
        self.info.configure(text='If you close this, it is installed the next time Dither Pie starts.')
        self.cancel.configure(text='Later')
        self.action.configure(text='Restart now', command=self.restart)
        self.action.grid()

    def restart(self):
        if self.app._video_busy or self.app._export_jobs.busy:
            self.info.configure(text='An export is still running. Restart when it has finished.')
            return
        updates.restart()
        self.close()
        self.app._on_closing()

    def failed(self, error):
        self.progress.grid_remove()
        self.heading.configure(text='The update did not download')
        self.detail.configure(text=str(error)[:280])
        self.info.configure(text='Nothing was changed. You can also download it yourself.')
        self.page.grid()
        self.action.configure(text='Retry', command=self.start)
        self.action.grid()

    def poll(self):
        self.timer = None
        latest = None
        while not self.reports.empty():
            latest = self.reports.get()
        if latest and not self.stop.is_set():
            done, total, speed = latest
            self.progress.set(done / total)
            self.detail.configure(text=f'{done / 1e6:.0f} / {total / 1e6:.0f} MB')
            if done == total:
                self.info.configure(text='Checking and unpacking. This can take a minute…')
            elif speed > 0:
                self.info.configure(text=f'{speed / 1e6:.1f} MB/s   ·   {(total - done) / speed:.0f} s left')
        self.jobs.poll()
        if self.winfo_exists():
            if self.stop.is_set() and not self.jobs.busy:
                self.close()
            else:
                self.timer = self.after(70, self.poll)

    def close(self):
        if self.jobs.busy:
            self.stop.set()
            self.jobs.invalidate()
            self.cancel.configure(state='disabled')
            self.heading.configure(text='Cancelling…')
            return
        if self.timer is not None:
            self.after_cancel(self.timer)
        self.jobs.close()
        super().close()
