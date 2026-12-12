"""Clip inspection and export controls."""

import customtkinter as ctk
from PIL import Image, ImageOps

from ditherpie.clip_export import Clip, available_encoders
from ditherpie.recipes import EMBEDDED
from ditherpie.render_engine import generate_palette
from ui.preview_jobs import LatestPreviewJob
from ditherpie.video_processor import _process_frame_image
from .processing import read_video_frame
from .modal import Dialog
from .widgets import Btn, Label


def samples(path, info, indices, size=(160, 90)):
    out = []
    for index in indices:
        image = read_video_frame(path, info, index)
        image.thumbnail(size)
        out.append(image)
    return out


class Timeline(Dialog):
    def __init__(self, app):
        super().__init__(app, 'Timeline · clip settings', size=(850, 710), resizable=True)
        self.path, self.info = app.video_path, app._video_info
        self.last = max(1, (self.info['frame_count'] or 1) - 1)
        self.jobs, self.scan, self.thumbnails = (
            LatestPreviewJob(),
            LatestPreviewJob(),
            LatestPreviewJob(),
        )
        self.body.grid_rowconfigure(0, weight=1)
        self.preview = ctk.CTkLabel(self.body, text='Reading frames…')
        self.preview.grid(row=0, column=0, sticky='nsew')
        self.strip = ctk.CTkFrame(self.body, fg_color='transparent')
        self.strip.grid(row=1, column=0, pady=6)
        self.position = ctk.CTkSlider(
            self.body, from_=0, to=self.last, number_of_steps=self.last, command=self.seek
        )
        self.position.grid(row=2, column=0, sticky='ew', pady=6)
        self.position.set(0)
        controls = ctk.CTkFrame(self.body, fg_color='transparent')
        controls.grid(row=3, column=0, pady=6)
        clip = getattr(app, 'clip', None) or Clip()

        def entry(label, value):
            Label(controls, label, 'small').pack(side='left', padx=4)
            field = ctk.CTkEntry(controls, width=72)
            field.insert(0, str(value))
            field.pack(side='left')
            return field

        self.start = entry('In (s)', clip.start)
        self.end = entry('Out (s)', clip.end or '')
        self.quality = entry('Quality · lower is better', clip.quality)
        self.codec = ctk.CTkOptionMenu(controls, values=[clip.codec])
        self.codec.pack(side='left', padx=8)
        row = ctk.CTkFrame(self.body, fg_color='transparent')
        row.grid(row=4, column=0, pady=5)
        for name, cmd in [
            ('Set in', lambda: self.mark(self.start)),
            ('Set out', lambda: self.mark(self.end)),
            ('Preview 12 frames', self.play),
            ('Lock clip palette', self.palette),
        ]:
            Btn(row, name, command=cmd).pack(side='left', padx=4)
        self.status = Label(self.footer, 'Scrub to inspect original frames.', 'small', wraplength=390)
        self.status.grid(row=0, column=0, sticky='w')
        self.add_actions(
            Btn(self.footer, 'Use frame', command=self.use),
            Btn(self.footer, 'Save range', command=self.apply, variant='primary'),
        )
        self.playback = self.debounce = None
        self.timer = self.after(40, self.poll)
        path, info = self.path, self.info
        indices = self.indices(6)
        self.thumbnails.submit(lambda: samples(path, info, indices, (480, 280)), self.ready, self.error)
        self.scan.submit(available_encoders, self.codecs, self.error)

    def codecs(self, options):
        if options:
            self.codec.configure(values=options)
            if self.codec.get() not in options:
                self.codec.set(options[0])

    def time_at(self, index):
        if 'durations' in self.info:
            return sum(self.info['durations'][:index]) / 1000
        return index / self.info['fps']

    def mark(self, field):
        index = int(self.position.get()) + int(field is self.end)
        field.delete(0, 'end')
        field.insert(0, f'{self.time_at(index):.6f}')

    def settings(self):
        return Clip(
            float(self.start.get()),
            float(self.end.get()) if self.end.get() else None,
            self.codec.get(),
            int(self.quality.get()),
        )

    def indices(self, n):
        return [round(i * self.last / (n - 1)) for i in range(n)]

    def ready(self, images):
        for image, index in zip(images, self.indices(6)):
            tile = ImageOps.contain(image, (116, 64))
            Btn(
                self.strip,
                '',
                image=ctk.CTkImage(tile, size=tile.size),
                width=124,
                height=70,
                command=lambda i=index: self.seek(i),
            ).pack(side='left', padx=2)
        if not self.position.get() and not self.jobs.busy:
            self.show(images[0])

    def show(self, image):
        tile = ImageOps.contain(image, (720, 300), Image.Resampling.NEAREST)
        self.preview.configure(text='', image=ctk.CTkImage(tile, size=tile.size))

    def stop(self):
        for token in (self.playback, self.debounce):
            if token:
                self.after_cancel(token)
        self.playback = self.debounce = None
        self.jobs.invalidate()

    def seek(self, value):
        self.stop()
        index = int(value)
        self.position.set(index)
        self.status.configure(text=f'Frame {index + 1} · {self.time_at(index):.3f} s')
        path, info = self.path, self.info

        def start():
            self.debounce = None
            self.jobs.submit(lambda: read_video_frame(path, info, index), self.show, self.error)

        self.debounce = self.after(90, start)

    def play(self):
        self.stop()
        app = self.master
        path, info = self.path, self.info
        spec = app._pixelize_spec or (None, 64)
        plan = app._snapper_plan
        req = app._rendered_request
        processor = req.ditherer(app.last_palette) if req else None
        index = int(self.position.get())
        end = min(index + 12, self.last + 1)
        self.status.configure(text='Rendering preview…')

        def compute():
            images = []
            for i in range(index, end):
                source = read_video_frame(path, info, i)
                if processor:
                    processor.frame_index = i
                image = _process_frame_image(source, processor, *spec, snapper_plan=plan, animation=True)
                image.thumbnail((720, 300))
                images.append(image)
            return images

        def ready(images):
            self.status.configure(text='Preview · current rendered settings')

            def step(i):
                self.playback = None
                self.show(images[i])
                if i + 1 < len(images):
                    ms = round((self.time_at(index + i + 1) - self.time_at(index + i)) * 1000)
                    self.playback = self.after(max(ms, 16), step, i + 1)

            step(0)

        self.jobs.submit(compute, ready, self.error)

    def palette(self):
        self.stop()
        count = int(self.master.colors_entry.get())
        path, info, indices = self.path, self.info, self.indices(12)
        self.status.configure(text='Sampling twelve positions…')

        def compute():
            frames = samples(path, info, indices)
            strip = Image.new('RGBA', (160, 90 * len(frames)))
            for i, image in enumerate(frames):
                strip.paste(image, (0, i * 90))
            return generate_palette(strip, 'Median Cut', count)

        def done(colors):
            self.master._embedded = tuple(colors)
            self.master._refresh_palettes()
            self.master.palette_var.set(EMBEDDED)
            self.status.configure(text='Clip palette locked')

        self.jobs.submit(compute, done, self.error)

    def apply(self):
        try:
            self.master.clip = self.settings()
        except ValueError as error:
            self.error(error)
            return
        self.close()

    def use(self):
        app = self.master
        path, info, index = self.path, self.info, int(self.position.get())
        self.close()
        app._begin_image_job(
            lambda: read_video_frame(path, info, index),
            lambda image: app._source_loaded(image, path, info),
            'Loading frame…',
        )

    def error(self, error):
        self.status.configure(text=str(error))

    def poll(self):
        self.jobs.poll()
        self.scan.poll()
        self.thumbnails.poll()
        self.timer = self.after(40, self.poll)

    def close(self):
        self.stop()
        self.after_cancel(self.timer)
        self.jobs.close()
        self.scan.close()
        self.thumbnails.close()
        super().close()
