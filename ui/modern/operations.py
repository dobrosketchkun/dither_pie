"""Real image/video workflows for the modern shell."""
from pathlib import Path
from queue import Empty
import random
from tkinter import filedialog, messagebox

from ditherpie.dithering_lib import DitherMode, PixelizeMethod
from ditherpie.pixelization import NeuralPixelizer, pixelize_regular
from ui import clipboard
from ditherpie.utils import alpha_save_filetypes, check_save_format, has_actual_transparency, save_image_atomic
from ditherpie.video_processor import VideoProcessor
from .model_setup import ensure_models
from .processing import DitherRequest, GENERATED, read_image, read_video_frame


class Operations:
    def _poll_work(self):
        if self._shutdown_requested:
            self._shutdown_requested = False
            self._on_closing()
        if self._closing:
            return
        # A failed callback must not stop every future job from being delivered.
        try:
            self._deliver_work()
        finally:
            if not self._closing:
                self.after(30, self._poll_work)

    def _deliver_work(self):
        self._image_jobs.poll()
        self._preview_jobs.poll()
        self._palette_jobs.poll()
        self._import_jobs.poll()
        self._clipboard_jobs.poll()
        self._export_jobs.poll()
        self._video_jobs.poll()
        # Rendering every queued progress event can starve input and repaint.
        latest = None
        try:
            while True:
                latest = self._progress.get_nowait()
        except Empty:
            pass
        if latest is not None and self._video_busy:
            fraction, text = latest
            self.status_bar.show_progress(fraction)
            self.set_status(text, 'busy')

    def _error(self, error):
        self._refresh_capabilities()
        self.set_status(str(error), 'err')
        messagebox.showerror('Processing failed', str(error), parent=self)

    def _cancel_preview(self):
        if getattr(self, '_draft_visible', False):
            self._draft_visible = False
            self.show_view({'current': 'Original', 'pixelized': 'Pixelized',
                            'dithered': 'Dithered'}[self.display_state])
        self._preview_jobs.invalidate()
        if self._preview_after is not None:
            self.after_cancel(self._preview_after)
            self._preview_after = None

    def _request_preview(self, *_, activate=False):
        self._cancel_preview()
        self._preview_dirty = True
        if self.current_image is None or self._image_busy:
            return
        if activate or self.live_var.get():
            self._preview_after = self.after(180, lambda: self._on_apply_dithering(activate=True))
            self.set_status('Preparing preview…', 'busy')
        else:
            self.set_status('Settings changed — update preview', 'warn')

    def _request_snapshot(self):
        name = self.palette_var.get()
        colors = self._selected_palette_colors()
        if name not in GENERATED and not colors:
            raise ValueError('Select a nonempty palette.')
        return DitherRequest(self.dither_mode.get(), int(self.colors_entry.get()),
                             self.gamma_var.get(), name,
                             None if colors is None else tuple(colors),
                             dict(self.dither_parameters.get(self.dither_mode.get(), {})))

    def _on_apply_dithering(self, activate=True):
        self._cancel_preview()
        if self.current_image is None or self._image_busy:
            return
        try:
            self._commit_numbers()
            self._cancel_preview()
            request = self._request_snapshot()
        except ValueError as error:
            self._error(error)
            return
        source = self.pixelized_image or self.current_image
        self._preview_dirty = True
        view_revision = self._view_revision
        self.set_status('Generating preview…', 'busy')

        def done(result):
            self._draft_visible = False
            self.dithered_image, self.last_palette = result
            self._rendered_request = request
            from .variations import Revision
            from ditherpie.recipes import recipe
            try:
                scale = self.resize_multiplier_entry.get() if self.final_resize_var.get() else 1
                settings = recipe(request, self._pixelize_spec, int(scale))
            except Exception as error:
                history_warning = str(error)
            else:
                history_warning = None
                self.history.add(Revision(self.current_image, self.pixelized_image, request, result,
                    settings, self._pixelization_method, self._pixelize_spec, self._snapper_plan,
                    self._last_loaded_file, self._video_info))
            self._preview_dirty = False
            if request.palette_name in GENERATED:
                self._generated_palettes[request.palette_name] = self.last_palette
                self._filter_palettes()
            if view_revision == self._view_revision and (activate or self.display_state == 'dithered'):
                self.show_view('Dithered')
            self._update_resize_preview()
            if history_warning:
                self.set_status(f'Applied without history: {history_warning}', 'warn')
            else:
                self.set_status(f'Applied: {request.palette_name} · {request.mode}')
        cached = self.history.find(source, request)
        if cached is not None:
            done(cached)
            return

        def failed(error):
            self._cancel_preview()
            self._error(error)

        def full():
            self._preview_jobs.submit(lambda: request.render(source), done, failed)

        if source.width * source.height > 1_000_000 and activate:
            def draft():
                from PIL import ImageOps
                return request.render(ImageOps.contain(source, (320, 320)))[0]
            def display(image):
                if self._view_revision == view_revision:
                    self._draft_visible = True
                    self.image_viewer.set_image(image, fit=False)
                    self.set_status('Draft · rendering full resolution…', 'busy')
                full()
            self._preview_jobs.submit(draft, display, lambda _: full())
        else:
            full()

    def _cancel_image_status(self):
        if self._image_status_after is not None:
            self.after_cancel(self._image_status_after)
            self._image_status_after = None

    def _begin_image_job(self, compute, on_result, text):
        self._cancel_preview()
        self._cancel_image_status()
        self._image_busy = True
        self._refresh_capabilities()
        # A quick decode should not briefly map and animate a progress overlay.
        def show_status():
            self._image_status_after = None
            self.set_status(text, 'busy')
        self._image_status_after = self.after(150, show_status)
        def done(value):
            self._cancel_image_status()
            self._image_busy = False
            on_result(value)
            self._refresh_capabilities()
        def failed(error):
            self._cancel_image_status()
            self._image_busy = False
            self._error(error)
        self._image_jobs.submit(compute, done, failed)

    def copy_image(self):
        if getattr(self, '_draft_visible', False):
            self.set_status('Wait for the full-resolution result to copy', 'warn')
            return
        image = self.image_viewer.image_a
        if image is None:
            self.set_status('Open an image to copy first.', 'warn')
            return
        def publish(data):
            try:
                clipboard.publish_image(self.winfo_id(), *data)
            except Exception as error:
                self._error(error)
                return
            self.set_status('Image copied')
        self.set_status('Copying image…', 'busy')
        self._clipboard_jobs.submit(lambda: clipboard.prepare_image(image), publish, self._error)

    def paste_image(self):
        def loaded(value):
            if isinstance(value, Path):
                self.load_image(str(value))
            else:
                self._source_loaded(value, None)
        self._begin_image_job(clipboard.read_image, loaded, 'Pasting image…')

    def _enable_drop(self):
        import tkinter as tk
        try:
            from tkinterdnd2 import TkinterDnD, DND_FILES
            TkinterDnD.require(self)
            self.image_viewer.drop_target_register(DND_FILES)
            self.image_viewer.dnd_bind('<<Drop>>', self._drop_files)
        except (ImportError, RuntimeError, tk.TclError, OSError) as error:
            self.set_status(f'File drops unavailable: {error}', 'warn')

    def _drop_files(self, event):
        import tkinter as tk
        try:
            paths = self.tk.splitlist(event.data)
        except tk.TclError:
            paths = ()
        if len(paths) == 1:
            path = Path(paths[0])
            ext = path.suffix.lower()
            if path.is_file():
                if ext in ('.mp4', '.avi', '.mov', '.mkv', '.webm'):
                    self.load_video(str(path))
                    return 'copy'
                if ext in ('.png', '.jpg', '.jpeg', '.gif', '.webp', '.bmp', '.tif', '.tiff'):
                    self.load_image(str(path))
                    return 'copy'
        self.set_status('Drop one image, GIF or video on the viewer.', 'warn')
        return 'refuse_drop'

    def load_image(self, path=None):
        if path is None:
            path = filedialog.askopenfilename(parent=self,
                initialdir=self.config.get_last_path('image'),
                filetypes=[('Images', '*.png *.jpg *.jpeg *.webp *.gif *.bmp *.tiff'), ('All files', '*.*')])
        if path:
            if Path(path).suffix.lower() == '.gif':
                from ditherpie.video_snapper import is_animated_gif
                if is_animated_gif(path):
                    self.load_video(path)
                    return
            self._begin_image_job(lambda: read_image(path),
                lambda image: self._source_loaded(image, path), 'Loading image…')

    def load_video(self, path=None):
        if path is None:
            path = filedialog.askopenfilename(parent=self,
                initialdir=self.config.get_last_path('video'),
                filetypes=[('Videos / animations', '*.mp4 *.avi *.mov *.mkv *.webm *.gif'), ('All files', '*.*')])
        if not path:
            return
        def compute():
            info = VideoProcessor().get_video_info(path)
            return read_video_frame(path, info), info
        self._begin_image_job(compute,
            lambda result: self._source_loaded(result[0], path, result[1]), 'Loading video frame…')

    def _source_loaded(self, image, path, video_info=None):
        self._cancel_preview()
        self.current_image = image
        self.is_video = video_info is not None
        self.video_path = str(path) if self.is_video else None
        if self._video_info is not video_info:
            self.clip = None
        self._video_info = video_info
        self._last_loaded_file = str(path) if path is not None else None
        self.source_has_alpha = has_actual_transparency(image) or bool(video_info and video_info.get('has_alpha'))
        self._reset_processing()
        if path is not None:
            self.config.update_last_path('video' if self.is_video else 'image', str(path))
            self.config.add_recent_file(str(path))
        self.file_label.configure(text=Path(path).name if path is not None else 'Clipboard image')
        self.source_label.configure(text=f'{image.width} × {image.height}' +
            (f"  ·  {video_info['fps']:.3f} fps" if self.is_video else
             ('  ·  transparency' if self.source_has_alpha else '  ·  RGB')))
        self.show_view('Original', fit=True)
        self._update_resize_preview()
        self._refresh_recent()
        self._refresh_palettes()
        self.set_status('Video loaded' if self.is_video else 'Image loaded')

    def open_timeline(self):
        if self.is_video and self._video_info.get('frame_count'):
            from .timeline import Timeline
            Timeline(self)
        else:
            self.set_status('A video with a known duration is required', 'warn')

    def load_random_frame(self):
        if not self.is_video or not self._video_info:
            return
        count = self._video_info.get('frame_count')
        if not count:
            self.set_status('Video has no known frame count', 'warn')
            return
        index = random.randrange(count)
        path, info = self.video_path, self._video_info
        self._begin_image_job(lambda: read_video_frame(path, info, index),
            lambda image: self._source_loaded(image, path, info), f'Loading frame {index}…')

    def _pixelize(self, method):
        if self.current_image is None or self._image_busy:
            return
        if method == PixelizeMethod.NEURAL and self.source_has_alpha:
            self.set_status('Neural pixelization cannot preserve transparency', 'warn')
            return
        if method == PixelizeMethod.NEURAL and not ensure_models(self):
            return
        self._commit_numbers()
        size = int(self.max_size_entry.get())
        source = self.current_image
        def compute():
            return (NeuralPixelizer().pixelize(source, size) if method == PixelizeMethod.NEURAL
                    else pixelize_regular(source, size))
        def done(image):
            self._reset_processing(image, method.value, spec=(method.value, size))
            self.show_view('Pixelized')
            self._update_resize_preview()
            self.set_status('Pixelization complete')
            self._refresh_palettes()
        self._begin_image_job(compute, done, 'Pixelizing…')

    def _on_pixelize_regular(self):
        self._pixelize(PixelizeMethod.REGULAR)

    def _on_pixelize_neural(self):
        self._pixelize(PixelizeMethod.NEURAL)

    def _on_pixelization_editor(self):
        if self.current_image is None or self.is_video or self._image_busy:
            return
        self._cancel_preview()
        from .editor import ModernPixelizationEditor
        source = (self.pixelized_image if self._pixelization_method == 'snapper'
                  else self.current_image)
        dialog = ModernPixelizationEditor(self, source, config=self.config,
                                           alpha_cutoff=int(self.alpha_cutoff_entry.get()))
        self.wait_window(dialog)
        if dialog.result_image is None:
            return
        result = dialog.result_image
        # Neural pixelization always reads the original source.
        mode = 'RGBA' if has_actual_transparency(result) else 'RGB'
        self._reset_processing(result.convert(mode), 'editor')
        self.show_view('Pixelized')
        self._update_resize_preview()
        self._refresh_palettes()
        self._refresh_capabilities()
        self.set_status('Pixelization editor applied')

    def _on_pixel_snapper(self):
        if self.current_image is None or self._image_busy or self._video_busy:
            self.set_status('Load an image or video to use Pixel Snapper', 'warn')
            return
        self._cancel_preview()
        from .pixel_snapper import ModernPixelSnapperDialog
        options = {'video_path': self.video_path} if self.is_video else {}
        dialog = ModernPixelSnapperDialog(self, self.current_image, config=self.config, **options)
        self.wait_window(dialog)
        if dialog.result_image is None:
            return
        self._reset_processing(dialog.result_image, 'snapper', plan=dialog.result_plan)
        self.show_view('Pixelized')
        self._update_resize_preview()
        self._refresh_palettes()
        self._refresh_capabilities()
        self.set_status('Pixel Snapper applied')

    def _reset_processing(self, image=None, method=None, *, spec=None, plan=None):
        self._cancel_preview()
        self.pixelized_image = image
        self._pixelization_method = method
        self._pixelize_spec = spec
        self._snapper_plan = plan
        self.dithered_image = self.last_palette = self._rendered_request = None
        self._preview_dirty = False

    def _use_original(self):
        if self.current_image is None:
            return
        self._image_jobs.invalidate()
        self._cancel_image_status()
        self._image_busy = False
        self._reset_processing()
        self.show_view('Original')
        self._update_resize_preview()
        self._refresh_capabilities()
        self._refresh_palettes()
        self.set_status('Using original size')

    def _update_resize_preview(self, *_):
        image = self.dithered_image or self.pixelized_image or self.current_image
        text = ''
        if self.final_resize_var.get() and image is not None:
            scale = int(self.resize_multiplier_entry.get())
            text = f'Result: {image.width * scale} × {image.height * scale}'
        self.resize_preview_label.configure(text=text)

    def _output_name(self, extension, *, video=False):
        source = self.video_path if video else self._last_loaded_file
        parts = [Path(source).stem[:30] if source else ('video' if video else 'image')]
        if self.pixelized_image and (video or not self.dithered_image):
            parts.append('pixelized')
        if self._rendered_request and self.dithered_image:
            parts.extend((self._rendered_request.mode, f'{len(self.last_palette)}c'))
            if self._rendered_request.gamma:
                parts.append('gamma')
        elif not video and not self.pixelized_image:
            parts.append('original')
        return '_'.join(parts) + extension

    def save_image(self):
        if self._export_jobs.busy:
            self.set_status('An image is already being saved', 'busy')
            return
        self._commit_numbers()
        if (self._image_busy or self._preview_after is not None or self._preview_jobs.busy
                or (self.dithered_image is not None and self._preview_dirty)):
            self.set_status('Update the preview before saving', 'warn')
            return
        image = self.dithered_image or self.pixelized_image or self.current_image
        if image is None:
            self.set_status('Load an image before saving', 'warn')
            return
        path = filedialog.asksaveasfilename(parent=self, initialdir=self.config.get_last_path('save'),
            initialfile=self._output_name('.png'), defaultextension='.png',
            filetypes=alpha_save_filetypes(has_actual_transparency(image)))
        if not path:
            return
        problem = check_save_format(image, path)
        if problem:
            messagebox.showerror('Unsupported Format', problem, parent=self)
            return
        scale = int(self.resize_multiplier_entry.get()) if self.final_resize_var.get() else 1

        def compute():
            # Processing replaces images, so this reference keeps the selected
            # revision alive even if a new source loads during the write.
            output = image
            if scale > 1:
                from PIL import Image
                output = image.resize((image.width * scale, image.height * scale), Image.Resampling.NEAREST)
            save_image_atomic(output, path)

        self._export_image(path, compute)

    def _export_image(self, path, compute, report=None):
        def done(_):
            self.config.update_last_path('save', path)
            self._refresh_capabilities()
            self.set_status(f'Saved: {Path(path).name}')
            if report:
                report('Sheet saved')
            if self._close_after_export:
                self._close_after_export = False
                self._shutdown_requested = True

        def failed(error):
            self._close_after_export = False
            if report:
                report('Sheet export failed')
            self._error(error)

        self._export_jobs.submit(compute, done, failed)
        self._refresh_capabilities()
        self.set_status(f'Saving {Path(path).name}…', 'busy')

    def _apply_to_video_workflow(self):
        self._commit_numbers()
        if self._video_busy or self._image_busy:
            return
        plan = getattr(self, '_snapper_plan', None)
        if not self.video_path or (not self.last_palette and plan is None) or self._preview_dirty:
            self.set_status('Apply Snapper or generate a dithered preview before exporting video', 'warn')
            return
        if self._pixelize_spec and self._pixelize_spec[0] == 'neural' and not ensure_models(self):
            return
        animated_gif = str(self.video_path).lower().endswith('.gif')
        extension = '.gif' if animated_gif else '.mp4'
        formats = [('GIF animation', '*.gif'), ('MP4 video', '*.mp4')] if animated_gif else [('MP4 video', '*.mp4')]
        formats.extend([('Animated WebP', '*.webp'), ('Animated PNG', '*.apng'),
                        ('PNG sequence folder', '*.frames')])
        path = filedialog.asksaveasfilename(parent=self,
            initialdir=self.config.get_last_path('save'), defaultextension=extension,
            initialfile=self._output_name(extension, video=True), filetypes=formats)
        if not path:
            return
        self.config.update_last_path('save', path)
        source = self.video_path
        clip = self.clip
        request = self._rendered_request
        palette = list(self.last_palette) if self.last_palette else None
        spec = self._pixelize_spec
        multiplier = int(self.resize_multiplier_entry.get()) if self.final_resize_var.get() else None
        workers = self.workers.get()
        self._cancel_video.clear()
        self._video_busy = True
        self.cancel_video_button.configure(state='normal')
        self._refresh_capabilities()

        def progress(fraction, message):
            if self._cancel_video.is_set():
                raise RuntimeError('Video processing cancelled')
            self._progress.put((fraction, message))
        def compute():
            processor = VideoProcessor(workers, progress)
            options = {'snapper_plan': plan} if plan is not None else {}
            return processor.process_video_streaming(source, path, request.ditherer(palette) if request else None,
                pixelize_func=spec, final_resize_multiplier=multiplier, clip=clip, **options)
        def done(ok):
            self._video_busy = False
            self.status_bar.hide_progress()
            self.cancel_video_button.configure(state='disabled')
            self._refresh_capabilities()
            self.set_status('Video saved' if ok else ('Video cancelled' if self._cancel_video.is_set()
                                                     else 'Video failed; see console for details'),
                            'idle' if ok else 'warn')
        def failed(error):
            done(False)
            if not self._cancel_video.is_set():
                self._error(error)
        self._video_jobs.submit(compute, done, failed)

    def _refresh_capabilities(self):
        ready = self.current_image is not None and not self._image_busy
        for widget, enabled in (
            (self.btn_pixelize, ready), (self.btn_dither, ready),
            (self.btn_save, ready and not self._export_jobs.busy),
            (self.btn_pixelize_neural, ready and not self.source_has_alpha),
            (self.btn_pixelize_editor, ready and not self.is_video),
            (self.btn_pixel_snapper, ready and not self._video_busy),
            (self.timeline_button, ready and self.is_video and not self._video_busy),
            (self.random_frame_button, ready and self.is_video),
            (self.apply_video_button, ready and self.is_video and not self._video_busy),
        ):
            state = 'normal' if enabled else 'disabled'
            if widget.cget('state') != state:
                widget.configure(state=state)
