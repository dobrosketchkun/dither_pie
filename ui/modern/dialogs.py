"""Searchable actions and an algorithm gallery rendered by the real library."""

import customtkinter as ctk
from .gallery import ModeGallery, gallery_images
from .variations import Versions
from . import theme as T, winchrome
from .widgets import Btn, make_entry

__all__ = ['ModeGallery', 'gallery_images', 'CommandPalette', 'Modal']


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
        if not self.winfo_viewable():
            self.wait_visibility()
        winchrome.place_dialog(self)
        self.grab_set()

    def close(self):
        self.grab_release()
        self.destroy()


class CommandPalette(Modal):
    def __init__(self, app):
        super().__init__(app, 'Commands', '500x480')
        self.commands = [
            ('Edit or lock colors', app.open_swatches),
            ('Processing history', lambda: Versions(app)), ('Algorithm gallery', lambda: ModeGallery(app)),
            ('Processing presets', app.open_presets), ('Batch images', app.open_batch),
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
