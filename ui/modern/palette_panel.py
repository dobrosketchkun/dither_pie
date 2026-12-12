"""The prototype's palette layout, backed by real palette data."""
import tkinter as tk
from tkinter import filedialog, messagebox, simpledialog
import secrets
import customtkinter as ctk
from ui.palettes import CustomPaletteCreator, PaletteImagePreviewDialog
from ditherpie.utils import import_lospec_palette, rgb_to_hex
from . import theme as T
from .library import LIBRARY_PALETTES
from .processing import GENERATED, generate_palette, read_image
from .widgets import Btn, Icon, IconBtn, Label, PaletteCard, Segmented, Toggle


class PalettePanel:
    def open_swatches(self):
        from .swatches import Swatches
        Swatches(self)

    def _build_palette(self):
        panel = self.panels[2]
        body = self._card(2, 'Colors', 'sliders')
        self.colors_entry = self._number(body, 'Palette size', 2, 64,
            self.config.get('defaults', 'num_colors'), 1, (1, 256), self._palette_count_changed).entry
        self.gamma = Toggle(body, 'Gamma correction', 'Mix colors in linear light.',
            self.config.get('defaults', 'use_gamma'), command=self._request_preview)
        self.gamma.grid(row=2, column=0, sticky='ew', pady=(6, 0))
        self.gamma_var = self.gamma.var
        self.palette_var = tk.StringVar(value=GENERATED[0])
        self.palette_var.trace_add('write', self._palette_changed)
        tools = ctk.CTkFrame(panel, fg_color='transparent')
        tools.grid(row=2, column=0, sticky='ew', pady=(0, 8))
        tools.grid_columnconfigure(0, weight=1)
        search = ctk.CTkFrame(tools, fg_color=T.c('card'), corner_radius=T.R_CTRL,
                             border_width=1, border_color=T.c('border'))
        search.grid(row=0, column=0, sticky='ew')
        search.grid_columnconfigure(1, weight=1)
        Icon(search, 'search', 13, T.c('faint')).grid(row=0, column=0, padx=(10, 0))
        self.palette_search = ctk.CTkEntry(search, placeholder_text='Search palettes', width=1,
            border_width=0, fg_color='transparent', height=32, font=T.f('body'), text_color=T.c('text'))
        self.palette_search.grid(row=0, column=1, sticky='ew', padx=(6, 8))
        self.palette_search.bind('<KeyRelease>', self._schedule_palette_search)
        for col, (icon, callback, tip) in enumerate([
            ('plus', lambda: CustomPaletteCreator(self, self.palette_mgr, self._refresh_palettes), 'New custom palette'),
            ('link', self._import_from_lospec, 'Import from Lospec'),
            ('dropper', self._create_palette_from_image, 'Extract from image')], 1):
            IconBtn(tools, icon, callback, size=32, tooltip=tip).grid(row=0, column=col, padx=(4, 0))
        self.palette_filter = Segmented(panel, ['All', 'Generated', 'Library', 'Mine'],
                                        command=lambda _: self._filter_palettes(), height=30)
        self.palette_filter.grid(row=3, column=0, sticky='ew', pady=(0, 10))
        self.palette_list = ctk.CTkFrame(panel, fg_color='transparent')
        self.palette_list.grid(row=4, column=0, sticky='ew')
        self.palette_list.grid_columnconfigure(0, weight=1)
        self.palette_cards = {}
        footer = ctk.CTkFrame(panel, fg_color='transparent')
        footer.grid(row=5, column=0, sticky='ew', pady=12)
        footer.grid_columnconfigure(0, weight=1)
        Btn(footer, 'Update preview', variant='primary', command=self._on_apply_dithering).grid(row=0, column=0, sticky='ew')
        self.delete_palette_button = Btn(footer, 'Delete selected custom palette', variant='subtle', command=self._delete_palette)
        self.delete_palette_button.grid(row=1, column=0, sticky='ew', pady=(6, 0))
        Btn(footer, 'Edit or lock colors…', command=self.open_swatches).grid(row=2, column=0, sticky='ew', pady=6)
        self._generated_palettes = {}
        self._palette_key = None
        self._refresh_palettes()

    def _save_palette_change(self, action, *args):
        try:
            action(*args)
        except OSError as error:
            self._error(error)
            return False
        self._refresh_palettes()
        return True

    def _import_from_lospec(self):
        url = simpledialog.askstring('Import palette', 'Paste a Lospec palette URL', parent=self)
        if not url:
            return

        def done(palette):
            if not palette:
                self._error(ValueError('Unable to download a valid Lospec palette.'))
                return
            name = palette['name']
            if name in GENERATED or self.palette_mgr.get_palette(name):
                self._error(ValueError(f'A palette named {name!r} already exists.'))
                return
            if self._save_palette_change(self.palette_mgr.add_palette, name, palette['colors']):
                self.set_status(f'Imported {name}')

        self.set_status('Importing palette…', 'busy')
        self._import_jobs.submit(lambda: import_lospec_palette(url.strip()), done, self._error)

    def _create_palette_from_image(self):
        path = filedialog.askopenfilename(parent=self, filetypes=[
            ('Images', '*.png *.jpg *.jpeg *.gif *.bmp *.webp *.tiff'), ('All files', '*.*')])
        if not path:
            return
        self._commit_numbers()
        count = int(self.colors_entry.get())

        def done(colors):
            self.set_status('Palette ready')
            dialog = PaletteImagePreviewDialog(self, colors, path, used_clusters=len(colors))
            self.wait_window(dialog)
            if dialog.choose_another:
                self._create_palette_from_image()
            elif dialog.use_result:
                name = f'img_{secrets.token_hex(3)}_{len(colors)}colors'
                hex_colors = [rgb_to_hex(color) for color in colors]
                if self._save_palette_change(self.palette_mgr.add_palette, name, hex_colors):
                    self.palette_var.set(name)

        self.set_status('Extracting palette…', 'busy')
        self._import_jobs.submit(lambda: generate_palette(read_image(path), 'K-means', count),
                                 done, self._error)

    def _palette_count_changed(self, *_):
        self._refresh_palettes()
        self._request_preview()

    def _palette_entries(self):
        from ditherpie.recipes import EMBEDDED
        saved = self.palette_mgr.list_palette_names()
        active = [(EMBEDDED, 'custom', self._embedded)] if getattr(self, '_embedded', None) else []
        return ([(name, 'generated', self._generated_palettes.get(name)) for name in GENERATED]
                + active + [(name, 'library', colors) for name, _, colors in LIBRARY_PALETTES if name not in saved]
                + [(name, 'custom', self.palette_mgr.get_palette_colors_rgb(name)) for name in saved])

    def _selected_palette_colors(self):
        name = self.palette_var.get()
        if name in GENERATED:
            # Preview and export must use the same swatches shown on the card.
            source = self.pixelized_image or self.current_image
            if self._palette_key == (id(source), int(self.colors_entry.get())):
                return self._generated_palettes.get(name)
            return None
        return next((colors for n, _, colors in self._palette_entries() if n == name), None)

    def _open_palettes(self):
        self._palette_open_after = None
        self._refresh_palettes()

    def _refresh_palettes(self):
        source = self.pixelized_image or self.current_image
        count = int(self.colors_entry.get())
        # Generating swatches (especially K-means) competes with decoding and
        # displaying the first frame. Only request them for the visible panel.
        key = (id(source), count) if source is not None and self.active_panel == 2 else None
        if key != self._palette_key or key is None:
            self._palette_key = key
            self._generated_palettes = {}
            self._palette_jobs.invalidate()
            if key is not None:
                def compute():
                    return {name: generate_palette(source, name, count) for name in GENERATED}
                def done(palettes):
                    self._generated_palettes = palettes
                    self._filter_palettes()
                self._palette_jobs.submit(compute, done, lambda e: self.set_status(str(e), 'err'))
        if self.palette_var.get() not in [name for name, _, _ in self._palette_entries()]:
            self.palette_var.set(GENERATED[0])
        self._filter_palettes()

    def _schedule_palette_search(self, _event=None):
        if self._palette_search_after is not None:
            self.after_cancel(self._palette_search_after)
        self._palette_search_after = self.after(120, self._filter_palettes)

    def _filter_palettes(self):
        self._palette_search_after = None
        entries = self._palette_entries()
        query = self.palette_search.get().strip().lower()
        group = self.palette_filter.get()
        # Swatches change independently of the list structure. Leave the
        # library and custom rows in place when a worker finishes.
        signature = (query, group, [(name, badge, colors if badge != 'generated' else None)
                                    for name, badge, colors in entries])
        placeholder = 'Generating swatches…' if self.current_image is not None else 'Load a source image'
        if signature == getattr(self, '_palette_list_signature', None):
            for name in GENERATED:
                if name in self.palette_cards:
                    self.palette_cards[name].update_swatches(self._generated_palettes.get(name) or [], placeholder)
            return
        self._palette_list_signature = signature
        for child in self.palette_list.winfo_children():
            child.destroy()
        self.palette_cards = {}
        groups = {'Generated': 'generated', 'Library': 'library', 'Mine': 'custom'}
        for name, badge, colors in entries:
            if query not in name.lower() or (group != 'All' and groups[group] != badge):
                continue
            card = PaletteCard(self.palette_list, name, colors or [], badge, self.palette_var.set,
                placeholder=placeholder)
            card.grid(row=len(self.palette_cards), column=0, sticky='ew', pady=(0, 7))
            card.set_selected(name == self.palette_var.get())
            self.palette_cards[name] = card
        if not self.palette_cards:
            Label(self.palette_list, 'No palette matches that.', 'small', T.c('faint')).grid(row=0, column=0, pady=16)
        self._update_delete_palette()

    def _update_delete_palette(self):
        self.delete_palette_button.configure(state='normal' if self.palette_mgr.get_palette(self.palette_var.get()) else 'disabled')

    def _palette_changed(self, *_):
        for name, card in getattr(self, 'palette_cards', {}).items():
            card.set_selected(name == self.palette_var.get())
        self._update_delete_palette()
        self._request_preview(activate=True)

    def _delete_palette(self):
        name = self.palette_var.get()
        if self.palette_mgr.get_palette(name) and messagebox.askyesno('Delete palette', f'Delete {name}?', parent=self):
            self._save_palette_change(self.palette_mgr.remove_palette, name)
