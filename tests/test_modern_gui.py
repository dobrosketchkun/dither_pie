"""Production GUI integration tests with real widgets and temporary preferences."""
from pathlib import Path
from io import BytesIO
from types import SimpleNamespace
import tempfile
import time
import shutil
import subprocess
import unittest
import gc
import sys
import tkinter as tk
from unittest.mock import patch

from PIL import Image

from ditherpie.config_manager import ConfigManager
from ditherpie.dithering_lib import DitherMode
from ui.modern.app import ModernApp, Preferences
from ui.modern.dialogs import ModeGallery, CommandPalette
from ui.modern.processing import DitherRequest
from ui.modern.editor import ModernPixelizationEditor
from ditherpie.utils import PaletteManager
from ditherpie.video_processor import VideoProcessor


class ModernGUITests(unittest.TestCase):
    def setUp(self):
        # Collect widgets from preceding test roots on Tk's owning thread.
        gc.collect()
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.config = ConfigManager(str(self.root / 'config.json'))
        self.palette = PaletteManager(str(self.root / 'palette.json'))
        self.palette.add_palette('Test', ['#000000', '#ffffff'])
        with patch('ui.modern.app.ConfigManager', return_value=self.config), \
             patch('ui.modern.app.PaletteManager', return_value=self.palette):
            self.app = ModernApp()
        self.addCleanup(self.app.destroy)
        self.errors = []
        self.app.report_callback_exception = lambda *args: self.errors.append(args)
        self.pump(.3)

    def pump(self, duration=.05):
        until = time.monotonic() + duration
        while time.monotonic() < until:
            self.app.update()
            time.sleep(.005)
        self.assertFalse(self.errors, self.errors)

    def finish(self):
        until = time.monotonic() + 30
        jobs = (self.app._image_jobs, self.app._preview_jobs, self.app._video_jobs,
                self.app._palette_jobs, self.app._clipboard_jobs, self.app._export_jobs)
        while (any(j.busy for j in jobs) or self.app._preview_after is not None
               or self.app._palette_open_after is not None):
            self.assertLess(time.monotonic(), until, 'Job timed out')
            self.pump()
        self.pump()

    def test_palette_studio_lock(self):
        from ui.modern.swatches import Swatches
        self.load()
        app = self.app
        app.palette_var.set('Test')
        studio = Swatches(app)
        studio.sort('Brightness')
        studio.apply()
        self.finish()
        self.load()
        self.assertEqual(app._selected_palette_colors(), ((255,255,255), (0,0,0)))

    def test_empty_canvas_actions_and_spacing(self):
        app = self.app
        viewer = app.image_viewer
        self.assertFalse(app.view_controls.winfo_ismapped())
        boxes = [viewer.bbox(tag) for tag in ('landscape','empty-title','empty-hint','open-image')]
        for upper, lower in zip(boxes,boxes[1:]):
            self.assertLess(upper[3],lower[1])
        for kind in ('image','video'):
            x,y,right,bottom = viewer.bbox('open-'+kind)
            with patch.object(app, 'load_'+kind) as open_file:
                viewer.event_generate('<ButtonPress-1>',x=(x+right)//2,y=(y+bottom)//2)
                open_file.assert_called_once()
        self.load()
        self.assertTrue(app.view_controls.winfo_ismapped())
        self.assertFalse(viewer.find_withtag('open-image'))

    @unittest.skipUnless(sys.platform == 'win32', 'Windows custom title bar')
    def test_gallery_maximize_and_restore(self):
        from ui.modern import winchrome
        self.load()
        gallery = ModeGallery(self.app)
        self.addCleanup(gallery.close)
        self.pump()
        original = winchrome.window_rect(gallery)
        x, y, width, height = winchrome.work_area(gallery)
        gallery._max_btn.invoke()
        self.pump()
        self.assertEqual(winchrome.window_rect(gallery), (x, y, x+width, y+height))
        for _ in range(2):
            gallery._head._canvas.event_generate('<ButtonPress-1>', x=10, y=10)
            gallery._head._canvas.event_generate('<ButtonRelease-1>', x=10, y=10)
        self.pump()
        self.assertEqual(winchrome.window_rect(gallery), original)
        self.assertIs(gallery.grab_current(), gallery)

    def test_gallery_sheet_renders_missing_modes_on_demand(self):
        self.load()
        app = self.app
        app.palette_var.set('Test')
        gallery = ModeGallery(app)
        self.assertTrue(gallery.winfo_viewable())
        self.assertFalse(gallery._startup_ids)
        until = time.monotonic()+30
        while gallery.jobs.busy:
            self.assertLess(time.monotonic(), until)
            self.pump()
        self.assertEqual(list(gallery.items), ['none', 'bayer'])
        out = self.root/'full-sheet.png'
        with patch('tkinter.filedialog.asksaveasfilename', return_value=str(out)):
            gallery.save_sheet()
        gallery.close()
        self.finish()
        with Image.open(out) as result:
            self.assertEqual(result.size, (960, 224*7))

    def test_live_gallery_history(self):
        from ui.modern.variations import Versions, sheet
        app = self.app
        self.load()
        app.palette_var.set('Test')
        app._on_apply_dithering()
        self.finish()
        original = app.dithered_image
        self.assertIsNotNone(original)
        with patch('ditherpie.render_engine.DitherRequest.render', side_effect=AssertionError('cache miss')):
            app._on_apply_dithering()
            self.assertIs(app.dithered_image, original)
        gallery = ModeGallery(app)
        until = time.monotonic()+30
        while gallery.jobs.busy:
            self.assertLess(time.monotonic(), until)
            self.pump()
        self.assertEqual(list(gallery.items), ['none', 'bayer'])
        self.assertEqual(len(gallery.panes), 2)
        self.assertGreater(sheet(gallery.selection()).width, 0)
        self.pump(.25)
        a,b = gallery.panes[:2]
        self.assertGreater(a.photo.width(), 260)
        self.assertEqual(a.photo.width(), b.photo.width())
        gallery.magnify(3)
        gallery.move(.65,.5,a)
        self.pump()
        self.assertAlmostEqual(gallery.center[0],.65)
        gallery.page(1)
        self.assertEqual(gallery.zoom, 3)
        self.assertEqual(gallery.visible[0], DitherMode.ERROR_DIFFUSION.value)
        gallery.favorite('bayer', True)
        gallery.only.select()
        gallery.filter()
        self.assertEqual(gallery.visible, ['bayer'])
        gallery.fit()
        self.assertEqual(gallery.center, (.5,.5))
        gallery.close()
        app._use_original()
        versions = Versions(app)
        versions.restore(app.history.entries[0])
        self.assertIs(app.dithered_image, original)
        self.assertFalse(app._preview_dirty)

    def test_gallery_shared_pointer_controls(self):
        from ui.modern.gallery import viewport
        gallery = ModeGallery(self.app)
        self.pump(.35)
        a,b = gallery.panes[:2]
        a.canvas.event_generate('<MouseWheel>', delta=120, x=120, y=110)
        self.pump(.1)
        self.assertGreater(gallery.zoom, 1)
        a.canvas.event_generate('<ButtonPress-1>', x=120, y=110)
        a.canvas.event_generate('<B1-Motion>', x=30, y=110)
        a.canvas.event_generate('<ButtonRelease-1>', x=30, y=110)
        self.pump(.1)
        self.assertGreater(gallery.center[0], .5)
        for pane in (a,b):
            area = (pane.canvas.winfo_width(),pane.canvas.winfo_height())
            _,size,_ = viewport(pane.image.size,area,gallery.zoom,gallery.center)
            self.assertEqual((pane.photo.width(),pane.photo.height()),size)
        b.select('Error diffusion')
        self.pump(.1)
        self.assertEqual(gallery.visible,['none','error_diffusion'])
        self.assertEqual(b.image,gallery.items['error_diffusion'])
        self.assertGreater(gallery.center[0], .5)
        gallery.close()

    def test_gallery_native_detail_and_layout(self):
        app = self.app
        source = Image.new('RGB',(680,420),'gray')
        app._source_loaded(source,None)
        app.palette_var.set('Test')
        gallery = ModeGallery(app)
        self.pump(.3)
        gallery.actual_size()
        until = time.monotonic()+30
        while gallery.jobs.busy:
            self.assertLess(time.monotonic(),until)
            self.pump()
        self.pump(.1)
        self.assertEqual(len(gallery.selection()),2)
        self.assertEqual(gallery.detail['bayer'].size,source.size)
        self.assertEqual(gallery.items['none'].width,320)
        pane = gallery.panes[0]
        self.assertEqual(pane.photo.width(),min(pane.canvas.winfo_width(),source.width))
        gallery.layout.set('1',notify=True)
        self.pump(.2)
        self.assertEqual(gallery.visible,['none'])
        self.assertEqual(pane.photo.width(),source.width)
        gallery.layout.set('4',notify=True)
        self.pump(.1)
        self.assertEqual(len(gallery.visible),4)
        gallery.close()

    @unittest.skipUnless(sys.platform == 'win32', 'Windows custom title bar')
    def test_dialog_header_moves_from_text_and_background(self):
        from ui.modern import winchrome
        from ui.modern.modal import Dialog
        dialog = Dialog(self.app, 'Drag test')
        self.addCleanup(dialog.close)
        self.pump(.2)
        self.assertIs(dialog.grab_current(), dialog)
        rect = winchrome.window_rect(dialog)
        self.assertEqual(rect, winchrome.dialog_bounds(
            winchrome.window_rect(self.app), (rect[2] - rect[0], rect[3] - rect[1]),
            winchrome.work_area(self.app)))
        title = dialog._head.grid_slaves(row=0, column=0)[0]
        for surface in (dialog._head._canvas, title._label):
            before = winchrome.window_rect(dialog)
            surface.event_generate('<ButtonPress-1>', x=8, y=8)
            surface.event_generate('<B1-Motion>', x=42, y=27)
            surface.event_generate('<ButtonRelease-1>', x=42, y=27)
            self.pump()
            self.assertEqual(winchrome.window_rect(dialog),
                             tuple(v + d for v, d in zip(before, (34, 19, 34, 19))))

    def test_model_setup_requires_consent_and_continues(self):
        from ui.modern.model_setup import ModelSetup
        app = self.app
        app._source_loaded(Image.new('RGB', (24, 24), 'red'), None)
        self.finish()
        missing = ({}, ['alias_net.pth'], self.root)
        ready = ({'alias_net.pth': self.root/'alias_net.pth'}, [], self.root)
        choices = []
        until = time.monotonic() + 15

        def consent():
            dialog = next((w for w in app.winfo_children() if isinstance(w, ModelSetup)), None)
            if dialog is not None and not dialog.jobs.busy and dialog.action.winfo_ismapped():
                choices.append(dialog.action.cget('text'))
                if choices == ['Download and continue']:
                    dialog.action.invoke()
                else:
                    dialog.close()
            elif time.monotonic() < until:
                app.after(60, consent)
            elif dialog is not None:
                dialog.close()

        with patch('ui.modern.model_setup.inspect_models', side_effect=[missing, ready]), \
             patch('models.download.download') as transfer, \
             patch('ui.modern.operations.NeuralPixelizer') as neural:
            neural.return_value.pixelize.return_value = Image.new('RGB', (8, 8), 'blue')
            app.after(60, consent)
            app._on_pixelize_neural()
            self.finish()
            self.assertEqual(choices, ['Download and continue'])
            transfer.assert_called_once()
            self.assertEqual(transfer.call_args.args[:2], (missing[1], self.root))
            neural.return_value.pixelize.assert_called_once()
            self.assertEqual(app.pixelized_image.size, (8, 8))

    def test_lists_scroll_by_touchpad_steps_and_by_holding_the_wheel_button(self):
        from types import SimpleNamespace
        from ui.modern import scrolling
        self.app.select_panel(2)
        self.pump(.5)
        canvas = self.app.panels[2]._parent_canvas
        card = list(self.app.palette_cards.values())[2]
        top = lambda: round(canvas.canvasy(0))

        def wheel(delta, times):
            for _ in range(times):
                card.event_generate('<MouseWheel>', delta=delta, x=3, y=3)
            self.pump(.2)
        # macOS with Tk 8.6 reports lines instead, and has no middle button.
        legacy_mac = sys.platform == 'darwin' and tk.TkVersion < 8.7
        if not legacy_mac:
            notch = 20 if sys.platform == 'win32' else 30
            wheel(-120, 1)
            self.assertEqual(top(), notch)
            # A touchpad sends many steps that are each smaller than one pixel row.
            wheel(-3, 40)
            self.assertEqual(top(), 2 * notch)
            wheel(3, 40)
            wheel(120, 1)
            self.assertEqual(top(), 0)
        # Tk 9 reports two-finger scrolling with both axes packed into delta.
        scrolling.touchpad(SimpleNamespace(widget=card, delta=(-25) & 0xffff))
        self.assertEqual(top(), 25)
        scrolling.touchpad(SimpleNamespace(widget=card, delta=(7 << 16) | 25))
        self.assertEqual(top(), 0)
        self.assertIsNone(scrolling.frame_at(self.app.image_viewer))
        if legacy_mac:
            return
        pointer = self.app.winfo_pointery()
        card.event_generate('<ButtonPress-2>', x=3, y=3, rooty=pointer - 5)
        self.pump(.3)
        self.assertEqual(top(), 0)
        card.event_generate('<ButtonRelease-2>', x=3, y=3)
        card.event_generate('<ButtonPress-2>', x=3, y=3, rooty=pointer - 80)
        self.pump(.3)
        self.assertGreater(top(), 40)
        card.event_generate('<ButtonRelease-2>', x=3, y=3)
        held = top()
        self.pump(.2)
        self.assertEqual(top(), held)

    def test_release_shows_a_newer_version_and_the_switch_turns_the_check_off(self):
        with patch('ui.modern.app.updates.current', return_value='v1.0.0'), \
             patch('ui.modern.app.updates.newer', return_value='v1.1.0') as newer, \
             patch('ui.modern.app.webbrowser.open') as browser:
            self.assertFalse(self.app.update_button.winfo_ismapped())
            self.app.check_for_update()
            self.pump(.8)
            self.assertTrue(self.app.update_button.winfo_ismapped())
            self.assertIn('v1.1.0 available', self.app.update_button.cget('text'))
            self.app.update_button.invoke()
            browser.assert_called_once_with('https://github.com/dobrosketchkun/dither_pie/releases/latest')
            self.config.set('modern_gui', 'check_updates', value=False)
            self.app.check_for_update()
            self.pump(.2)
            newer.assert_called_once()

    def test_update_dialog_downloads_then_restarts_into_the_new_version(self):
        from ui.modern.update_dialog import UpdateDialog

        def download(progress, stop):
            progress('archive', 50, 100)

        with patch('ui.modern.app.updates.can_install', return_value=True), \
             patch('ui.modern.update_dialog.updates.current', return_value='v1.0.0'), \
             patch('ui.modern.update_dialog.updates.download_size', return_value=104_000_000), \
             patch('ui.modern.update_dialog.updates.download', side_effect=download) as fetch, \
             patch('ui.modern.update_dialog.updates.restart') as restart, \
             patch.object(self.app, '_on_closing') as closing:
            self.app._update_tag = 'v1.1.0'
            self.app.open_update()
            self.pump(.4)
            dialog = next(w for w in self.app.winfo_children() if isinstance(w, UpdateDialog))
            self.assertEqual(dialog.heading.cget('text'), 'Update v1.0.0 to v1.1.0?')
            self.assertIn('104 MB', dialog.detail.cget('text'))
            self.assertTrue(dialog.page.winfo_ismapped())
            self.assertEqual(dialog.action.cget('text'), 'Update here')
            fetch.assert_not_called()
            dialog.action.invoke()
            self.pump(.5)
            self.assertEqual(dialog.heading.cget('text'), 'v1.1.0 is ready')
            self.app._video_busy = True
            dialog.action.invoke()
            restart.assert_not_called()
            self.app._video_busy = False
            dialog.action.invoke()
            restart.assert_called_once()
            closing.assert_called_once()
            self.assertFalse(dialog.winfo_exists())

    def test_update_dialog_offers_the_downloads_page_instead(self):
        from ui.modern.update_dialog import UpdateDialog
        with patch('ui.modern.update_dialog.updates.current', return_value='v1.0.0'), \
             patch('ui.modern.update_dialog.updates.download_size', return_value=104_000_000), \
             patch('ui.modern.update_dialog.updates.download') as fetch, \
             patch('ui.modern.update_dialog.webbrowser.open') as browser:
            dialog = UpdateDialog(self.app, 'v1.1.0')
            self.pump(.3)
            dialog.page.invoke()
            browser.assert_called_once_with('https://github.com/dobrosketchkun/dither_pie/releases/latest')
            fetch.assert_not_called()
            self.assertFalse(dialog.winfo_exists())

    def test_update_dialog_reports_a_failed_download_and_changes_nothing(self):
        from ui.modern.update_dialog import UpdateDialog
        with patch('ui.modern.update_dialog.updates.current', return_value='v1.0.0'), \
             patch('ui.modern.update_dialog.updates.download_size', return_value=104_000_000), \
             patch('ui.modern.update_dialog.updates.download', side_effect=OSError('offline')), \
             patch('ui.modern.update_dialog.updates.restart') as restart:
            dialog = UpdateDialog(self.app, 'v1.1.0')
            self.pump(.3)
            dialog.action.invoke()
            self.pump(.5)
            self.assertEqual(dialog.heading.cget('text'), 'The update did not download')
            self.assertEqual(dialog.detail.cget('text'), 'offline')
            self.assertEqual(dialog.action.cget('text'), 'Retry')
            restart.assert_not_called()
            dialog.close()

    def test_checkout_does_not_check_for_updates(self):
        with patch('ui.modern.app.updates.newer') as newer:
            self.app.check_for_update()
            self.pump(.2)
        newer.assert_not_called()
        self.assertFalse(self.app.update_button.winfo_ismapped())

    def test_model_setup_offers_pytorch_in_a_release_then_checks_models(self):
        from ui.modern.model_setup import ModelSetup
        parent = Preferences(self.app)
        self.addCleanup(parent.close)
        self.pump(.25)
        ready = ({'alias_net.pth': self.root/'alias_net.pth'}, [], self.root)
        with patch('ui.modern.model_setup.runtime_needed', return_value=(144_000_000, None, self.root)), \
             patch('ui.modern.model_setup.inspect_models', return_value=ready), \
             patch('ditherpie.neural_runtime.install') as install:
            dialog = ModelSetup(parent, manage=True)
            self.pump(.4)
            self.assertEqual(dialog.heading.cget('text'), 'Download 144 MB of PyTorch?')
            self.assertFalse(dialog.ready)
            install.assert_not_called()
            dialog.action.invoke()
            self.pump(.4)
            install.assert_called_once()
            self.assertFalse(install.call_args.args[2])
            self.assertEqual(dialog.heading.cget('text'), 'Both models verified')
            self.assertTrue(dialog.ready)
            dialog.close()

    def test_model_setup_offers_gpu_build_first_when_nvidia_is_present(self):
        from ui.modern.model_setup import ModelSetup
        parent = Preferences(self.app)
        self.addCleanup(parent.close)
        self.pump(.25)
        ready = ({'alias_net.pth': self.root/'alias_net.pth'}, [], self.root)
        offers = [(144_000_000, 2_274_000_000, self.root), (None, 2_274_000_000, self.root)]
        for offer, heading, other in zip(offers, ('Download PyTorch', 'Switch to PyTorch'),
                                         ('CPU version · 144 MB', 'Keep CPU version')):
            with patch('ui.modern.model_setup.runtime_needed', return_value=offer), \
                 patch('ui.modern.model_setup.inspect_models', return_value=ready), \
                 patch('ditherpie.neural_runtime.install') as install:
                dialog = ModelSetup(parent, manage=True)
                self.pump(.4)
                self.assertIn(heading, dialog.heading.cget('text'))
                self.assertEqual(dialog.action.cget('text'), 'GPU version · 2.3 GB')
                self.assertEqual(dialog.other.cget('text'), other)
                if offer[0]:
                    dialog.action.invoke()
                    self.pump(.4)
                    self.assertTrue(install.call_args.args[2])
                else:
                    dialog.other.invoke()
                    self.pump(.4)
                    install.assert_not_called()
                self.assertEqual(dialog.heading.cget('text'), 'Both models verified')
                self.assertFalse(dialog.other.winfo_ismapped())
                dialog.close()

    def test_model_setup_cancel_retry_and_nested_grab(self):
        from ui.modern.model_setup import ModelSetup, ensure_models
        parent = Preferences(self.app)
        self.addCleanup(parent.close)
        self.pump(.25)
        missing = ({}, ['alias_net.pth'], self.root)
        with patch('ui.modern.model_setup.inspect_models', return_value=missing), \
             patch('models.download.download', side_effect=OSError('offline')) as transfer:
            def cancel():
                dialog = next(w for w in parent.winfo_children() if isinstance(w, ModelSetup))
                dialog.close()
            parent.after(300, cancel)
            self.assertFalse(ensure_models(parent))
            self.assertIs(self.app.grab_current(), parent)
            transfer.assert_not_called()
            dialog = ModelSetup(parent)
            self.pump(.25)
            dialog.action.invoke()
            self.pump(.25)
            self.assertEqual(dialog.action.cget('text'), 'Retry')
            dialog.action.invoke()
            self.pump(.25)
            self.assertEqual(dialog.action.cget('text'), 'Download and continue')
            transfer.assert_called_once()
            dialog.close()

    def test_batch_direct_saved_preset_and_explicit_start(self):
        from ditherpie.recipes import starters
        from ui.modern.batch import Batch
        from ui.modern.workflow import Presets
        app = self.app
        saved = starters()['Game Boy DMG']
        saved['pixelization']['max_size'] = 32
        app.config.set('presets', value={'Mine': saved})
        presets = Presets(app)
        presets.select('Mine')
        presets.batch_btn.invoke()
        dialog = next(w for w in app.winfo_children() if isinstance(w, Batch))
        self.addCleanup(dialog.close)
        self.assertEqual(dialog.choice.get(), 'Saved · Mine')
        self.assertEqual(dialog.values[0].cget('text'), 'Regular · 32 px')
        self.assertEqual(dialog.start_btn.cget('state'), 'disabled')
        source = self.root / 'input.png'
        Image.new('RGB', (20, 10), 'red').save(source)
        with patch('tkinter.filedialog.askopenfilenames', return_value=[str(source)]):
            dialog.add_files()
            dialog.add_files()
        self.assertEqual(dialog.paths, [source])
        with patch('tkinter.filedialog.askdirectory', return_value=str(self.root)):
            dialog.choose_destination()
        self.pump()
        output = self.root / 'input_dithered.png'
        self.assertFalse(output.exists())
        self.assertEqual(dialog.start_btn.cget('state'), 'normal')
        dialog.start_btn.invoke()
        self.assertEqual(dialog.start_btn.cget('state'), 'disabled')
        until = time.monotonic() + 20
        while dialog.jobs.busy:
            self.assertLess(time.monotonic(), until)
            self.pump()
        self.assertFalse(dialog.failures)
        with Image.open(output) as result:
            self.assertEqual(result.size, (64, 32))
        self.assertIsNone(app.current_image)
        dialog.files.selection_set(0)
        dialog.remove()
        self.assertEqual(dialog.paths, [])

    def test_batch_folder_review_and_settings_switch(self):
        app = self.app
        batch = app.open_batch()
        self.addCleanup(batch.close)
        self.assertEqual(batch.choice.get(), 'Current settings')
        batch.choice.set('Built-in · PC-98')
        folder = self.root / 'inputs'
        folder.mkdir()
        Image.new('RGB', (12, 12), 'red').save(folder / 'photo.jpg')
        with patch('tkinter.filedialog.askdirectory', return_value=str(folder)):
            batch.add_folder()
            until = time.monotonic() + 10
            while batch.jobs.busy:
                self.assertLess(time.monotonic(), until)
                self.pump()
        self.assertEqual(batch.paths, [folder / 'photo.jpg'])
        self.assertEqual(batch.recipe['dithering']['parameters']['size'], '2x2')
        batch.format.set('TIFF')
        batch.suffix_text.set('_test')
        self.assertEqual(batch.example.cget('text'), 'photo_test.tiff')
        self.assertFalse(batch.jobs.busy)
        self.assertIsNone(app.current_image)

    def test_preset_preview_switching_and_sample(self):
        from ui.modern.workflow import Presets
        dialog = Presets(self.app)
        self.addCleanup(dialog.close)
        self.assertEqual(dialog.apply_btn.cget('state'), 'disabled')
        self.assertFalse(dialog.rename_btn.winfo_ismapped())
        for name in ('Early Macintosh', 'Game Boy DMG', 'PC-98'):
            dialog.buttons[name].invoke()
        until = time.monotonic() + 15
        while dialog.jobs.busy:
            self.assertLess(time.monotonic(), until)
            self.pump()
        self.assertEqual(dialog.selected, 'PC-98')
        self.assertEqual(dialog.values[1].cget('text'), 'Bayer · 2×2')
        self.assertIsNotNone(dialog.result, dialog.status.cget('text'))
        image, colors = dialog.result
        self.assertLessEqual(image.width, 224)
        self.assertLessEqual(image.height, 180)
        self.assertEqual(len(colors), 16)
        self.assertIsNone(self.app.current_image)

    def test_preset_save_rename_export_import(self):
        from ui.modern.workflow import Presets
        self.load()
        dialog = Presets(self.app)
        path = self.root / 'look.json'
        with patch('tkinter.simpledialog.askstring', side_effect=['New', 'Renamed', 'Imported']):
            dialog.save()
            self.pump()
            self.assertTrue(dialog.rename_btn.winfo_ismapped())
            self.assertEqual(dialog.apply_btn.cget('state'), 'normal')
            dialog.rename()
            with patch('tkinter.filedialog.asksaveasfilename', return_value=str(path)):
                dialog.export()
            with patch('tkinter.filedialog.askopenfilename', return_value=str(path)):
                dialog.load()
        saved = ConfigManager(str(self.root / 'config.json')).get('presets')
        self.assertEqual(set(saved), {'Renamed', 'Imported'})
        self.assertEqual(saved['Renamed'], saved['Imported'])
        dialog.apply()
        self.finish()
        self.assertIsNotNone(self.app.dithered_image)

    def test_full_result_replaces_draft_and_uses_native_size(self):
        from threading import Event
        app = self.app
        source = Image.new('RGB', (1200, 900), 'gray')
        app._source_loaded(source, None)
        app.palette_var.set('Test')
        release = Event()
        original = DitherRequest.render
        def render(req, image):
            if image is source:
                release.wait(10)
            return original(req, image)
        with patch.object(DitherRequest, 'render', render):
            app._on_apply_dithering()
            try:
                until = time.monotonic()+10
                while not getattr(app, '_draft_visible', False):
                    self.assertLess(time.monotonic(), until)
                    self.pump()
                self.assertLess(app.image_viewer.image_a.width, source.width)
                with patch('tkinter.filedialog.asksaveasfilename') as ask:
                    app.save_image()
                    ask.assert_not_called()
            finally:
                release.set()
            self.finish()
        self.assertFalse(app._draft_visible)
        self.assertEqual(app.image_viewer.image_a.size, source.size)
        self.assertEqual(app.history.entries[0].result[0].size, source.size)

    def test_recipe_roundtrip_gui_cli(self):
        from ditherpie.recipes import starters
        from ui.modern.workflow import Presets
        from ditherpie.processing_config import validate_config
        from ditherpie.dither_cli import process_single_image
        app = self.app
        self.load()
        dialog = Presets(app)
        self.assertEqual(len(starters()), 7)
        dialog.close()
        app.palette_var.set('Test')
        app.final_resize_var.set(False)
        job = app.current_recipe()
        app.apply_recipe(job)
        self.finish()
        self.assertEqual(app.current_recipe(), job)
        path = self.root / 'cli.png'
        params = dict(job, input=str(self.root / 'source.png'), output=str(path))
        self.assertTrue(process_single_image(validate_config(params, self.root / 'job.json')))
        with Image.open(path) as result:
            self.assertEqual(result.tobytes(), app.dithered_image.tobytes())

    def test_drop_unicode_and_reject_multiple_during_preview(self):
        app = self.app
        self.load()
        path = self.root / '雪 fall.PNG'
        Image.new('RGB', (8, 11)).save(path)
        data = '{' + path.as_posix() + '}'
        self.assertEqual(app._drop_files(SimpleNamespace(data=data + ' ' + data)), 'refuse_drop')
        app._on_apply_dithering()
        self.assertEqual(app._drop_files(SimpleNamespace(data=data)), 'copy')
        self.finish()
        self.assertIsNone(app.dithered_image)
        self.assertEqual(app.current_image.size, (8, 11))
        self.assertEqual(app._last_loaded_file, str(path))

    def test_clipboard_native_view_and_recent_files(self):
        app = self.app
        self.load()
        recent = list(self.config.get_recent_files())
        image = Image.new('RGBA', (12, 10), (12, 34, 56, 90))
        with patch('ui.clipboard.ImageGrab.grabclipboard', return_value=image.copy()):
            app.paste_image()
            self.finish()
        self.assertEqual(app.current_image.tobytes(), image.tobytes())
        self.assertIsNone(app._last_loaded_file)
        self.assertEqual(self.config.get_recent_files(), recent)
        app.pixelized_image = image.resize((6, 5))
        app.show_view('Pixelized')
        with patch('ui.clipboard.publish_image') as publish:
            app.copy_image()
            app.show_view('Original')
            self.finish()
            publish.assert_called_once()
            with Image.open(BytesIO(publish.call_args.args[1])) as result:
                self.assertEqual(result.size, (6, 5))
                self.assertEqual(result.tobytes(), app.pixelized_image.tobytes())
        with patch.object(app, 'copy_image') as copy:
            app._clipboard_shortcut(SimpleNamespace(widget=app.colors_entry._entry, keysym='c'))
            copy.assert_not_called()
            app._clipboard_shortcut(SimpleNamespace(widget=app, keysym='c'))
            copy.assert_called_once()

    def test_background_export_failure_allows_retry(self):
        from threading import Event, get_ident
        app = self.app
        self.load()
        main = get_ident()
        started, release = Event(), Event()

        def blocked(image, path):
            if get_ident() != main:
                started.set()
                release.wait(5)
            raise OSError('locked')

        output = self.root / 'retry.png'
        with patch('tkinter.filedialog.asksaveasfilename', return_value=str(output)) as choose:
            with patch('ui.modern.operations.save_image_atomic', blocked), patch(
                    'tkinter.messagebox.showerror') as error:
                app.save_image()
                try:
                    self.assertTrue(started.wait(2))
                    self.pump()
                    self.assertEqual(app.btn_save.cget('state'), 'disabled')
                    app.save_image()
                    choose.assert_called_once()
                    app._on_closing()
                    self.assertFalse(app._closing)
                finally:
                    release.set()
                self.finish()
                error.assert_called_once()
                self.assertFalse(app._close_after_export)
                self.assertEqual(app.btn_save.cget('state'), 'normal')
            app.save_image()
            self.finish()
            self.assertTrue(output.exists())

    def test_preferences_save_failure_can_cancel_close(self):
        with patch.object(self.config, 'save', side_effect=OSError('locked')), patch(
                'tkinter.messagebox.askyesno', return_value=False) as question:
            self.app._on_closing()
            question.assert_called_once()
            self.assertFalse(self.app._closing)

    def load(self):
        path = self.root / 'source.png'
        image = Image.new('RGBA', (24, 16), (160, 50, 100, 255))
        image.paste((0, 0, 0, 0), (0, 0, 4, 4))
        image.save(path)
        self.app.load_image(str(path))
        self.finish()
        return image

    @unittest.skipUnless(sys.platform == 'win32', 'Windows custom chrome')
    def test_maximize_on_small_secondary_work_area(self):
        from ui.modern import winchrome
        app = self.app
        normal = winchrome.window_rect(app)
        with patch.object(winchrome, 'work_area', return_value=(0, 0, 1024, 720)):
            app.toggle_maximize()
            self.pump()
            self.assertEqual(winchrome.window_rect(app), (0, 0, 1024, 720))
            app.toggle_maximize()
            self.pump()
            self.assertEqual(winchrome.window_rect(app), normal)

    @unittest.skipUnless(sys.platform == 'win32', 'Windows custom title bar')
    def test_titlebar_double_click_maximizes_and_restores_once(self):
        from ui.modern.chrome import drag_targets
        from ui.modern import winchrome
        app = self.app
        self.assertTrue(app._custom_chrome)
        normal = winchrome.window_rect(app)
        timestamp = 1000
        for widget in (app.topbar, app.file_label, app.logo):
            for target in drag_targets(widget):
                with self.subTest(widget=str(target)), patch.object(app, 'toggle_maximize', wraps=app.toggle_maximize) as toggle:
                    for expected in (True, False):
                        for delta in (0, 100):
                            target.event_generate('<ButtonPress-1>', x=10, y=10, time=timestamp + delta)
                            target.event_generate('<ButtonRelease-1>', x=10, y=10, time=timestamp + delta + 10)
                        timestamp += 1000
                        self.pump()
                        self.assertEqual(app._maximized, expected)
                        if expected:
                            x, y, w, h = winchrome.work_area(app)
                            self.assertEqual(winchrome.window_rect(app), (x, y, x + w, y + h))
                        else:
                            self.assertEqual(winchrome.window_rect(app), normal)
                    self.assertEqual(toggle.call_count, 2)

    @unittest.skipUnless(sys.platform == 'win32', 'Windows icon')
    def test_app_icon_survives_customtkinter_delayed_default(self):
        import ctypes
        from ctypes import wintypes
        from ui.modern.winchrome import hwnd_of
        from ui.app_icon import ICON_PATH
        self.assertTrue(self.app._iconbitmap_method_called)
        with Image.open(ICON_PATH) as image:
            self.assertIn((16, 16), image.ico.sizes())
            self.assertIn((256, 256), image.ico.sizes())
        # Tk's iconbitmap getter returns an empty string for Windows ICO files.
        # Check the actual native icons, including after CTk's default callback.
        send = ctypes.PyDLL('user32').SendMessageW
        send.argtypes = [wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM]
        send.restype = wintypes.HANDLE
        hwnd = hwnd_of(self.app)
        icons = tuple(send(hwnd, 0x7F, kind, 0) for kind in (0, 1))  # WM_GETICON
        self.assertTrue(all(icons))
        self.app._windows_set_titlebar_icon()
        self.pump()
        self.assertEqual(tuple(send(hwnd, 0x7F, kind, 0) for kind in (0, 1)), icons)

    def test_real_image_pixelize_dither_and_save(self):
        source = self.load()
        app = self.app
        self.assertEqual(app.current_image.tobytes(), source.tobytes())
        self.assertEqual(app.file_label.cget('text'), 'source.png')
        self.assertFalse(app.preview_feedback.winfo_ismapped(), 'Loaded filename belongs in the top bar only')
        self.assertEqual(app.btn_pixelize_neural.cget('state'), 'disabled')
        field = next(f for f in app._numbers if f.entry is app.max_size_entry)
        field.var.set(8)
        field._sync_entry()
        app._on_pixelize_regular()
        self.finish()
        self.assertEqual(app.pixelized_image.size, (12, 8))
        app.palette_var.set('Test')
        app.gamma_var.set(True)
        app._on_apply_dithering()
        self.finish()
        expected = DitherRequest(app.dither_mode.get(), 16, True, 'Test',
                                 ((0, 0, 0), (255, 255, 255)), {}).render(app.pixelized_image)[0]
        self.assertEqual(app.dithered_image.tobytes(), expected.tobytes())
        self.assertEqual(app.dithered_image.getchannel('A').tobytes(), app.pixelized_image.getchannel('A').tobytes())
        output = self.root / 'output.png'
        app.final_resize_var.set(True)
        with patch('tkinter.filedialog.asksaveasfilename', return_value=str(output)):
            app.save_image()
            self.finish()
        with Image.open(output) as saved:
            self.assertEqual(saved.size, (24, 16))
            self.assertEqual(saved.mode, 'RGBA')
        app._use_original()
        self.finish()
        self.assertIsNone(app.pixelized_image)
        self.assertIsNone(app.last_palette)
        self.assertIsNone(app._rendered_request)

    def test_all_real_parameter_schemas_and_numeric_arrows(self):
        for mode in DitherMode:
            self.app.dither_mode.set(mode.value)
            self.app._on_dither_mode_changed(mode.value)
            self.pump(.01)
        field = self.app.workers
        field.entry.delete(0, 'end')
        field.entry.insert(0, '32')
        field._nudge(1)
        self.assertEqual(field.get(), 33)

    def test_gallery_and_command_palette_use_real_actions(self):
        with patch('ditherpie.dithering_lib.ImageDitherer.apply_dithering', side_effect=AssertionError('Gallery must be pre-rendered')):
            gallery = ModeGallery(self.app)
        self.assertEqual(len(gallery.items), len(list(DitherMode)))
        gallery._choose(DitherMode.NONE.value)
        self.assertEqual(self.app.dither_mode.get(), DitherMode.NONE.value)
        commands = CommandPalette(self.app)
        commands.entry.insert(0, 'fit image')
        commands._filter()
        self.assertEqual(len(commands.filtered), 1)
        commands._first()
        self.pump()
        self.assertIsNone(self.app.grab_current())

    def test_production_editor_apply_preserves_transparency(self):
        self.load()
        app = self.app
        visited = []
        def apply_editor():
            dialog = next(w for w in app.winfo_children() if isinstance(w, ModernPixelizationEditor))
            self.assertIsInstance(dialog, ModernPixelizationEditor)
            self.assertTrue(dialog._head.winfo_ismapped())
            visited.append(dialog)
            dialog.grid_w, dialog.grid_h = 2, 2
            dialog.canvas.set_grid(2, 2)
            dialog._conversion_done([[(255, 0, 0), None], [None, (0, 0, 0)]], None)
            dialog._on_apply()
        app.after(500, apply_editor)
        app._on_pixelization_editor()
        self.finish()
        self.assertEqual(len(visited), 1)
        self.assertEqual(app.pixelized_image.mode, 'RGBA')
        self.assertEqual(app.pixelized_image.getpixel((1, 0))[3], 0)
        self.assertEqual(app._pixelization_method, 'editor')

    def test_editor_shift_drag_bindings_move_image_and_grid_without_jumping(self):
        source = Image.new('RGB', (128, 128), (40, 80, 120))
        dialog = ModernPixelizationEditor(self.app, source, config=self.config)
        self.pump(.3)
        canvas = dialog.canvas
        for zoom in (1, 30):
            for tool in ('brush', 'picker'):
                for button, mask in ((1, 0x100), (3, 0x400)):
                    with self.subTest(editor=ModernPixelizationEditor.__name__, zoom=zoom, tool=tool, button=button):
                        canvas.zoom_factor = zoom
                        canvas.preview_grid_scale = 5
                        canvas.offset_x, canvas.offset_y = -20.25, 17.5
                        canvas.preview_grid_offset_x, canvas.preview_grid_offset_y = 47.25, -16.5
                        canvas.pan_start_x = canvas.pan_start_y = -9999
                        canvas._last_pan_event = None
                        canvas._auto_fit_on_resize = False
                        canvas.tool = tool
                        canvas.update_view()
                        before_image = canvas._get_image_draw_rect()
                        before_grid = canvas._get_preview_grid_rect()
                        canvas.event_generate(f'<ButtonPress-{button}>', x=200, y=150, state=1)
                        canvas.event_generate(f'<B{button}-Motion>', x=220, y=163, state=1 | mask)
                        canvas.event_generate(f'<ButtonRelease-{button}>', x=220, y=163, state=1)
                        self.pump(.02)
                        after_image = canvas._get_image_draw_rect()
                        after_grid = canvas._get_preview_grid_rect()
                        self.assertEqual(after_image[0] - before_image[0], 20)
                        self.assertEqual(after_image[1] - before_image[1], 13)
                        self.assertEqual(after_grid[0] - before_grid[0], 20)
                        self.assertEqual(after_grid[1] - before_grid[1], 13)
                        self.assertIsNone(canvas._last_pan_event)
        dialog._on_cancel()
        self.pump(.05)

    def test_editor_high_zoom_keeps_raster_and_grid_within_viewport(self):
        source = Image.new('RGBA', (1024, 1024), (40, 80, 120, 255))
        with self.subTest(editor=ModernPixelizationEditor.__name__):
            dialog = ModernPixelizationEditor(self.app, source, config=self.config)
            self.pump(.2)
            canvas = dialog.canvas
            canvas.zoom_factor = 30
            canvas.preview_grid_scale = 10
            canvas._auto_fit_on_resize = False
            canvas.update_view()
            self.assertLessEqual(canvas.displayed_image.width(), canvas.winfo_width() + 1)
            self.assertLessEqual(canvas.displayed_image.height(), canvas.winfo_height() + 1)
            self.assertLess(len(canvas.find_withtag('grid')), 100)
            dialog.grid_w = dialog.grid_h = 64
            canvas.set_grid(64, 64)
            dialog._conversion_done([[(40, 80, 120)] * 64 for _ in range(64)], None)
            canvas.zoom_factor = 30
            canvas.update_view()
            photo = canvas.displayed_image
            from types import SimpleNamespace
            event = SimpleNamespace(x=canvas.winfo_width() // 2, y=canvas.winfo_height() // 2)
            canvas._on_motion(event)
            self.assertIs(canvas.displayed_image, photo, 'Hover must not resample the image')
            canvas.set_draw_color((1, 2, 3))
            canvas.set_tool('brush')
            cell = canvas._canvas_to_cell(event.x, event.y)
            canvas._on_left_down(event)
            canvas._on_left_up(event)
            self.assertEqual(canvas.pixel_colors[cell[1]][cell[0]], (1, 2, 3))
            canvas.undo()
            self.assertEqual(canvas.pixel_colors[cell[1]][cell[0]], (40, 80, 120))
            dialog._on_cancel()
            self.pump(.05)

    def test_editor_conversion_runs_off_ui_and_closes_safely(self):
        from threading import get_ident
        from ui.pixelization_editor import sample_editor_grid
        source = self.load()
        dialog = ModernPixelizationEditor(self.app, source, config=self.config, alpha_cutoff=128)
        self.pump(.2)
        owner = get_ident()
        calls = []
        original_transform = dialog.canvas._get_image_transform
        def read_transform():
            self.assertEqual(get_ident(), owner)
            return original_transform()
        def sample(*args):
            calls.append(get_ident())
            time.sleep(.1)
            return sample_editor_grid(*args)
        with patch.object(dialog.canvas, '_get_image_transform', read_transform), \
             patch('ui.pixelization_editor.sample_editor_grid', sample):
            dialog._start_conversion()
            until = time.monotonic() + 5
            while dialog._conversion_jobs._running:
                self.assertLess(time.monotonic(), until)
                self.pump()
        self.assertTrue(calls)
        self.assertNotEqual(calls[0], owner)
        self.assertTrue(dialog.canvas.get_pixel_data())
        dialog.target_field._on_type()
        self.assertEqual(dialog.canvas.mode, 'edit', 'Unchanged size must not discard edits')
        self.assertLess(dialog.target_size_entry.winfo_rootx() + dialog.target_size_entry.winfo_width(),
                        dialog.canvas.winfo_rootx())
        self.assertLess(dialog.apply_button.winfo_rooty() + dialog.apply_button.winfo_height(),
                        dialog.winfo_rooty() + dialog.winfo_height())
        dialog._start_conversion()
        dialog._on_cancel()
        self.pump(.2)
        self.assertIsNone(self.app.grab_current())

    def test_preferences_modal_and_persistence(self):
        app = self.app
        self.assertEqual(self.config.get('theme', 'appearance_mode'), 'light')
        app.open_settings()
        self.pump(.2)
        dialog = next(w for w in app.winfo_children() if isinstance(w, Preferences))
        app.set_appearance('Dark')
        app.set_design_system('Swiss Grid')
        self.pump()
        self.assertTrue(dialog.winfo_viewable())
        from ui.modern import theme
        self.assertEqual(set(dialog._system_swatches), set(theme.SYSTEMS))
        self.assertTrue(all(len(swatches) == 3 for swatches in dialog._system_swatches.values()))
        self.assertIs(app.grab_current(), dialog)
        dialog.close()
        app.open_settings()
        self.pump(.2)
        app.grab_current().close()
        app._on_closing()
        loaded = ConfigManager(str(self.root / 'config.json'))
        self.assertEqual(loaded.get('theme', 'appearance_mode'), 'dark')
        self.assertEqual(loaded.get('modern_gui', 'design_system'), 'Swiss Grid')

    @unittest.skipUnless(shutil.which('ffmpeg') and shutil.which('ffprobe'), 'FFmpeg required')
    def test_real_video_load_preview_and_export(self):
        source = self.root / 'source.mp4'
        output = self.root / 'result.mp4'
        subprocess.run(['ffmpeg', '-nostdin', '-v', 'error', '-y', '-f', 'lavfi',
            '-i', 'testsrc2=size=32x24:rate=24000/1001:duration=0.25',
            '-c:v', 'libx264', '-pix_fmt', 'yuv420p', str(source)],
            capture_output=True, check=True, timeout=30)
        app = self.app
        app.load_video(str(source))
        self.finish()
        self.assertTrue(app.is_video)
        from ui.modern.timeline import Timeline
        with patch('ui.modern.timeline.available_encoders', return_value=['libx264']):
            timeline = Timeline(app)
            until = time.monotonic()+30
            while timeline.thumbnails.busy:
                self.assertLess(time.monotonic(),until)
                self.pump()
            self.assertEqual(len(timeline.strip.winfo_children()),6)
            timeline.seek(3)
            timeline.mark(timeline.end)
            timeline.apply()
        self.assertAlmostEqual(app.clip.end, 4*1001/24000, places=5)
        self.assertEqual(app.btn_pixelize_editor.cget('state'), 'disabled')
        self.assertEqual(app.current_image.size, (32, 24))
        app.palette_var.set('Test')
        app._on_apply_dithering()
        self.finish()
        app.final_resize_var.set(True)
        app.workers.var.set(1)
        app.workers._sync_entry()
        with patch('ui.modern.operations.filedialog.asksaveasfilename', return_value=str(output)):
            app._apply_to_video_workflow()
        self.finish()
        self.assertTrue(output.exists())
        info = VideoProcessor().get_video_info(str(output))
        self.assertEqual((info['width'], info['height']), (64, 48))
        self.assertEqual(info['fps_fraction'], '24000/1001')
        self.assertEqual(info['frame_count'], 4)
        self.assertFalse(app.status_bar._progress_shown)

    def test_failed_load_preserves_previous_exportable_preview(self):
        self.load()
        app = self.app
        app.palette_var.set('Test')
        self.finish()
        previous = app.dithered_image
        self.assertIsNotNone(previous)
        with patch('tkinter.messagebox.showerror') as error:
            app.load_image(str(self.root / 'missing.png'))
            self.finish()
            error.assert_called_once()
        self.assertIs(app.dithered_image, previous)
        self.assertFalse(app._preview_dirty)

    def test_close_saves_settings_and_stops_jobs(self):
        app = self.app
        app.gamma_var.set(True)
        app._on_closing()
        self.assertTrue(app._closing)
        self.assertTrue(ConfigManager(self.config.config_file).get('defaults', 'use_gamma'))
        self.assertTrue(app._import_jobs._closed)

    def test_late_preview_cannot_replace_new_source(self):
        from threading import Event
        started, release = Event(), Event()
        self.addCleanup(release.set)
        self.load()
        app = self.app
        app.palette_var.set('Test')
        original = DitherRequest.render
        def slow(request, source):
            started.set()
            release.wait(5)
            return original(request, source)
        with patch.object(DitherRequest, 'render', slow):
            app._on_apply_dithering()
            self.assertTrue(started.wait(5))
            app._source_loaded(Image.new('RGB', (10, 10)), self.root / 'new.png')
            release.set()
            self.finish()
        self.assertIsNone(app.dithered_image)
        self.assertEqual(app.current_image.size, (10, 10))

    def test_new_source_pixelization_does_not_reapply_previous_dither(self):
        self.load()
        app = self.app
        app.palette_var.set('Test')
        app._on_apply_dithering()
        self.finish()
        self.assertIsNotNone(app.dithered_image)
        app._source_loaded(Image.new('RGB', (60, 40), 'red'), self.root / 'next.png')
        app._on_pixelize_regular()
        self.finish()
        self.assertIsNotNone(app.pixelized_image)
        self.assertIsNone(app.dithered_image)
        self.assertIsNone(app.last_palette)
        self.assertFalse(app._preview_dirty)
        app.gamma_var.set(not app.gamma_var.get())
        app._request_preview()
        self.finish()
        self.assertIsNotNone(app.dithered_image)

    def test_palette_and_algorithm_choices_preview_and_report_activity(self):
        from threading import Event
        release, started = Event(), Event()
        self.addCleanup(release.set)
        self.load()
        app = self.app
        original = DitherRequest.render
        def slow(request, source):
            started.set()
            release.wait(10)
            return original(request, source)
        with patch.object(DitherRequest, 'render', slow):
            app.palette_var.set('Test')
            self.pump(.4)
            self.assertTrue(started.is_set())
            self.assertTrue(app.preview_activity.winfo_ismapped())
            self.assertIsNotNone(app.status_bar._spin_after)
            with patch('tkinter.filedialog.asksaveasfilename') as choose_path:
                app.save_image()
                choose_path.assert_not_called()
            release.set()
            self.finish()
        self.assertEqual(app.display_state, 'dithered')
        self.assertIn('Applied: Test', app.preview_feedback_label.cget('text'))
        self.assertFalse(app.preview_activity.winfo_ismapped())
        app.show_view('Original')
        app.dither_mode.set(DitherMode.NONE.value)
        app._on_dither_mode_changed(DitherMode.NONE.value)
        self.finish()
        self.assertEqual(app.display_state, 'dithered')
        self.assertIn(DitherMode.NONE.value, app.preview_feedback_label.cget('text'))

    def test_palette_layout_is_compact_and_toggle_has_visible_track(self):
        app = self.app
        app.select_panel(2)
        self.pump()
        card = app.gamma.master.master
        self.assertLess(card.winfo_height() / card._get_widget_scaling(), 180)
        palette_card = next(iter(app.palette_cards.values()))
        self.assertLess(palette_card.winfo_height() / palette_card._get_widget_scaling(), 78)
        self.assertNotEqual(app.gamma.switch.cget('fg_color'), card.cget('fg_color'))

    def test_view_switches_preserve_scene_size_pan_and_comparison(self):
        self.load()
        app = self.app
        viewer = app.image_viewer
        viewer.off_x, viewer.off_y = 25, -12
        original_width = viewer.image_a.width * viewer.zoom
        app.pixelized_image = app.current_image.resize((6, 4), Image.Resampling.NEAREST)
        app.show_view('Pixelized')
        app.toggle_compare()
        self.assertTrue(viewer.compare)
        self.assertEqual(viewer.image_b.size, (24, 16))
        for _ in range(4):
            app.show_view('Original')
            app.show_view('Pixelized')
            self.assertAlmostEqual(viewer.image_a.width * viewer.zoom, original_width)
            self.assertEqual((viewer.off_x, viewer.off_y), (25, -12))
        viewer.zoom = 80
        viewer.zoom_by(1.15)
        self.assertAlmostEqual(viewer.zoom, 92)
        self.pump()

    def test_tile_preview_views_comparison_and_export(self):
        from PIL import ImageTk
        app = self.app
        self.load()
        viewer = app.image_viewer
        app.tile_control.button.invoke()
        self.assertEqual(viewer.repeats, 3)
        viewer.actual_size()
        self.pump()
        self.assertEqual((viewer._photo.width(), viewer._photo.height()), (72, 48))
        self.assertFalse(viewer.find_withtag('tile-guide'))
        app.pixelized_image = Image.new('RGB', (12, 8), 'blue')
        app.show_view('Pixelized')
        app.dithered_image = Image.new('RGB', (12, 8), 'white')
        app.show_view('Dithered')
        app.toggle_compare()
        app.tile_control.menu.invoke(4)
        self.pump()
        self.assertTrue(viewer.find_withtag('tile-guide'))
        result = ImageTk.getimage(viewer._photo)
        self.assertEqual(result.size, (72, 48))
        self.assertEqual(result.getpixel((2, 3))[:3], (0, 0, 255))
        self.assertEqual(result.getpixel((66, 3))[:3], (255, 255, 255))
        app.final_resize_var.set(False)
        path = self.root / 'single.png'
        with patch('tkinter.filedialog.asksaveasfilename', return_value=str(path)):
            app.save_image()
        self.finish()
        with Image.open(path) as output:
            self.assertEqual(output.size, (12, 8))
            self.assertEqual(output.tobytes(), app.dithered_image.tobytes())
        app.tile_control.menu.invoke(0)
        self.assertEqual(viewer.repeats, 2)
        x, y, w, h = viewer.geometry_of_image()
        viewer._wheel(SimpleNamespace(delta=120, x=200, y=170))
        nx, ny, nw, nh = viewer.geometry_of_image()
        self.assertAlmostEqual((200-x)/w, (200-nx)/nw)
        self.assertAlmostEqual((170-y)/h, (170-ny)/nh)
        viewer.focus_force()
        self.pump()
        viewer.event_generate('<Key-t>')
        self.pump()
        self.assertEqual(viewer.repeats, 1)
        self.assertFalse(viewer.find_withtag('tile-guide'))

    def test_tile_gallery_synchronized_views(self):
        gallery = ModeGallery(self.app)
        self.addCleanup(gallery.close)
        self.pump(.25)
        gallery.tile_control.menu.invoke(2)
        gallery.tile_control.menu.invoke(4)
        self.pump(.12)
        self.assertEqual(gallery.repeats, 5)
        a, b = gallery.panes
        for pane in (a, b):
            self.assertTrue(pane.canvas.find_withtag('tile-guide'))
            self.assertEqual(pane.photo.width() % 5, 0)
        # Five rounded-up tiles would occupy 505 pixels and clip the last column.
        with patch.object(a.canvas, 'winfo_width', return_value=504), \
             patch.object(a.canvas, 'winfo_height', return_value=1000):
            a.draw()
            self.assertEqual(a.photo.width(), 500)
        gallery.magnify(3, a)
        gallery.move(.6, .6, a)
        self.pump()
        self.assertGreater(gallery.center[0], .5)
        for pane in (a, b):
            self.assertLessEqual(pane.photo.width(), pane.canvas.winfo_width())
            self.assertIs(pane.image, gallery.items[pane.name])
        gallery.actual_size()
        self.pump()
        guide = a.canvas.coords(a.canvas.find_withtag('tile-guide')[0])
        self.assertEqual(guide[2]-guide[0], a.image.width)
        gallery.tile_control.toggle()
        self.pump()
        self.assertEqual(gallery.repeats, 1)
        self.assertEqual(gallery.zoom, 1)

    def test_comparison_samples_original_detail_and_alpha(self):
        from PIL import ImageTk
        viewer = self.app.image_viewer
        viewer.show_pixel_grid = False
        original = Image.new('RGBA', (64, 64), (0, 0, 0, 0))
        original.paste('red', (10, 10, 11, 11))
        viewer.set_image(Image.new('RGB', (2, 2), 'white'), fit=False)
        viewer.zoom = 64
        viewer.set_compare_image(original)
        viewer.set_compare(True)
        viewer.split = 1
        viewer._render()
        rendered = ImageTk.getimage(viewer._photo)
        self.assertEqual(rendered.getpixel((20, 20))[:3], (255, 0, 0))
        self.assertNotEqual(rendered.getpixel((0, 0))[:3], (0, 0, 0))

    def test_palette_cards_have_real_swatches_and_category_filters(self):
        self.load()
        app = self.app
        self.assertFalse(app._generated_palettes)
        original = dict(app.palette_cards)
        app.select_panel(2)
        self.finish()
        self.assertEqual(original, app.palette_cards)
        self.assertIn('Median Cut', app._generated_palettes)
        self.assertTrue(all(app._generated_palettes.values()))
        self.assertFalse(hasattr(app, 'palette_menu'))
        app.palette_filter.set('Mine', notify=True)
        self.assertEqual(set(app.palette_cards), {'Test'})
        app.palette_filter.set('Library', notify=True)
        self.assertTrue(app.palette_cards)
        self.assertNotIn('Test', app.palette_cards)

    def test_switching_panels_keeps_layout_and_skips_unused_palette_work(self):
        app = self.app
        self.load()
        recent = app.recent_body.winfo_children()
        app._refresh_recent()
        self.assertEqual(app.recent_body.winfo_children(), recent)
        with patch.object(app._palette_jobs, 'submit') as submit:
            app.select_panel(2)
            app.select_panel(1)
            self.pump(.25)
            submit.assert_not_called()
        self.assertTrue(all(panel.winfo_ismapped() for panel in app.panels))
        self.assertEqual(app.active_panel, 1)
        self.assertIsNone(app._image_status_after)
        self.assertIsNone(app._palette_open_after)

    def test_recent_filename_fits_with_extension(self):
        from ui.modern.widgets import RecentFileButton
        name = '3b4848fda6de964b34ba606077fb04e60f4246b.jpg'
        button = RecentFileButton(self.app, self.root / name, lambda: None)
        button.place(x=30, y=90)
        button.configure(width=200)
        self.pump()
        self.assertIn('…', button.cget('text'))
        self.assertTrue(button.cget('text').endswith('.jpg'))
        self.assertLess(button._font.measure(button.cget('text')), 180)
        button.destroy()


if __name__ == '__main__':
    unittest.main()
