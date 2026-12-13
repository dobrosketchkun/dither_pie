"""Routing remains lazy: CLI use must not initialize either GUI."""
import ctypes
import sys
import types
import unittest
from unittest.mock import Mock, patch

import dither_pie


@unittest.skipUnless(sys.platform == 'win32' and ctypes.sizeof(ctypes.c_void_p) == 8,
                     'requires 64-bit Windows')
class WindowsDpiTests(unittest.TestCase):
    def test_large_monitor_handle_survives_dpi_lookup(self):
        from ui.windows_dpi import configure_dpi_lookup

        # Check both conversions without passing a synthetic handle to Windows.
        with patch.object(ctypes.windll, 'shcore', types.SimpleNamespace(GetDpiForMonitor=Mock())):
            configure_dpi_lookup()
            result_type = ctypes.windll.user32.MonitorFromWindow.restype
            argument_type = ctypes.windll.shcore.GetDpiForMonitor.argtypes[0]
            handle = result_type(0x100010001).value
            self.assertEqual(argument_type(handle).value, 0x100010001)


class LaunchTests(unittest.TestCase):
    def test_default_is_modern(self):
        launch = Mock()
        with patch.object(sys, 'argv', ['dither_pie.py']), \
             patch.dict(sys.modules, {'ui.modern.app': types.SimpleNamespace(launch_gui=launch)}):
            dither_pie.main()
        launch.assert_called_once_with()

    def test_explicit_design_routes(self):
        for flag in ('--old-design', '--old_design', '--new-design', '--new_design'):
            launch = Mock()
            with self.subTest(flag=flag), patch.object(sys, 'argv', ['dither_pie.py', flag]), \
                 patch.dict(sys.modules, {'ui.modern.app': types.SimpleNamespace(launch_gui=launch)}):
                dither_pie.main()
                launch.assert_called_once_with()

    def test_cli_unchanged(self):
        cli = Mock()
        with patch.object(sys, 'argv', ['dither_pie.py', '--help']), \
             patch.dict(sys.modules, {'ditherpie.dither_cli': types.SimpleNamespace(main=cli)}):
            dither_pie.main()
        cli.assert_called_once_with()

    def test_mixed_design_arguments_rejected(self):
        with patch.object(sys, 'argv', ['dither_pie.py', '--old-design', '--help']):
            with self.assertRaises(SystemExit):
                dither_pie.main()


class DialogPlacementTests(unittest.TestCase):
    def test_negative_monitor_origins_and_disconnected_editor(self):
        from ui.modern.winchrome import dialog_bounds
        self.assertEqual(dialog_bounds((-1800, 80, -200, 980), (600, 400),
                                       (-1920, 40, 1920, 1040), (100, 100)),
                         (-1300, 330, -700, 730))
        self.assertEqual(dialog_bounds((0, -1200, 1920, -80), (500, 400),
                                       (0, -1200, 1920, 1160), (120, -900)),
                         (120, -900, 620, -500))

    def test_straddling_owner_and_oversized_dialog(self):
        from ui.modern.winchrome import dialog_bounds
        self.assertEqual(dialog_bounds((-800, 0, 600, 1100), (640, 500),
                                       (-1280, 0, 1280, 720)), (-640, 220, 0, 720))
        self.assertEqual(dialog_bounds((1900, 100, 2900, 800), (2000, 1000),
                                       (1920, 50, 1280, 720)), (1920, 50, 3200, 770))

    def test_placement_uses_parent_monitor_and_outer_window_pixels(self):
        from ui.modern import winchrome
        window = Mock()
        parent = window.master.winfo_toplevel.return_value
        window._get_window_scaling.return_value = parent._get_window_scaling.return_value = 1.25
        with patch.object(winchrome, 'window_rect', side_effect=[
                (-1250, -950, -50, -50), (50, 50, 750, 650)]), \
             patch.object(winchrome, 'work_area', return_value=(-1280, -1024, 1280, 984)) as area, \
             patch.object(winchrome, 'move_window', return_value=True) as move:
            winchrome.place_dialog(window)
        area.assert_called_once_with(parent)
        move.assert_called_once_with(window, -1000, -800)
        window.wm_geometry.assert_not_called()

    def test_mixed_dpi_corrects_first_resize_only(self):
        from ui.modern import winchrome
        window, parent = Mock(), Mock()
        window._get_window_scaling.return_value = 1
        parent._get_window_scaling.return_value = 1.5
        winchrome._watch_initial_scale(window, parent, None)
        resized = window.bind.call_args.args[1]
        event = types.SimpleNamespace(widget=window)
        resized(event)
        window.after_idle.assert_not_called()
        with patch.object(winchrome, 'work_area', return_value=(-1920, 0, 1920, 1040)):
            window._get_window_scaling.return_value = 1.5
            resized(event)
            resized(event)
        window.after_idle.assert_called_once_with(winchrome.place_dialog, window, None)
