"""Failure paths for preferences and palette writes, using only temporary files."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from ditherpie.config_manager import ConfigManager
from ditherpie.utils import PaletteManager


class StorageTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / 'data.json'

    def test_incomplete_json_and_failed_replace_keep_original_and_allow_retry(self):
        config = ConfigManager(self.path)
        original = self.path.read_bytes()
        config.set('defaults', 'num_colors', value=object())
        with self.assertRaises(OSError):
            config.save()
        self.assertEqual(self.path.read_bytes(), original)
        config.set('defaults', 'num_colors', value=9)
        with patch('ditherpie.json_store.os.replace', side_effect=PermissionError('locked')):
            with self.assertRaises(OSError):
                config.save()
        self.assertEqual(list(self.path.parent.iterdir()), [self.path])
        self.assertEqual(self.path.read_bytes(), original)
        config.save()
        self.assertEqual(ConfigManager(self.path).get('defaults', 'num_colors'), 9)

    def test_failed_palette_changes_leave_memory_and_disk_in_sync(self):
        manager = PaletteManager(self.path)
        manager.add_palette('A', ['#112233'])
        original = self.path.read_bytes()
        with patch('ditherpie.json_store.os.replace', side_effect=PermissionError('locked')):
            for action in (lambda: manager.add_palette('B', ['000000']),
                           lambda: manager.add_palette('A', ['abcdef']),
                           lambda: manager.remove_palette('A')):
                with self.assertRaises(OSError):
                    action()
                self.assertEqual(manager.list_palette_names(), ['A'])
                self.assertEqual(manager.get_palette_colors_rgb('A'), [(17, 34, 51)])
                self.assertEqual(self.path.read_bytes(), original)
        manager.remove_palette('A')
        self.assertEqual(PaletteManager(self.path).palettes, [])

    def test_malformed_data_is_never_replaced_with_fallback_defaults(self):
        for cls, data in [(ConfigManager, '{'), (ConfigManager, '{"theme": []}'),
                          (PaletteManager, '{}'), (PaletteManager, '[{"name":"A","colors":["xx"]}]')]:
            with self.subTest(data=data):
                self.path.write_text(data, encoding='utf-8')
                with patch('builtins.print'):
                    manager = cls(self.path)
                with self.assertRaisesRegex(OSError, 'left untouched'):
                    manager.save()
                self.assertEqual(self.path.read_text(encoding='utf-8'), data)
                self.path.rename(self.path.with_suffix('.bak.' + str(len(data))))
                manager.save()
                self.assertIsNone(cls(self.path).load_error)
