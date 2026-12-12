import ctypes
from io import BytesIO
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock, patch

from PIL import Image, BmpImagePlugin
from ui import clipboard


class ClipboardTests(unittest.TestCase):
    def test_file_and_unsupported_data(self):
        with patch.object(clipboard.ImageGrab, 'grabclipboard',
                          side_effect=[['a.png'], ['a.png', 'b.png'], None]):
            self.assertEqual(clipboard.read_image(), Path('a.png'))
            for _ in range(2):
                with self.assertRaises(ValueError):
                    clipboard.read_image()

    @unittest.skipUnless(sys.platform == 'win32', 'Windows clipboard formats')
    def test_windows_clipboard_memory_and_formats(self):
        _, kernel = clipboard._windows_apis()
        user = Mock()
        user.RegisterClipboardFormatW.return_value = 50000
        source = Image.new('RGBA', (7, 5), (8, 19, 55, 120))
        png, dib = clipboard.prepare_image(source)
        received = {}

        def accept(fmt, handle):
            ptr = kernel.GlobalLock(handle)
            self.assertTrue(ptr)
            try:
                received[fmt] = ctypes.string_at(ptr, len(png if fmt == 50000 else dib))
            finally:
                kernel.GlobalUnlock(handle)
                kernel.GlobalFree(handle)
            return handle

        user.SetClipboardData.side_effect = accept
        memory = Mock(wraps=kernel)
        with patch.object(clipboard, '_windows_apis', return_value=(user, memory)):
            user.OpenClipboard.return_value = False
            with self.assertRaises(OSError):
                clipboard.publish_image(1, png, dib)
            user.EmptyClipboard.assert_not_called()
            self.assertEqual(memory.GlobalFree.call_count, 2)
            user.OpenClipboard.return_value = True
            clipboard.publish_image(1, png, dib)
            self.assertEqual(memory.GlobalFree.call_count, 2)
            user.CloseClipboard.assert_called_once()
        self.assertEqual(Image.open(BytesIO(received[50000])).tobytes(), source.tobytes())
        bitmap = BmpImagePlugin.DibImageFile(BytesIO(received[8]))
        self.assertEqual(bitmap.tobytes(), source.convert('RGB').tobytes())
