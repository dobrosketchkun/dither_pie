"""Image clipboard adapters. No Tk calls here."""
import ctypes
from io import BytesIO
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

from PIL import Image, ImageGrab


def read_image():
    value = ImageGrab.grabclipboard()
    if isinstance(value, Image.Image):
        with value:
            return value.convert('RGBA' if 'A' in value.getbands() or 'transparency' in value.info else 'RGB')
    if isinstance(value, list) and len(value) == 1:
        return Path(value[0])
    raise ValueError('Copy an image or a single image file first.')


def _encode(image, fmt):
    data = BytesIO()
    image.save(data, format=fmt)
    return data.getvalue()


def _windows_apis():
    from ctypes import wintypes as w
    user = ctypes.WinDLL('user32', use_last_error=True)
    kernel = ctypes.WinDLL('kernel32', use_last_error=True)
    # Local DLL instances keep these pointer-sized signatures isolated from Tk.
    for function, args, result in (
        (user.OpenClipboard, [w.HWND], w.BOOL),
        (user.CloseClipboard, [], w.BOOL),
        (user.EmptyClipboard, [], w.BOOL),
        (user.RegisterClipboardFormatW, [w.LPCWSTR], w.UINT),
        (user.SetClipboardData, [w.UINT, w.HANDLE], w.HANDLE),
        (kernel.GlobalAlloc, [w.UINT, ctypes.c_size_t], w.HANDLE),
        (kernel.GlobalLock, [w.HANDLE], ctypes.c_void_p),
        (kernel.GlobalUnlock, [w.HANDLE], w.BOOL),
        (kernel.GlobalFree, [w.HANDLE], w.HANDLE),
    ):
        function.argtypes, function.restype = args, result
    return user, kernel


def _publish_windows(owner, png, dib):
    user, kernel = _windows_apis()
    png_format = user.RegisterClipboardFormatW('PNG')
    if not png_format:
        raise ctypes.WinError(ctypes.get_last_error())
    pending = {}
    try:
        # Prepare both formats before clearing the clipboard. PNG keeps alpha,
        # CF_DIB lets older Windows programs read an opaque bitmap.
        for fmt, data in ((png_format, png), (8, dib)):
            handle = kernel.GlobalAlloc(2, len(data))  # GMEM_MOVEABLE
            if not handle:
                raise MemoryError('Could not allocate clipboard memory.')
            pending[fmt] = handle
            address = kernel.GlobalLock(handle)
            if not address:
                raise ctypes.WinError(ctypes.get_last_error())
            try:
                ctypes.memmove(address, data, len(data))
            finally:
                kernel.GlobalUnlock(handle)
        if not user.OpenClipboard(owner):
            raise OSError('The clipboard is in use. Try copying again.')
        try:
            if not user.EmptyClipboard():
                raise ctypes.WinError(ctypes.get_last_error())
            for fmt in (png_format, 8):
                if not user.SetClipboardData(fmt, pending[fmt]):
                    raise ctypes.WinError(ctypes.get_last_error())
                del pending[fmt]  # Ownership has transferred to Windows.
        finally:
            user.CloseClipboard()
    finally:
        for handle in pending.values():
            kernel.GlobalFree(handle)


def prepare_image(image):
    png = _encode(image, 'PNG')
    dib = _encode(image.convert('RGB'), 'BMP')[14:] if sys.platform == 'win32' else None
    return png, dib


def publish_image(owner, png, dib):
    if sys.platform == 'win32':
        _publish_windows(owner, png, dib)
    elif sys.platform == 'darwin':
        with TemporaryDirectory() as folder:
            path = Path(folder) / 'clipboard.png'
            path.write_bytes(png)
            script = ('on run argv\nset the clipboard to (read (POSIX file '
                      '(item 1 of argv)) as «class PNGf»)\nend run')
            subprocess.run(['osascript', '-e', script, str(path)], check=True, timeout=10)
    elif os.getenv('WAYLAND_DISPLAY') and shutil.which('wl-copy'):
        subprocess.run(['wl-copy', '--type', 'image/png'], input=png, check=True, timeout=10)
    elif shutil.which('xclip'):
        subprocess.run(['xclip', '-selection', 'clipboard', '-t', 'image/png'],
                       input=png, check=True, timeout=10)
    else:
        raise OSError('Install wl-clipboard or xclip to copy images.')
