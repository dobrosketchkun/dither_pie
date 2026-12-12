"""Windows monitor bindings shared by CustomTkinter and the custom title bar."""
import ctypes
from ctypes import wintypes
import sys


monitor_from_window = None
if sys.platform == 'win32':
    # CustomTkinter uses the same cached windll functions. Keep the monitor
    # handle pointer-sized on both sides of its DPI lookup.
    monitor_from_window = ctypes.windll.user32.MonitorFromWindow
    monitor_from_window.argtypes = [wintypes.HWND, wintypes.DWORD]
    monitor_from_window.restype = wintypes.HANDLE


def configure_dpi_lookup():
    """Set the argument types before CustomTkinter creates its first window."""
    if sys.platform != 'win32':
        return
    try:
        get_dpi = ctypes.windll.shcore.GetDpiForMonitor
    except (AttributeError, OSError):
        return  # Unavailable before Windows 8.1.
    get_dpi.argtypes = [
        wintypes.HANDLE, ctypes.c_int,
        ctypes.POINTER(wintypes.UINT), ctypes.POINTER(wintypes.UINT),
    ]
