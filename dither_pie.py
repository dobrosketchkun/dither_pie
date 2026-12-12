#!/usr/bin/env python3
"""
Dither Pie - Entry Point

Routes to GUI or CLI mode based on command-line arguments:
- No arguments: Launch the modern GUI
- --old-design / --old_design: Launch the original GUI
- Other arguments: Launch CLI
"""

import sys

__all__ = ['main']


def _fix_windows_dpi_calls():
    """Work around an OverflowError in customtkinter's DPI detection on 64-bit Windows.

    ctypes treats the return value of MonitorFromWindow as a 32-bit int by default,
    so a large HMONITOR handle overflows when it is passed to GetDpiForMonitor.
    Declaring proper restype/argtypes fixes it.
    """
    if sys.platform != 'win32':
        return
    try:
        import ctypes
        from ctypes import wintypes
        ctypes.windll.user32.MonitorFromWindow.argtypes = [wintypes.HWND, wintypes.DWORD]
        ctypes.windll.user32.MonitorFromWindow.restype = ctypes.c_void_p
        ctypes.windll.shcore.GetDpiForMonitor.argtypes = [
            ctypes.c_void_p, ctypes.c_int,
            ctypes.POINTER(wintypes.UINT), ctypes.POINTER(wintypes.UINT),
        ]
    except (AttributeError, OSError):
        pass


def main():
    """Main entry point - routes to GUI or CLI."""
    gui_flags = {'--old-design', '--old_design', '--new-design', '--new_design'}
    requested = gui_flags.intersection(sys.argv[1:])
    if requested or len(sys.argv) == 1:
        _fix_windows_dpi_calls()
    if requested:
        if len(sys.argv) != 2:
            raise SystemExit('GUI design flags must be used alone; CLI processing options are separate.')
        if sys.argv[1] in {'--new-design', '--new_design'}:
            from ui.modern.app import launch_gui
        else:
            from dither_pie_gui import launch_gui
        launch_gui()
    elif len(sys.argv) == 1:
        # No arguments - launch the production panel interface.
        from ui.modern.app import launch_gui
        launch_gui()
    else:
        # Arguments present - launch CLI
        from dither_cli import main as cli_main
        cli_main()


if __name__ == "__main__":
    main()
