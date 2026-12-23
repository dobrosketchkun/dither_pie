"""Wheel, touchpad and middle-button scrolling for every CTkScrollableFrame.

CustomTkinter's own handler drops what it does not expect:
- touchpads on Windows send many small wheel steps, which it rounds to zero;
- Tk 9 (bundled with the macOS and Linux releases) reports two-finger
  scrolling as <TouchpadScroll>, which it never binds;
- Tk 9 on Linux reports the wheel as <MouseWheel>, which it reads as "down".
One handler here replaces it and keeps the fraction of a step between events.
"""

import sys
import tkinter as tk

import customtkinter as ctk

OWN_SCROLLING = (ctk.CTkScrollbar, ctk.CTkSlider, ctk.CTkTextbox, tk.Listbox, tk.Text)
DEAD_ZONE = 10  # Pixels the pointer leaves the middle-click point before the list moves.


def frame_at(widget):
    """The scrollable frame that contains this widget, if any."""
    while isinstance(widget, tk.Misc):
        if isinstance(widget, OWN_SCROLLING):
            return None
        if isinstance(widget, ctk.CTkScrollableFrame):
            return widget
        if isinstance(widget, tk.Canvas):
            for child in widget.winfo_children():
                if isinstance(child, ctk.CTkScrollableFrame) and child._parent_canvas is widget:
                    return child
        widget = widget.master
    return None


def scroll(frame, pixels):
    canvas = frame._parent_canvas
    if canvas.yview() == (0.0, 1.0):
        return
    if str(canvas.cget('yscrollincrement')) != '1':
        # CustomTkinter sets 8 or 30 pixel steps on macOS and Linux, which makes a touchpad jump.
        canvas.configure(yscrollincrement=1)
    total = getattr(frame, '_scroll_rest', 0) + pixels
    whole = int(total)
    frame._scroll_rest = total - whole
    if whole:
        canvas.yview_scroll(whole, 'units')


def wheel(event):
    frame = frame_at(event.widget)
    if frame is None:
        return
    if event.num in (4, 5):  # Linux with Tk 8.6.
        scroll(frame, -30 if event.num == 4 else 30)
    elif sys.platform == 'darwin' and tk.TkVersion < 8.7:  # Reports lines.
        scroll(frame, -event.delta * 8)
    else:  # 120 per wheel notch. Touchpads on Windows send far less at a time.
        scroll(frame, -event.delta / 120 * (20 if sys.platform == 'win32' else 30))


def touchpad(event):
    frame = frame_at(event.widget)
    if frame is not None:
        # Tk packs both axes into one number. See tk::PreciseScrollDeltas.
        down = event.delta & 0xffff
        scroll(frame, -(down if down < 0x8000 else down - 0x10000))


def install(root):
    """Route every scroll gesture in this application through this module."""
    ctk.CTkScrollableFrame._mouse_wheel_all = lambda self, event: None
    for name in ('<MouseWheel>', '<Button-4>', '<Button-5>'):
        root.bind_all(name, wheel, add=True)
    if tk.TkVersion >= 8.7:
        root.bind_all('<TouchpadScroll>', touchpad, add=True)
    if sys.platform == 'darwin' and tk.TkVersion < 8.7:
        return  # Button 2 is the secondary click there.
    held = []

    def press(event):
        frame = frame_at(event.widget)
        if frame is not None and not held:
            held[:] = [frame, event.y_root]
            glide()

    def glide():
        # Like a browser: the further the pointer is from where the wheel
        # button went down, the faster the list moves.
        if held and held[0].winfo_exists():
            offset = root.winfo_pointery() - held[1]
            if abs(offset) > DEAD_ZONE:
                scroll(held[0], (offset - DEAD_ZONE if offset > 0 else offset + DEAD_ZONE) / 5)
            root.after(16, glide)

    root.bind_all('<ButtonPress-2>', press, add=True)
    root.bind_all('<ButtonRelease-2>', lambda _: held.clear(), add=True)
