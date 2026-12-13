"""Shared custom dialog frame matching the design prototype."""
import tkinter as tk
import customtkinter as ctk
from . import theme as T, winchrome
from .widgets import Icon, Label

class DialogHeader:
    _maximizable = False
    _max_btn = _restore_rect = None
    _manual_drag = _drag_from = None

    def _apply_chrome(self):
        """Match the main window: drop the native caption, drag by the header."""
        if not getattr(self.master, "_custom_chrome", False):
            if getattr(self, "_header_bound", False):
                winchrome.restore_caption(self)
            self._close_btn.grid_remove()
            return
        if not winchrome.hide_caption(self, resizable=self._resizable):
            return
        winchrome.round_corners(self, True)
        if self._maximizable and self._max_btn is None:
            self._max_btn = ctk.CTkButton(
                self._head, text=T.ICON["win_max"], width=32, height=28,
                corner_radius=T.R_CTRL, font=T.icon_font(11),
                fg_color="transparent", text_color=T.c("dim"),
                hover_color=T.c("card_hi"), command=self._toggle_maximize)
            self._max_btn.grid(row=0, column=2, sticky="e")
        self._close_btn.grid(row=0, column=3, sticky="e")
        if getattr(self, "_header_bound", False):
            return
        self._header_bound = True
        self._head.configure(fg_color=T.c("card_alt"))
        self._head.grid_configure(sticky="ew", padx=0, pady=0, ipady=5)
        for child in self._head.winfo_children():
            if child.grid_info().get("column") == 0:
                child.grid_configure(padx=(16, 8))
        from .chrome import drag_targets
        for widget in (self._head,) + tuple(self._head.winfo_children()):
            if widget in (self._close_btn, self._max_btn):
                continue
            for target in drag_targets(widget):
                # CTk forwards bind() to the canvas and label. Bind each
                # actual Tk surface once, including the text and blank space.
                tk.Widget.configure(target, cursor="fleur")
                tk.Misc.bind(target, "<Button-1>", self._drag_press, add="+")
                tk.Misc.bind(target, "<B1-Motion>", self._drag_motion, add="+")
                tk.Misc.bind(target, "<ButtonRelease-1>", self._drag_release, add="+")
                if self._maximizable:
                    tk.Misc.bind(target, "<Double-Button-1>", self._toggle_maximize, add="+")

    def _toggle_maximize(self, event=None):
        self._drag_release(event)
        if self._restore_rect is None:
            area = winchrome.work_area(self)
            rect = winchrome.window_rect(self)
            if not area or not rect:
                return
            x, y, width, height = area
            if not winchrome.set_window_rect(self, (x, y, x + width, y + height)):
                return
            self._restore_rect = rect
        elif winchrome.set_window_rect(self, self._restore_rect):
            self._restore_rect = None
        restored = self._restore_rect is None
        winchrome.round_corners(self, restored)
        self._max_btn.configure(text=T.ICON["win_max" if restored else "win_restore"])

    def _drag_press(self, event):
        self._drag_from = (event.x_root, event.y_root)

    def _drag_motion(self, event):
        if self._drag_from is None:
            return
        start_x, start_y = self._drag_from
        dx, dy = event.x_root - start_x, event.y_root - start_y
        if self._manual_drag is None:
            if max(abs(dx), abs(dy)) < 4:
                return
            rect = winchrome.window_rect(self)
            if rect is None:
                self._manual_drag = self.winfo_x(), self.winfo_y()
            elif self._restore_rect is not None:
                fraction = (start_x - rect[0]) / max(1, rect[2] - rect[0])
                width = self._restore_rect[2] - self._restore_rect[0]
                self._toggle_maximize()
                self._drag_from = start_x, start_y
                self._manual_drag = start_x - int(width * fraction), rect[1]
            else:
                self._manual_drag = rect[:2]
        x, y = self._manual_drag
        if not winchrome.move_window(self, x + dx, y + dy):
            self.wm_geometry("+%d+%d" % (x + dx, y + dy))

    def _drag_release(self, _event):
        self._drag_from = None
        self._manual_drag = None


class Dialog(DialogHeader, winchrome.StableTitlebar, ctk.CTkToplevel):
    """Frameless-feeling dialog: own header row, body area, footer actions."""

    def __init__(self, parent, title: str, icon: str = None,
                 size=(520, 420), resizable=False, staged=False, maximizable=False):
        super().__init__(parent)
        if staged:
            self.withdraw()
        self.title(title)
        self.geometry("%dx%d" % size)
        self.minsize(360, 260)
        self.resizable(resizable, resizable)
        self._resizable = resizable
        self.configure(fg_color=T.c("bg"))
        self.transient(parent)
        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(1, weight=1)

        head = ctk.CTkFrame(self, fg_color="transparent", height=46)
        head.grid(row=0, column=0, sticky="ew", padx=18, pady=(16, 0))
        head.grid_columnconfigure(1, weight=1)
        col = 0
        if icon:
            Icon(head, icon, 15, T.c("faint")).grid(row=0, column=0,
                                                       padx=(0, 9))
            col = 1
        Label(head, title, "h1").grid(row=0, column=col, sticky="w")
        self._close_btn = ctk.CTkButton(
            head, text=T.ICON["win_close"], width=32, height=28,
            corner_radius=T.R_CTRL, font=T.icon_font(11),
            fg_color="transparent", text_color=T.c("dim"),
            hover_color=T.c("err"), command=self.close)
        self._close_btn.bind("<Enter>", lambda e: self._close_btn.configure(
            text_color=("#FFFFFF", "#FFFFFF")), add="+")
        self._close_btn.bind("<Leave>", lambda e: self._close_btn.configure(
            text_color=T.c("dim")), add="+")
        self._head = head
        self._maximizable = maximizable

        self.body = ctk.CTkFrame(self, fg_color="transparent")
        self.body.grid(row=1, column=0, sticky="nsew", padx=18, pady=(14, 0))
        self.body.grid_columnconfigure(0, weight=1)
        # Subclasses declare which of their rows absorbs the slack.

        self.footer = ctk.CTkFrame(self, fg_color="transparent")
        self.footer.grid(row=2, column=0, sticky="ew", padx=18, pady=16)
        self.footer.grid_columnconfigure(0, weight=1)

        self.bind("<Escape>", lambda e: self.close())
        self.protocol("WM_DELETE_WINDOW", self.close)
        self._startup_ids = [] if staged else [
            self.after(0, self._finish_layout), self.after(120, self.grab_set)
        ]

    def _finish_layout(self):
        self._apply_chrome()
        self.update_idletasks()
        winchrome.place_dialog(self)

    def _show_staged(self):
        # Windows must have an HWND before the caption can be removed. Finish
        # that frame change and lay out the client area while still transparent.
        if winchrome.IS_WINDOWS:
            self.attributes('-alpha', 0)
        self.update_idletasks()
        self.deiconify()
        self.update_idletasks()
        self._finish_layout()
        self.update_idletasks()
        if winchrome.IS_WINDOWS:
            self.attributes('-alpha', 1)
        if self.winfo_viewable():
            self.grab_set()
        else:
            self._startup_ids.append(self.after(100, self.grab_set))

    def add_actions(self, *buttons):
        for i, b in enumerate(buttons):
            b.grid(row=0, column=i + 1, padx=(8, 0))

    def close(self):
        for token in self._startup_ids:
            self.after_cancel(token)
        self._startup_ids.clear()
        self.grab_release()
        self.destroy()
