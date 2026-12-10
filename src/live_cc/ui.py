"""Tkinter floating Closed-Caption GUI overlay for Live-CC."""

from __future__ import annotations

import queue
import signal
import sys
import threading
import time
import tkinter as tk
from dataclasses import dataclass
from datetime import datetime
from tkinter import filedialog, ttk
from typing import Optional

from live_cc.app import (
    CaptionEvent,
    ErrorEvent,
    GapEvent,
    LevelEvent,
    PipelineController,
    StatusEvent,
)
from live_cc.audio import AudioSource
from live_cc.config import (
    AVAILABLE_DEVICES,
    AVAILABLE_MODELS,
    SOURCE_LANGUAGES,
    AppConfig,
    AppPaths,
    save_config,
)
from live_cc.engine import CaptionResult

VISIBLE_CAPTION_LIMIT = 250
_UI_FONT = "Helvetica Neue" if sys.platform == "darwin" else "DejaVu Sans"

_MODE_LABELS: tuple[tuple[str, str], ...] = (
    ("auto_translate", "Translate -> EN (+ Original)"),
    ("direct_en", "Fast English CC Only"),
    ("transcribe", "Transcribe / Dictate Only"),
)


@dataclass
class CaptionEntry:
    utterance_id: int
    timestamp: str
    result: CaptionResult


class LiveCCWindow:
    """Sleek dark floating closed-caption overlay with collapsible controls."""

    BG = "#0f1218"
    HEADER_BG = "#161b24"
    PANEL_BG = "#131821"
    TEXT_PRIMARY = "#f8fafc"
    TEXT_INTERIM = "#93c5fd"
    TEXT_ORIG = "#94a3b8"
    TEXT_MUTED = "#64748b"
    ACCENT_BLUE = "#2563eb"
    ACCENT_RED = "#dc2626"
    ACCENT_GREEN = "#22c55e"
    ACCENT_CYAN = "#38bdf8"
    ACCENT_AMBER = "#f59e0b"

    def __init__(
        self,
        controller: PipelineController,
        config: AppConfig,
        paths: AppPaths,
        autostart: bool = False,
    ) -> None:
        self.controller = controller
        self.config = config
        self.paths = paths
        self.autostart = autostart

        self._sources: list[AudioSource] = []
        self._history: list[CaptionEntry] = []
        self._has_interim = False
        self._drag_offset: Optional[tuple[int, int]] = None

        self.root = tk.Tk()
        self.root.title("Live-CC — Real-Time Voice Translator & Captions")
        self.root.configure(bg=self.BG)
        self.root.minsize(420, 150)

        try:
            self.root.geometry(self.config.window_geometry)
        except tk.TclError:
            self.root.geometry("760x360+120+220")
        self._clamp_geometry_to_screen()

        self._apply_window_attributes()
        self._configure_styles()
        self._build_ui()
        self._refresh_sources()

        if self.config.compact_mode:
            self._apply_compact_mode(True)

        self._closing = False
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)
        self._install_signal_handlers()
        self.root.after(40, self._poll_events)

        if self.autostart:
            self.root.after(200, self._toggle_start_stop)

    def _clamp_geometry_to_screen(self) -> None:
        """Keep the window inside the current display (e.g. when moving from desktop to laptop)."""
        self.root.update_idletasks()
        sw = max(420, self.root.winfo_screenwidth())
        sh = max(240, self.root.winfo_screenheight())
        w = min(max(420, self.root.winfo_reqwidth() if self.root.winfo_width() <= 1 else self.root.winfo_width()), sw - 20)
        h = min(max(180, self.root.winfo_reqheight() if self.root.winfo_height() <= 1 else self.root.winfo_height()), sh - 60)
        geom = self.config.window_geometry
        # Parse WxH+X+Y when available to preserve preferred size.
        if "x" in geom:
            size_part = geom.split("+", 1)[0].split("-", 1)[0]
            parts = size_part.split("x")
            if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit():
                w = min(max(420, int(parts[0])), sw - 20)
                h = min(max(180, int(parts[1])), sh - 60)
        x = max(0, min(self.root.winfo_x(), sw - w))
        y = max(24 if sys.platform == "darwin" else 0, min(self.root.winfo_y(), sh - h))
        self.root.geometry(f"{w}x{h}+{x}+{y}")

    def _apply_window_attributes(self) -> None:
        try:
            self.root.wm_attributes("-topmost", bool(self.config.always_on_top))
        except tk.TclError:
            pass
        try:
            self.root.wm_attributes("-alpha", float(self.config.opacity))
        except tk.TclError:
            pass

    def _configure_styles(self) -> None:
        style = ttk.Style(self.root)
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass

        style.configure(
            "Dark.TCombobox",
            fieldbackground="#1e2533",
            background="#1e2533",
            foreground=self.TEXT_PRIMARY,
            arrowcolor=self.TEXT_PRIMARY,
            bordercolor="#2d3748",
        )
        style.map(
            "Dark.TCombobox",
            fieldbackground=[("readonly", "#1e2533")],
            foreground=[("readonly", self.TEXT_PRIMARY)],
            selectbackground=[("readonly", "#1e2533")],
            selectforeground=[("readonly", self.TEXT_PRIMARY)],
        )

        # Custom clam button styles ensure consistent dark/accent colors on macOS Aqua & Linux.
        button_specs = (
            ("Dark.TButton", "#1e2533", "#283142", self.TEXT_PRIMARY, (_UI_FONT, 8), (7, 3)),
            ("DarkBold.TButton", "#1e2533", "#283142", self.TEXT_PRIMARY, (_UI_FONT, 8, "bold"), (7, 3)),
            ("Muted.TButton", "#1e2533", "#283142", self.TEXT_ORIG, (_UI_FONT, 8), (7, 3)),
            ("Start.TButton", self.ACCENT_BLUE, "#1d4ed8", "#ffffff", (_UI_FONT, 9, "bold"), (10, 3)),
            ("Stop.TButton", self.ACCENT_RED, "#b91c1c", "#ffffff", (_UI_FONT, 9, "bold"), (10, 3)),
            ("ToggleOn.TButton", "#0f766e", "#0d9488", "#ffffff", (_UI_FONT, 8, "bold"), (7, 3)),
            ("ToggleOff.TButton", "#1e2533", "#283142", self.TEXT_PRIMARY, (_UI_FONT, 8, "bold"), (7, 3)),
        )
        for name, bg, active_bg, fg, font, pad in button_specs:
            style.configure(
                name,
                background=bg,
                foreground=fg,
                borderwidth=0,
                focusthickness=0,
                padding=pad,
                font=font,
                relief="flat",
            )
            style.map(
                name,
                background=[("active", active_bg), ("pressed", active_bg)],
                foreground=[("active", fg), ("pressed", fg)],
            )

        style.configure(
            "Dark.TCheckbutton",
            background=self.PANEL_BG,
            foreground=self.TEXT_PRIMARY,
            indicatorcolor="#1e2533",
            font=(_UI_FONT, 8),
        )
        style.map(
            "Dark.TCheckbutton",
            background=[("active", self.PANEL_BG)],
            foreground=[("active", self.TEXT_PRIMARY)],
            indicatorcolor=[("selected", self.ACCENT_BLUE)],
        )

    def _build_ui(self) -> None:
        # --- Header / Draggable Toolbar ---
        self.header = tk.Frame(self.root, bg=self.HEADER_BG, padx=10, pady=6)
        self.header.pack(fill=tk.X, side=tk.TOP)

        self.header.bind("<ButtonPress-1>", self._start_drag)
        self.header.bind("<B1-Motion>", self._on_drag)

        self.status_dot = tk.Label(
            self.header,
            text="●",
            bg=self.HEADER_BG,
            fg=self.TEXT_MUTED,
            font=(_UI_FONT, 11, "bold"),
        )
        self.status_dot.pack(side=tk.LEFT, padx=(0, 6))
        self.status_dot.bind("<ButtonPress-1>", self._start_drag)
        self.status_dot.bind("<B1-Motion>", self._on_drag)

        self.status_var = tk.StringVar(value="Idle - Click Start to listen to desktop audio")
        self.status_label = tk.Label(
            self.header,
            textvariable=self.status_var,
            bg=self.HEADER_BG,
            fg=self.TEXT_ORIG,
            font=(_UI_FONT, 9),
            anchor="w",
        )
        self.status_label.pack(side=tk.LEFT, fill=tk.X, expand=True)
        self.status_label.bind("<ButtonPress-1>", self._start_drag)
        self.status_label.bind("<B1-Motion>", self._on_drag)
        self.gap_label = tk.Label(
            self.header, text="Caption gap", bg=self.HEADER_BG, fg=self.ACCENT_AMBER,
        )

        # Live audio level bar
        self.level_canvas = tk.Canvas(
            self.header,
            width=76,
            height=10,
            bg="#0b0e14",
            highlightthickness=1,
            highlightbackground="#283142",
        )
        self.level_canvas.pack(side=tk.LEFT, padx=(6, 10))
        self.level_rect = self.level_canvas.create_rectangle(0, 0, 0, 10, fill=self.ACCENT_GREEN, width=0)

        self.start_btn = ttk.Button(
            self.header,
            text="▶ Start",
            command=self._toggle_start_stop,
            style="Start.TButton",
            cursor="hand2",
        )
        self.start_btn.pack(side=tk.LEFT, padx=(0, 6))

        self.pin_var = tk.BooleanVar(value=self.config.always_on_top)
        self.pin_btn = ttk.Button(
            self.header,
            text="Pin",
            command=self._toggle_pin_button,
            style="ToggleOn.TButton" if self.config.always_on_top else "ToggleOff.TButton",
            cursor="hand2",
        )
        self.pin_btn.pack(side=tk.LEFT, padx=(0, 4))

        self.compact_var = tk.BooleanVar(value=self.config.compact_mode)
        self.compact_btn = ttk.Button(
            self.header,
            text="Overlay",
            command=self._toggle_compact_button,
            style="ToggleOn.TButton" if self.config.compact_mode else "ToggleOff.TButton",
            cursor="hand2",
        )
        self.compact_btn.pack(side=tk.LEFT, padx=(0, 4))

        self.settings_visible = not self.config.compact_mode
        self.gear_btn = ttk.Button(
            self.header,
            text="⚙",
            command=self._toggle_settings_drawer,
            style="Dark.TButton",
            width=3,
            cursor="hand2",
        )
        self.gear_btn.pack(side=tk.LEFT)

        # --- Collapsible Settings Drawer ---
        self.controls_frame = tk.Frame(self.root, bg=self.PANEL_BG, padx=10, pady=8)
        if self.settings_visible:
            self.controls_frame.pack(fill=tk.X, side=tk.TOP)

        row1 = tk.Frame(self.controls_frame, bg=self.PANEL_BG)
        row1.pack(fill=tk.X, pady=(0, 6))

        tk.Label(row1, text="Audio:", bg=self.PANEL_BG, fg=self.TEXT_ORIG, font=(_UI_FONT, 9)).pack(
            side=tk.LEFT, padx=(0, 4)
        )
        self.source_var = tk.StringVar()
        self.source_combo = ttk.Combobox(
            row1, textvariable=self.source_var, state="readonly", style="Dark.TCombobox", width=36
        )
        self.source_combo.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 4))
        self.source_combo.bind("<<ComboboxSelected>>", self._on_source_changed)

        ttk.Button(
            row1,
            text="↻",
            command=self._refresh_sources,
            style="Dark.TButton",
            width=3,
            cursor="hand2",
        ).pack(side=tk.LEFT, padx=(0, 10))

        tk.Label(row1, text="Stream Lang:", bg=self.PANEL_BG, fg=self.TEXT_ORIG, font=(_UI_FONT, 9)).pack(
            side=tk.LEFT, padx=(0, 4)
        )
        self.lang_var = tk.StringVar()
        lang_labels = [label for _, label in SOURCE_LANGUAGES]
        self.lang_combo = ttk.Combobox(
            row1, textvariable=self.lang_var, values=lang_labels, state="readonly", style="Dark.TCombobox", width=13
        )
        self.lang_combo.pack(side=tk.LEFT)
        self._set_lang_display(self.config.source_language)
        self.lang_combo.bind("<<ComboboxSelected>>", self._on_lang_changed)

        row2 = tk.Frame(self.controls_frame, bg=self.PANEL_BG)
        row2.pack(fill=tk.X, pady=(0, 6))

        tk.Label(row2, text="Mode:", bg=self.PANEL_BG, fg=self.TEXT_ORIG, font=(_UI_FONT, 9)).pack(
            side=tk.LEFT, padx=(0, 4)
        )
        self.mode_var = tk.StringVar()
        self.mode_combo = ttk.Combobox(
            row2,
            textvariable=self.mode_var,
            values=[lbl for _, lbl in _MODE_LABELS],
            state="readonly",
            style="Dark.TCombobox",
            width=24,
        )
        self.mode_combo.pack(side=tk.LEFT, padx=(0, 10))
        self._set_mode_display(self.config.mode)
        self.mode_combo.bind("<<ComboboxSelected>>", self._on_mode_changed)

        tk.Label(row2, text="Model:", bg=self.PANEL_BG, fg=self.TEXT_ORIG, font=(_UI_FONT, 9)).pack(
            side=tk.LEFT, padx=(0, 4)
        )
        self.model_var = tk.StringVar(value=self.config.model_size)
        self.model_combo = ttk.Combobox(
            row2,
            textvariable=self.model_var,
            values=list(AVAILABLE_MODELS),
            state="readonly",
            style="Dark.TCombobox",
            width=9,
        )
        self.model_combo.pack(side=tk.LEFT, padx=(0, 10))
        self.model_combo.bind("<<ComboboxSelected>>", self._on_model_or_device_changed)

        tk.Label(row2, text="Device:", bg=self.PANEL_BG, fg=self.TEXT_ORIG, font=(_UI_FONT, 9)).pack(
            side=tk.LEFT, padx=(0, 4)
        )
        self.device_var = tk.StringVar(value=self.config.device)
        self.device_combo = ttk.Combobox(
            row2,
            textvariable=self.device_var,
            values=list(AVAILABLE_DEVICES),
            state="readonly",
            style="Dark.TCombobox",
            width=6,
        )
        self.device_combo.pack(side=tk.LEFT)
        self.device_combo.bind("<<ComboboxSelected>>", self._on_model_or_device_changed)

        row3 = tk.Frame(self.controls_frame, bg=self.PANEL_BG)
        row3.pack(fill=tk.X)

        self.show_orig_var = tk.BooleanVar(value=self.config.show_original)
        ttk.Checkbutton(
            row3,
            text="Show Original",
            variable=self.show_orig_var,
            command=self._on_show_orig_toggle,
            style="Dark.TCheckbutton",
        ).pack(side=tk.LEFT, padx=(0, 8))

        tk.Label(row3, text="Opacity:", bg=self.PANEL_BG, fg=self.TEXT_ORIG, font=(_UI_FONT, 8)).pack(
            side=tk.LEFT
        )
        self.opacity_var = tk.DoubleVar(value=self.config.opacity)
        tk.Scale(
            row3,
            from_=0.50,
            to=1.00,
            resolution=0.05,
            orient=tk.HORIZONTAL,
            variable=self.opacity_var,
            command=self._on_opacity_change,
            showvalue=False,
            length=75,
            bg=self.PANEL_BG,
            troughcolor="#1e2533",
            highlightthickness=0,
            bd=0,
        ).pack(side=tk.LEFT, padx=(2, 8))

        ttk.Button(
            row3,
            text="A-",
            command=lambda: self._adjust_font(-2),
            style="DarkBold.TButton",
            width=3,
        ).pack(side=tk.LEFT, padx=(0, 2))
        ttk.Button(
            row3,
            text="A+",
            command=lambda: self._adjust_font(2),
            style="DarkBold.TButton",
            width=3,
        ).pack(side=tk.LEFT, padx=(0, 10))

        # Utility buttons on right side
        ttk.Button(
            row3,
            text="Clear",
            command=self._clear_captions,
            style="Muted.TButton",
        ).pack(side=tk.RIGHT)
        ttk.Button(
            row3,
            text="Save TXT",
            command=self._save_transcript,
            style="Dark.TButton",
        ).pack(side=tk.RIGHT, padx=(0, 4))
        ttk.Button(
            row3,
            text="Copy",
            command=self._copy_captions,
            style="Dark.TButton",
        ).pack(side=tk.RIGHT, padx=(0, 4))

        # --- Closed-Caption Display Box ---
        self.cc_frame = tk.Frame(self.root, bg=self.BG, padx=12, pady=8)
        self.cc_frame.pack(fill=tk.BOTH, expand=True)

        self.cc_text = tk.Text(
            self.cc_frame,
            bg=self.BG,
            fg=self.TEXT_PRIMARY,
            insertbackground=self.BG,
            relief=tk.FLAT,
            borderwidth=0,
            highlightthickness=0,
            wrap=tk.WORD,
            cursor="arrow",
            padx=4,
            pady=4,
        )
        self.cc_text.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        self.scrollbar = tk.Scrollbar(
            self.cc_frame,
            command=self.cc_text.yview,
            bg=self.HEADER_BG,
            troughcolor=self.BG,
            relief=tk.FLAT,
            width=10,
        )
        self.cc_text.configure(yscrollcommand=self.scrollbar.set)
        if not self.config.compact_mode:
            self.scrollbar.pack(side=tk.RIGHT, fill=tk.Y)

        self._configure_text_tags()
        self._show_welcome_hint()
        self.cc_text.configure(state=tk.DISABLED)

    def _configure_text_tags(self) -> None:
        fs = self.config.font_size
        orig_fs = max(10, fs - 4)
        badge_fs = max(9, fs - 5)
        self.cc_text.tag_configure("cc_final", foreground=self.TEXT_PRIMARY, font=(_UI_FONT, fs, "bold"))
        self.cc_text.tag_configure("cc_interim", foreground=self.TEXT_INTERIM, font=(_UI_FONT, fs, "italic"))
        self.cc_text.tag_configure("orig_line", foreground=self.TEXT_ORIG, font=(_UI_FONT, orig_fs))
        self.cc_text.tag_configure("badge_tr", foreground=self.ACCENT_CYAN, font=(_UI_FONT, badge_fs, "bold"))
        self.cc_text.tag_configure("badge_en", foreground=self.ACCENT_GREEN, font=(_UI_FONT, badge_fs, "bold"))
        self.cc_text.tag_configure("timestamp", foreground=self.TEXT_MUTED, font=(_UI_FONT, badge_fs))

    def _show_welcome_hint(self) -> None:
        self.cc_text.configure(state=tk.NORMAL)
        self.cc_text.delete("1.0", tk.END)
        self.cc_text.insert(
            tk.END,
            "Ready for live captions.\n",
            "cc_final",
        )
        self.cc_text.insert(
            tk.END,
            "Select 'Desktop Audio (Auto)' and press ▶ Start while watching a stream. "
            "Foreign speech will be automatically detected and translated to English here.\n",
            "orig_line",
        )
        self.cc_text.configure(state=tk.DISABLED)

    def _start_drag(self, event: tk.Event) -> None:  # type: ignore[type-arg]
        self._drag_offset = (event.x_root - self.root.winfo_x(), event.y_root - self.root.winfo_y())

    def _on_drag(self, event: tk.Event) -> None:  # type: ignore[type-arg]
        if self._drag_offset is None:
            return
        x = event.x_root - self._drag_offset[0]
        y = event.y_root - self._drag_offset[1]
        self.root.geometry(f"+{x}+{y}")

    def _refresh_sources(self) -> None:
        self._sources = self.controller.list_sources()
        labels = [s.display_label for s in self._sources]
        self.source_combo["values"] = labels
        selected_idx = 0
        for idx, src in enumerate(self._sources):
            if src.name == self.config.audio_source:
                selected_idx = idx
                break
        if labels:
            self.source_combo.current(selected_idx)
            self.config.audio_source = self._sources[selected_idx].name

    def _set_lang_display(self, code: str) -> None:
        for c, lbl in SOURCE_LANGUAGES:
            if c == code:
                self.lang_var.set(lbl)
                return
        self.lang_var.set("Auto-detect")

    def _set_mode_display(self, mode: str) -> None:
        for m, lbl in _MODE_LABELS:
            if m == mode:
                self.mode_var.set(lbl)
                return
        self.mode_var.set(_MODE_LABELS[0][1])

    def _on_source_changed(self, _evt: object = None) -> None:
        idx = self.source_combo.current()
        if 0 <= idx < len(self._sources):
            self.config.audio_source = self._sources[idx].name
            self._save_prefs()
            if self.controller.is_running:
                self.controller.stop()
                self._start_pipeline()

    def _on_lang_changed(self, _evt: object = None) -> None:
        lbl = self.lang_var.get()
        for code, name in SOURCE_LANGUAGES:
            if name == lbl:
                self.config.source_language = code
                break
        self.controller.update_live_settings(self.config)
        self._save_prefs()

    def _on_mode_changed(self, _evt: object = None) -> None:
        lbl = self.mode_var.get()
        for mode, name in _MODE_LABELS:
            if name == lbl:
                self.config.mode = mode
                break
        self.controller.update_live_settings(self.config)
        self._save_prefs()

    def _on_model_or_device_changed(self, _evt: object = None) -> None:
        self.config.model_size = self.model_var.get()
        self.config.device = self.device_var.get()
        self._save_prefs()
        if self.controller.is_running:
            self.controller.stop()
            self._start_pipeline()

    def _toggle_pin_button(self) -> None:
        self.pin_var.set(not bool(self.pin_var.get()))
        self._on_pin_toggle()

    def _on_pin_toggle(self) -> None:
        pinned = bool(self.pin_var.get())
        self.config.always_on_top = pinned
        self.pin_btn.configure(style="ToggleOn.TButton" if pinned else "ToggleOff.TButton")
        self._apply_window_attributes()
        self._save_prefs()

    def _toggle_compact_button(self) -> None:
        self.compact_var.set(not bool(self.compact_var.get()))
        self._on_compact_toggle()

    def _on_compact_toggle(self) -> None:
        compact = bool(self.compact_var.get())
        self.config.compact_mode = compact
        self.compact_btn.configure(style="ToggleOn.TButton" if compact else "ToggleOff.TButton")
        self._apply_compact_mode(compact)
        self._save_prefs()

    def _apply_compact_mode(self, compact: bool) -> None:
        if compact:
            self.controls_frame.pack_forget()
            self.settings_visible = False
            self.scrollbar.pack_forget()
            try:
                self.root.overrideredirect(True)
            except tk.TclError:
                pass
        else:
            try:
                self.root.overrideredirect(False)
            except tk.TclError:
                pass
            self.scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
            self.controls_frame.pack(fill=tk.X, side=tk.TOP, after=self.header)
            self.settings_visible = True
        self._apply_window_attributes()

    def _toggle_settings_drawer(self) -> None:
        if self.settings_visible:
            self.controls_frame.pack_forget()
            self.settings_visible = False
        else:
            self.controls_frame.pack(fill=tk.X, side=tk.TOP, after=self.header)
            self.settings_visible = True

    def _on_show_orig_toggle(self) -> None:
        self.config.show_original = bool(self.show_orig_var.get())
        self._rerender_history()
        self._save_prefs()

    def _on_opacity_change(self, _val: object = None) -> None:
        self.config.opacity = float(self.opacity_var.get())
        self._apply_window_attributes()

    def _adjust_font(self, delta: int) -> None:
        self.config.font_size = max(11, min(36, self.config.font_size + delta))
        self._configure_text_tags()
        self._save_prefs()

    def _toggle_start_stop(self) -> None:
        if self.controller.is_running:
            self.controller.stop()
            self.start_btn.configure(text="▶ Start", style="Start.TButton")
        else:
            self._start_pipeline()

    def _start_pipeline(self) -> None:
        self.start_btn.configure(text="⏸ Stop", style="Stop.TButton")
        self.gap_label.pack_forget()
        self.controller.start()

    def _poll_events(self) -> None:
        drained = 0
        while drained < 40:
            try:
                evt = self.controller.ui_queue.get_nowait()
            except queue.Empty:
                break
            drained += 1
            self._handle_event(evt)

        level = self.controller.take_level()
        if level is not None:
            self._handle_event(level)
        self.root.after(40, self._poll_events)

    def _handle_event(self, evt: object) -> None:
        if isinstance(evt, StatusEvent):
            self.status_var.set(evt.message)
            color_map = {
                "idle": self.TEXT_MUTED,
                "loading": self.ACCENT_AMBER,
                "listening": self.ACCENT_GREEN,
                "speaking": self.ACCENT_CYAN,
                "translating": self.ACCENT_AMBER,
                "error": self.ACCENT_RED,
            }
            self.status_dot.configure(fg=color_map.get(evt.state, self.TEXT_MUTED))
            if evt.state in ("idle", "error") and not self.controller.is_running:
                self.start_btn.configure(text="▶ Start", style="Start.TButton")

        elif isinstance(evt, LevelEvent):
            # Map RMS ~0..0.18 smoothly to 0..76 px bar width.
            norm = min(1.0, evt.rms / 0.14)
            width = int(norm * 76)
            color = self.ACCENT_CYAN if evt.speaking else self.ACCENT_GREEN
            self.level_canvas.coords(self.level_rect, 0, 0, width, 10)
            self.level_canvas.itemconfigure(self.level_rect, fill=color)

        elif isinstance(evt, CaptionEvent):
            self._apply_caption(evt.result)

        elif isinstance(evt, GapEvent):
            self.gap_label.pack(side=tk.LEFT, before=self.level_canvas)
            if self._has_interim:
                self.cc_text.configure(state=tk.NORMAL)
                self.cc_text.delete("interim_start", tk.END)
                self.cc_text.configure(state=tk.DISABLED)
                self._has_interim = False

        elif isinstance(evt, ErrorEvent):
            self.status_var.set(evt.message)
            self.status_dot.configure(fg=self.ACCENT_RED)

    def _insert_entry_block(self, entry: CaptionEntry, *, interim: bool) -> None:
        res = entry.result
        lang_upper = res.source_language.upper()
        badge = f"[{lang_upper} → EN] " if res.translated else f"[{lang_upper}] "
        badge_tag = "badge_tr" if res.translated else "badge_en"
        text_tag = "cc_interim" if interim else "cc_final"

        if not interim:
            self.cc_text.insert(tk.END, f"{entry.timestamp} ", "timestamp")
        self.cc_text.insert(tk.END, badge, badge_tag)
        display_line = res.english_text + (" ..." if interim else "")
        self.cc_text.insert(tk.END, f"{display_line}\n", text_tag)

        if self.config.show_original and res.translated and res.original_text:
            self.cc_text.insert(tk.END, f"    {res.original_text}\n", "orig_line")

    def _apply_caption(self, res: CaptionResult) -> None:
        ts = datetime.now().strftime("%H:%M:%S")
        entry = CaptionEntry(utterance_id=res.utterance_id, timestamp=ts, result=res)

        self.cc_text.configure(state=tk.NORMAL)
        if not self._history and not self._has_interim:
            self.cc_text.delete("1.0", tk.END)

        if self._has_interim:
            self.cc_text.delete("interim_start", tk.END)
            self._has_interim = False

        if res.is_final:
            if len(self._history) >= VISIBLE_CAPTION_LIMIT:
                oldest = self._history[-VISIBLE_CAPTION_LIMIT].result
                lines = 1 + bool(self.config.show_original and oldest.translated and oldest.original_text)
                self.cc_text.delete("1.0", f"1.0 + {lines} lines")
            self._history.append(entry)
            self._insert_entry_block(entry, interim=False)
        else:
            self.cc_text.mark_set("interim_start", "end-1c")
            self.cc_text.mark_gravity("interim_start", tk.LEFT)
            self._insert_entry_block(entry, interim=True)
            self._has_interim = True

        self.cc_text.see(tk.END)
        self.cc_text.configure(state=tk.DISABLED)

    def _rerender_history_locked(self) -> None:
        self.cc_text.delete("1.0", tk.END)
        for entry in self._history[-VISIBLE_CAPTION_LIMIT:]:
            self._insert_entry_block(entry, interim=False)

    def _rerender_history(self) -> None:
        if not self._history:
            return
        self.cc_text.configure(state=tk.NORMAL)
        self._rerender_history_locked()
        self._has_interim = False
        self.cc_text.see(tk.END)
        self.cc_text.configure(state=tk.DISABLED)

    def _clear_captions(self) -> None:
        self._history.clear()
        self._has_interim = False
        self.cc_text.configure(state=tk.NORMAL)
        self.cc_text.delete("1.0", tk.END)
        self.cc_text.configure(state=tk.DISABLED)

    def _format_plain_transcript(self) -> str:
        lines: list[str] = []
        for item in self._history:
            r = item.result
            tag = f"{r.source_language.upper()}->EN" if r.translated else r.source_language.upper()
            lines.append(f"[{item.timestamp}] ({tag}) {r.english_text}")
            if r.translated and r.original_text:
                lines.append(f"    Original: {r.original_text}")
        return "\n".join(lines) + ("\n" if lines else "")

    def _copy_captions(self) -> None:
        txt = self._format_plain_transcript()
        if not txt:
            return
        self.root.clipboard_clear()
        self.root.clipboard_append(txt)
        self.status_var.set("Copied transcript to clipboard")

    def _save_transcript(self) -> None:
        txt = self._format_plain_transcript()
        if not txt:
            return
        self.paths.transcript_dir.mkdir(parents=True, exist_ok=True)
        default_name = f"live-cc-{time.strftime('%Y%m%d-%H%M%S')}.txt"
        out_path = filedialog.asksaveasfilename(
            parent=self.root,
            initialdir=str(self.paths.transcript_dir),
            initialfile=default_name,
            defaultextension=".txt",
            filetypes=[("Text files", "*.txt"), ("All files", "*.*")],
        )
        if out_path:
            with open(out_path, "w", encoding="utf-8") as fh:
                fh.write(txt)
            self.status_var.set(f"Saved transcript to {out_path}")

    def _save_prefs(self) -> None:
        try:
            self.config.window_geometry = self.root.geometry()
        except tk.TclError:
            pass
        save_config(self.config, self.paths.config_file)

    def _install_signal_handlers(self) -> None:
        if threading.current_thread() is not threading.main_thread():
            return

        def _handle_sig(_signum: int, _frame: object) -> None:
            try:
                self.root.after_idle(self._on_close)
            except tk.TclError:
                pass

        for sig in (signal.SIGINT, signal.SIGTERM):
            try:
                signal.signal(sig, _handle_sig)
            except (ValueError, OSError):
                pass

    def _on_close(self) -> None:
        if self._closing:
            return
        self._closing = True
        self._save_prefs()
        self.controller.stop()
        try:
            self.root.destroy()
        except tk.TclError:
            pass

    def run(self) -> None:
        self.root.mainloop()
