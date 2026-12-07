"""Windows-first offline workbench. Tk widgets are only touched on the main thread."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from datetime import datetime, timezone
import json
from pathlib import Path
from queue import Empty, Queue
from threading import Thread
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from typing import Any


BG = "#101621"
SURFACE = "#172232"
EDITOR = "#111b2a"
LINE = "#304259"
TEXT = "#eef4fb"
MUTED = "#b2c2d5"
ACCENT = "#65e3d3"
ACCENT_INK = "#102521"
GOOD = "#93e8ab"
WARN = "#ffcb82"
BAD = "#ff9a9a"

TITLE_FONT = ("Segoe UI", 24, "bold")
HEADING_FONT = ("Segoe UI", 15, "bold")
BODY_FONT = ("Segoe UI", 11)
SMALL_FONT = ("Segoe UI", 10)
MONO_FONT = ("Consolas", 10)

SAMPLE_PROMPT = (
    "A hypothetical report says US inflation was 3.1% versus 3.0% expected. "
    "What might that mean for the dollar, and what information is still missing?"
)


def _string(value: Any, default: str = "—") -> str:
    return default if value is None or value == "" else str(value)


def _value(row: Mapping[str, Any], *keys: str) -> str:
    for key in keys:
        if key in row and row[key] is not None and row[key] != "":
            return _string(row[key])
    return "—"


def _caption(value: Any, default: str = "—") -> str:
    return _string(value, default).replace("_", " ")


def _time(value: Any, *, short: bool = True) -> str:
    if value is None or value == "":
        return "—"
    try:
        if isinstance(value, (int, float)):
            dt = datetime.fromtimestamp(value, tz=timezone.utc)
        else:
            dt = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
        if dt.tzinfo is None:
            # Don't label a timestamp with an unconfirmed time zone as UTC.
            return str(value)
        dt = dt.astimezone(timezone.utc)
        return dt.strftime("%H:%M:%S UTC" if short else "%d %b %Y  %H:%M:%S UTC")
    except (ValueError, TypeError, OSError, OverflowError):
        return str(value)


def _safe_json(data: Any) -> str:
    try:
        return json.dumps(data, ensure_ascii=False, indent=2, default=str)
    except (ValueError, TypeError):
        return str(data)


class App:
    """UI for the injected controller; no broker or model I/O runs in Tk callbacks."""

    def __init__(self, root: tk.Tk, controller: Any):
        self.root = root
        self.controller = controller
        self._inbox: Queue[tuple[str, str, Any]] = Queue()
        self._busy: set[str] = set()
        self._trace_rows: dict[str, dict[str, Any]] = {}
        self._trace_sequence = 0
        self._bundle_loaded = False
        self._active_bundle_display = ""
        self._bundle_candidate = ""
        self._log_selected = False
        self._log_rows: dict[str, dict[str, Any]] = {}
        self._closed = False

        root.title("VistaAI FX Workbench")
        root.configure(bg=BG)
        root.geometry("1160x775")
        root.minsize(900, 625)
        root.protocol("WM_DELETE_WINDOW", self._close)
        self._theme()
        self._build()
        root.after(45, self._drain)
        self._refresh_bot()

    def _theme(self) -> None:
        style = ttk.Style(self.root)
        style.theme_use("clam")
        self.root.option_add("*Font", BODY_FONT)
        style.configure("Workbench.TFrame", background=BG)
        style.configure("Surface.TFrame", background=SURFACE)
        style.configure("Workbench.TLabel", background=BG, foreground=TEXT, font=BODY_FONT)
        style.configure("Muted.TLabel", background=BG, foreground=MUTED, font=SMALL_FONT)
        style.configure("Surface.TLabel", background=SURFACE, foreground=TEXT, font=BODY_FONT)
        style.configure("SurfaceMuted.TLabel", background=SURFACE, foreground=MUTED, font=SMALL_FONT)
        style.configure("SurfaceHeading.TLabel", background=SURFACE, foreground=TEXT, font=HEADING_FONT)
        style.configure("Workbench.TButton", padding=(12, 7), background=SURFACE, foreground=TEXT, bordercolor=LINE,
                        lightcolor=SURFACE, darkcolor=SURFACE, focusthickness=1, focuscolor=ACCENT, relief="flat")
        style.map("Workbench.TButton", background=[("disabled", BG), ("pressed", LINE), ("active", "#253951")],
                  foreground=[("disabled", "#8393a8")])
        style.configure("Accent.TButton", padding=(12, 7), background=ACCENT, foreground=ACCENT_INK,
                        font=("Segoe UI", 10, "bold"), bordercolor=ACCENT, lightcolor=ACCENT, darkcolor=ACCENT,
                        focusthickness=1, focuscolor=TEXT, relief="flat")
        style.map("Accent.TButton", background=[("disabled", "#294642"), ("pressed", "#4ec6b6"), ("active", "#a3f5e9")],
                  foreground=[("disabled", MUTED)])
        style.configure("Workbench.TCheckbutton", background=SURFACE, foreground=TEXT, font=BODY_FONT,
                        padding=(4, 4), indicatorcolor=EDITOR, focuscolor=ACCENT)
        style.map("Workbench.TCheckbutton", background=[("active", SURFACE)], foreground=[("disabled", "#8393a8")],
                  indicatorcolor=[("selected", ACCENT), ("active", LINE)])
        style.configure("Workbench.TNotebook", background=BG, borderwidth=0, tabmargins=(0, 0, 0, 0))
        style.configure("Workbench.TNotebook.Tab", background=SURFACE, foreground=MUTED, padding=(17, 8),
                        font=("Segoe UI", 11, "bold"), borderwidth=0)
        style.map("Workbench.TNotebook.Tab", background=[("selected", LINE), ("active", "#253951")],
                  foreground=[("selected", TEXT), ("active", TEXT)])
        style.configure("Workbench.Treeview", background=EDITOR, fieldbackground=EDITOR, foreground=TEXT,
                        rowheight=30, borderwidth=0, font=SMALL_FONT)
        style.configure("Workbench.Treeview.Heading", background=LINE, foreground=TEXT, relief="flat",
                        font=("Segoe UI", 10, "bold"), padding=(7, 6))
        style.map("Workbench.Treeview", background=[("selected", "#28536a")], foreground=[("selected", TEXT)])
        style.map("Workbench.Treeview.Heading", background=[("active", "#3d5a74")])
        style.configure("Workbench.Vertical.TScrollbar", background=LINE, troughcolor=EDITOR, borderwidth=0,
                        arrowcolor=TEXT)
        style.configure("Workbench.Horizontal.TScrollbar", background=LINE, troughcolor=EDITOR, borderwidth=0,
                        arrowcolor=TEXT)
        style.configure("Workbench.TEntry", fieldbackground=EDITOR, foreground=TEXT, insertcolor=ACCENT,
                        bordercolor=LINE, lightcolor=EDITOR, darkcolor=EDITOR, padding=5)
        style.configure("Workbench.TCombobox", fieldbackground=EDITOR, foreground=TEXT, background=SURFACE,
                        arrowcolor=ACCENT, bordercolor=LINE, lightcolor=EDITOR, darkcolor=EDITOR, padding=4)
        style.map("Workbench.TCombobox", fieldbackground=[("readonly", EDITOR)], foreground=[("readonly", TEXT)])

    def _build(self) -> None:
        shell = ttk.Frame(self.root, style="Workbench.TFrame", padding=(24, 18, 24, 12))
        shell.pack(fill="both", expand=True)
        header = ttk.Frame(shell, style="Workbench.TFrame")
        header.pack(fill="x", pady=(0, 14))
        tk.Label(header, text="VISTAAI  /  FX", bg=BG, fg=ACCENT, font=("Segoe UI", 10, "bold")).pack(anchor="w")
        title_row = ttk.Frame(header, style="Workbench.TFrame")
        title_row.pack(fill="x")
        tk.Label(title_row, text="FX Workbench", bg=BG, fg=TEXT, font=TITLE_FONT).pack(side="left")
        tk.Label(title_row, text="PAPER ONLY  ·  NO LIVE ORDERS", bg="#3b2f29", fg=WARN,
                 font=("Segoe UI", 9, "bold"), padx=10, pady=5).pack(side="right")
        ttk.Label(header, text="Inspect the paper bot, chat with a local model, and audit every tool step.",
                  style="Muted.TLabel").pack(anchor="w", pady=(2, 0))

        self.tabs = ttk.Notebook(shell, style="Workbench.TNotebook")
        self.tabs.pack(fill="both", expand=True)
        bot = ttk.Frame(self.tabs, style="Workbench.TFrame", padding=(0, 12, 0, 0))
        model = ttk.Frame(self.tabs, style="Workbench.TFrame", padding=(0, 12, 0, 0))
        logs = ttk.Frame(self.tabs, style="Workbench.TFrame", padding=(0, 12, 0, 0))
        release = ttk.Frame(self.tabs, style="Workbench.TFrame", padding=(0, 12, 0, 0))
        self.model_tab = model
        self.tabs.add(bot, text="01  Bot & journal")
        self.tabs.add(model, text="02  Model & tools")
        self.tabs.add(release, text="03  Release evidence")
        self.tabs.add(logs, text="04  Bot log analysis")
        self.tabs.enable_traversal()
        self._build_bot(bot)
        self._build_model(model)
        self._build_logs(logs)
        self._build_release(release)

        footer = ttk.Frame(shell, style="Workbench.TFrame")
        footer.pack(fill="x", pady=(9, 0))
        ttk.Label(footer, text="LOCAL WORKSPACE  •  No market connection is started by this app.",
                  style="Muted.TLabel").pack(side="left")
        ttk.Label(footer, text="Ctrl + Enter to send", style="Muted.TLabel").pack(side="right")

    def _build_bot(self, parent: ttk.Frame) -> None:
        info = ttk.Frame(parent, style="Surface.TFrame", padding=(16, 13))
        info.pack(fill="x", pady=(0, 10))
        line = ttk.Frame(info, style="Surface.TFrame")
        line.pack(fill="x")
        ttk.Label(line, text="Bot status", style="SurfaceHeading.TLabel").pack(side="left")
        self.bot_status = tk.Label(line, text="CHECKING", bg=EDITOR, fg=MUTED,
                                   font=("Segoe UI", 10, "bold"), padx=9, pady=4)
        self.bot_status.pack(side="left", padx=(11, 0))
        self.refresh_button = ttk.Button(line, text="Refresh", command=self._refresh_bot, style="Workbench.TButton")
        self.refresh_button.pack(side="right")
        self.bot_meta = ttk.Label(info, text="Mode: paper  •  Updated: —", style="SurfaceMuted.TLabel")
        self.bot_meta.pack(anchor="w", pady=(6, 2))
        self.bot_message = ttk.Label(info, text="Reading local status…", style="Surface.TLabel", wraplength=730)
        self.bot_message.pack(fill="x", anchor="w")
        self._wrap_on_resize(info, self.bot_message, 38)
        actions = ttk.Frame(info, style="Surface.TFrame")
        actions.pack(fill="x", pady=(9, 0))
        self.demo_button = ttk.Button(actions, text="Run paper demo", command=self._run_demo, style="Accent.TButton")
        self.demo_button.pack(side="left")
        self.journal_button = ttk.Button(actions, text="Open paper journal…", command=self._choose_journal,
                                         style="Workbench.TButton")
        self.journal_button.pack(side="left", padx=(8, 0))
        self.replay_button = ttk.Button(actions, text="Analyze historical candles…", command=self._choose_replay,
                                        style="Workbench.TButton")
        self.replay_button.pack(side="left", padx=(8, 0))

        journal = ttk.Frame(parent, style="Surface.TFrame", padding=(16, 13))
        journal.pack(fill="both", expand=True)
        title_row = ttk.Frame(journal, style="Surface.TFrame")
        title_row.pack(fill="x", pady=(0, 6))
        self.journal_heading = ttk.Label(title_row, text="Paper journal", style="SurfaceHeading.TLabel")
        self.journal_heading.pack(side="left")
        self.journal_scope = ttk.Label(title_row, text="SIMULATED  ·  Not broker receipts or realized returns",
                                       style="SurfaceMuted.TLabel")
        self.journal_scope.pack(side="right")
        self.journal_note = ttk.Label(
            journal, text="Run the paper demo to inspect a sample from signal through fill and cost.",
            style="SurfaceMuted.TLabel",
        )
        self.journal_note.pack(fill="x", pady=(0, 8))
        columns = (
            ("time", "Time", 113, 90), ("symbol", "Symbol", 90, 78), ("side", "Side", 76, 58),
            ("phase", "Phase", 98, 78), ("status", "Status", 112, 82),
            ("net", "Paper net", 92, 74), ("note", "Notes", 290, 160),
        )
        self.journal = self._table(journal, columns, grow={"note"}, height=9)

    def _build_release(self, parent: ttk.Frame) -> None:
        panel = ttk.Frame(parent, style="Surface.TFrame", padding=(18, 14))
        panel.pack(fill="both", expand=True)
        ttk.Label(panel, text="Release evidence", style="SurfaceHeading.TLabel").pack(anchor="w")
        hint = ttk.Label(panel, style="SurfaceMuted.TLabel", wraplength=700,
                         text="Read a trusted local snapshot at its stated cutoff. The source supplies its verification; "
                              "this app does not certify it or fetch live releases. No model or broker is used.")
        hint.pack(fill="x", pady=(5, 9))
        self._wrap_on_resize(panel, hint, 40)
        row = ttk.Frame(panel, style="Surface.TFrame")
        row.pack(fill="x", pady=(0, 10))
        self.open_release_button = ttk.Button(row, text="Open evidence JSON…", command=self._choose_release,
                                              style="Accent.TButton")
        self.open_release_button.pack(side="left")
        self.release_demo_button = ttk.Button(row, text="Try synthetic correction", command=self._release_demo,
                                              style="Workbench.TButton")
        self.release_demo_button.pack(side="left", padx=8)
        self.release_text = self._scroll_text(panel, height=7, font=BODY_FONT)
        self._replace_text(self.release_text, "No release evidence selected.")

    def _choose_release(self) -> None:
        path = filedialog.askopenfilename(parent=self.root, title="Choose a trusted local release snapshot",
                                          filetypes=[("Evidence JSON", "*.json")])
        if path:
            self._replace_text(self.release_text, "Checking the selected snapshot…")
            self._submit("release", lambda: self.controller.select_release(path))

    def _release_demo(self) -> None:
        self._submit("release", self.controller.release_demo)

    def _build_model(self, parent: ttk.Frame) -> None:
        settings = ttk.Frame(parent, style="Surface.TFrame", padding=(15, 10))
        settings.pack(fill="x", pady=(0, 10))
        row = ttk.Frame(settings, style="Surface.TFrame")
        row.pack(fill="x")
        ttk.Label(row, text="Model workspace", style="SurfaceHeading.TLabel").pack(side="left")
        self.bundle_status = tk.Label(row, text="NO LOCAL BUNDLE", bg=EDITOR, fg=WARN,
                                      font=("Segoe UI", 9, "bold"), padx=8, pady=4)
        self.bundle_status.pack(side="left", padx=(10, 0))
        self.load_button = ttk.Button(row, text="Load bundle folder", command=self._choose_bundle,
                                      style="Workbench.TButton")
        self.load_button.pack(side="right")
        self.bundle_label = ttk.Label(settings, text="Choose the folder containing your local VistaAI model bundle.",
                                      style="SurfaceMuted.TLabel", wraplength=700)
        self.bundle_label.pack(fill="x", pady=(3, 0))
        self._wrap_on_resize(settings, self.bundle_label, 30)

        body = tk.PanedWindow(parent, orient="horizontal", bg=BG, borderwidth=0, sashwidth=11,
                              sashrelief="flat", opaqueresize=True)
        body.pack(fill="both", expand=True)
        chat = ttk.Frame(body, style="Surface.TFrame", padding=(13, 10))
        audit = ttk.Frame(body, style="Surface.TFrame", padding=(13, 10))
        body.add(chat, minsize=400, stretch="always", width=560)
        body.add(audit, minsize=380, stretch="always", width=445)

        chat_head = ttk.Frame(chat, style="Surface.TFrame")
        chat_head.pack(fill="x", pady=(0, 6))
        ttk.Label(chat_head, text="Model chat", style="SurfaceHeading.TLabel").pack(side="left")
        self.clear_button = ttk.Button(chat_head, text="Clear chat", command=self._clear_chat, style="Workbench.TButton")
        self.clear_button.pack(side="right")
        self.sample_button = ttk.Button(chat_head, text="Use example", command=self._load_sample, style="Workbench.TButton")
        self.sample_button.pack(side="right", padx=(0, 7))

        self.transcript = self._scroll_text(chat, height=7, font=BODY_FONT)
        self.transcript.tag_configure("speaker", foreground=ACCENT, font=("Segoe UI", 10, "bold"), spacing1=3)
        self.transcript.tag_configure("system", foreground=MUTED)
        self.transcript.tag_configure("error", foreground=BAD)
        self._append_chat("Welcome", "Load a local bundle, then ask a question or try the example. "
                          "Tools use local evidence only and cannot place orders.", "system")

        compose = ttk.Frame(chat, style="Surface.TFrame")
        compose.pack(fill="x", pady=(9, 0))
        controls = ttk.Frame(compose, style="Surface.TFrame")
        controls.pack(fill="x", pady=(0, 5))
        self.tools = tk.BooleanVar(self.root, value=False)
        self.tools_toggle = ttk.Checkbutton(controls, text="Use tools", variable=self.tools,
                                            command=self._set_tools_explanation, style="Workbench.TCheckbutton")
        self.tools_toggle.pack(side="left")
        self.send_button = ttk.Button(controls, text="Send", command=self._ask, style="Accent.TButton", state="disabled")
        self.send_button.pack(side="right")
        self.tools_hint = ttk.Label(compose, text="", style="SurfaceMuted.TLabel", wraplength=350)
        self.tools_hint.pack(fill="x", pady=(0, 5))
        self._wrap_on_resize(compose, self.tools_hint, 8)
        self._set_tools_explanation()
        self.prompt = tk.Text(compose, wrap="word", height=3, bg=EDITOR, fg=TEXT, insertbackground=ACCENT,
                              selectbackground="#28536a", padx=9, pady=6, font=BODY_FONT, bd=0,
                              highlightthickness=1, highlightbackground=LINE, highlightcolor=ACCENT, undo=True)
        self.prompt.pack(fill="x")
        self.prompt.bind("<Control-Return>", self._ask_key)
        self.prompt.bind("<<Modified>>", self._prompt_modified)
        self.chat_status = ttk.Label(compose, text="Load a bundle to enable Send.", style="SurfaceMuted.TLabel")
        self.chat_status.pack(fill="x", pady=(5, 0))

        trace_head = ttk.Frame(audit, style="Surface.TFrame")
        trace_head.pack(fill="x", pady=(0, 5))
        ttk.Label(trace_head, text="Tool inspector", style="SurfaceHeading.TLabel").pack(side="left")
        self.export_button = ttk.Button(trace_head, text="Export trace", command=self._export,
                                        style="Workbench.TButton", state="disabled")
        self.export_button.pack(side="right")
        self.trace_status = ttk.Label(audit, text="No steps yet. Run a prompt to inspect what happened.",
                                     style="SurfaceMuted.TLabel", wraplength=345)
        self.trace_status.pack(fill="x", pady=(0, 7))
        self._wrap_on_resize(audit, self.trace_status, 26)

        trace_top = ttk.Frame(audit, style="Surface.TFrame")
        trace_top.pack(fill="x")
        columns = (("time", "Time (UTC)", 78, 66), ("phase", "Phase", 128, 88),
                   ("status", "Status", 86, 63), ("turn", "Turn", 64, 48))
        self.trace = self._table(trace_top, columns, grow={"phase", "turn"}, height=5)
        self.trace.bind("<<TreeviewSelect>>", self._inspect_trace)
        self.trace.tag_configure("ok", foreground=GOOD)
        self.trace.tag_configure("bad", foreground=BAD)
        self.trace.tag_configure("working", foreground=WARN)

        detail_bar = ttk.Frame(audit, style="Surface.TFrame")
        detail_bar.pack(fill="x", pady=(7, 4))
        ttk.Label(detail_bar, text="Selected step (JSON)", style="SurfaceMuted.TLabel").pack(side="left")
        self.copy_button = ttk.Button(detail_bar, text="Copy JSON", command=self._copy_detail, style="Workbench.TButton",
                                      state="disabled")
        self.copy_button.pack(side="right")
        self.detail = self._scroll_text(audit, height=6, font=MONO_FONT)
        self._replace_text(self.detail, "Select a phase to see its recorded inputs, result or error.")

    def _build_logs(self, parent: ttk.Frame) -> None:
        info = ttk.Frame(parent, style="Surface.TFrame", padding=(16, 13))
        info.pack(fill="x", pady=(0, 10))
        bar = ttk.Frame(info, style="Surface.TFrame")
        bar.pack(fill="x")
        ttk.Label(bar, text="Bot log analysis", style="SurfaceHeading.TLabel").pack(side="left")
        self.log_status = tk.Label(bar, text="NO FILE OPEN", bg=EDITOR, fg=WARN,
                                   font=("Segoe UI", 9, "bold"), padx=9, pady=4)
        self.log_status.pack(side="left", padx=(10, 0))
        self.open_log_button = ttk.Button(bar, text="Open log…", command=self._choose_log, style="Accent.TButton")
        self.open_log_button.pack(side="right")
        self.refresh_log_button = ttk.Button(bar, text="Refresh", command=self._refresh_log, style="Workbench.TButton")
        self.refresh_log_button.pack(side="right", padx=(0, 8))
        self.log_summary = ttk.Label(info, style="Surface.TLabel", text="Choose a local log to inspect. No log is read until you open it.", wraplength=700)
        self.log_summary.pack(fill="x", pady=(7, 0))
        self._wrap_on_resize(info, self.log_summary, 32)
        self.log_findings = ttk.Label(info, style="SurfaceMuted.TLabel", text="", wraplength=700)
        self.log_findings.pack(fill="x", pady=(4, 0))
        self._wrap_on_resize(info, self.log_findings, 32)

        content = ttk.Frame(parent, style="Surface.TFrame", padding=(16, 10))
        content.pack(fill="both", expand=True)
        filters = ttk.Frame(content, style="Surface.TFrame")
        filters.pack(fill="x", pady=(0, 8))
        ttk.Label(filters, text="Search", style="SurfaceMuted.TLabel").pack(side="left", padx=(0, 7))
        self.log_query = tk.StringVar(self.root)
        self.log_query_entry = ttk.Entry(filters, textvariable=self.log_query, style="Workbench.TEntry", width=16)
        self.log_query_entry.pack(side="left", fill="x", expand=True)
        self.log_query_entry.bind("<Return>", lambda _e: self._refresh_log())
        self.log_level = tk.StringVar(self.root, value="ALL")
        self.log_level_box = ttk.Combobox(filters, values=("ALL", "CRITICAL", "ERROR", "WARNING", "INFO", "DEBUG", "OTHER"),
                                          textvariable=self.log_level, state="readonly", width=9, style="Workbench.TCombobox")
        self.log_level_box.pack(side="left", padx=(8, 0))
        self.log_level_box.bind("<<ComboboxSelected>>", lambda _e: self._refresh_log())
        self.filter_button = ttk.Button(filters, text="Apply", command=self._refresh_log, style="Workbench.TButton")
        self.filter_button.pack(side="left", padx=(8, 0))
        self.ask_logs_button = ttk.Button(filters, text="Ask VistaAI about these logs", command=self._ask_about_logs,
                                         style="Workbench.TButton")
        self.ask_logs_button.pack(side="right", padx=(11, 0))
        columns = (("seq", "Line", 69, 55), ("time", "Logged time", 160, 115), ("level", "Severity", 85, 72),
                   ("message", "Message (redacted view)", 550, 225))
        self.log_tree = self._table(content, columns, grow={"message"}, height=6)
        self.log_tree.tag_configure("error", foreground=BAD)
        self.log_tree.tag_configure("warning", foreground=WARN)
        self.log_tree.bind("<<TreeviewSelect>>", self._inspect_log)
        ttk.Label(content, text="Selected line", style="SurfaceMuted.TLabel").pack(anchor="w", pady=(7, 3))
        self.log_detail = self._scroll_text(content, height=4, font=MONO_FONT)
        self._replace_text(self.log_detail, "Select a line to read the available redacted message.")

    def _wrap_on_resize(self, frame: ttk.Frame, label: ttk.Label, margin: int) -> None:
        frame.bind("<Configure>", lambda e: label.configure(wraplength=max(200, e.width - margin)), add="+")

    def _table(self, parent: ttk.Frame, columns: tuple, *, grow: set[str], height: int) -> ttk.Treeview:
        panel = ttk.Frame(parent, style="Surface.TFrame")
        panel.pack(fill="both", expand=True)
        panel.rowconfigure(0, weight=1)
        panel.columnconfigure(0, weight=1)
        tree = ttk.Treeview(panel, columns=tuple(c[0] for c in columns), show="headings",
                            selectmode="browse", height=height, style="Workbench.Treeview")
        tree.grid(row=0, column=0, sticky="nsew")
        vertical = ttk.Scrollbar(panel, orient="vertical", command=tree.yview, style="Workbench.Vertical.TScrollbar")
        horizontal = ttk.Scrollbar(panel, orient="horizontal", command=tree.xview, style="Workbench.Horizontal.TScrollbar")
        vertical.grid(row=0, column=1, sticky="ns")
        horizontal.grid(row=1, column=0, sticky="ew")
        tree.configure(yscrollcommand=vertical.set, xscrollcommand=horizontal.set)
        for key, title, width, minimum in columns:
            anchor = "e" if key == "net" else "w"
            tree.heading(key, text=title, anchor=anchor)
            tree.column(key, width=width, minwidth=minimum, stretch=key in grow, anchor=anchor)
        tree.tag_configure("alternate", background="#18283a")
        return tree

    def _scroll_text(self, parent: ttk.Frame, *, height: int, font: tuple) -> tk.Text:
        panel = ttk.Frame(parent, style="Surface.TFrame")
        panel.pack(fill="both", expand=True)
        panel.rowconfigure(0, weight=1)
        panel.columnconfigure(0, weight=1)
        box = tk.Text(panel, wrap="word", height=height, bg=EDITOR, fg=TEXT,
                      selectbackground="#28536a", padx=9, pady=7, font=font, bd=0,
                      highlightthickness=1, highlightbackground=LINE, highlightcolor=ACCENT, state="disabled")
        box.grid(row=0, column=0, sticky="nsew")
        scrollbar = ttk.Scrollbar(panel, orient="vertical", command=box.yview, style="Workbench.Vertical.TScrollbar")
        scrollbar.grid(row=0, column=1, sticky="ns")
        box.configure(yscrollcommand=scrollbar.set)
        return box

    def _submit(self, job: str, function: Callable[[], Any]) -> None:
        if self._closed:
            return
        self._busy.add(job)
        self._sync_buttons()

        def execute() -> None:
            try:
                result = function()
            except Exception as exc:
                self._inbox.put(("error", job, str(exc) or type(exc).__name__))
            else:
                self._inbox.put(("done", job, result))

        Thread(target=execute, name=f"vista-ui-{job}", daemon=True).start()

    def _sync_buttons(self) -> None:
        bot_busy = bool(self._busy & {"refresh", "demo", "journal", "replay"})
        model_busy = bool(self._busy & {"load", "ask", "clear"})
        log_busy = bool(self._busy & {"logs", "open_log"})
        for button in (self.refresh_button, self.demo_button, self.journal_button, self.replay_button):
            button.configure(state="disabled" if bot_busy else "normal")
        for control in (self.load_button, self.clear_button, self.tools_toggle):
            control.configure(state="disabled" if model_busy else "normal")
        self._sync_send()
        for control in (self.open_release_button, self.release_demo_button):
            control.configure(state="disabled" if self._busy & {"release", "ask"} else "normal")
        self.export_button.configure(state="normal" if self._trace_rows and "export" not in self._busy else "disabled")
        self.open_log_button.configure(state="disabled" if log_busy or "ask" in self._busy else "normal")
        for control in (self.refresh_log_button, self.filter_button, self.log_query_entry, self.ask_logs_button):
            control.configure(state="normal" if self._log_selected and not log_busy else "disabled")
        self.log_level_box.configure(state="readonly" if self._log_selected and not log_busy else "disabled")

    def _prompt_modified(self, _event: tk.Event) -> None:
        if self.prompt.edit_modified():
            self.prompt.edit_modified(False)
            self._sync_send()

    @staticmethod
    def _is_explicit(prompt: str) -> bool:
        return prompt.strip().partition(" ")[0].lower() in {"/logs", "/bot", "/figures"}

    def _sync_send(self) -> None:
        use_explicit_tool = self._is_explicit(self.prompt.get("1.0", "end-1c"))
        self.send_button.configure(state="normal" if (self._bundle_loaded or use_explicit_tool)
                                   and not self._busy & {"load", "ask", "clear", "open_log"} else "disabled")

    def _drain(self) -> None:
        if self._closed:
            return
        # A burst of traces shouldn't prevent painting or keyboard events.
        for _ in range(60):
            try:
                kind, job, payload = self._inbox.get_nowait()
            except Empty:
                break
            if kind == "event":
                self._add_trace(payload)
            else:
                self._busy.discard(job)
                if kind == "error":
                    self._job_error(job, payload)
                else:
                    self._job_done(job, payload)
        self._sync_buttons()
        if not self._closed:
            self.root.after(55, self._drain)

    def _refresh_bot(self) -> None:
        if not self._busy & {"refresh", "demo", "journal", "replay"}:
            self._submit("refresh", self.controller.bot_snapshot)

    def _run_demo(self) -> None:
        if not self._busy & {"refresh", "demo", "journal", "replay"}:
            self.bot_message.configure(text="Running a local paper demonstration. No broker order will be sent.")
            self._submit("demo", self.controller.run_demo)

    def _choose_journal(self) -> None:
        path = filedialog.askopenfilename(parent=self.root, title="Choose a local paper-only journal",
                                           filetypes=[("Paper journals", "*.jsonl"), ("All files", "*.*")])
        if path:
            self.bot_message.configure(text="Reading the selected paper-only records…")
            self._submit("journal", lambda: self.controller.set_journal(path))

    def _choose_replay(self) -> None:
        path = filedialog.askopenfilename(parent=self.root, title="Choose a local historical candle snapshot",
                                           filetypes=[("Candle snapshots", "*.csv"), ("All files", "*.*")])
        if path:
            self.bot_message.configure(text="Evaluating the strategy against local candles. No fills are simulated.")
            self._submit("replay", lambda: self.controller.run_replay(path))

    def _render_bot(self, snapshot: Any) -> None:
        if not isinstance(snapshot, Mapping):
            self._job_error("refresh", "The controller returned an invalid status snapshot.")
            return
        status = _caption(snapshot.get("status"), "unavailable")
        status_lower = status.lower()
        color = BAD if any(i in status_lower for i in ("error", "failed")) else (
            WARN if any(i in status_lower for i in ("unavailable", "standby", "missing", "idle")) else ACCENT
        )
        self.bot_status.configure(text=status[:50].upper(), fg=color)
        mode = _caption(snapshot.get("mode"), "not reported")
        replay = "replay" in mode.lower() or "candle" in mode.lower() or "replay" in status_lower
        if replay and snapshot.get("mode") == "offline_demo":
            replay = False
        self.journal_heading.configure(text="Historical strategy analysis" if replay else "Paper journal")
        self.journal_scope.configure(text=("SIGNAL ONLY  ·  No fills or net P&L" if replay else
                                            "SIMULATED  ·  Not broker receipts or realized returns"))
        self.journal.heading("net", text="Net (pips)" if snapshot.get("mode") == "offline_demo" else "Paper net", anchor="e")
        self.bot_meta.configure(text=f"Mode: {mode}  •  Updated: {_time(snapshot.get('updated_at'), short=False)}")
        self.bot_message.configure(text=_string(snapshot.get("message"), "No status detail was reported."))
        self.journal.delete(*self.journal.get_children())
        rows = snapshot.get("rows", ())
        count = 0
        for raw in rows if isinstance(rows, (list, tuple)) else ():
            if not isinstance(raw, Mapping):
                continue
            row = raw
            values = (
                _time(_value(row, "timestamp", "time", "created_at", "captured_at", "closed_at", "updated_at")),
                _value(row, "symbol", "instrument"),
                _caption(_value(row, "side", "direction", "action")),
                _caption(_value(row, "phase", "type", "stage", "event")),
                _caption(_value(row, "status", "outcome", "result")),
                "—" if replay else _value(row, "net_pnl", "net_pnl_usd", "net", "pnl", "profit"),
                _value(row, "detail", "message", "note", "reason"),
            )
            self.journal.insert("", "end", values=values, tags=("alternate",) if count % 2 else ())
            count += 1
        self.journal_note.configure(
            text=((f"{count} historical strategy decision{'s' if count != 1 else ''}. Only a signal assessment is shown."
                   if count else "No strategy decisions are available for this snapshot.") if replay else
                  (f"{count} local paper record{'s' if count != 1 else ''}. See notes for measurement and costs."
                   if count else "No paper records yet. Run the demo to inspect a sample signal and its result."))
        )

    def _choose_log(self) -> None:
        path = filedialog.askopenfilename(parent=self.root, title="Choose a local bot log",
                                           filetypes=[("Text logs", ("*.log", "*.txt", "*.jsonl")), ("All files", "*.*")])
        if path:
            self.log_query.set("")
            self.log_level.set("ALL")
            self.log_status.configure(text="OPENING", fg=WARN)
            self.log_summary.configure(text="Reading the selected file locally…")
            self._clear_log_rows()
            self._submit("open_log", lambda: self.controller.set_log(path))

    def _refresh_log(self) -> None:
        if not self._log_selected or self._busy & {"logs", "open_log"}:
            return
        query, level = self.log_query.get().strip(), self.log_level.get()
        self._submit("logs", lambda: self.controller.logs(query=query, level=level))

    def _clear_log_rows(self) -> None:
        self._log_rows.clear()
        self.log_tree.delete(*self.log_tree.get_children())
        self._replace_text(self.log_detail, "Select a line to read the available redacted message.")

    def _render_log(self, result: Any) -> None:
        if not isinstance(result, Mapping):
            self._job_error("logs", "The controller returned an invalid log view.")
            return
        source = _string(result.get("source"), "No file")
        ready = bool(result.get("ready"))
        self.log_status.configure(text="IMPORTED" if ready else "NOT READY", fg=GOOD if ready else WARN)
        self.log_summary.configure(text=f"{source}  ·  {_string(result.get('summary'), 'No summary reported.')}")
        results = result.get("findings", ())
        findings = "; ".join(f"{entry.get('category', 'Other')}: {entry.get('count', 0)}"
                             for entry in results[:5] if isinstance(entry, Mapping)) if isinstance(results, (list, tuple)) else ""
        self.log_findings.configure(text=f"Findings: {findings}" if findings else "Select a row for its redacted detail.")
        self._clear_log_rows()
        for index, record in enumerate(result.get("rows") or ()):
            if not isinstance(record, Mapping):
                continue
            iid = f"log-{index}"
            level = _string(record.get("level"), "OTHER").upper()
            tags = ("error",) if level in {"CRITICAL", "ERROR"} else ("warning",) if level == "WARNING" else ()
            if index % 2:
                tags += ("alternate",)
            self._log_rows[iid] = dict(record)
            self.log_tree.insert("", "end", iid=iid, values=(
                _string(record.get("sequence")), _time(record.get("time"), short=False), level, _string(record.get("message")),
            ), tags=tags)

    def _inspect_log(self, _event: tk.Event | None = None) -> None:
        selection = self.log_tree.selection()
        row = self._log_rows.get(selection[0]) if selection else None
        if row:
            content = f"{_string(row.get('sequence'))}  •  {_string(row.get('level'))}  •  {_time(row.get('time'), short=False)}\n\n"
            self._replace_text(self.log_detail, content + _string(row.get("message")))

    def _ask_about_logs(self) -> None:
        if not self._log_selected:
            return
        self.tabs.select(self.model_tab)
        self.prompt.delete("1.0", "end")
        self.prompt.insert("1.0", "/logs What stands out, and what should I check next?")
        self.chat_status.configure(text=("Review the question, then Send. This reads the selected log, not just the current filter."
                                         if self._bundle_loaded else
                                         "Send for a read-only log report. Load a bundle for model interpretation."))
        self._sync_send()
        self.prompt.focus_set()

    def _choose_bundle(self) -> None:
        folder = filedialog.askdirectory(parent=self.root, title="Select VistaAI local bundle folder", mustexist=True)
        if not folder:
            return
        self._bundle_candidate = folder
        self.bundle_status.configure(text="LOADING", fg=WARN)
        self.bundle_label.configure(text=folder)
        self.chat_status.configure(text="Loading the local model…")
        self._submit("load", lambda: self.controller.set_bundle(folder))

    def _load_sample(self) -> None:
        self.prompt.delete("1.0", "end")
        self.prompt.insert("1.0", SAMPLE_PROMPT)
        self.prompt.focus_set()

    def _set_tools_explanation(self) -> None:
        self.tools_hint.configure(
            text=("On: the model may request a read-only tool. /logs, /bot and /figures always work explicitly."
                  if self.tools.get() else "Off: no automatic tools. /logs, /bot and /figures explicitly request a read-only report.")
        )

    def _ask_key(self, _event: tk.Event) -> str:
        self._ask()
        return "break"

    def _ask(self) -> None:
        if self._busy & {"load", "ask", "clear", "open_log", "release"}:
            return
        prompt = self.prompt.get("1.0", "end-1c").strip()
        if not self._bundle_loaded and not self._is_explicit(prompt):
            self.chat_status.configure(text="Choose a local bundle, or enter /logs, /bot, or /figures for a read-only report.")
            return
        if not prompt:
            self.chat_status.configure(text="Enter a question to send.")
            self.prompt.focus_set()
            return
        use_tools = bool(self.tools.get())
        self.prompt.delete("1.0", "end")
        self._append_chat("You", prompt)
        self.chat_status.configure(text=("Reading local tool evidence…" if self._is_explicit(prompt) else
                                         "Generating with local tools…" if use_tools else "Generating locally…"))
        self._submit("ask", lambda: self.controller.ask(prompt, tools=use_tools, emit=self._emit))

    def _emit(self, report: dict[str, Any]) -> None:
        if isinstance(report, Mapping):
            self._inbox.put(("event", "ask", dict(report)))

    def _clear_chat(self) -> None:
        if not self._busy & {"load", "ask", "clear"}:
            self._submit("clear", self.controller.clear_chat)

    def _add_trace(self, event: dict[str, Any]) -> None:
        self._trace_sequence += 1
        record_id = f"phase-{self._trace_sequence}"
        self._trace_rows[record_id] = event
        if len(self._trace_rows) > 300:
            oldest = next(iter(self._trace_rows))
            del self._trace_rows[oldest]
            self.trace.delete(oldest)
        raw_phase = _caption(event.get("phase"), "event")
        status = _caption(event.get("status"), "recorded")
        status_lower = status.lower()
        if any(k in status_lower for k in ("error", "failed", "blocked", "invalid")):
            tag = "bad"
        elif any(k in status_lower for k in ("success", "complete", "done", "passed", " ok")) or status_lower == "ok":
            tag = "ok"
        else:
            tag = "working"
        turn = _string(event.get("turn_id"))
        turn_display = turn if len(turn) <= 8 else turn[:8] + "…"
        self.trace.insert("", "end", iid=record_id, values=(
            _time(event.get("captured_at")).replace(" UTC", ""),
            raw_phase.title(), status.title(), turn_display,
        ), tags=(tag,))
        if len(self._trace_rows) == 1:
            self.trace.selection_set(record_id)
            self.trace.focus(record_id)
        self.trace.see(record_id)
        self.trace_status.configure(text=f"{len(self._trace_rows)} recent step{'s' if len(self._trace_rows) != 1 else ''}. "
                                    f"Latest: {raw_phase} · {status}.")

    def _inspect_trace(self, _event: tk.Event | None = None) -> None:
        selection = self.trace.selection()
        event = self._trace_rows.get(selection[0]) if selection else None
        if event is None:
            self._replace_text(self.detail, "Select a phase to see its recorded inputs, result or error.")
            self.copy_button.configure(state="disabled")
        else:
            self._replace_text(self.detail, _safe_json(event))
            self.copy_button.configure(state="normal")

    def _copy_detail(self) -> None:
        selection = self.trace.selection()
        event = self._trace_rows.get(selection[0]) if selection else None
        if event is not None:
            self.root.clipboard_clear()
            self.root.clipboard_append(_safe_json(event))

    def _export(self) -> None:
        path = filedialog.asksaveasfilename(
            parent=self.root, title="Export model tool trace", initialfile="vistaai-tool-trace.json",
            defaultextension=".json", filetypes=[("JSON files", "*.json"), ("All files", "*.*")],
        )
        if path:
            self._submit("export", lambda: (self.controller.export_trace(path), path))

    @staticmethod
    def _replace_text(widget: tk.Text, content: str) -> None:
        widget.configure(state="normal")
        widget.delete("1.0", "end")
        widget.insert("1.0", content)
        widget.configure(state="disabled")

    def _append_chat(self, speaker: str, content: str, tag: str = "") -> None:
        self.transcript.configure(state="normal")
        self.transcript.insert("end", f"{speaker}\n", "speaker")
        self.transcript.insert("end", f"{content}\n\n", tag or ())
        self.transcript.configure(state="disabled")
        self.transcript.see("end")

    def _job_done(self, job: str, result: Any) -> None:
        if job in {"refresh", "demo", "journal", "replay"}:
            self._render_bot(result)
        elif job in {"open_log", "logs"}:
            if job == "open_log" and isinstance(result, Mapping):
                self._log_selected = bool(result.get("source") or result.get("ready"))
            self._render_log(result)
        elif job == "release":
            self._replace_text(self.release_text, result.summary())
        elif job == "ask":
            answer = _string(result, "The local model returned no text.")
            self._append_chat("VistaAI", answer)
            self.chat_status.configure(text=("Ready for your next question." if self._bundle_loaded else
                                             "Read-only reporting available. Load a bundle for model chat."))
        elif job == "load":
            if not isinstance(result, Mapping):
                self._job_error(job, "The controller returned an invalid bundle result.")
                return
            status = str(result.get("status", "")).lower()
            if result.get("ok") is False or result.get("loaded") is False or result.get("error") or status in {
                "error", "failed", "unavailable", "invalid", "not_loaded"
            }:
                self._job_error(job, _string(result.get("error") or result.get("message") or result.get("reason"),
                                             "Could not load that bundle."))
                return
            self._bundle_loaded = True
            label = _value(result, "path", "bundle_path", "model_name", "name")
            if label == "—":
                label = self._bundle_candidate or "Local model bundle"
            params = result.get("parameter_count")
            context = result.get("context_tokens")
            extra = [str(result[key]) for key in ("training_stage",) if result.get(key)]
            if type(params) is int and params > 0:
                extra.append(f"{params:,} parameters")
            if type(context) is int and context > 0:
                extra.append(f"{context:,}-token context")
            self._active_bundle_display = f"{label}\n" + "  ·  ".join(extra) if extra else label
            self.bundle_label.configure(text=self._active_bundle_display)
            self.bundle_status.configure(text="BUNDLE LOADED", fg=GOOD)
            self.chat_status.configure(text="Ready. Ask a question or use the example.")
            self.prompt.focus_set()
        elif job == "clear":
            self._replace_text(self.transcript, "")
            self._append_chat("VistaAI", "Conversation cleared. Your tool trace remains available for inspection.", "system")
            self.chat_status.configure(text="Ready to chat." if self._bundle_loaded else "Load a bundle to enable Send.")
        elif job == "export":
            exported, path = result
            if isinstance(exported, Mapping) and (exported.get("ok") is False or exported.get("error")):
                self._job_error(job, _string(exported.get("error") or exported.get("message"), "Export failed."))
            else:
                self.trace_status.configure(text=f"Exported to {Path(path).name}.")

    def _job_error(self, job: str, error: str) -> None:
        if job == "release":
            self._replace_text(self.release_text, "Evidence rejected. No previous figure remains active. " + error)
            return
        if job in {"refresh", "demo", "journal", "replay"}:
            self.bot_status.configure(text="UNAVAILABLE", fg=BAD)
            self.bot_message.configure(text=error)
        elif job in {"open_log", "logs"}:
            self.log_status.configure(text="UNAVAILABLE", fg=BAD)
            self.log_summary.configure(text=error)
            self.log_findings.configure(text="")
            if job == "open_log":
                self._log_selected = False
            self._clear_log_rows()
        elif job == "load":
            # LocalModel keeps the preceding valid bundle if a new folder fails.
            if self._bundle_loaded and self._active_bundle_display:
                self.bundle_status.configure(text="PREVIOUS BUNDLE ACTIVE", fg=WARN)
                self.bundle_label.configure(text=self._active_bundle_display)
                self.chat_status.configure(text="The new bundle failed to load. The preceding model is still active.")
            else:
                self.bundle_status.configure(text="NOT LOADED", fg=BAD)
                self.chat_status.configure(text="Choose a valid bundle and try again.")
            self._append_chat("Bundle error", error, "error")
        elif job in {"ask", "clear"}:
            self.chat_status.configure(text="Could not finish. See the error above.")
            self._append_chat("Error", error, "error")
        elif job == "export":
            messagebox.showerror("Trace export failed", error, parent=self.root)

    def _close(self) -> None:
        self._closed = True
        self.root.destroy()
