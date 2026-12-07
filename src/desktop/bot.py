"""Offline Bot Lab: a deterministic replay and a read-only paper journal viewer."""

from __future__ import annotations

import json
import math
import os
import stat
import unicodedata
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path
from typing import Any

_TAIL_BYTES = 512 * 1024
_MAX_ROWS = 80
_PIP = Decimal("0.0001")
_MAX_SPREAD_PIPS = Decimal("2.0")
_SLIPPAGE_PER_FILL = Decimal("0.1")
_COMMISSION_ROUND_TRIP = Decimal("0.4")
# Built-in sample quotes, not historical fills or live market quotes.
_QUOTE_FIXTURE = (
    # time, side, entry bid, entry ask, exit bid, exit ask
    ("2026-01-08T09:00:00Z", "BUY", "1.10000", "1.10010", "1.10034", "1.10044"),
    ("2026-01-08T09:05:00Z", "SELL", "1.10030", "1.10042", "1.10020", "1.10032"),
    ("2026-01-08T09:10:00Z", "BUY", "1.10025", "1.10050", "1.10070", "1.10081"),
    ("2026-01-08T09:15:00Z", "SELL", "1.10070", "1.10078", "1.10030", "1.10039"),
)


def _safe_text(value: Any, limit: int = 120) -> str:
    if not isinstance(value, str):
        return ""
    return "".join(ch for ch in value[:limit] if not unicodedata.category(ch).startswith("C")).strip()


def _numeric_text(value: Any) -> str:
    if type(value) not in (int, float):
        return ""
    try:
        number = float(value)
    except (OverflowError, ValueError):
        return ""
    return f"{number:+.4g}" if math.isfinite(number) else ""


def _paper_record(entry: Any) -> dict[str, Any] | None:
    if not isinstance(entry, dict) or entry.get("execution_mode") != "paper_only":
        return None
    event = entry.get("event")
    if event not in ("paper_trade_open", "paper_trade_close"):
        return None
    strategy = entry.get("strategy")
    side = _safe_text(entry.get("direction") or (strategy.get("direction") if isinstance(strategy, dict) else ""), 10)
    side = {"BULLISH": "BUY", "BEARISH": "SELL", "BUY": "BUY", "SELL": "SELL"}.get(side.upper(), "—")
    symbol = _safe_text(entry.get("symbol"), 24)
    timestamp = _safe_text(entry.get("closed_at") if event == "paper_trade_close" else entry.get("timestamp"), 40)
    if not symbol or not timestamp:
        return None
    record: dict[str, Any] = {"time": timestamp, "symbol": symbol, "side": side, "net": None}
    if event == "paper_trade_open":
        record.update(status="Paper open", detail="Simulated entry; no realized net P&L.")
    else:
        outcome = _safe_text(entry.get("outcome"), 8)
        record["status"] = f"Paper close · {outcome}" if outcome in ("SL", "TP") else "Paper close"
        points = _numeric_text(entry.get("pnl_points"))
        record["detail"] = (f"Gross price move {points} points; fees unavailable." if points
                            else "Gross price proxy; net P&L unavailable.")
    return record


def _read_records(path: Path) -> tuple[list[dict[str, Any]], int]:
    # Nonblocking on platforms that support it; verify the actual open object is a regular file.
    flags = os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_NOFOLLOW", 0)
    if not stat.S_ISREG(path.lstat().st_mode):
        raise ValueError("Journal must be a regular local JSONL file.")
    with os.fdopen(os.open(path, flags), "rb") as fh:
        info = os.fstat(fh.fileno())
        if not stat.S_ISREG(info.st_mode):
            raise ValueError("Journal must be a regular local JSONL file.")
        offset = max(0, info.st_size - _TAIL_BYTES)
        if offset:
            fh.seek(offset - 1)
            aligned = fh.read(1) == b"\n"
        else:
            aligned = True
        block = fh.read(_TAIL_BYTES)
    lines = block.split(b"\n")
    if not aligned:
        lines = lines[1:]  # Starts inside a record.
    records: list[dict[str, Any]] = []
    skipped = 0
    for raw in reversed(lines):
        if not raw.strip():
            continue
        try:
            record = _paper_record(json.loads(raw.decode("utf-8")))
        except (ValueError, RecursionError):
            skipped += 1
            continue
        if record:
            records.append(record)
            if len(records) == _MAX_ROWS:
                break
    return records, skipped


def _demo_rows() -> tuple[list[dict[str, Any]], Decimal]:
    rows = []
    total = Decimal(0)
    for timestamp, side, *prices in _QUOTE_FIXTURE:
        bid, ask, final_bid, final_ask = map(Decimal, prices)
        entry_spread = (ask - bid) / _PIP
        exit_spread = (final_ask - final_bid) / _PIP
        row = {"time": timestamp, "symbol": "EURUSD", "side": side, "net": None}
        if entry_spread > _MAX_SPREAD_PIPS:
            row.update(status="Skipped", detail=f"Entry spread {entry_spread:.1f} pips exceeds the {_MAX_SPREAD_PIPS:.1f}-pip limit.")
        else:
            # Buys cross ask at entry and bid at close; sells do the reverse.
            gross = (final_bid - ask) / _PIP if side == "BUY" else (bid - final_ask) / _PIP
            net = gross - 2 * _SLIPPAGE_PER_FILL - _COMMISSION_ROUND_TRIP
            total += net
            row.update(
                status="Replay close",
                net=float(net),
                detail=(f"Net {net:+.1f} pips; entry/exit spread {entry_spread:.1f}/{exit_spread:.1f} pips; "
                        f"{2 * _SLIPPAGE_PER_FILL + _COMMISSION_ROUND_TRIP:.1f} pips additional friction."),
            )
        rows.append(row)
    return rows, total


class BotLab:
    """Never executes a bot, writes to a journal, or connects to a broker."""

    def __init__(self, data_dir: Path):
        default_journal = Path(data_dir) / "paper_trades.paper_only.jsonl"
        self._journal: Path | None = default_journal if default_journal.is_file() else None
        self._demo: dict[str, Any] | None = None
        self._replay: dict[str, Any] | None = None

    @staticmethod
    def _result(status: str, mode: str, message: str, rows: list[dict[str, Any]] | None = None) -> dict[str, Any]:
        return {
            "status": status,
            "mode": mode,
            "updated_at": datetime.now(timezone.utc).isoformat(),
            "message": message,
            "rows": rows if rows is not None else [],
        }

    def snapshot(self) -> dict[str, Any]:
        if self._replay is not None:
            return {**self._replay, "rows": [dict(row) for row in self._replay["rows"]]}
        if self._demo is not None:
            return {**self._demo, "rows": [dict(row) for row in self._demo["rows"]]}
        if self._journal is None:
            return self._result("idle", "paper_journal", "Select a local paper-only JSONL journal or run the offline demo. No broker is connected.")
        try:
            rows, skipped = _read_records(self._journal)
        except (OSError, ValueError):
            return self._result("journal_unavailable", "paper_journal", "The selected journal is missing, unreadable, or is not a regular local file.")
        if not rows:
            return self._result("journal_empty", "paper_journal", "No valid paper-only open or close records found in the latest journal block.")
        message = f"{len(rows)} recent paper-only records. The original journal reports a gross price proxy, not net P&L."
        if skipped:
            message += f" Skipped {skipped} malformed lines."
        return self._result("journal_ready", "paper_journal", message, rows)

    def set_journal(self, path: str) -> dict[str, Any]:
        """Select a local JSONL file; do not overwrite or create it."""
        self._demo = None
        self._replay = None
        self._journal = None
        try:
            candidate = Path(path)
            # Don't allow network/UNC selections or device paths from this local-only panel.
            if str(path).startswith(("//", "\\\\")) or candidate.suffix.lower() != ".jsonl":
                raise ValueError
            self._journal = candidate
        except (TypeError, ValueError):
            return self._result("journal_unavailable", "paper_journal", "Choose an existing local .jsonl paper-only journal.")
        return self.snapshot()

    def run_replay(self, path: str) -> dict[str, Any]:
        from .replay import ReplayInputError, load_strategy_snapshot

        self._demo = None
        try:
            result = load_strategy_snapshot(path)
        except ReplayInputError as exc:
            self._replay = self._result("replay_unavailable", "strategy_snapshot", str(exc))
        else:
            self._replay = self._result("replay_ready", "strategy_snapshot", result["message"], result["rows"])
        return self.snapshot()

    def run_demo(self) -> dict[str, Any]:
        self._replay = None
        rows, total = _demo_rows()
        self._demo = self._result(
            "demo_ready",
            "offline_demo",
            f"Offline sample-quote replay: {total:+.1f} net pips after spread, slippage and commission. "
            "This is not live market data or a profitability result.",
            rows,
        )
        return self.snapshot()
