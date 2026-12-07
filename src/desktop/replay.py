"""One repository strategy decision on selected local OHLCV data, never orders."""

from __future__ import annotations

import csv
import io
import math
import os
import re
import stat
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from src.market_data import Candle
from src.strategy.decision_tree import evaluate_top_down_decision_tree

CSV_FIELDS = ("timestamp", "timeframe", "symbol", "open", "high", "low", "close", "volume")
# Match the normal live ingestion windows, including its optional M10 target
# without fabricating an aggregate when M10 is absent.
_WINDOWS = {
    "D1": (timedelta(days=1), 10),
    "H4": (timedelta(hours=4), 14),
    "H1": (timedelta(hours=1), 24),
    "M30": (timedelta(minutes=30), 20),
    "M15": (timedelta(minutes=15), 100),
    "M10": (timedelta(minutes=10), 8),
    "M5": (timedelta(minutes=5), 60),
}
_MAX_BYTES = 8 * 1024 * 1024
_MAX_CANDLES = 30_000
_SYMBOL = re.compile(r"[A-Z0-9][A-Z0-9._-]{0,23}")


class ReplayInputError(ValueError):
    """A user-readable input validation failure."""


def _utc(timestamp: datetime) -> datetime:
    if timestamp.tzinfo is None or timestamp.utcoffset() is None:
        raise ValueError("Timezone missing")
    return timestamp.astimezone(timezone.utc)


def _read_file(path: str | Path) -> str:
    try:
        path_text = os.fspath(path)
        path = Path(path_text)
        if path_text.startswith(("//", "\\\\")) or path.suffix.casefold() != ".csv":
            raise ValueError
        if not stat.S_ISREG(path.lstat().st_mode):
            raise ValueError
        flags = os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_NOFOLLOW", 0)
        with os.fdopen(os.open(path, flags), "rb") as fh:
            meta = os.fstat(fh.fileno())
            if not stat.S_ISREG(meta.st_mode):
                raise ValueError
            if meta.st_size > _MAX_BYTES:
                raise ReplayInputError("The CSV exceeds the 8 MiB local replay limit.")
            block = fh.read(_MAX_BYTES + 1)
            if len(block) > _MAX_BYTES:
                raise ReplayInputError("The CSV exceeds the 8 MiB local replay limit.")
    except ReplayInputError:
        raise
    except (OSError, TypeError, ValueError) as exc:
        raise ReplayInputError("Choose an existing regular local .csv file.") from exc
    try:
        return block.decode("utf-8-sig")
    except UnicodeError as exc:
        raise ReplayInputError("Save the CSV with UTF-8 encoding.") from exc


def _parse_candle(row: dict[str, str], number: int) -> tuple[str, Candle]:
    try:
        frame = row["timeframe"].strip().upper()
        symbol = row["symbol"].strip().upper()
        if frame not in _WINDOWS or _SYMBOL.fullmatch(symbol) is None:
            raise ValueError("Unsupported timeframe or symbol")
        raw_time = row["timestamp"].strip()
        if len(raw_time) > 44 or "T" not in raw_time:
            raise ValueError("Use an ISO 8601 candle-open timestamp with timezone")
        timestamp = _utc(datetime.fromisoformat(raw_time.replace("Z", "+00:00")))
        # Validate that even an extreme input has a representable close.
        timestamp + _WINDOWS[frame][0]
        open_, high, low, close = (float(row[k]) for k in ("open", "high", "low", "close"))
        if not all(math.isfinite(v) and 1e-12 <= v <= 1e12 for v in (open_, high, low, close)):
            raise ValueError("Invalid price")
        if high < max(open_, close) or low > min(open_, close):
            raise ValueError("Inconsistent OHLC prices")
        volume_token = row["volume"].strip()
        if not volume_token.isascii() or not volume_token.isdecimal() or len(volume_token) > 12:
            raise ValueError("Volume must be a nonnegative integer")
        volume = int(volume_token)
        return symbol, Candle(timestamp, open_, high, low, close, volume, frame)
    except (AttributeError, KeyError, TypeError, ValueError, OverflowError) as exc:
        raise ReplayInputError(f"Invalid candle on CSV line {number}. Check timezone, symbol, timeframe, prices, and integer volume.") from exc


def load_strategy_snapshot(path: str | Path, *, now: datetime | None = None) -> dict[str, Any]:
    """Read one symbol and evaluate all frame windows at the last observed M5 open."""
    now = _utc(now if now is not None else datetime.now(timezone.utc))
    frames: dict[str, list[Candle]] = {frame: [] for frame in _WINDOWS}
    symbol: str | None = None
    try:
        reader = csv.DictReader(io.StringIO(_read_file(path), newline=""), strict=True)
        headings = reader.fieldnames or []
        if len(set(headings)) != len(headings) or any(field not in headings for field in CSV_FIELDS):
            raise ReplayInputError("CSV header must include timestamp,timeframe,symbol,open,high,low,close,volume.")
        for count, row in enumerate(reader, 1):
            if count > _MAX_CANDLES:
                raise ReplayInputError("The CSV exceeds the 30,000-candle replay limit.")
            if None in row:
                raise ReplayInputError(f"CSV line {reader.line_num} has more fields than the header.")
            row_symbol, candle = _parse_candle(row, reader.line_num)
            if symbol is not None and row_symbol != symbol:
                raise ReplayInputError("Replay accepts exactly one symbol per file.")
            symbol = row_symbol
            frames[candle.timeframe].append(candle)
    except csv.Error as exc:
        raise ReplayInputError("The candle CSV is not well formed.") from exc

    # Use the open of an observed fastest-frame bar, not its unverified close,
    # as the data watermark. Never let a future M5 row advance that watermark.
    as_of = max((row.timestamp for row in frames["M5"] if row.timestamp <= now), default=None)
    if not symbol or as_of is None:
        raise ReplayInputError("No M5 candle open at or before the current UTC clock; no historical cutoff can be established.")

    windows: dict[str, list[Candle]] = {}
    problems = []
    for frame, (duration, size) in _WINDOWS.items():
        observed = sorted((row for row in frames[frame] if row.timestamp <= as_of),
                          key=lambda row: row.timestamp)
        if any(left.timestamp + duration > right.timestamp for left, right in zip(observed, observed[1:])):
            raise ReplayInputError(f"The {frame} series contains overlapping or duplicate bars before the cutoff.")
        closed = [row for row in observed if row.timestamp + duration <= as_of]
        if len(closed) < size:
            problems.append(f"{frame} {len(closed)}/{size}")
        elif as_of - (closed[-1].timestamp + duration) >= duration:
            problems.append(f"{frame} stale")
        windows[f"{frame.lower()}_candles"] = closed[-size:]
    if problems:
        raise ReplayInputError(f"Insufficient fresh closed candles at {as_of.isoformat()}: {', '.join(problems)}.")

    decision = evaluate_top_down_decision_tree(symbol=symbol, risk_buffer=0.05, **windows)
    if decision.is_trade:
        side = {"bullish": "BUY", "bearish": "SELL"}.get(str(decision.direction.value).casefold(), "—")
        detail = (
            f"Entry reference {decision.entry_price:.8g}; stop reference {decision.stop_loss:.8g}; "
            f"target reference {decision.take_profit:.8g}. Not an execution."
        )
        status = "Historical plan"
    else:
        side = "—"
        detail = f"{decision.failed_node.replace('_', ' ')}: {decision.reason.replace('_', ' ')}."
        status = "No historical setup"
    stamp = as_of.isoformat()
    return {
        "message": (
            f"{symbol} historical strategy snapshot as of {stamp}. Only bars closed by the latest observed M5 "
            "open were used. Repository defaults; no external inputs, simulated fills, or net P&L."
        ),
        "rows": [{
            "time": stamp, "symbol": symbol, "side": side, "phase": "strategy",
            "status": status, "net": None, "detail": detail,
        }],
    }
