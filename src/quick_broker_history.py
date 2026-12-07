"""Read-only normalized closed position outcomes for the Quick edge gate."""

from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from math import fsum, isclose, isfinite


@dataclass(frozen=True)
class ClosedPosition:
    pnl: float
    closed_at: datetime


def _number(value):
    number = float(value)
    if not isfinite(number):
        raise ValueError("non-finite history field")
    return number


def _net(row, *, mt5):
    keys = ("profit", "commission", "swap", "fee") if mt5 else ("profit", "commission", "swap")
    return fsum(_number(getattr(row, key)) for key in keys)


def _quick(row, prefix):
    return str(getattr(row, "comment", "")).startswith(prefix)


def _native_positions(broker, symbol, prefix, now):
    # Use a bounded bulk query, then fetch exact position history to recover
    # entries that predate the window. Group closing fills before scoring P&L.
    since = now - timedelta(days=90)
    rows = broker.history_deals_get(since, now)
    if rows is None:
        return None
    buy = getattr(broker, "DEAL_TYPE_BUY", 0)
    sell = getattr(broker, "DEAL_TYPE_SELL", 1)
    entry_in = getattr(broker, "DEAL_ENTRY_IN", 0)
    entry_out = getattr(broker, "DEAL_ENTRY_OUT", 1)
    entry_inout = getattr(broker, "DEAL_ENTRY_INOUT", 2)
    entry_out_by = getattr(broker, "DEAL_ENTRY_OUT_BY", 3)
    exits = {entry_out, entry_inout, entry_out_by}
    groups = defaultdict(list)
    linked_charges = defaultdict(list)
    # Some accounts book commissions as separate balance deals. Do not
    # silently approve a Quick edge when they cannot be assigned.
    commission_types = {
        getattr(broker, f"DEAL_TYPE_COMMISSION{suffix}", fallback)
        for suffix, fallback in (("", 7), ("_DAILY", 8), ("_MONTHLY", 9),
                                 ("_AGENT_DAILY", 10), ("_AGENT_MONTHLY", 11))
    }
    unallocated_commission = False
    for row in rows:
        if getattr(row, "symbol", None) == symbol and row.type in (buy, sell):
            if int(row.position_id) > 0:
                groups[int(row.position_id)].append(row)
            elif _quick(row, prefix):
                return None
        elif getattr(row, "position_id", 0) and getattr(row, "symbol", None) in ("", symbol):
            if getattr(row, "type", None) not in (buy, sell):
                linked_charges[int(row.position_id)].append(row)
        elif getattr(row, "type", None) in commission_types and getattr(row, "symbol", None) in ("", symbol):
            unallocated_commission = unallocated_commission or bool(_net(row, mt5=True))

    closed = []
    for pos_id, position_rows in groups.items():
        if not any(row.entry in exits for row in position_rows):
            continue
        if any(row.entry == entry_in for row in position_rows):
            position_rows = position_rows + linked_charges.get(pos_id, [])
        else:
            all_rows = broker.history_deals_get(position=pos_id)
            if all_rows is None or not all_rows:
                return None
            position_rows = [row for row in all_rows if getattr(row, "position_id", None) == pos_id]
        trade_rows = [row for row in position_rows if row.type in (buy, sell)]
        opening = [row for row in trade_rows if row.entry == entry_in]
        if not opening:
            return None  # Cannot attribute a close without finding its opening deal.
        if not any(_quick(row, prefix) for row in opening):
            if any(_quick(row, prefix) for row in trade_rows):
                return None  # A closing comment alone cannot establish ownership.
            continue
        if not all(_quick(row, prefix) for row in opening):
            return None  # Mixed strategies in a netting position are ambiguous.
        if any(row.entry not in {entry_in, entry_out, entry_out_by} for row in trade_rows):
            return None  # Reversals require splitting costs and exposure.
        if len({row.type for row in opening}) != 1:
            return None
        closing = [row for row in trade_rows if row.entry in {entry_out, entry_out_by}]
        size_in = fsum(_number(row.volume) for row in opening)
        size_out = fsum(_number(row.volume) for row in closing)
        if size_in <= 0 or size_out > size_in + 1e-9:
            return None
        if not isclose(size_in, size_out, rel_tol=0.0, abs_tol=1e-9):
            continue  # Still partially open. Never call a partial position a win.
        when = max(datetime.fromtimestamp(row.time, timezone.utc) for row in closing)
        if since <= when <= now:
            closed.append(ClosedPosition(fsum(_net(row, mt5=True) for row in position_rows), when))
    return None if closed and unallocated_commission else closed


def read_closed_positions(broker, symbol, prefix, now=None):
    """Return observed complete round trips, or None when attribution/costs are unknown.

    MT5 uses UTC. MT4 exports broker-wall timestamps; its report day is the
    broker's current day, not necessarily the corresponding UTC day.
    """
    now = now or datetime.now(timezone.utc)
    try:
        if callable(getattr(broker, "history_deals_get", None)):
            positions = _native_positions(broker, symbol, prefix, now)
        elif callable(getattr(broker, "history_get", None)):
            rows = broker.history_get()
            if rows is None:
                return None
            positions = []
            for row in rows:
                if getattr(row, "symbol", None) != symbol or not _quick(row, prefix):
                    continue
                if getattr(row, "type", 0) not in (0, 1):
                    continue
                if not getattr(row, "close_time", None):
                    continue
                when = datetime.strptime(row.close_time, "%Y.%m.%d %H:%M:%S").replace(tzinfo=timezone.utc)
                positions.append(ClosedPosition(_net(row, mt5=False), when))
        else:
            return None
        return None if positions is None else sorted(positions, key=lambda item: item.closed_at)
    except (OSError, RuntimeError, AttributeError, ValueError, TypeError, OverflowError):
        return None


def closed_today(broker, positions, now=None):
    if positions is None:
        return None
    now = now or datetime.now(timezone.utc)
    day_reader = getattr(broker, "history_report_date", None)
    day = day_reader() if callable(day_reader) else now.date()
    return None if day is None else [item for item in positions if item.closed_at.date() == day]
