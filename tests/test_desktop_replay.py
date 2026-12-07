import csv
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest

from src.desktop import replay
from src.desktop.bot import BotLab

AS_OF = datetime(2026, 11, 8, 12, tzinfo=timezone.utc)
NOW = AS_OF + timedelta(minutes=1)


def _row(frame, timestamp, *, close=100, symbol="XAUUSD"):
    return (timestamp.isoformat(), frame, symbol, 100, max(101, close + 1), 99, close, 10)


def _standard_rows():
    rows = []
    for frame, (duration, count) in replay._WINDOWS.items():
        rows.extend(_row(frame, AS_OF - duration * i) for i in range(count, 0, -1))
        rows.append(_row(frame, AS_OF, close=111))  # Open, not yet closed; last M5 open gives the watermark.
        rows.append(_row(frame, AS_OF + duration * 2, close=119))  # Future export data must not affect now.
    return rows


def _csv(tmp_path, rows):
    path = tmp_path / "candles.csv"
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(replay.CSV_FIELDS)
        writer.writerows(rows)
    return path


def test_strategy_inputs_have_no_future_or_still_open_candles(tmp_path, monkeypatch):
    observed = {}

    def strategy(**kwargs):
        observed.update(kwargs)
        return SimpleNamespace(is_trade=True, direction=SimpleNamespace(value="bullish"),
                               entry_price=100, stop_loss=99, take_profit=102)

    monkeypatch.setattr(replay, "evaluate_top_down_decision_tree", strategy)
    result = replay.load_strategy_snapshot(_csv(tmp_path, reversed(_standard_rows())), now=NOW)
    for frame, (duration, count) in replay._WINDOWS.items():
        bars = observed[f"{frame.lower()}_candles"]
        assert len(bars) == count
        assert max(bar.timestamp + duration for bar in bars) == AS_OF
        assert {bar.close for bar in bars} == {100}
    [row] = result["rows"]
    assert row["time"] == AS_OF.isoformat()
    assert row["status"] == "Historical plan"
    assert row["side"] == "BUY"
    assert row["net"] is None


def test_real_repo_decision_tree_runs_on_local_candles(tmp_path):
    result = replay.load_strategy_snapshot(_csv(tmp_path, _standard_rows()), now=NOW)
    [row] = result["rows"]
    assert row["status"] == "No historical setup"
    assert row["net"] is None
    assert row["detail"]


def test_stale_frame_blocks_without_running_strategy(tmp_path, monkeypatch):
    monkeypatch.setattr(replay, "evaluate_top_down_decision_tree", lambda **_: pytest.fail("tried stale inputs"))
    rows = _standard_rows()
    # Move all closed H1 candles one hour earlier, making its latest close stale at cutoff.
    for i, row in enumerate(rows):
        timestamp = datetime.fromisoformat(row[0])
        if row[1] == "H1" and timestamp < AS_OF:
            rows[i] = _row("H1", timestamp - timedelta(hours=1))
    with pytest.raises(replay.ReplayInputError, match="H1 stale"):
        replay.load_strategy_snapshot(_csv(tmp_path, rows), now=NOW)


def test_duplicate_closed_bars_and_insufficient_history_are_rejected(tmp_path):
    rows = _standard_rows()
    with pytest.raises(replay.ReplayInputError, match="duplicate"):
        replay.load_strategy_snapshot(_csv(tmp_path, [rows[0], *rows]), now=NOW)
    with pytest.raises(replay.ReplayInputError, match="M15 0/100"):
        replay.load_strategy_snapshot(_csv(tmp_path, [row for row in rows if row[1] != "M15"]), now=NOW)


def test_invalid_and_mixed_data_refused(tmp_path):
    wrong = _row("M5", AS_OF, symbol="EURUSD")
    with pytest.raises(replay.ReplayInputError, match="one symbol"):
        replay.load_strategy_snapshot(_csv(tmp_path, [wrong, *_standard_rows()]), now=NOW)
    invalid = ("2026-12-07T10:00:00", "M5", "XAUUSD", 100, 101, 99, 100, 100)
    with pytest.raises(replay.ReplayInputError, match="line 2"):
        replay.load_strategy_snapshot(_csv(tmp_path, [invalid]), now=NOW)


def test_replay_integrates_with_bot_panel_without_writing_csv(tmp_path):
    rows = [row for row in _standard_rows() if datetime.fromisoformat(row[0]) <= AS_OF]
    path = _csv(tmp_path, rows)
    before = path.read_bytes()
    lab = BotLab(tmp_path)
    result = lab.run_replay(str(path))
    assert result["mode"] == "strategy_snapshot"
    assert result["status"] == "replay_ready"
    assert lab.snapshot() == result
    assert lab.run_demo()["status"] == "demo_ready"
    assert lab.run_replay("missing.csv")["status"] == "replay_unavailable"
    assert path.read_bytes() == before
