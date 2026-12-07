import json

from src.desktop import bot


def _event(event="paper_trade_close", **changes):
    return {
        "event": event, "execution_mode": "paper_only", "economics": "gross_price_proxy",
        "symbol": "XAUUSD", "direction": "BEARISH", "timestamp": "2026-12-07T10:00:00Z",
        "closed_at": "2026-12-07T10:01:00Z", "outcome": "TP", "pnl_points": 1.25,
        **changes,
    }


def test_demo_crosses_spread_charges_friction_and_never_passes_as_live(tmp_path):
    lab = bot.BotLab(tmp_path)
    assert lab.snapshot()["status"] == "idle"

    demo = lab.run_demo()
    assert demo["status"] == "demo_ready"
    assert demo["mode"] == "offline_demo"
    assert "not live" in demo["message"]
    assert "+3.5 net pips" in demo["message"]
    assert [row["net"] for row in demo["rows"]] == [1.8, -0.8, None, 2.5]
    assert demo["rows"][2]["status"] == "Skipped"
    assert lab.snapshot() == demo
    assert list(tmp_path.iterdir()) == []


def test_journal_fails_to_promote_gross_to_net_and_excludes_live_mirror(tmp_path):
    path = tmp_path / "history.jsonl"
    records = [
        _event(event="paper_trade_open", direction=None, strategy={"direction": "BULLISH"}),
        _event(execution_mode="live_mirror"),
        _event(net_pnl=999),  # Gross-only journal may not provide evidence for claimed net.
    ]
    original = ("\n".join(json.dumps(e) for e in records) + "\n{bad pending tail").encode()
    path.write_bytes(original)
    lab = bot.BotLab(tmp_path)
    lab.run_demo()

    result = lab.set_journal(str(path))
    assert result["mode"] == "paper_journal"
    assert result["status"] == "journal_ready"
    assert "Skipped 1" in result["message"]
    assert [row["side"] for row in result["rows"]] == ["SELL", "BUY"]
    assert [row["net"] for row in result["rows"]] == [None, None]
    assert "+1.25 points" in result["rows"][0]["detail"]
    assert path.read_bytes() == original

    with path.open("ab") as fh:
        fh.write(b"\n" + json.dumps(_event(symbol="USDJPY")).encode() + b"\n")
    assert lab.snapshot()["rows"][0]["symbol"] == "USDJPY"


def test_default_journal_uses_only_bounded_tail_rows(tmp_path, monkeypatch):
    monkeypatch.setattr(bot, "_TAIL_BYTES", 650)
    monkeypatch.setattr(bot, "_MAX_ROWS", 2)
    path = tmp_path / "paper_trades.paper_only.jsonl"
    with path.open("w") as fh:
        fh.write(json.dumps(_event(symbol="old" * 900)) + "\n")
        for i in range(10):
            fh.write(json.dumps(_event(symbol=f"instrument-{i}")) + "\n")
    rows = bot.BotLab(tmp_path).snapshot()["rows"]
    assert [row["symbol"] for row in rows] == ["instrument-9", "instrument-8"]


def test_invalid_missing_and_directory_selections_are_unavailable(tmp_path):
    lab = bot.BotLab(tmp_path)
    assert lab.set_journal(str(tmp_path / "missing.jsonl"))["status"] == "journal_unavailable"
    assert lab.set_journal(str(tmp_path / "not-a-journal.txt"))["status"] == "journal_unavailable"
    directory = tmp_path / "folder.jsonl"
    directory.mkdir()
    assert lab.set_journal(str(directory))["status"] == "journal_unavailable"
    assert lab.set_journal(r"\\remote\file.jsonl")["status"] == "journal_unavailable"


def test_invalid_rows_do_not_prevent_journal_view(tmp_path):
    path = tmp_path / "data.jsonl"
    path.write_bytes(b"\xff\nnull\n42\n[]\n" + json.dumps(_event(symbol="\x00XAUUSD")).encode())
    result = bot.BotLab(tmp_path).set_journal(str(path))
    assert result["rows"][0]["symbol"] == "XAUUSD"
    assert "Skipped 1" in result["message"]
