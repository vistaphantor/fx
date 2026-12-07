from datetime import datetime, timezone

import pytest

import backtest_quick as quick


@pytest.mark.parametrize("tp_hit", [False, True])
def test_proxy_debits_spread_and_declared_fees_on_all_closes(monkeypatch, tp_hit):
    monkeypatch.setattr(quick, "WARMUP", 1)
    monkeypatch.setattr(quick, "_tick_dir", lambda *_: quick.Dir.BUY)
    monkeypatch.setattr(quick, "_fib_zone", lambda *_: (quick.Dir.BUY, "test"))
    monkeypatch.setattr(quick, "_fib_allows", lambda *_: True)
    monkeypatch.setattr(quick, "_rsi", lambda *_: 50)
    monkeypatch.setattr(quick, "_sar", lambda *_: 90)
    monkeypatch.setattr(quick, "_atr", lambda *_: 1.0)
    now = datetime(2026, 8, 13, tzinfo=timezone.utc)
    candles = [
        quick.Candle(now, 100, 100.1, 99.9, 100.05, 1),
        quick.Candle(now, 100, 100.1, 99.9, 100.05, 1),
        quick.Candle(now, 100, 100.1, 99.9, 100.05, 1),
    ]
    if tp_hit:
        candles.append(quick.Candle(now, 100, 104, 99.9, 103, 1))
        monkeypatch.setattr(quick, "_tick_dir", lambda window, *_: quick.Dir.BUY if len(window) == 2 else None)
    params = quick.Params(1, 3, 3, 0, 0, 1, 10)
    result = quick.simulate(candles, params, roundtrip_fees_usd=0.4)
    assert result["trades"] == 1
    assert result["net_pnl"] == pytest.approx(29.4 if tp_hit else -0.1)
    assert result["max_dd"] == pytest.approx(0 if tp_hit else 0.1)
    assert result["evidence"] == "in_sample_futures_proxy"
