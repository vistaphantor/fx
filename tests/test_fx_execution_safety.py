from types import SimpleNamespace

import numpy as np
import pytest

from scripts.train_live_market_edge import CANDLE_DIRECTION_TARGET, main as train_candle_research
from src.live_trade_loop import _build_local_edge_model, _reduce_lot
from src.strategy.breakout import BreakoutDirection
from src.strategy.equity_tracker import compute_position_size
from src.strategy.local_edge_model import FEATURE_NAMES, LocalEdgeModel, save_model
from src.trade_executor import TradeExecutor


def test_risk_budget_below_broker_minimum_is_not_rounded_up():
    size = compute_position_size(
        equity=100.0, win_rate=0.6, avg_win=2.0, avg_loss=1.0, omega_t=1.0,
        r_max=0.009, volume_min=0.01, volume_step=0.01, price_per_lot=100.0,
    )
    assert size == 0


def test_downstream_adjustments_never_revive_or_increase_refused_risk():
    assert _reduce_lot(0, 1.4, 1.2) == 0
    assert _reduce_lot(0.01, 0.5) == pytest.approx(0.005)
    assert _reduce_lot(0.01, 1.5) == pytest.approx(0.01)
    assert _reduce_lot(0.01, float("nan")) == 0


@pytest.mark.parametrize("lot", [0.0, 0.005, float("nan")])
def test_executor_rejects_zero_invalid_and_subminimum_lots_without_sending(lot):
    attempted = []
    broker = SimpleNamespace(
        symbol_select=lambda *_: True,
        symbol_info=lambda _symbol: SimpleNamespace(volume_min=0.01, volume_max=1.0, volume_step=0.01),
        symbol_info_tick=lambda _symbol: SimpleNamespace(ask=2000.2, bid=2000.0),
        order_send=lambda order: attempted.append(order),
    )
    with pytest.raises(RuntimeError, match="Risk lot below broker minimum"):
        TradeExecutor(broker).open_strategy_trade(
            "XAUUSD", BreakoutDirection.BULLISH, lot, 1999.0, 2002.0, "strategy-live"
        )
    assert attempted == []


@pytest.mark.parametrize(
    ("target_kind", "eligible"),
    [(CANDLE_DIRECTION_TARGET, False), ("unverified_legacy", False), ("broker_net_trade_outcome_v1", True)],
)
def test_live_gate_only_loads_explicit_net_outcome_targets(tmp_path, target_kind, eligible):
    size = len(FEATURE_NAMES)
    weights = {"w1": np.zeros((size, 1)), "b1": np.zeros(1), "w2": np.zeros((1, 1)), "b2": np.zeros(1)}
    candidate = tmp_path / "market_model.npz"
    save_model(LocalEdgeModel(weights, np.zeros(size), np.ones(size), target_kind=target_kind), candidate)
    logs = []
    settings = SimpleNamespace(local_edge_enabled=True, local_edge_model_path=candidate)
    assert (_build_local_edge_model(settings, logs.append) is not None) == eligible


def test_candle_research_cannot_promote_or_overwrite_live_artifact(tmp_path):
    live = tmp_path / "live.npz"
    live.write_bytes(b"keep")
    for args in (["--promote"], ["--candidate-model", str(live), "--live-model", str(live)]):
        with pytest.raises(SystemExit) as failure:
            train_candle_research(args)
        assert failure.value.code == 2
    assert live.read_bytes() == b"keep"


def test_paper_only_has_no_broker_mutations_or_live_artifact_writes(tmp_path, monkeypatch):
    import json
    from datetime import datetime, timezone
    from src.live_trade_loop import run_live_signal_loop
    from src.strategy.decision_tree import TopDownTradePlan

    def forbidden(*_args, **_kwargs):
        pytest.fail("Paper-only tried to touch a live tool or artifact")

    monkeypatch.chdir(tmp_path)
    (tmp_path / "panic.signal").touch()
    candle = SimpleNamespace(timestamp=datetime(2026, 8, 13, tzinfo=timezone.utc), close=2350.)
    monkeypatch.setattr(
        "src.live_trade_loop.build_live_strategy_input",
        lambda *_: SimpleNamespace(symbol="XAUUSD", d1_candles=[], h4_candles=[],
                                   h1_candles=[], m30_candles=[], m15_candles=[candle]),
    )
    monkeypatch.setattr(
        "src.live_trade_loop.evaluate_top_down_decision_tree",
        lambda **_: TopDownTradePlan(True, BreakoutDirection.BULLISH, 2350., 2345., 2365.,
                                      2360., "plan", {}),
    )
    monkeypatch.setattr("src.live_trade_loop._assess_live_execution", lambda **_: SimpleNamespace(
        is_tradeable=True, recommended_lot_multiplier=1.0,
    ))
    monkeypatch.setattr("src.live_trade_loop.save_training_snapshot", forbidden)
    monkeypatch.setattr("src.live_trade_loop.save_bot_state", forbidden)
    executor = SimpleNamespace(
        list_bot_positions=forbidden, open_strategy_trade=forbidden,
        close_position=forbidden, update_position_stop_loss=forbidden,
    )
    live_journal = tmp_path / "paper_trades.jsonl"
    run_live_signal_loop(
        mt5_module=SimpleNamespace(order_send=forbidden), executor=executor,
        symbol="XAUUSD", lot=0.01, risk_buffer=0.05, max_candles_since_breakout=3,
        poll_seconds=1, max_loops=2, sleep_fn=lambda *_: None, log_fn=lambda *_: None,
        paper_only=True, settings=SimpleNamespace(
            fusion_enabled=False, paper_trade_enabled=False, paper_trade_log_path=live_journal,
        ),
    )
    assert (tmp_path / "panic.signal").exists()
    assert not live_journal.exists()
    isolated = tmp_path / "paper_trades.paper_only.jsonl"
    rows = [json.loads(line) for line in isolated.read_text().splitlines()]
    assert len(rows) == 1
    assert rows[0]["execution_mode"] == "paper_only"
    assert rows[0]["economics"] == "gross_price_proxy"
