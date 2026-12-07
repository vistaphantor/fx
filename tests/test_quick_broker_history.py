from datetime import datetime, timedelta, timezone
from types import SimpleNamespace as Row

import pytest

from src.mt4_bridge import Mt4BridgeModule
from src.quick_broker_history import read_closed_positions
from src.quick_scalp_loop import (
    QuickShadowEdge,
    closed_quick_pnl_today,
    closed_quick_trade_count_today,
    resolve_quick_history_edge,
    should_block_for_unproven_edge,
)

NOW = datetime(2026, 12, 7, 12, tzinfo=timezone.utc)
SYMBOL = "XAUUSD"


def deal(position_id, kind, entry, comment, volume, *, profit=0, commission=0, swap=0, fee=0, offset=0):
    return Row(
        position_id=position_id,
        type=kind,
        entry=entry,
        symbol=SYMBOL,
        comment=comment,
        time=int((NOW - timedelta(minutes=offset)).timestamp()),
        volume=volume,
        profit=profit,
        commission=commission,
        swap=swap,
        fee=fee,
    )


def test_native_round_trip_groups_partial_closes_and_adds_signed_entry_exit_costs():
    rows = [
        deal(11, 1, 1, "[tp]", .01, profit=1, fee=-.1),
        deal(11, 0, 0, "quick-scalp", .02, commission=-.2, offset=100),
        deal(11, 1, 1, "manual", .01, profit=1, swap=-.4, commission=-.3, offset=1),
        deal(22, 0, 0, "manual", .01, offset=200),
        deal(22, 1, 1, "[tp]", .01, profit=999, offset=3),
        deal(33, 0, 0, "quick-scalp", .02, offset=30),
        deal(33, 1, 1, "[tp]", .01, profit=999, offset=3),
    ]
    broker = Row(history_deals_get=lambda *_: rows)
    assert closed_quick_pnl_today(broker, SYMBOL, NOW) == pytest.approx(1)
    assert closed_quick_trade_count_today(broker, SYMBOL, NOW) == 1


def test_native_position_lookup_recovers_pre_window_entry_cost():
    opening = deal(11, 0, 0, "quick-scalp", .01, commission=-.7, offset=200_000)
    closing = deal(11, 1, 1, "[tp]", .01, profit=.3)
    broker = Row(history_deals_get=lambda *args, position=None: [opening, closing] if position == 11 else [closing])
    assert closed_quick_pnl_today(broker, SYMBOL, NOW) == pytest.approx(-.4)


def test_native_does_not_ignore_unallocated_account_commission():
    charge = deal(0, 7, 0, "", 0, profit=-2.0)
    charge.symbol = ""
    rows = [
        deal(11, 0, 0, "quick-scalp", .01, offset=100),
        deal(11, 1, 1, "[tp]", .01, profit=1.0),
        charge,
    ]
    broker = Row(history_deals_get=lambda *_: rows)
    assert closed_quick_pnl_today(broker, SYMBOL, NOW) is None


def test_native_refuses_netting_position_shared_with_another_strategy():
    rows = [
        deal(11, 0, 0, "quick-scalp", .01, offset=100),
        deal(11, 0, 0, "manual", .01, offset=99),
        deal(11, 1, 1, "[tp]", .02, profit=100),
    ]
    broker = Row(history_deals_get=lambda *_: rows)
    assert closed_quick_pnl_today(broker, SYMBOL, NOW) is None


@pytest.mark.parametrize("broker", [Row(), Row(history_deals_get=lambda *_: None)])
def test_unknown_history_does_not_print_zero_or_let_shadow_prove_edge(broker):
    edge = resolve_quick_history_edge(broker, SYMBOL)
    assert edge.allowed is False
    assert edge.net_profit is None
    assert closed_quick_pnl_today(broker, SYMBOL, NOW) is None
    assert closed_quick_trade_count_today(broker, SYMBOL, NOW) is None
    assert should_block_for_unproven_edge(edge, QuickShadowEdge(True, "shadow", 90, 1, 12, 0, 12, 0))


def test_mt4_gross_win_can_be_real_net_loss():
    rows = [
        Row(symbol=SYMBOL, comment="quick-scalp", close_time="2026.12.07 08:24:00", profit=.10, commission=-.12, swap=0)
        for _ in range(30)
    ]
    broker = Row(history_get=lambda: rows)
    edge = resolve_quick_history_edge(broker, SYMBOL)
    assert edge.net_profit == pytest.approx(-.60)
    assert not edge.allowed


def test_mt4_versioned_snapshot_reads_signed_costs_uses_broker_day_and_rejects_partial_file(tmp_path):
    (tmp_path / "fx_bridge_heartbeat.csv").write_text("ignored,123,100,100,100,true\n")
    snapshot = tmp_path / "fx_bridge_history_v2.csv"
    rows = "1,XAUUSD,0.01,0,10,11,9,12,0.10,2026.12.07 23:50:00,2026.12.08 00:05:00,quick-scalp,0,-0.12,0\n"
    snapshot.write_text("FX_HISTORY_V2,123,2026.12.08,1\n" + rows + "FX_HISTORY_END\n")
    bridge = Mt4BridgeModule(tmp_path)
    assert closed_quick_pnl_today(bridge, SYMBOL, NOW) == pytest.approx(-.02)
    snapshot.write_text("FX_HISTORY_V2,123,2026.12.08,1\n" + rows)
    assert read_closed_positions(bridge, SYMBOL, "quick-scalp", NOW) is None


def test_mt4_old_bridge_file_cannot_be_treated_as_zero_profits(tmp_path):
    (tmp_path / "fx_bridge_history.csv").write_text("")
    assert closed_quick_pnl_today(Mt4BridgeModule(tmp_path), SYMBOL, NOW) is None
