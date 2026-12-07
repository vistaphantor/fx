import json
import os
import time
from dataclasses import replace
from types import SimpleNamespace

import pytest

import quick
import run
from tests.test_quick import _settings


@pytest.fixture
def startup(monkeypatch):
    for module in (run, quick):
        for hook in ("ensure_requirements_satisfied", "configure_logging", "set_keep_awake", "start_dashboard"):
            monkeypatch.setattr(module, hook, lambda: None)
        monkeypatch.setattr(module, "supports_local_terminal_launch", lambda: False)
        monkeypatch.setattr(module, "Mt5Session", lambda **kwargs: pytest.fail("MT5 session shouldn't launch"))

    def _missing():
        raise RuntimeError("No native MT5")

    def _no_windows(*args, **kwargs):
        pytest.fail("No Windows terminal launch/installation on Linux")

    monkeypatch.setattr(run, "create_mt5_module", _missing)
    monkeypatch.setattr(quick, "create_mt5_module", _missing)
    monkeypatch.setattr(run, "Mt4FallbackSession", _no_windows)
    monkeypatch.setattr(run, "install_mt4_bridge_ea", _no_windows)
    monkeypatch.setattr(run, "start_ngrok", lambda: None)
    monkeypatch.setattr(quick, "clear_dashboard_state", lambda: None)
    monkeypatch.setattr("sys.argv", ["run.py"])


def _bridge_fixture(tmp_path, *, login=123456, allowed=True, age=0):
    data_dir = tmp_path / "Terminal" / "ID"
    (data_dir / "MQL4").mkdir(parents=True)
    common = data_dir.parent / "Common" / "Files"
    common.mkdir(parents=True)
    heartbeat = common / "fx_bridge_heartbeat.csv"
    heartbeat.write_text(f"2026-12-07 10:00:00,{login},100,101,95,{int(allowed)}\n")
    mt = time.time() - age
    os.utime(heartbeat, (mt, mt))
    return replace(_settings(), mt4_fallback_enabled=True, mt4_data_path=str(data_dir))


@pytest.mark.parametrize("module", [run, quick])
def test_configured_existing_bridge_is_selected_after_import_failure(tmp_path, monkeypatch, startup, module):
    settings = _bridge_fixture(tmp_path)
    monkeypatch.setattr(module, "load_settings", lambda: settings)
    calls = []
    monkeypatch.setattr(module, "TradeExecutor", lambda adapter: ("executor", adapter))
    loop = "run_live_signal_loop" if module is run else "run_quick_scalp_loop"
    monkeypatch.setattr(module, loop, lambda **kwargs: calls.append(kwargs))

    assert module.main() == 0
    [kwargs] = calls
    assert kwargs["executor"] == ("executor", kwargs["mt5_module"])
    assert kwargs["mt5_module"].account_info().login == 123456


def test_quick_prefers_configured_mt4_without_attempting_mt5_import(tmp_path, monkeypatch, startup):
    settings = replace(_bridge_fixture(tmp_path), quick_prefer_mt4=True)
    monkeypatch.setattr(quick, "load_settings", lambda: settings)

    def _unexpected():
        pytest.fail("Native MT5 should not be touched in preferred MT4 mode")

    monkeypatch.setattr(quick, "create_mt5_module", _unexpected)
    monkeypatch.setattr(quick, "TradeExecutor", lambda adapter: SimpleNamespace())
    calls = []
    monkeypatch.setattr(quick, "run_quick_scalp_loop", lambda **kwargs: calls.append(kwargs))

    assert quick.main() == 0
    assert len(calls) == 1


@pytest.mark.parametrize("kwargs", [{"login": 333}, {"allowed": False}, {"age": 50}, {"age": -60}])
def test_linux_bridge_rejects_unverified_heartbeat(tmp_path, startup, kwargs):
    settings = _bridge_fixture(tmp_path, **kwargs)
    assert run.launch_mt4_fallback(settings) is None


@pytest.mark.parametrize("module", [run, quick])
def test_configured_but_missing_bridge_exits_without_starting_dashboard(monkeypatch, startup, module):
    settings = replace(_settings(), mt4_fallback_enabled=True, mt4_data_path="")
    monkeypatch.setattr(module, "load_settings", lambda: settings)
    calls = []
    monkeypatch.setattr(module, "start_dashboard", lambda: calls.append("dashboard"))
    monkeypatch.setattr(module, "TradeExecutor", lambda _adapter: calls.append("executor"))

    assert module.main() == run.BROKER_NOT_READY_EXIT
    assert calls == []


def test_explicit_dashboard_only_standby_is_not_broker_ready(tmp_path, monkeypatch, startup):
    state_path = tmp_path / "bot_state.json"
    monkeypatch.setattr("src.quick_scalp_loop.BOT_STATE_FILE", str(state_path))
    events = []
    monkeypatch.setattr(quick, "load_settings", _settings)
    monkeypatch.setattr(quick, "build_code_watcher", lambda: SimpleNamespace(has_changes=lambda: True))
    monkeypatch.setattr(quick, "restart_process", lambda: events.append("reload"))
    monkeypatch.setattr(quick, "start_dashboard", lambda: events.append("dashboard"))
    monkeypatch.setattr(quick, "TradeExecutor", lambda _adapter: pytest.fail("No trading in standby"))

    assert quick.main() == 0
    assert events == ["dashboard", "reload"]
    state = json.loads(state_path.read_text())
    assert state["status"] == "linux_standby"
    assert state["broker_ready"] is False
    assert state["trading_active"] is False


def test_paper_only_cli_routes_to_non_mutating_strategy_loop(tmp_path, monkeypatch, startup):
    settings = replace(_bridge_fixture(tmp_path, allowed=False), tradingview_webhook_enabled=True)
    monkeypatch.setattr(run, "supports_local_terminal_launch", lambda: True)
    monkeypatch.setattr("sys.argv", ["run.py", "--paper-only"])
    monkeypatch.setattr(run, "load_settings", lambda: settings)
    for hook in ("TradeExecutor", "start_dashboard", "start_ngrok", "start_tradingview_webhook_server"):
        monkeypatch.setattr(run, hook, lambda *args, _hook=hook, **kwargs: pytest.fail(f"No {_hook} in paper-only mode"))
    calls = []
    monkeypatch.setattr(run, "run_live_signal_loop", lambda **kwargs: calls.append(kwargs))

    assert run.main() == 0
    [kwargs] = calls
    assert kwargs["paper_only"] is True
    assert kwargs["executor"] is None
    assert kwargs["tradingview_alert_store"] is None


def test_backtest_and_paper_only_are_mutually_exclusive(monkeypatch, startup):
    monkeypatch.setattr("sys.argv", ["run.py", "--backtest", "--paper-only"])
    with pytest.raises(SystemExit) as exc:
        run.main()
    assert exc.value.code == 2
