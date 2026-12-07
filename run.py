import argparse
import logging
import os
from pathlib import Path
import sys
import ctypes
from dataclasses import is_dataclass, replace

from src.requirements_check import ensure_requirements_satisfied


RELOAD_REQUESTED = "reload_requested"


def load_settings():
    from src.config import load_settings as load_app_settings

    return load_app_settings()


def create_mt5_module():
    try:
        import MetaTrader5 as mt5
    except ImportError as exc:
        raise RuntimeError(
            "MetaTrader5 Python package is only available on Windows; "
            "use an explicitly configured compatible MT4 file bridge or run Quick in dashboard-only standby."
        ) from exc

    return mt5


def run_live_signal_loop(**kwargs):
    from src.live_trade_loop import run_live_signal_loop as run_app_live_signal_loop

    return run_app_live_signal_loop(**kwargs)


def Mt5Session(*args, **kwargs):
    from src.mt5_client import Mt5Session as AppMt5Session

    return AppMt5Session(*args, **kwargs)


def Mt4FallbackSession(*args, **kwargs):
    from src.mt5_client import Mt4FallbackSession as AppMt4FallbackSession

    return AppMt4FallbackSession(*args, **kwargs)


def install_mt4_bridge_ea(*args, **kwargs):
    from src.mt4_bridge import install_bridge_ea

    return install_bridge_ea(*args, **kwargs)


def mt4_bridge_client(*args, **kwargs):
    from src.mt4_bridge import Mt4FileBridgeClient

    return Mt4FileBridgeClient(*args, **kwargs)


def mt4_bridge_module(*args, **kwargs):
    from src.mt4_bridge import Mt4BridgeModule

    return Mt4BridgeModule(*args, **kwargs)


def TradeExecutor(*args, **kwargs):
    from src.trade_executor import TradeExecutor as AppTradeExecutor

    return AppTradeExecutor(*args, **kwargs)


def TradingViewAlertStore(*args, **kwargs):
    from src.tradingview import TradingViewAlertStore as AppTradingViewAlertStore

    return AppTradingViewAlertStore(*args, **kwargs)


def start_tradingview_webhook_server(**kwargs):
    from src.tradingview import start_tradingview_webhook_server as start_app_tradingview_webhook_server

    return start_app_tradingview_webhook_server(**kwargs)


import threading
import subprocess
import sys
import time

NGROK_DOMAIN = "heftiness-handler-vocalize.ngrok-free.app"
NGROK_LOCAL_PORT = 8000


def start_dashboard():
    """Start the dashboard server in a separate process."""
    def run_server():
        app_dir = Path(__file__).resolve().parent
        subprocess.Popen(
            [sys.executable, str(app_dir / "dashboard_server.py")],
            cwd=str(app_dir),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    
    thread = threading.Thread(target=run_server, daemon=True)
    thread.start()
    logging.info("DASHBOARD START REQUESTED at http://localhost:%s", NGROK_LOCAL_PORT)


def start_ngrok():
    """Start ngrok tunnel pointing to the dashboard server using the fixed free domain."""
    def run_tunnel():
        try:
            cmd = [
                "ngrok", "http",
                f"--domain={NGROK_DOMAIN}",
                str(NGROK_LOCAL_PORT),
                "--log=stdout",
            ]
            proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
            )
            # Stream first few lines so startup errors are visible
            for i, line in enumerate(proc.stdout):
                if i < 10:
                    logging.info("[ngrok] %s", line.rstrip())
        except FileNotFoundError:
            logging.warning(
                "ngrok not found — GoCharting webhooks will NOT reach this bot. "
                "Install ngrok and ensure it is on PATH."
            )
        except Exception as exc:
            logging.warning("ngrok tunnel failed to start: %s", exc)

    # Small delay so the dashboard server is ready before ngrok connects
    time.sleep(1.5)
    thread = threading.Thread(target=run_tunnel, daemon=True)
    thread.start()
    logging.info(
        "NGROK TUNNEL STARTING → https://%s  (orderflow webhook: https://%s/api/orderflow)",
        NGROK_DOMAIN,
        NGROK_DOMAIN,
    )


def configure_logging() -> None:
    logging.basicConfig(level=logging.DEBUG, format="%(asctime)s %(levelname)s %(message)s")


class CodeWatcher:
    def __init__(self, project_root: str | Path):
        self.project_root = Path(project_root)
        self._snapshot = self._build_snapshot()

    def has_changes(self) -> bool:
        current_snapshot = self._build_snapshot()
        if current_snapshot != self._snapshot:
            self._snapshot = current_snapshot
            return True
        return False

    def _build_snapshot(self) -> dict[str, int]:
        snapshot = {}
        for path in self.project_root.rglob("*.py"):
            if any(part == "__pycache__" for part in path.parts):
                continue
            if path.is_file():
                snapshot[str(path.resolve())] = path.stat().st_mtime_ns
        return snapshot


def build_code_watcher(project_root: str | Path | None = None) -> CodeWatcher:
    root = Path(project_root) if project_root is not None else Path(__file__).resolve().parent
    return CodeWatcher(root)


def restart_process() -> None:
    os.execv(sys.executable, [sys.executable, *sys.argv])


def set_keep_awake():
    """Prevents Windows from entering sleep mode while the bot is running."""
    if os.name == 'nt':
        # ES_CONTINUOUS | ES_SYSTEM_REQUIRED | ES_AWAYMODE_REQUIRED
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001 | 0x00000040)
        logging.info("SYSTEM STAY-AWAKE ACTIVE (Windows Power Management Override)")


def force_standard_settings(settings):
    if is_dataclass(settings):
        return replace(settings, quick_scalp_enabled=False)
    setattr(settings, "quick_scalp_enabled", False)
    return settings


BROKER_NOT_READY_EXIT = 2


def supports_local_terminal_launch() -> bool:
    """The local MT4 launcher starts a Windows executable."""
    return os.name == "nt"


def _verified_mt4_account(bridge, expected_login, *, require_trade_permission: bool = True) -> bool:
    try:
        account = bridge.account_info()
        if account is None or int(account.login) != int(expected_login):
            logging.error("MT4 bridge is unavailable: heartbeat account does not match the configured account")
            return False
    except (AttributeError, OSError, TypeError, ValueError):
        logging.error("MT4 bridge is unavailable: account heartbeat could not be read")
        return False
    if require_trade_permission and getattr(account, "trade_allowed", None) is not True:
        logging.error("MT4 bridge is unavailable: terminal trading permission is not confirmed")
        return False
    return True


def _attach_external_mt4_bridge(settings, *, read_only: bool = False):
    """Attach to an explicitly configured, already running MT4 file bridge."""
    data_path = getattr(settings, "mt4_data_path", "")
    if not data_path:
        logging.error("MT4 bridge is unavailable: set MT4_DATA_PATH to the running terminal's data directory")
        return None
    expected_login = getattr(settings, "mt4_login", None) or getattr(settings, "hfm_login", None)
    try:
        data_dir = Path(data_path).expanduser().resolve()
        common_files_dir = data_dir.parent / "Common" / "Files"
        if not (data_dir / "MQL4").is_dir() or not common_files_dir.is_dir():
            logging.error("MT4 bridge is unavailable: terminal data or sibling Common/Files is missing")
            return None
        client = mt4_bridge_client(common_files_dir)
        # Refuse future/stale timestamps, including incorrectly mounted copies.
        if not expected_login or not client.is_alive(max_age_seconds=10.0):
            logging.error("MT4 bridge is unavailable: configured account or fresh heartbeat is missing")
            return None
        if client.heartbeat_file.stat().st_mtime > time.time() + 1.0:
            logging.error("MT4 bridge is unavailable: heartbeat timestamp is in the future")
            return None
        bridge = mt4_bridge_module(common_files_dir)
    except (OSError, RuntimeError):
        logging.error("MT4 bridge is unavailable: configured path or heartbeat could not be read")
        return None
    if not _verified_mt4_account(bridge, expected_login, require_trade_permission=not read_only):
        return None
    logging.info("BROKER %s CONNECTOR READY: existing MT4 file bridge", "DATA" if read_only else "ORDER")
    return bridge


def launch_mt4_fallback(settings, *, read_only: bool = False):
    if not getattr(settings, "mt4_fallback_enabled", False):
        return None
    if read_only or not supports_local_terminal_launch():
        return _attach_external_mt4_bridge(settings, read_only=read_only)
    mt4_login = getattr(settings, "mt4_login", None) or getattr(settings, "hfm_login")
    mt4_password = getattr(settings, "mt4_password", "") or getattr(settings, "hfm_password")
    mt4_server = getattr(settings, "mt4_server", "") or getattr(settings, "hfm_server")
    mt4_path = getattr(settings, "mt4_terminal_path", "")
    if not mt4_path:
        logging.error("MT4 fallback is enabled but MT4_TERMINAL_PATH is not set")
        return None

    common_files_dir = None
    try:
        install = install_mt4_bridge_ea(
            Path(__file__).resolve().parent,
            getattr(settings, "mt4_data_path", ""),
        )
        common_files_dir = install.common_files_dir
        logging.warning("Installed MT4 bridge EA: %s", install.destination)
        logging.warning("MT4 bridge shared files folder: %s", install.common_files_dir)
    except Exception as exc:
        logging.warning("Could not install MT4 bridge EA automatically: %s", exc)

    logging.warning("MT5 terminal is not available; launching MT4 fallback terminal")
    session = Mt4FallbackSession(
        terminal_path=mt4_path,
        startup_wait_seconds=settings.mt5_startup_wait_seconds,
    )
    session.launch_terminal(
        login=mt4_login,
        password=mt4_password,
        server=mt4_server,
        symbol=getattr(settings, "mt4_chart_symbol", getattr(settings, "trading_symbol", "")),
        period=getattr(settings, "mt4_chart_period", "M1"),
        expert="FxPythonBridge",
    )
    if common_files_dir is not None:
        client = mt4_bridge_client(common_files_dir)
        for _ in range(max(1, int(settings.mt5_startup_wait_seconds))):
            if client.is_alive(max_age_seconds=10.0):
                bridge = mt4_bridge_module(common_files_dir)
                if _verified_mt4_account(bridge, mt4_login):
                    logging.info("BROKER CONNECTOR READY: launched MT4 file bridge")
                    return bridge
            time.sleep(1)
        logging.warning("MT4 launched and FxPythonBridge auto-attach was requested, but no bridge heartbeat was detected")
    else:
        logging.warning("MT4 launched with configured account details and requested FxPythonBridge auto-attach")
    return None


def run_backtest_mode(mt5, settings, days, starting_equity=10000.0):
    """Run a high-fidelity backtest with Session Gating, DXY Correlation, and Trailing Stop."""
    symbol = settings.trading_symbol
    logging.info(
        "STARTING ADVANCED MACRO BACKTEST: symbol=%s days=%s starting_equity=%.2f",
        symbol,
        days,
        starting_equity,
    )
    
    from src.market_data import fetch_candles, Candle
    from src.strategy.m5_engine import M5SignalEngine
    from src.strategy.m15_engine import M15SignalEngine
    from src.strategy.context_engine import ContextEngine
    from src.strategy.session_engine import SessionEngine
    from src.strategy.quant_engine import evaluate_master_equation, QuantParams
    from src.strategy.features import FeatureExtractor
    import math
    from dataclasses import dataclass
    from datetime import datetime, timezone

    def aggregate_candles(m1_candles, factor, label):
        aggregated = []
        for i in range(0, len(m1_candles), factor):
            chunk = m1_candles[i:i + factor]
            if not chunk: continue
            aggregated.append(Candle(
                timestamp=chunk[0].timestamp,
                open=chunk[0].open,
                high=max(c.high for c in chunk),
                low=min(c.low for c in chunk),
                close=chunk[-1].close,
                volume=sum(c.volume for c in chunk),
                timeframe=label
            ))
        return aggregated

    @dataclass
    class Trade:
        direction: str
        entry: float
        sl: float
        tp: float
        omega: float
        peak_price: float

    count = int(days * 1440) + 100
    logging.info("Fetching %s M1 candles for %s and USDIndex...", count, symbol)
    try:
        candles = fetch_candles(mt5, symbol, "TIMEFRAME_M1", count)
    except Exception as e:
        logging.error("Failed to fetch backtest data for %s: %s", symbol, e)
        return
    try:
        dxy_candles = fetch_candles(mt5, "USDIndex", "TIMEFRAME_M1", count)
    except Exception as e:
        logging.warning("USDIndex backtest data unavailable; continuing with neutral DXY trend: %s", e)
        dxy_candles = candles

    m5_eng = M5SignalEngine()
    m15_eng = M15SignalEngine()
    ctx_eng = ContextEngine()
    session_eng = SessionEngine()
    feat_ext = FeatureExtractor(window=20)
    quant_params = QuantParams()
    
    closed_pnls = []
    active_trade = None
    start_idx = min(4320, max(300, len(candles) // 3))
    
    if len(candles) <= start_idx + 1:
        logging.error("Not enough history for backtest: candles=%s warmup=%s", len(candles), start_idx)
        return
    # Sync DXY and Gold by timestamp
    dxy_map = {c.timestamp: c.close for c in dxy_candles}

    for i in range(start_idx, len(candles) - 1):
        if i % 1000 == 0:
            logging.info("Backtest Progress: %d / %d", i, len(candles))
            
        curr = candles[i]
        nxt = candles[i+1]
        
        if active_trade:
            trail_dist = 1.0 
            if active_trade.direction == "BUY":
                if curr.high > active_trade.peak_price:
                    active_trade.peak_price = curr.high
                    active_trade.sl = max(active_trade.sl, active_trade.peak_price - trail_dist)
                if nxt.low <= active_trade.sl:
                    closed_pnls.append(active_trade.sl - active_trade.entry)
                    active_trade = None
                elif nxt.high >= active_trade.tp:
                    closed_pnls.append(active_trade.tp - active_trade.entry)
                    active_trade = None
            else:
                if curr.low < active_trade.peak_price:
                    active_trade.peak_price = curr.low
                    active_trade.sl = min(active_trade.sl, active_trade.peak_price + trail_dist)
                if nxt.high >= active_trade.sl:
                    closed_pnls.append(active_trade.entry - active_trade.sl)
                    active_trade = None
                elif nxt.low <= active_trade.tp:
                    closed_pnls.append(active_trade.entry - active_trade.tp)
                    active_trade = None
        
        if active_trade: continue
        
        m5_c = aggregate_candles(candles[max(0, i-300):i+1], 5, "M5")
        m15_c = aggregate_candles(candles[max(0, i-900):i+1], 15, "M15")
        m30_c = aggregate_candles(candles[max(0, i-1800):i+1], 30, "M30")
        h1_c = aggregate_candles(candles[max(0, i-3600):i+1], 60, "H1")
        d1_c = aggregate_candles(candles[max(0, i-4320):i+1], 1440, "D1")
        
        # Safe Context padding to prevent ValueError on short history
        if m5_c:
            if len(m5_c) < 50: m5_c = [m5_c[0]] * (50 - len(m5_c)) + m5_c
        if m15_c:
            if len(m15_c) < 50: m15_c = [m15_c[0]] * (50 - len(m15_c)) + m15_c
        if m30_c:
            if len(m30_c) < 6: m30_c = [m30_c[0]] * (6 - len(m30_c)) + m30_c
        if h1_c:
            if len(h1_c) < 6: h1_c = [h1_c[0]] * (6 - len(h1_c)) + h1_c
        if d1_c:
            if len(d1_c) < 2: d1_c = [d1_c[0]] * (2 - len(d1_c)) + d1_c
        
        m5_s = m5_eng.compute(m5_c)
        m15_s = m15_eng.compute(m15_c)
        ctx_s = ctx_eng.compute(h1_c, m30_c, d1_c)
        
        if not (m5_s and m15_s and ctx_s): continue

        # Session Score
        dt = curr.timestamp
        s_score = session_eng.compute_session_score(dt)

        # DXY Trend (M15 equivalent)
        dxy_trend = 0.0
        try:
            dxy_now = dxy_map.get(curr.timestamp, dxy_candles[i].close)
            dxy_prev = dxy_map.get(candles[i-15].timestamp, dxy_candles[i-15].close)
            dxy_trend = (dxy_now - dxy_prev) / dxy_prev * 1000.0
        except Exception: pass

        # Features for Master Equation
        returns = [(candles[j].close - candles[j-1].close)/candles[j-1].close for j in range(i-50, i+1)]
        feat_snap = feat_ext.update(
            momentum_raw=m15_s.composite_score,
            trend_raw=ctx_s.composite_context,
            volume_raw=m5_s.composite_score,
            order_block_raw=0.5,
            volatility_risk_raw=0.5,
            entry_distance_raw=0.0,
            spread_danger_raw=0.0,
            orderflow_raw=0.0,
            m5_score_raw=m5_s.composite_score,
            m15_score_raw=m15_s.composite_score,
            context_score_raw=ctx_s.composite_context,
            expected_return=sum(returns)/len(returns),
            return_std=math.sqrt(sum(r**2 for r in returns)/len(returns)),
            timestamp=curr.timestamp
        )

        decision = evaluate_master_equation(
            features=feat_snap,
            params=quant_params,
            equity=float(starting_equity),
            drawdown_ratio=0.0,
            recent_returns=returns,
            transaction_cost=0.0001,
            session_score=s_score,
            dxy_trend=dxy_trend,
        )

        # High-Fidelity Confluence Gating and Fusion
        m10_c = aggregate_candles(candles[max(0, i-600):i+1], 10, "M10")
        h4_c = aggregate_candles(candles[max(0, i-14400):i+1], 240, "H4")
        if m10_c:
            if len(m10_c) < 15: m10_c = [m10_c[0]] * (15 - len(m10_c)) + m10_c
        if h4_c:
            if len(h4_c) < 6: h4_c = [h4_c[0]] * (6 - len(h4_c)) + h4_c

        from src.strategy.decision_tree import evaluate_top_down_decision_tree
        strategy_result = evaluate_top_down_decision_tree(
            symbol=symbol,
            d1_candles=d1_c,
            h4_candles=h4_c,
            h1_candles=h1_c,
            m30_candles=m30_c,
            m15_candles=m15_c,
            m10_candles=m10_c,
            m5_candles=m5_c,
            risk_buffer=0.05,
            dxy_trend=dxy_trend,
        )

        from src.strategy.decision_fusion import fuse_decision
        fusion_decision = fuse_decision(
            strategy_result=strategy_result,
            quant_decision=decision,
            local_edge_probability=0.65,  # Standard proxy
            settings=settings,
            live_input=False,
        )

        if fusion_decision.action in {"BUY", "SELL"}:
            atr = (max(c.high for c in candles[i-14:i+1]) - min(c.low for c in candles[i-14:i+1])) / 2.0
            if atr <= 0: continue
            entry = nxt.open
            direction = fusion_decision.action
            active_trade = Trade(direction, entry, entry - atr*1.5 if direction=="BUY" else entry+atr*1.5, 
                                 entry + atr*3.0 if direction=="BUY" else entry-atr*3.0, decision.omega_t, entry)

    logging.info("BACKTEST COMPLETE")
    if not closed_pnls:
        logging.info("No trades executed.")
        return
    net = sum(closed_pnls)
    wins = sum(1 for p in closed_pnls if p > 0)
    wr = wins / len(closed_pnls) * 100
    logging.info("RESULTS: Trades=%s NetPnL=%.4f WinRate=%.2f%%", len(closed_pnls), net, wr)


def main() -> int:
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--backtest", action="store_true", help="Run in backtest mode")
    mode.add_argument("--paper-only", action="store_true", help="Read market data and simulate trades without submitting broker orders")
    parser.add_argument("--days", type=int, default=15, help="Number of days to backtest")
    parser.add_argument("--backtest-equity", type=float, default=10000.0, help="Starting account equity for run.py backtest")
    args = parser.parse_args()

    ensure_requirements_satisfied()
    configure_logging()
    set_keep_awake()
    settings = force_standard_settings(load_settings())
    
    def configured_fallback():
        # Do not launch MT4 with automated trading enabled for read-only modes.
        if args.paper_only or args.backtest:
            return launch_mt4_fallback(settings, read_only=True)
        return launch_mt4_fallback(settings)

    session = None
    reload_requested = False
    try:
        try:
            mt5 = create_mt5_module()
        except RuntimeError as exc:
            logging.warning("Native MT5 is unavailable: %s", exc)
            mt5 = configured_fallback()
            if mt5 is None:
                logging.error("BROKER NOT READY: Standard FX will not start")
                return BROKER_NOT_READY_EXIT
        else:
            session = Mt5Session(
                terminal_path=settings.mt5_terminal_path,
                startup_wait_seconds=settings.mt5_startup_wait_seconds,
                mt5_module=mt5,
            )
            logging.info("Launching MT5 terminal")
            try:
                session.launch_terminal()
            except FileNotFoundError:
                mt5 = configured_fallback()
                if mt5 is None:
                    logging.error("BROKER NOT READY: MT5 terminal missing and no MT4 bridge ready")
                    return BROKER_NOT_READY_EXIT
                session.shutdown()
                session = None
            else:
                logging.info("Initializing MT5 and logging into HFM")
                account_info = session.initialize_and_login(
                    login=settings.hfm_login,
                    password=settings.hfm_password,
                    server=settings.hfm_server,
                )
                if account_info is not None:
                    logging.info("Connected account login=%s", getattr(account_info, "login", "unknown"))

        if args.backtest:
            run_backtest_mode(mt5, settings, args.days, starting_equity=args.backtest_equity)
            return 0

        code_watcher = build_code_watcher()
        # Paper-only does not publish a live dashboard snapshot or expose a tunnel.
        if not args.paper_only:
            start_dashboard()
            start_ngrok()
        tradingview_alert_store = None
        tradingview_server = None
        if not args.paper_only and settings.tradingview_webhook_enabled:
            tradingview_alert_store = TradingViewAlertStore(
                max_age_seconds=settings.tradingview_alert_max_age_seconds,
            )
            tradingview_server = start_tradingview_webhook_server(
                host=settings.tradingview_webhook_host,
                port=settings.tradingview_webhook_port,
                expected_secret=settings.tradingview_webhook_secret,
                store=tradingview_alert_store,
                log_fn=logging.info,
            )
            logging.info(
                "TradingView webhook receiver listening on http://%s:%s/tradingview",
                settings.tradingview_webhook_host,
                settings.tradingview_webhook_port,
            )

        logging.info(
            "Starting %s strategy loop for symbol=%s lot=%s",
            "paper-only" if args.paper_only else "broker-order",
            settings.trading_symbol,
            settings.default_trade_lot,
        )
        executor = None if args.paper_only else TradeExecutor(mt5)
        loop_result = run_live_signal_loop(
            mt5_module=mt5,
            executor=executor,
            symbol=settings.trading_symbol,
            lot=settings.default_trade_lot,
            add_on_lot_increment=settings.add_on_lot_increment,
            campaign_max_exposure_pct=settings.campaign_max_exposure_pct,
            risk_buffer=settings.risk_buffer,
            max_candles_since_breakout=settings.max_candles_since_breakout,
            poll_seconds=settings.loop_poll_seconds,
            max_loops=settings.max_live_loops,
            tradingview_alert_store=tradingview_alert_store,
            strategy_profile=settings.strategy_profiles.get(settings.trading_symbol.split(",")[0].strip().upper()) if getattr(settings, "strategy_profiles", None) else None,
            reload_check_fn=code_watcher.has_changes,
            log_fn=logging.info,
            settings=settings,
            paper_only=args.paper_only,
        )
        reload_requested = loop_result == RELOAD_REQUESTED
        return 0
    finally:
        if "tradingview_server" in locals() and tradingview_server is not None:
            tradingview_server.shutdown()
        if session is not None:
            session.shutdown()
        if reload_requested:
            logging.info("RELOADING BOT")
            restart_process()


if __name__ == "__main__":
    raise SystemExit(main())
