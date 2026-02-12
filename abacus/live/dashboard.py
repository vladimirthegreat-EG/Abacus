"""Streamlit dashboard — full trading command center.

All-in-one dashboard:
  - Live price charts with signal overlays
  - Signal generation & scanning from the UI
  - One-click trade execution recording
  - Model training & retraining triggers
  - Portfolio tracking & performance analytics
  - Model health & registry management

Launch:
    python -m streamlit run abacus/live/dashboard.py --server.headless true
"""

from __future__ import annotations

import json
import subprocess
import sys
import threading
from datetime import datetime, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import streamlit as st
import pandas as pd
import numpy as np

# ── Page Config ──────────────────────────────────────────────

st.set_page_config(
    page_title="Abacus Engine",
    page_icon="\U0001f9ee",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Cached Resources ─────────────────────────────────────────


@st.cache_resource
def get_store():
    from abacus.data.store import DataStore
    from config.settings import settings
    return DataStore(db_path=settings.db_path)


@st.cache_resource
def get_registry():
    from abacus.ml.model_registry import ModelRegistry
    return ModelRegistry(get_store())


def get_universe() -> dict:
    p = Path(__file__).resolve().parent.parent.parent / "data" / "symbol_universe.json"
    if p.exists():
        return json.loads(p.read_text())
    return {"markets": {}}


def all_symbols() -> list[str]:
    u = get_universe()
    out = []
    for mkt in u.get("markets", {}).values():
        out.extend(s["ticker"] for s in mkt.get("symbols", []))
    return out


def symbol_name_map() -> dict[str, str]:
    u = get_universe()
    m = {}
    for mkt in u.get("markets", {}).values():
        for s in mkt.get("symbols", []):
            m[s["ticker"]] = s.get("name", s["ticker"])
    return m


# ── DB Helpers ────────────────────────────────────────────────


def load_signals(status=None, limit=200):
    q = "SELECT * FROM live_signals"
    p = []
    if status:
        q += " WHERE status = ?"
        p.append(status)
    q += " ORDER BY time DESC LIMIT ?"
    p.append(limit)
    try:
        return get_store().conn.execute(q, p).fetchdf()
    except Exception:
        return pd.DataFrame()


def load_trades(open_only=False, limit=200):
    q = "SELECT * FROM trade_journal"
    if open_only:
        q += " WHERE exit_price IS NULL"
    q += " ORDER BY entry_time DESC LIMIT ?"
    try:
        return get_store().conn.execute(q, [limit]).fetchdf()
    except Exception:
        return pd.DataFrame()


def load_models(symbol=None):
    q = "SELECT * FROM model_registry"
    p = []
    if symbol:
        q += " WHERE symbol = ?"
        p.append(symbol)
    q += " ORDER BY created_at DESC"
    try:
        return get_store().conn.execute(q, p).fetchdf()
    except Exception:
        return pd.DataFrame()


def fetch_price_data(symbol: str, period: str = "1y") -> pd.DataFrame:
    import yfinance as yf
    ticker = yf.Ticker(symbol)
    df = ticker.history(period=period)
    if df.empty:
        return df
    df.columns = [c.lower() for c in df.columns]
    return df


# ── Sidebar ──────────────────────────────────────────────────

st.sidebar.title("\U0001f9ee Abacus Engine")

page = st.sidebar.radio(
    "Navigate",
    [
        "\U0001f4e1 Signals & Scanner",
        "\U0001f4c8 Live Charts",
        "\U0001f3af Train Models",
        "\U0001f9e0 Trade Optimizer",
        "\U0001f3e5 Model Registry",
        "\U0001f4bc Portfolio",
        "\U0001f4ca Performance",
    ],
)

universe = get_universe()
all_markets = list(universe.get("markets", {}).keys())
selected_market = st.sidebar.selectbox("Market Filter", ["All"] + all_markets)

st.sidebar.divider()
st.sidebar.caption("Abacus Engine v0.1.0")
st.sidebar.caption(f"Session: {datetime.now():%Y-%m-%d %H:%M}")
if st.sidebar.button("\U0001f504 Refresh Data"):
    st.cache_resource.clear()
    st.rerun()


def _render_trade_plan(sig):
    """Render a full trade plan card for a signal."""
    emoji = "\U0001f7e2" if sig.direction == "long" else "\U0001f534"
    color = "green" if sig.direction == "long" else "red"
    names = symbol_name_map()
    name = names.get(sig.symbol, "")

    st.markdown(f"### {emoji} {sig.direction.upper()} {sig.symbol}")
    if name:
        st.caption(name)

    # Row 1: ML + regime + model
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.metric("ML Probability", f"{sig.ml_probability:.0%}")
    with c2:
        st.metric("Regime", sig.regime)
    with c3:
        st.metric("ATR", f"{sig.atr:.2f} ({sig.atr_pct:.1f}%)")
    with c4:
        st.metric("Volume", f"{sig.volume_ratio:.1f}x avg")

    # Row 2: Entry plan
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown("**Entry**")
        st.write(f"Price: **{sig.entry_price:.2f}**")
        if sig.entry_zone_low and sig.entry_zone_high:
            st.write(f"Limit zone: {sig.entry_zone_low:.2f} — {sig.entry_zone_high:.2f}")
    with c2:
        st.markdown("**Stop Loss**")
        st.write(f"Stop: **{sig.stop_price:.2f}** ({sig.stop_pct:.1f}%)")
        st.write(f"Trail: {sig.trail_stop_price:.2f}")
    with c3:
        st.markdown("**Risk/Reward**")
        st.write(f"TP1: {sig.risk_reward_tp1:.1f}R | TP2: {sig.risk_reward_tp2:.1f}R | TP3: {sig.risk_reward_tp3:.1f}R")

    # Row 3: Take profits
    c1, c2, c3 = st.columns(3)
    with c1:
        st.metric("TP1 (conservative)", f"{sig.tp1_price:.2f}", delta=f"exit {sig.partial_exit_pcts[0]:.0%}")
    with c2:
        st.metric("TP2 (moderate)", f"{sig.tp2_price:.2f}", delta=f"exit {sig.partial_exit_pcts[1]:.0%}")
    with c3:
        st.metric("TP3 (runner)", f"{sig.tp3_price:.2f}", delta=f"exit {sig.partial_exit_pcts[2]:.0%}")

    # Row 4: Position sizing
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.metric("Shares", f"{sig.position_size_shares:.0f}")
    with c2:
        st.metric("Position Value", f"${sig.position_value:,.0f}")
    with c3:
        st.metric("Dollar Risk", f"${sig.dollar_risk:,.0f}", delta=f"{sig.risk_pct_of_account:.1f}% of account")
    with c4:
        if sig.leverage > 1.0:
            st.metric("Leverage", f"{sig.leverage:.1f}x", delta=f"Exp: ${sig.effective_exposure:,.0f}")
        else:
            st.metric("Leverage", "1x (none)")

    # Strategies + model
    if sig.contributing_strategies:
        st.caption(f"Strategies: {', '.join(sig.contributing_strategies)} | Model: {sig.model_version}")

    st.divider()


# ══════════════════════════════════════════════════════════════
# PAGE: SIGNALS & SCANNER
# ══════════════════════════════════════════════════════════════

if page == "\U0001f4e1 Signals & Scanner":
    st.header("\U0001f4e1 Signal Scanner & Active Signals")

    tab_scan, tab_active, tab_history = st.tabs(["Scan for Signals", "Active Signals", "Signal History"])

    # ── Tab: Scan ──────────────────────────────────────────
    with tab_scan:
        st.subheader("Generate New Signals")

        col1, col2, col3 = st.columns(3)
        with col1:
            scan_mode = st.radio("Scan Mode", ["Single Symbol", "Full Market Scan"])
        with col2:
            threshold = st.slider("ML Threshold", 0.50, 0.90, 0.55, 0.05)
        with col3:
            if scan_mode == "Single Symbol":
                scan_symbol = st.selectbox("Symbol", all_symbols())
            else:
                scan_market = st.selectbox("Market", ["All"] + all_markets, key="scan_mkt")

        if st.button("\U0001f50d Run Signal Scan", type="primary", use_container_width=True):
            with st.spinner("Scanning... (loading data, building features, running ML filter)"):
                try:
                    from abacus.live.signal_engine import SignalEngine
                    store = get_store()
                    registry = get_registry()
                    engine = SignalEngine(store, registry, ml_threshold=threshold)

                    if scan_mode == "Single Symbol":
                        results = {scan_symbol: engine.generate_signals(scan_symbol)}
                        results = {k: v for k, v in results.items() if v}
                    else:
                        mkt = scan_market if scan_market != "All" else None
                        results = engine.scan_all(market=mkt)

                    if results:
                        st.success(f"Found {sum(len(s) for s in results.values())} signals across {len(results)} symbols!")
                        for sym, sigs in results.items():
                            for sig in sigs:
                                _render_trade_plan(sig)

                        # Send to Telegram
                        from config.settings import settings
                        if settings.monitoring.telegram_bot_token and settings.monitoring.telegram_chat_id:
                            from abacus.live.telegram_bot import TelegramNotifier
                            notifier = TelegramNotifier(settings.monitoring.telegram_bot_token, settings.monitoring.telegram_chat_id)
                            all_sigs = [s for sigs in results.values() for s in sigs]
                            notifier.send_daily_summary(all_sigs)
                            st.info("\U0001f4e8 Signals sent to Telegram!")
                    else:
                        st.warning("No signals above threshold. Try lowering the ML threshold or scanning a different market.")
                except Exception as e:
                    st.error(f"Scan failed: {e}")

    # ── Tab: Active Signals ────────────────────────────────
    with tab_active:
        signals = load_signals(status="pending")
        if signals.empty:
            st.info("No pending signals. Use the Scanner tab to generate signals.")
        else:
            if selected_market != "All":
                mkt_syms = [s["ticker"] for s in universe["markets"].get(selected_market, {}).get("symbols", [])]
                signals = signals[signals["symbol"].isin(mkt_syms)]

            st.subheader(f"{len(signals)} Active Signals")

            for i, (_, sig) in enumerate(signals.iterrows()):
                emoji = "\U0001f7e2" if sig["direction"] == "long" else "\U0001f534"
                c1, c2, c3, c4, c5 = st.columns([2, 1, 1, 1, 2])

                with c1:
                    names = symbol_name_map()
                    name = names.get(sig["symbol"], "")
                    st.markdown(f"**{emoji} {sig['direction'].upper()} {sig['symbol']}**")
                    if name:
                        st.caption(name)
                with c2:
                    st.metric("ML Prob", f"{sig.get('ml_probability', 0):.0%}")
                with c3:
                    st.metric("Bet Size", f"{sig.get('bet_size', 0):.2f}")
                with c4:
                    st.metric("Regime", sig.get("regime", "?"))
                with c5:
                    # One-click execution recording
                    with st.expander("Record Execution"):
                        exec_price = st.number_input("Price", value=0.0, key=f"price_{i}")
                        exec_qty = st.number_input("Quantity", value=100.0, key=f"qty_{i}")
                        if st.button("Record", key=f"exec_{i}"):
                            if exec_price > 0:
                                try:
                                    from abacus.live.trade_journal import TradeJournal
                                    journal = TradeJournal(get_store())
                                    entry_id = journal.record_execution(
                                        sig["signal_id"], exec_price, exec_qty,
                                        symbol=sig["symbol"], direction=sig["direction"],
                                    )
                                    st.success(f"Recorded: {entry_id}")
                                    st.rerun()
                                except Exception as e:
                                    st.error(str(e))
                            else:
                                st.warning("Enter a price > 0")
                st.divider()

    # ── Tab: History ───────────────────────────────────────
    with tab_history:
        col1, col2 = st.columns(2)
        with col1:
            status_filter = st.selectbox("Status", ["All", "pending", "executed", "expired", "skipped"])
        with col2:
            hist_limit = st.slider("Max rows", 50, 500, 200)

        signals = load_signals(
            status=status_filter if status_filter != "All" else None,
            limit=hist_limit,
        )
        if signals.empty:
            st.info("No signal history yet.")
        else:
            c1, c2, c3, c4 = st.columns(4)
            with c1:
                st.metric("Total", len(signals))
            with c2:
                executed = (signals["status"] == "executed").sum() if "status" in signals.columns else 0
                st.metric("Executed", executed)
            with c3:
                avg_p = signals["ml_probability"].mean() if "ml_probability" in signals.columns else 0
                st.metric("Avg ML Prob", f"{avg_p:.0%}")
            with c4:
                lp = (signals["direction"] == "long").mean() * 100 if "direction" in signals.columns else 0
                st.metric("Long %", f"{lp:.0f}%")

            cols = ["time", "symbol", "direction", "ml_probability", "bet_size", "regime", "status"]
            st.dataframe(signals[[c for c in cols if c in signals.columns]], use_container_width=True)


# ══════════════════════════════════════════════════════════════
# PAGE: LIVE CHARTS
# ══════════════════════════════════════════════════════════════

elif page == "\U0001f4c8 Live Charts":
    st.header("\U0001f4c8 Live Price Charts")

    col1, col2, col3 = st.columns([2, 1, 1])
    with col1:
        chart_symbol = st.selectbox("Symbol", all_symbols(), key="chart_sym")
    with col2:
        chart_period = st.selectbox("Period", ["1mo", "3mo", "6mo", "1y", "2y", "5y"], index=3)
    with col3:
        chart_type = st.selectbox("Chart Type", ["Candlestick", "Line"])

    if st.button("Load Chart", use_container_width=True):
        st.session_state["chart_data"] = (chart_symbol, chart_period, chart_type)

    if "chart_data" in st.session_state:
        sym, period, ctype = st.session_state["chart_data"]
        with st.spinner(f"Loading {sym}..."):
            df = fetch_price_data(sym, period)

        if df.empty:
            st.error(f"No data for {sym}")
        else:
            import plotly.graph_objects as go

            names = symbol_name_map()
            title = f"{sym} — {names.get(sym, '')} ({period})"

            if ctype == "Candlestick":
                fig = go.Figure(data=[go.Candlestick(
                    x=df.index,
                    open=df["open"], high=df["high"],
                    low=df["low"], close=df["close"],
                    name=sym,
                )])
            else:
                fig = go.Figure(data=[go.Scatter(
                    x=df.index, y=df["close"],
                    mode="lines", name=sym,
                    line=dict(color="#2196F3", width=2),
                )])

            # Overlay signals if they exist
            signals = load_signals(limit=500)
            if not signals.empty and "symbol" in signals.columns:
                sym_signals = signals[signals["symbol"] == sym]
                if not sym_signals.empty:
                    for _, sig in sym_signals.iterrows():
                        sig_time = sig["time"]
                        if hasattr(sig_time, "tz_localize") and sig_time.tzinfo is None:
                            pass  # keep as is
                        color = "green" if sig["direction"] == "long" else "red"
                        marker = "triangle-up" if sig["direction"] == "long" else "triangle-down"
                        # Find closest price
                        try:
                            close_price = df.loc[df.index.asof(sig_time), "close"] if sig_time >= df.index[0] else None
                        except Exception:
                            close_price = None

                        if close_price is not None:
                            fig.add_trace(go.Scatter(
                                x=[sig_time], y=[close_price],
                                mode="markers",
                                marker=dict(symbol=marker, size=14, color=color),
                                name=f"{sig['direction'].upper()} P={sig.get('ml_probability', 0):.0%}",
                                showlegend=True,
                            ))

            # Add volume subplot
            fig.add_trace(go.Bar(
                x=df.index, y=df["volume"],
                name="Volume", yaxis="y2",
                marker_color="rgba(100,100,200,0.3)",
                showlegend=False,
            ))

            fig.update_layout(
                title=title,
                yaxis=dict(title="Price", side="left"),
                yaxis2=dict(title="Volume", side="right", overlaying="y", showgrid=False, range=[0, df["volume"].max() * 4]),
                xaxis_rangeslider_visible=False,
                height=600,
                template="plotly_dark",
                legend=dict(orientation="h", yanchor="bottom", y=1.02),
            )
            st.plotly_chart(fig, use_container_width=True)

            # Price summary
            c1, c2, c3, c4, c5 = st.columns(5)
            with c1:
                st.metric("Last Close", f"{df['close'].iloc[-1]:.2f}")
            with c2:
                chg = (df['close'].iloc[-1] / df['close'].iloc[-2] - 1) * 100 if len(df) > 1 else 0
                st.metric("Daily Change", f"{chg:+.2f}%")
            with c3:
                ret = (df['close'].iloc[-1] / df['close'].iloc[0] - 1) * 100
                st.metric(f"Period Return", f"{ret:+.1f}%")
            with c4:
                vol = df['close'].pct_change().std() * np.sqrt(252) * 100
                st.metric("Ann. Volatility", f"{vol:.1f}%")
            with c5:
                st.metric("Bars", len(df))


# ══════════════════════════════════════════════════════════════
# PAGE: TRAIN MODELS
# ══════════════════════════════════════════════════════════════

elif page == "\U0001f3af Train Models":
    st.header("\U0001f3af Model Training")

    tab_train, tab_retrain, tab_status = st.tabs(["Train New Model", "Retrain Check", "Training History"])

    # ── Tab: Train ─────────────────────────────────────────
    with tab_train:
        st.subheader("Train a Model")

        col1, col2, col3, col4 = st.columns(4)
        with col1:
            train_symbol = st.selectbox("Symbol", all_symbols(), key="train_sym")
        with col2:
            train_period = st.selectbox("Data Period", ["2y", "3y", "5y", "10y"], index=2)
        with col3:
            train_model = st.selectbox("Model Type", ["lightgbm", "xgboost"])
        with col4:
            use_all = st.checkbox("All 9 feature groups", value=True)

        if st.button("\U0001f680 Start Training", type="primary", use_container_width=True):
            progress = st.empty()
            status_text = st.empty()

            with st.spinner(f"Training {train_symbol} ({train_period})... This may take a few minutes."):
                try:
                    from abacus.ml.retraining import RetrainingPipeline
                    store = get_store()
                    registry = get_registry()
                    pipeline = RetrainingPipeline([train_symbol], registry, store)

                    status_text.info("Fetching data and building features...")
                    result = pipeline.retrain(
                        train_symbol, period=train_period,
                        trigger="dashboard", use_all_features=use_all,
                    )

                    if result["status"] == "ok":
                        st.success("Training complete!")
                        c1, c2, c3, c4 = st.columns(4)
                        with c1:
                            st.metric("Version", result["version_id"])
                        with c2:
                            st.metric("F1 Score", f"{result['metrics']['f1']:.3f}")
                        with c3:
                            st.metric("Samples", result["samples"])
                        with c4:
                            st.metric("Promoted", "Yes" if result["promoted"] else "No")

                        st.info(f"Features: {result['features']} | Data: {result['data_range']}")

                        # Send Telegram notification
                        from config.settings import settings
                        if settings.monitoring.telegram_bot_token:
                            from abacus.live.telegram_bot import TelegramNotifier
                            notifier = TelegramNotifier(settings.monitoring.telegram_bot_token, settings.monitoring.telegram_chat_id)
                            notifier.send_retrain_report({train_symbol: result})
                            st.caption("\U0001f4e8 Training report sent to Telegram")
                    else:
                        st.error(f"Training failed: {result.get('reason', 'unknown')}")
                except Exception as e:
                    st.error(f"Error: {e}")

        # Batch training
        st.divider()
        st.subheader("Batch Train Multiple Symbols")
        batch_market = st.selectbox("Market to train", all_markets, key="batch_mkt")
        batch_period = st.selectbox("Period", ["3y", "5y"], index=1, key="batch_period")

        if st.button(f"Train all {batch_market.upper()} symbols"):
            mkt_syms = [s["ticker"] for s in universe["markets"].get(batch_market, {}).get("symbols", [])]
            prog = st.progress(0)
            results_log = st.empty()

            from abacus.ml.retraining import RetrainingPipeline
            store = get_store()
            registry = get_registry()
            pipeline = RetrainingPipeline(mkt_syms, registry, store)

            trained = 0
            for i, sym in enumerate(mkt_syms):
                prog.progress((i + 1) / len(mkt_syms), text=f"Training {sym} ({i+1}/{len(mkt_syms)})")
                try:
                    r = pipeline.retrain(sym, period=batch_period, trigger="batch_dashboard", use_all_features=False)
                    if r["status"] == "ok":
                        trained += 1
                except Exception:
                    pass

            st.success(f"Batch training complete: {trained}/{len(mkt_syms)} models trained")

    # ── Tab: Retrain Check ─────────────────────────────────
    with tab_retrain:
        st.subheader("Retraining Status")
        st.caption("Check which symbols need retraining based on staleness, drift, or degradation.")

        if st.button("Check All Symbols"):
            from abacus.ml.retraining import RetrainingPipeline
            store = get_store()
            registry = get_registry()
            syms = all_symbols()
            pipeline = RetrainingPipeline(syms, registry, store)

            rows = []
            for sym in syms:
                should, reason = pipeline.should_retrain(sym)
                rows.append({"Symbol": sym, "Needs Retrain": "YES" if should else "No", "Reason": reason})

            df = pd.DataFrame(rows)
            need = df[df["Needs Retrain"] == "YES"]
            ok = df[df["Needs Retrain"] == "No"]

            c1, c2 = st.columns(2)
            with c1:
                st.metric("Need Retrain", len(need))
            with c2:
                st.metric("Up to Date", len(ok))

            st.dataframe(df, use_container_width=True)

            if not need.empty:
                if st.button(f"Retrain all {len(need)} stale models"):
                    prog = st.progress(0)
                    for i, sym in enumerate(need["Symbol"]):
                        prog.progress((i + 1) / len(need), text=f"Retraining {sym}")
                        try:
                            pipeline.retrain(sym, trigger="dashboard_retrain", use_all_features=False)
                        except Exception:
                            pass
                    st.success("Retraining complete!")

    # ── Tab: Training History ──────────────────────────────
    with tab_status:
        st.subheader("Training Run History")
        try:
            history = get_store().conn.execute("""
                SELECT run_id, symbol, trigger, completed_at, samples, features, metrics, promoted
                FROM training_runs ORDER BY completed_at DESC LIMIT 50
            """).fetchdf()
            if not history.empty:
                st.dataframe(history, use_container_width=True)
            else:
                st.info("No training runs recorded yet.")
        except Exception:
            st.info("No training history yet. Train a model to see history here.")


# ══════════════════════════════════════════════════════════════
# PAGE: TRADE OPTIMIZER
# ══════════════════════════════════════════════════════════════

elif page == "\U0001f9e0 Trade Optimizer":
    st.header("\U0001f9e0 Adaptive Trade Optimizer")
    st.caption("ML-learned trade parameters vs hardcoded defaults")

    tab_preview, tab_train_opt, tab_compare_opt = st.tabs(["Preview", "Train Optimizer", "Compare vs Defaults"])

    # ── Tab: Preview ──────────────────────────────────────
    with tab_preview:
        st.subheader("What would the optimizer recommend?")

        opt_symbol = st.selectbox("Symbol", all_symbols(), key="opt_preview_sym")

        if st.button("Preview Predictions", use_container_width=True):
            with st.spinner("Loading optimizer and building features..."):
                try:
                    registry = get_registry()
                    optimizer = registry.load_model(opt_symbol, "trade_optimizer", version="production")

                    if optimizer is None or not hasattr(optimizer, "is_trained") or not optimizer.is_trained:
                        st.warning(f"No trade optimizer for {opt_symbol}. Train one in the 'Train Optimizer' tab.")
                    else:
                        df = fetch_price_data(opt_symbol, "2y")
                        if df.empty:
                            st.error(f"No price data for {opt_symbol}")
                        else:
                            from abacus.ml.data_prep import build_feature_matrix
                            from abacus.ml.trade_optimizer import SafetyGuardrails

                            features = build_feature_matrix(df, use_crisis=True, use_garch=True, use_lstm=False).dropna()

                            if features.empty:
                                st.error("Could not build features")
                            else:
                                raw = optimizer.predict(features.iloc[[-1]])
                                guardrails = SafetyGuardrails()

                                st.subheader("Raw Model Predictions")
                                c1, c2, c3, c4 = st.columns(4)
                                with c1:
                                    st.metric("Stop ATR", f"{raw.get('stop_atr', 0):.3f}", delta="vs 2.0 default")
                                with c2:
                                    st.metric("TP ATR", f"{raw.get('tp_atr', 0):.3f}", delta="vs 3.0 default")
                                with c3:
                                    st.metric("Risk %", f"{raw.get('risk_pct', 0):.4f}", delta="vs 0.02 default")
                                with c4:
                                    st.metric("Leverage", f"{raw.get('leverage', 0):.2f}", delta="vs 1.0 default")

                                st.divider()
                                st.subheader("After Safety Guardrails")

                                # Show across different scenarios
                                scenarios = [
                                    ("55% ML, Trending", 0.55, "trending"),
                                    ("70% ML, Trending", 0.70, "trending"),
                                    ("85% ML, Trending", 0.85, "trending"),
                                    ("70% ML, Volatile", 0.70, "volatile"),
                                    ("70% ML, Crisis", 0.70, "crisis"),
                                    ("95% ML, Trending", 0.95, "trending"),
                                ]

                                rows = []
                                for label, prob, regime in scenarios:
                                    safe = guardrails.apply(raw, prob, regime, opt_symbol)
                                    rows.append({
                                        "Scenario": label,
                                        "Stop ATR": f"{safe['stop_atr']:.2f}",
                                        "TP ATR": f"{safe['tp_atr']:.2f}",
                                        "Risk %": f"{safe['risk_pct']:.3f}",
                                        "Leverage": f"{safe['leverage']:.1f}x",
                                    })

                                st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
                                st.caption("Parameters adapt to ML confidence and market regime")

                                # Optimizer model metrics
                                if optimizer.metrics:
                                    st.divider()
                                    st.subheader("Optimizer Model Quality")
                                    c1, c2, c3, c4 = st.columns(4)
                                    with c1:
                                        st.metric("Stop R\u00b2", f"{optimizer.metrics.stop_r2:.3f}")
                                    with c2:
                                        st.metric("TP R\u00b2", f"{optimizer.metrics.tp_r2:.3f}")
                                    with c3:
                                        st.metric("Risk R\u00b2", f"{optimizer.metrics.risk_r2:.3f}")
                                    with c4:
                                        st.metric("Leverage R\u00b2", f"{optimizer.metrics.leverage_r2:.3f}")

                except Exception as e:
                    st.error(f"Error: {e}")

    # ── Tab: Train Optimizer ──────────────────────────────
    with tab_train_opt:
        st.subheader("Train Trade Optimizer")
        st.caption("Sweeps hundreds of parameter combos through backtests to learn what works best")

        c1, c2, c3 = st.columns(3)
        with c1:
            opt_train_sym = st.selectbox("Symbol", all_symbols(), key="opt_train_sym")
        with c2:
            opt_trials = st.slider("Backtest Trials", 100, 1000, 500, 50)
        with c3:
            opt_period = st.selectbox("Data Period", ["2y", "3y", "5y"], index=2, key="opt_period")

        if st.button("\U0001f680 Train Optimizer", type="primary", use_container_width=True):
            with st.spinner(f"Running {opt_trials} backtest trials for {opt_train_sym}... This may take several minutes."):
                try:
                    import yfinance as yf

                    from abacus.ml.data_prep import build_feature_matrix
                    from abacus.ml.trade_optimizer import (
                        TradeOptDataGenerator,
                        TradeOptimizer,
                    )
                    from abacus.strategy.ensemble import EnsembleStrategy

                    # Fetch data
                    ticker = yf.Ticker(opt_train_sym)
                    df = ticker.history(period=opt_period)
                    df.columns = [c.lower() for c in df.columns]
                    df = df[["open", "high", "low", "close", "volume"]]

                    # Build features
                    features = build_feature_matrix(df, use_crisis=True, use_garch=True, use_lstm=False).dropna()

                    # Sweep
                    gen = TradeOptDataGenerator(n_trials=opt_trials)
                    strategy = EnsembleStrategy()
                    training_data = gen.generate(opt_train_sym, df, strategy, features)

                    if training_data.empty:
                        st.error("Parameter sweep produced no valid results")
                    else:
                        # Train
                        optimizer = TradeOptimizer()
                        metrics = optimizer.train(training_data)

                        # Save
                        registry = get_registry()
                        version_id = registry.save_model(
                            optimizer, opt_train_sym,
                            model_type="trade_optimizer",
                            metrics=metrics.to_dict(),
                            feature_count=metrics.n_features,
                            sample_count=metrics.n_samples,
                            training_period=f"{df.index[0]:%Y-%m-%d} to {df.index[-1]:%Y-%m-%d}",
                            tags={"trigger": "dashboard", "trials": opt_trials},
                        )
                        registry.promote(version_id, "production")

                        st.success(f"Optimizer trained and promoted! Version: {version_id}")

                        c1, c2, c3, c4 = st.columns(4)
                        with c1:
                            st.metric("Stop R\u00b2", f"{metrics.stop_r2:.3f}")
                        with c2:
                            st.metric("TP R\u00b2", f"{metrics.tp_r2:.3f}")
                        with c3:
                            st.metric("Risk R\u00b2", f"{metrics.risk_r2:.3f}")
                        with c4:
                            st.metric("Leverage R\u00b2", f"{metrics.leverage_r2:.3f}")

                except Exception as e:
                    st.error(f"Training failed: {e}")

    # ── Tab: Compare vs Defaults ──────────────────────────
    with tab_compare_opt:
        st.subheader("Optimizer vs Hardcoded Defaults")

        comp_sym = st.selectbox("Symbol", all_symbols(), key="opt_comp_sym")
        comp_period = st.selectbox("Eval Period", ["1y", "2y", "3y"], index=1, key="opt_comp_period")

        if st.button("Run Comparison", use_container_width=True):
            with st.spinner("Running comparison backtests..."):
                try:
                    import yfinance as yf

                    from abacus.backtest.engine import BacktestEngine
                    from abacus.ml.data_prep import build_feature_matrix
                    from abacus.ml.trade_optimizer import SafetyGuardrails
                    from abacus.strategy.ensemble import EnsembleStrategy

                    registry = get_registry()
                    optimizer = registry.load_model(comp_sym, "trade_optimizer", version="production")

                    if optimizer is None or not optimizer.is_trained:
                        st.warning(f"No optimizer for {comp_sym}")
                    else:
                        ticker = yf.Ticker(comp_sym)
                        df = ticker.history(period=comp_period)
                        df.columns = [c.lower() for c in df.columns]
                        df = df[["open", "high", "low", "close", "volume"]]

                        strategy = EnsembleStrategy()

                        # Defaults
                        eng_def = BacktestEngine(stop_loss_atr=2.0, take_profit_atr=3.0, risk_per_trade=0.02)
                        res_def = eng_def.run(strategy, df, symbol=comp_sym)

                        # Optimizer
                        features = build_feature_matrix(df, use_crisis=True, use_garch=True, use_lstm=False).dropna()
                        if not features.empty:
                            params = optimizer.predict(features.iloc[[-1]])
                            guardrails = SafetyGuardrails()
                            safe = guardrails.apply(params, 0.7, "trending", comp_sym)
                        else:
                            safe = {"stop_atr": 2.0, "tp_atr": 3.0, "risk_pct": 0.02, "leverage": 1.0}

                        eng_opt = BacktestEngine(
                            stop_loss_atr=safe["stop_atr"],
                            take_profit_atr=safe["tp_atr"],
                            risk_per_trade=safe["risk_pct"],
                        )
                        res_opt = eng_opt.run(strategy, df, symbol=comp_sym)

                        # Display
                        c1, c2 = st.columns(2)
                        with c1:
                            st.markdown("### Defaults")
                            st.metric("Return", f"{res_def.total_return:+.1f}%")
                            st.metric("Sharpe", f"{res_def.sharpe_ratio:.2f}")
                            st.metric("Max DD", f"{res_def.max_drawdown:.1f}%")
                            st.metric("Win Rate", f"{res_def.win_rate:.0f}%")
                            st.metric("Trades", res_def.total_trades)
                        with c2:
                            st.markdown("### Optimizer")
                            delta_ret = res_opt.total_return - res_def.total_return
                            st.metric("Return", f"{res_opt.total_return:+.1f}%", delta=f"{delta_ret:+.1f}%")
                            delta_sh = res_opt.sharpe_ratio - res_def.sharpe_ratio
                            st.metric("Sharpe", f"{res_opt.sharpe_ratio:.2f}", delta=f"{delta_sh:+.2f}")
                            delta_dd = res_opt.max_drawdown - res_def.max_drawdown
                            st.metric("Max DD", f"{res_opt.max_drawdown:.1f}%", delta=f"{delta_dd:+.1f}%", delta_color="inverse")
                            st.metric("Win Rate", f"{res_opt.win_rate:.0f}%")
                            st.metric("Trades", res_opt.total_trades)

                        st.divider()
                        st.caption(f"Optimizer params: stop={safe['stop_atr']:.2f} ATR, "
                                  f"tp={safe['tp_atr']:.2f} ATR, risk={safe['risk_pct']:.3f}, "
                                  f"lev={safe['leverage']:.1f}x")

                except Exception as e:
                    st.error(f"Comparison failed: {e}")


# ══════════════════════════════════════════════════════════════
# PAGE: MODEL REGISTRY
# ══════════════════════════════════════════════════════════════

elif page == "\U0001f3e5 Model Registry":
    st.header("\U0001f3e5 Model Registry")

    tab_prod, tab_all, tab_compare = st.tabs(["Production Models", "All Versions", "Compare"])

    models = load_models()

    # ── Tab: Production ────────────────────────────────────
    with tab_prod:
        if models.empty:
            st.info("No models in registry. Go to Train Models to create some.")
        else:
            prod = models[models["stage"] == "production"] if "stage" in models.columns else pd.DataFrame()

            if prod.empty:
                st.warning("No models promoted to production yet.")
            else:
                st.subheader(f"{len(prod)} Production Models")
                for _, m in prod.iterrows():
                    metrics = json.loads(m["metrics"]) if isinstance(m.get("metrics"), str) and m["metrics"] else {}
                    c1, c2, c3, c4, c5 = st.columns([2, 1, 1, 1, 1])
                    with c1:
                        st.markdown(f"**{m['symbol']}** `{m['version_id']}`")
                        st.caption(f"Type: {m['model_type']}")
                    with c2:
                        st.metric("F1", f"{metrics.get('f1', 0):.3f}")
                    with c3:
                        st.metric("Accuracy", f"{metrics.get('accuracy', 0):.3f}")
                    with c4:
                        st.metric("Features", m.get("feature_count", 0))
                    with c5:
                        created = m.get("created_at", "")
                        if created and not isinstance(created, str):
                            st.metric("Age", f"{(datetime.now() - created).days}d")
                        else:
                            st.metric("Age", "?")
                    st.divider()

    # ── Tab: All Versions ──────────────────────────────────
    with tab_all:
        if models.empty:
            st.info("No models in registry.")
        else:
            # Filter
            filter_sym = st.selectbox("Filter by symbol", ["All"] + sorted(models["symbol"].unique().tolist()), key="reg_filter")
            if filter_sym != "All":
                filtered = models[models["symbol"] == filter_sym]
            else:
                filtered = models

            cols = ["version_id", "symbol", "model_type", "stage", "feature_count", "sample_count", "created_at", "metrics"]
            avail = [c for c in cols if c in filtered.columns]
            st.dataframe(filtered[avail], use_container_width=True)

            # Promote action
            st.subheader("Promote a Model")
            c1, c2, c3 = st.columns([2, 1, 1])
            with c1:
                promote_vid = st.text_input("Version ID to promote")
            with c2:
                promote_stage = st.selectbox("Target Stage", ["production", "staging"])
            with c3:
                st.write("")  # spacer
                st.write("")
                if st.button("Promote"):
                    if promote_vid:
                        try:
                            get_registry().promote(promote_vid, promote_stage)
                            st.success(f"Promoted {promote_vid} to {promote_stage}")
                            st.rerun()
                        except Exception as e:
                            st.error(str(e))

    # ── Tab: Compare ───────────────────────────────────────
    with tab_compare:
        if models.empty or len(models) < 2:
            st.info("Need at least 2 model versions to compare.")
        else:
            c1, c2 = st.columns(2)
            version_ids = models["version_id"].tolist()
            with c1:
                v1 = st.selectbox("Version 1", version_ids, index=0)
            with c2:
                v2 = st.selectbox("Version 2", version_ids, index=min(1, len(version_ids) - 1))

            if st.button("Compare"):
                try:
                    result = get_registry().compare_versions(v1, v2)
                    if result["deltas"]:
                        rows = []
                        for metric, vals in result["deltas"].items():
                            rows.append({
                                "Metric": metric,
                                "V1": f"{vals['v1']:.4f}",
                                "V2": f"{vals['v2']:.4f}",
                                "Delta": f"{vals['delta']:+.4f}",
                            })
                        st.dataframe(pd.DataFrame(rows), use_container_width=True)
                    else:
                        st.warning("No comparable numeric metrics found.")
                except Exception as e:
                    st.error(str(e))


# ══════════════════════════════════════════════════════════════
# PAGE: PORTFOLIO
# ══════════════════════════════════════════════════════════════

elif page == "\U0001f4bc Portfolio":
    st.header("\U0001f4bc Portfolio & Trade Journal")

    tab_open, tab_closed, tab_record = st.tabs(["Open Positions", "Closed Trades", "Record Trade"])

    # ── Tab: Open Positions ────────────────────────────────
    with tab_open:
        open_trades = load_trades(open_only=True)
        if open_trades.empty:
            st.info("No open positions.")
        else:
            st.subheader(f"{len(open_trades)} Open Positions")

            for i, (_, trade) in enumerate(open_trades.iterrows()):
                c1, c2, c3, c4 = st.columns([2, 1, 1, 2])
                with c1:
                    emoji = "\U0001f7e2" if trade.get("direction") == "long" else "\U0001f534"
                    st.markdown(f"**{emoji} {trade.get('direction', '?').upper()} {trade['symbol']}**")
                    st.caption(f"Entry: {trade.get('entry_time', '?')}")
                with c2:
                    st.metric("Entry Price", f"{trade.get('entry_price', 0):.2f}")
                with c3:
                    st.metric("Quantity", f"{trade.get('quantity', 0):.0f}")
                with c4:
                    with st.expander("Close Position"):
                        exit_price = st.number_input("Exit Price", value=0.0, key=f"exit_p_{i}")
                        exit_reason = st.selectbox("Reason", ["manual", "target_hit", "stop_hit", "time_exit"], key=f"exit_r_{i}")
                        if st.button("Record Exit", key=f"close_{i}"):
                            if exit_price > 0:
                                try:
                                    from abacus.live.trade_journal import TradeJournal
                                    journal = TradeJournal(get_store())
                                    result = journal.record_exit(trade["signal_id"], exit_price, exit_reason=exit_reason)
                                    if result:
                                        color = "success" if result["pnl"] > 0 else "error"
                                        getattr(st, color)(f"P&L: {result['pnl']:+.2f} ({result['pnl_pct']:+.1f}%)")
                                        st.rerun()
                                except Exception as e:
                                    st.error(str(e))
                st.divider()

    # ── Tab: Closed Trades ─────────────────────────────────
    with tab_closed:
        closed = load_trades(open_only=False, limit=100)
        if "exit_price" in closed.columns:
            closed = closed[closed["exit_price"].notna()]

        if closed.empty:
            st.info("No closed trades yet.")
        else:
            c1, c2, c3, c4 = st.columns(4)
            with c1:
                total_pnl = closed["pnl"].sum() if "pnl" in closed.columns else 0
                st.metric("Total P&L", f"{total_pnl:+,.2f}")
            with c2:
                wins = (closed["pnl"] > 0).sum() if "pnl" in closed.columns else 0
                st.metric("Win Rate", f"{wins / len(closed) * 100:.0f}%")
            with c3:
                st.metric("Trades", len(closed))
            with c4:
                avg = closed["pnl_pct"].mean() if "pnl_pct" in closed.columns else 0
                st.metric("Avg P&L %", f"{avg:+.1f}%")

            cols = ["symbol", "direction", "entry_price", "exit_price", "pnl", "pnl_pct", "exit_reason", "exit_time"]
            st.dataframe(closed[[c for c in cols if c in closed.columns]], use_container_width=True)

    # ── Tab: Record Trade ──────────────────────────────────
    with tab_record:
        st.subheader("Record a Manual Trade")
        st.caption("For trades executed on Thndr or other brokers")

        c1, c2 = st.columns(2)
        with c1:
            rec_symbol = st.selectbox("Symbol", all_symbols(), key="rec_sym")
            rec_direction = st.selectbox("Direction", ["long", "short"])
            rec_price = st.number_input("Entry Price", value=0.0, min_value=0.0)
        with c2:
            rec_qty = st.number_input("Quantity", value=100.0, min_value=1.0)
            rec_notes = st.text_input("Notes (optional)")

        if st.button("Record Trade", type="primary"):
            if rec_price > 0:
                try:
                    from abacus.live.trade_journal import TradeJournal
                    journal = TradeJournal(get_store())
                    # Create a manual signal entry first
                    signal_id = f"manual_{datetime.now():%Y%m%d_%H%M%S}"
                    get_store().conn.execute("""
                        INSERT INTO live_signals
                        (signal_id, time, symbol, direction, strength, ml_probability, bet_size, regime, contributing_strategies, status)
                        VALUES (?, ?, ?, ?, 0, 0, 0, 'manual', '[]', 'executed')
                    """, [signal_id, datetime.now(), rec_symbol, rec_direction])

                    entry_id = journal.record_execution(
                        signal_id, rec_price, rec_qty,
                        symbol=rec_symbol, direction=rec_direction, notes=rec_notes,
                    )
                    st.success(f"Trade recorded: {entry_id}")
                except Exception as e:
                    st.error(str(e))
            else:
                st.warning("Enter a valid price")


# ══════════════════════════════════════════════════════════════
# PAGE: PERFORMANCE
# ══════════════════════════════════════════════════════════════

elif page == "\U0001f4ca Performance":
    st.header("\U0001f4ca Performance Analytics")

    closed = load_trades(open_only=False, limit=500)
    if "exit_price" in closed.columns:
        closed = closed[closed["exit_price"].notna()]

    if closed.empty or len(closed) < 1:
        st.info("Need closed trades for performance analytics. Record some trades in the Portfolio page.")
    else:
        # Equity curve
        st.subheader("Equity Curve")
        if "pnl" in closed.columns and "exit_time" in closed.columns:
            import plotly.graph_objects as go
            sorted_t = closed.sort_values("exit_time")
            sorted_t["cumulative_pnl"] = sorted_t["pnl"].cumsum()
            fig = go.Figure(data=[go.Scatter(
                x=sorted_t["exit_time"], y=sorted_t["cumulative_pnl"],
                fill="tozeroy", line=dict(color="#4CAF50", width=2),
            )])
            fig.update_layout(
                title="Cumulative P&L", height=400, template="plotly_dark",
                yaxis_title="P&L", xaxis_title="Time",
            )
            st.plotly_chart(fig, use_container_width=True)

        # By direction
        st.subheader("Performance by Direction")
        c1, c2 = st.columns(2)
        for col_target, direction in [(c1, "long"), (c2, "short")]:
            with col_target:
                d = closed[closed["direction"] == direction] if "direction" in closed.columns else pd.DataFrame()
                if d.empty:
                    st.caption(f"No {direction} trades")
                else:
                    wins = (d["pnl"] > 0).sum()
                    st.metric(f"{direction.upper()} Trades", len(d))
                    st.metric("Win Rate", f"{wins / len(d) * 100:.0f}%")
                    st.metric("Avg P&L %", f"{d['pnl_pct'].mean():+.1f}%")

        # By symbol
        st.subheader("Performance by Symbol")
        if "symbol" in closed.columns and "pnl" in closed.columns:
            by_sym = closed.groupby("symbol").agg(
                trades=("pnl", "count"),
                total_pnl=("pnl", "sum"),
                avg_pnl_pct=("pnl_pct", "mean"),
                win_rate=("pnl", lambda x: (x > 0).mean() * 100),
            ).sort_values("total_pnl", ascending=False)
            st.dataframe(by_sym, use_container_width=True)

        # ML probability vs outcome
        st.subheader("ML Probability vs Outcome")
        try:
            accuracy = get_store().conn.execute("""
                SELECT s.ml_probability, t.pnl
                FROM trade_journal t
                JOIN live_signals s ON t.signal_id = s.signal_id
                WHERE t.exit_price IS NOT NULL AND s.ml_probability > 0
            """).fetchdf()

            if not accuracy.empty and len(accuracy) >= 3:
                accuracy["profitable"] = accuracy["pnl"] > 0
                accuracy["prob_bucket"] = pd.cut(
                    accuracy["ml_probability"],
                    bins=[0.5, 0.6, 0.7, 0.8, 1.0],
                    labels=["50-60%", "60-70%", "70-80%", "80%+"],
                )
                bucket_stats = accuracy.groupby("prob_bucket", observed=True).agg(
                    trades=("pnl", "count"),
                    win_rate=("profitable", "mean"),
                    avg_pnl=("pnl", "mean"),
                )
                bucket_stats["win_rate"] = (bucket_stats["win_rate"] * 100).round(1)
                st.dataframe(bucket_stats, use_container_width=True)
                st.caption("Higher ML probability should correlate with higher win rate.")
            else:
                st.info("Need more ML-signaled closed trades for this analysis.")
        except Exception:
            pass
