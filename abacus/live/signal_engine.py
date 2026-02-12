"""Signal engine — generates filtered trading signals across all tracked symbols.

Runs daily (or intraday) to:
  1. Fetch latest OHLCV for each symbol
  2. Load production model from registry
  3. Build feature matrix (all 9 groups)
  4. Run ensemble strategies → raw signals
  5. ML filter → filtered signals with probabilities
  6. Compute full trade plan: entry, stops, TPs, sizing, leverage, R:R
  7. Store signals in DuckDB and push notifications

Usage:
    engine = SignalEngine(store, registry)
    signals = engine.generate_signals("COMI.CA")
    engine.run_daily()
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Optional
from uuid import uuid4

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


@dataclass
class FilteredSignal:
    """A trading signal that passed the ML filter — full trade plan."""

    # Identity
    signal_id: str
    time: datetime
    symbol: str
    direction: str              # "long" | "short"

    # ML & strategy
    strength: float             # ensemble strength 0-1
    ml_probability: float       # ML filter P(profitable)
    regime: str                 # trending | mean_reverting | volatile | crisis
    contributing_strategies: list[str]
    model_version: str = ""

    # Entry
    entry_price: float = 0.0    # current close (or limit zone center)
    entry_zone_low: float = 0.0 # limit order zone lower bound
    entry_zone_high: float = 0.0

    # Stop loss
    stop_price: float = 0.0
    stop_distance: float = 0.0   # |entry - stop| in price
    stop_pct: float = 0.0        # |entry - stop| as percentage

    # Take profits (multiple levels)
    tp1_price: float = 0.0       # 1.5R (conservative)
    tp2_price: float = 0.0       # 2.5R (moderate)
    tp3_price: float = 0.0       # 4.0R (runner)
    partial_exit_pcts: list[float] = field(default_factory=lambda: [0.33, 0.33, 0.34])

    # Trailing stop
    trail_stop_price: float = 0.0  # initial trailing stop level
    trail_stop_atr: float = 0.0    # ATR distance for trailing

    # Risk/reward
    risk_reward_tp1: float = 0.0   # R:R to TP1
    risk_reward_tp2: float = 0.0   # R:R to TP2
    risk_reward_tp3: float = 0.0   # R:R to TP3

    # Position sizing
    bet_size: float = 0.0          # fraction of capital (Kelly)
    position_size_shares: float = 0.0  # shares/units to buy
    position_value: float = 0.0    # total position value in currency
    dollar_risk: float = 0.0       # max loss if stopped out
    risk_pct_of_account: float = 0.0  # dollar_risk / account_size

    # Leverage
    leverage: float = 1.0          # recommended leverage
    effective_exposure: float = 0.0  # position_value * leverage

    # Context
    atr: float = 0.0              # 14-period ATR
    atr_pct: float = 0.0          # ATR as % of price
    daily_range: float = 0.0      # today's high-low range
    volume_ratio: float = 0.0     # today's vol vs 20d avg


class SignalEngine:
    """Generates filtered trading signals for tracked symbols."""

    def __init__(
        self,
        store,
        registry,
        symbol_universe: Optional[dict] = None,
        ml_threshold: float = 0.55,
        trading_settings=None,
    ) -> None:
        self.store = store
        self.registry = registry
        self.ml_threshold = ml_threshold
        self._universe = symbol_universe or self._load_universe()
        self._notifiers: list = []
        self._optimizer_cache: dict = {}  # symbol -> TradeOptimizer

        # Load trading settings
        if trading_settings is None:
            from config.settings import settings
            self._ts = settings.trading
            self._opt_settings = settings.optimizer
        else:
            self._ts = trading_settings
            self._opt_settings = None

        # Safety guardrails (always active)
        from abacus.ml.trade_optimizer import SafetyGuardrails
        self._guardrails = SafetyGuardrails()

    def add_notifier(self, notifier) -> None:
        """Add a notification handler (Telegram, Discord, etc.)."""
        self._notifiers.append(notifier)

    def generate_signals(self, symbol: str, df: Optional[pd.DataFrame] = None) -> list[FilteredSignal]:
        """Generate filtered signals for a single symbol.

        Args:
            symbol: Trading symbol.
            df: Pre-loaded OHLCV data. If None, fetches via yfinance.

        Returns:
            List of FilteredSignal objects that passed the ML filter.
        """
        if df is None:
            df = self._fetch_data(symbol)

        if df.empty or len(df) < 200:
            logger.warning("Insufficient data for %s (%d bars)", symbol, len(df) if not df.empty else 0)
            return []

        # Load production model
        try:
            from abacus.ml.model_registry import ModelRegistry
            model = self.registry.load_model(symbol, "meta_labeler", version="production")
            prod_versions = self.registry.list_versions(symbol, "meta_labeler")
            prod = next((v for v in prod_versions if v.stage == "production"), None)
            model_version = prod.version_id if prod else "unknown"
        except Exception as e:
            logger.warning("No production model for %s: %s — skipping", symbol, e)
            return []

        # Build features
        try:
            from abacus.ml.data_prep import prepare_training_data
            news_df = self._load_news(symbol)

            X, _, info = prepare_training_data(
                df, symbol=symbol,
                pt_sl=(2.0, 2.0), num_days=10,
                news_df=news_df,
                use_crisis=True,
                use_garch=True,
                use_lstm=False,  # skip LSTM for speed in daily scan
            )
        except Exception as e:
            logger.error("Feature build failed for %s: %s", symbol, e)
            return []

        if X.empty:
            return []

        # Get ML predictions for latest bars
        try:
            probabilities = model.predict_proba(X)
        except Exception as e:
            logger.error("Prediction failed for %s: %s", symbol, e)
            return []

        # Get regime
        regime = self._detect_regime(df)

        # Get strategy signals from info
        strategy_signals = info.get("strategy_signals", {})

        # Generate signals for the most recent bar
        latest_idx = X.index[-1]
        latest_prob = probabilities[-1]

        if latest_prob < self.ml_threshold:
            logger.debug("%s: ML probability %.3f below threshold %.3f",
                        symbol, latest_prob, self.ml_threshold)
            return []

        # Determine direction from strategy consensus
        direction = self._determine_direction(info, latest_idx)
        if direction is None:
            return []

        # Contributing strategies
        contributing = []
        for strat_name, sigs in strategy_signals.items():
            if isinstance(sigs, pd.Series) and latest_idx in sigs.index:
                if sigs.loc[latest_idx] != 0:
                    contributing.append(strat_name)

        # ── Compute full trade plan ──
        signal = self._build_trade_plan(
            symbol=symbol,
            direction=direction,
            ml_probability=float(latest_prob),
            regime=regime,
            contributing=contributing,
            model_version=model_version,
            df=df,
        )

        # Store in DB
        self._store_signal(signal)

        return [signal]

    def _load_trade_optimizer(self, symbol: str):
        """Load trade optimizer from registry if available."""
        if symbol in self._optimizer_cache:
            return self._optimizer_cache[symbol]

        # Check if optimizer is enabled
        if self._opt_settings and not self._opt_settings.enabled:
            self._optimizer_cache[symbol] = None
            return None

        try:
            model = self.registry.load_model(symbol, "trade_optimizer", version="production")
            if model is not None and hasattr(model, "is_trained") and model.is_trained:
                self._optimizer_cache[symbol] = model
                logger.info("Loaded trade optimizer for %s", symbol)
                return model
        except Exception as e:
            logger.debug("No trade optimizer for %s: %s", symbol, e)

        self._optimizer_cache[symbol] = None
        return None

    def _build_trade_plan(
        self,
        symbol: str,
        direction: str,
        ml_probability: float,
        regime: str,
        contributing: list[str],
        model_version: str,
        df: pd.DataFrame,
    ) -> FilteredSignal:
        """Compute all trade metrics: entry, stops, TPs, sizing, leverage, R:R.

        Uses the trained TradeOptimizer when available, otherwise
        falls back to hardcoded defaults.
        """

        last_close = float(df["close"].iloc[-1])
        atr = self._compute_atr(df)
        atr_pct = (atr / last_close * 100) if last_close > 0 else 0

        # ── Entry zone ──
        entry_price = last_close
        zone_half = 0.3 * atr
        if direction == "long":
            entry_zone_low = round(last_close - zone_half, 2)
            entry_zone_high = round(last_close, 2)
        else:
            entry_zone_low = round(last_close, 2)
            entry_zone_high = round(last_close + zone_half, 2)

        # ── Determine parameters: optimizer or hardcoded ──
        optimizer = self._load_trade_optimizer(symbol)
        used_optimizer = False

        if optimizer is not None:
            try:
                # Build features for optimizer prediction
                features = self._get_optimizer_features(df, ml_probability, regime)
                if features is not None:
                    params = optimizer.predict_with_guardrails(
                        features, ml_probability, regime, symbol,
                    )
                    stop_atr_mult = params["stop_atr"]
                    tp_atr_base = params["tp_atr"]
                    bet_size = params["risk_pct"]
                    leverage = params["leverage"]
                    used_optimizer = True
                    logger.debug(
                        "%s optimizer params: stop=%.2f tp=%.2f risk=%.3f lev=%.1f",
                        symbol, stop_atr_mult, tp_atr_base, bet_size, leverage,
                    )
            except Exception as e:
                logger.warning("Optimizer prediction failed for %s: %s, using defaults", symbol, e)

        if not used_optimizer:
            # Fallback: hardcoded defaults
            stop_atr_mult = {
                "trending": 2.0,
                "mean_reverting": 1.5,
                "volatile": 2.5,
                "crisis": 3.0,
                "unknown": 2.0,
            }.get(regime, 2.0)

            tp_atr_base = self._ts.tp_ratios[0]  # 1.5R base

            # Kelly bet sizing
            edge = ml_probability - 0.5
            kelly_fraction = 2 * edge
            regime_mult = {
                "trending": 1.0,
                "mean_reverting": 0.8,
                "volatile": 0.6,
                "crisis": 0.3,
                "unknown": 0.5,
            }.get(regime, 0.5)
            bet_size = min(kelly_fraction * regime_mult * 0.5, self._ts.max_risk_per_trade)
            bet_size = max(0.005, bet_size)

            leverage = self._get_leverage(symbol, regime)

        # ── Stop loss ──
        stop_distance = stop_atr_mult * atr
        if direction == "long":
            stop_price = entry_price - stop_distance
        else:
            stop_price = entry_price + stop_distance

        stop_pct = (stop_distance / entry_price * 100) if entry_price > 0 else 0

        # ── Take profit levels ──
        if used_optimizer:
            # Optimizer predicts a single TP ATR; derive 3 levels as ratios of it
            tp_ratios = [tp_atr_base, tp_atr_base * 1.5, tp_atr_base * 2.5]
        else:
            tp_ratios = self._ts.tp_ratios  # [1.5, 2.5, 4.0] = R-multiples

        tp_prices = []
        rr_ratios = []
        for r in tp_ratios:
            tp_dist = r * stop_distance
            if direction == "long":
                tp = entry_price + tp_dist
            else:
                tp = entry_price - tp_dist
            tp_prices.append(round(tp, 2))
            rr_ratios.append(round(r, 2))

        tp1 = tp_prices[0] if len(tp_prices) > 0 else 0
        tp2 = tp_prices[1] if len(tp_prices) > 1 else 0
        tp3 = tp_prices[2] if len(tp_prices) > 2 else 0

        # ── Trailing stop ──
        trail_atr = self._ts.trail_stop_atr_mult * atr
        if direction == "long":
            trail_stop = entry_price - trail_atr
        else:
            trail_stop = entry_price + trail_atr

        # ── Position sizing ──
        account_size = self._ts.account_size
        dollar_risk = account_size * bet_size
        risk_pct = bet_size * 100

        if stop_distance > 0:
            position_size_shares = dollar_risk / stop_distance
        else:
            position_size_shares = 0

        position_value = position_size_shares * entry_price

        # ── Leverage ──
        effective_exposure = position_value * leverage

        # ── Context metrics ──
        daily_range = float(df["high"].iloc[-1] - df["low"].iloc[-1])

        vol_20 = df["volume"].tail(20).mean()
        volume_ratio = float(df["volume"].iloc[-1] / vol_20) if vol_20 > 0 else 1.0

        return FilteredSignal(
            signal_id=f"sig_{datetime.now():%Y%m%d_%H%M%S}_{uuid4().hex[:6]}",
            time=datetime.now(),
            symbol=symbol,
            direction=direction,
            strength=ml_probability,
            ml_probability=ml_probability,
            regime=regime,
            contributing_strategies=contributing,
            model_version=model_version,
            # Entry
            entry_price=round(entry_price, 2),
            entry_zone_low=round(entry_zone_low, 2),
            entry_zone_high=round(entry_zone_high, 2),
            # Stop
            stop_price=round(stop_price, 2),
            stop_distance=round(stop_distance, 2),
            stop_pct=round(stop_pct, 2),
            # Take profits
            tp1_price=tp1,
            tp2_price=tp2,
            tp3_price=tp3,
            partial_exit_pcts=self._ts.partial_exit_pcts,
            # Trailing stop
            trail_stop_price=round(trail_stop, 2),
            trail_stop_atr=round(trail_atr, 2),
            # R:R
            risk_reward_tp1=rr_ratios[0] if rr_ratios else 0,
            risk_reward_tp2=rr_ratios[1] if len(rr_ratios) > 1 else 0,
            risk_reward_tp3=rr_ratios[2] if len(rr_ratios) > 2 else 0,
            # Sizing
            bet_size=round(bet_size, 4),
            position_size_shares=round(position_size_shares, 1),
            position_value=round(position_value, 2),
            dollar_risk=round(dollar_risk, 2),
            risk_pct_of_account=round(risk_pct, 2),
            # Leverage
            leverage=leverage,
            effective_exposure=round(effective_exposure, 2),
            # Context
            atr=round(atr, 4),
            atr_pct=round(atr_pct, 2),
            daily_range=round(daily_range, 4),
            volume_ratio=round(volume_ratio, 2),
        )

    def _get_leverage(self, symbol: str, regime: str) -> float:
        """Determine appropriate leverage based on asset class and regime."""
        # Crypto
        if "-USD" in symbol:
            base_lev = self._ts.crypto_leverage
        # Futures
        elif symbol.endswith("=F") or symbol.endswith("=X"):
            base_lev = self._ts.futures_leverage
        # Equities (EGX / US)
        else:
            base_lev = self._ts.default_leverage

        # Reduce leverage in volatile/crisis regimes
        regime_adj = {
            "trending": 1.0,
            "mean_reverting": 0.8,
            "volatile": 0.5,
            "crisis": 0.3,
            "unknown": 0.7,
        }.get(regime, 0.7)

        return round(max(1.0, base_lev * regime_adj), 1)

    def _get_optimizer_features(
        self, df: pd.DataFrame, ml_probability: float, regime: str,
    ) -> Optional[pd.DataFrame]:
        """Build feature row for trade optimizer prediction."""
        try:
            from abacus.ml.data_prep import build_feature_matrix
            features = build_feature_matrix(
                df, use_crisis=True, use_garch=True, use_lstm=False,
            )
            if features.empty:
                return None
            # Take the last row and add ML probability + regime encoding
            row = features.iloc[[-1]].copy()
            row["ml_probability"] = ml_probability
            regime_map = {
                "trending": 0, "mean_reverting": 1,
                "volatile": 2, "crisis": 3, "unknown": 4,
            }
            row["regime_encoded"] = regime_map.get(regime, 4)
            return row
        except Exception as e:
            logger.debug("Failed to build optimizer features: %s", e)
            return None

    def scan_all(self, market: Optional[str] = None) -> dict[str, list[FilteredSignal]]:
        """Scan all symbols in the universe for signals.

        Args:
            market: Filter to specific market ("egx", "us", "crypto", "commodities").
                    None scans all markets.

        Returns:
            {symbol: [signals]} mapping.
        """
        results = {}
        symbols = self._get_symbols(market)

        logger.info("Scanning %d symbols for signals...", len(symbols))

        for sym_info in symbols:
            ticker = sym_info["ticker"]
            try:
                signals = self.generate_signals(ticker)
                if signals:
                    results[ticker] = signals
                    logger.info("Signal found: %s %s P=%.2f",
                               signals[0].direction.upper(), ticker, signals[0].ml_probability)
            except Exception as e:
                logger.error("Error scanning %s: %s", ticker, e)

        logger.info("Scan complete: %d symbols with signals out of %d scanned",
                    len(results), len(symbols))
        return results

    def run_daily(self) -> dict[str, list[FilteredSignal]]:
        """Run daily signal generation and push notifications."""
        logger.info("Running daily signal scan...")
        results = self.scan_all()

        # Send notifications
        all_signals = []
        for signals in results.values():
            all_signals.extend(signals)

        if all_signals and self._notifiers:
            for notifier in self._notifiers:
                try:
                    notifier.send_daily_summary(all_signals)
                except Exception as e:
                    logger.error("Notification failed: %s", e)

        return results

    def _fetch_data(self, symbol: str, period: str = "2y") -> pd.DataFrame:
        """Fetch historical data for signal generation."""
        import yfinance as yf
        ticker = yf.Ticker(symbol)
        df = ticker.history(period=period)
        if df.empty:
            return df
        df.columns = [c.lower() for c in df.columns]
        required = ["open", "high", "low", "close", "volume"]
        return df[[c for c in required if c in df.columns]]

    def _load_news(self, symbol: str) -> Optional[pd.DataFrame]:
        try:
            news_df = self.store.get_news(symbol=symbol)
            return news_df if not news_df.empty else None
        except Exception:
            return None

    def _detect_regime(self, df: pd.DataFrame) -> str:
        """Simple regime detection from recent data."""
        if len(df) < 50:
            return "unknown"

        returns = df["close"].pct_change().dropna()
        recent_vol = returns.tail(20).std() * np.sqrt(252)
        hist_vol = returns.std() * np.sqrt(252)

        # ADX-like trend strength
        high = df["high"].tail(50)
        low = df["low"].tail(50)
        close = df["close"].tail(50)
        tr = pd.concat([
            high - low,
            (high - close.shift(1)).abs(),
            (low - close.shift(1)).abs(),
        ], axis=1).max(axis=1)
        atr = tr.rolling(14).mean().iloc[-1]
        price_range = close.max() - close.min()
        trend_strength = price_range / (atr * 50) if atr > 0 else 0

        if recent_vol > hist_vol * 1.5:
            return "crisis" if recent_vol > 0.4 else "volatile"
        elif trend_strength > 0.3:
            return "trending"
        else:
            return "mean_reverting"

    def _determine_direction(self, info: dict, latest_idx) -> Optional[str]:
        """Determine trade direction from strategy consensus."""
        strategy_signals = info.get("strategy_signals", {})
        votes = 0
        for strat_name, sigs in strategy_signals.items():
            if isinstance(sigs, pd.Series) and latest_idx in sigs.index:
                votes += sigs.loc[latest_idx]

        if votes > 0:
            return "long"
        elif votes < 0:
            return "short"
        return None

    def _compute_bet_size(self, ml_prob: float, regime: str) -> float:
        """Kelly-inspired bet sizing with regime adjustment."""
        edge = ml_prob - 0.5
        kelly = 2 * edge
        regime_mult = {
            "trending": 1.0,
            "mean_reverting": 0.8,
            "volatile": 0.6,
            "crisis": 0.3,
            "unknown": 0.5,
        }
        mult = regime_mult.get(regime, 0.5)
        bet = kelly * mult * 0.5
        return round(max(0.05, min(0.5, bet)), 2)

    def _compute_atr(self, df: pd.DataFrame, period: int = 14) -> float:
        """Compute Average True Range."""
        high = df["high"].tail(period + 1)
        low = df["low"].tail(period + 1)
        close = df["close"].tail(period + 1)

        tr = pd.concat([
            high - low,
            (high - close.shift(1)).abs(),
            (low - close.shift(1)).abs(),
        ], axis=1).max(axis=1)

        return tr.rolling(period).mean().iloc[-1]

    def _store_signal(self, signal: FilteredSignal) -> None:
        """Store signal in DuckDB."""
        try:
            self.store.conn.execute("""
                INSERT INTO live_signals
                (signal_id, time, symbol, direction, strength, ml_probability,
                 bet_size, regime, contributing_strategies, status)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'pending')
            """, [
                signal.signal_id, signal.time, signal.symbol,
                signal.direction, signal.strength, signal.ml_probability,
                signal.bet_size, signal.regime,
                json.dumps(signal.contributing_strategies),
            ])
        except Exception as e:
            logger.error("Failed to store signal: %s", e)

    def _get_symbols(self, market: Optional[str] = None) -> list[dict]:
        """Get symbols from universe, optionally filtered by market."""
        symbols = []
        for mkt_name, mkt_data in self._universe.get("markets", {}).items():
            if market and mkt_name != market:
                continue
            symbols.extend(mkt_data.get("symbols", []))
        return symbols

    def _load_universe(self) -> dict:
        """Load symbol universe from JSON."""
        universe_path = Path(__file__).resolve().parent.parent.parent / "data" / "symbol_universe.json"
        if universe_path.exists():
            return json.loads(universe_path.read_text())
        return {"markets": {}}
