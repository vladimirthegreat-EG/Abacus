"""ML data preparation — build the feature matrix that teaches the model WHEN to trade.

The core insight from de Prado: strategy signals tell you WHAT direction,
but the model needs to learn WHEN those signals are worth acting on.

Feature groups:
  1. Technical indicators (25+) — from Kaufman, Person, Hull, Bodie
  2. Strategy signals — which strategies fired, strength, confidence
  3. Regime features — ADX, ER, volatility, bandwidth (Mandelbrot, Taleb)
  4. Fractionally differentiated prices — memory-preserving stationarity (de Prado)
  5. Cross-sectional — lagged returns, momentum at multiple horizons
  6. News sentiment (9) — Finnhub/FinBERT scores aligned via event_time
  7. Crisis detection (4) — historical crisis fingerprint similarity
  8. GARCH volatility (7) — forward-looking conditional vol from GARCH/GJR/EGARCH
  9. LSTM direction (5) — neural price direction, magnitude, confidence

Target: triple-barrier label (de Prado Ch. 3)
  1 = profitable trade (hit profit-take barrier)
  0 = unprofitable (hit stop-loss or timed out negative)
"""

from __future__ import annotations

import logging
from typing import Optional

import numpy as np
import pandas as pd

from abacus.features import indicators as ind
from abacus.features.labeling import (
    fractional_diff,
    get_daily_volatility,
    triple_barrier_labels,
)

logger = logging.getLogger(__name__)


def build_feature_matrix(
    df: pd.DataFrame,
    strategy_signals: Optional[dict[str, pd.DataFrame]] = None,
    frac_diff_d: float = 0.4,
    news_df: Optional[pd.DataFrame] = None,
    use_crisis: bool = False,
    use_garch: bool = False,
    use_lstm: bool = False,
    primary_signals: Optional[pd.Series] = None,
    lstm_model_path: Optional[str] = None,
) -> pd.DataFrame:
    """Build the complete feature matrix from OHLCV data.

    Args:
        df: OHLCV DataFrame with columns: open, high, low, close, volume.
            Index should be DatetimeIndex.
        strategy_signals: Optional dict of strategy_name -> DataFrame with
            columns [signal_type, strength, confidence] indexed by time.
        frac_diff_d: Fractional differentiation order (de Prado recommends 0.3-0.5).
        news_df: Optional news DataFrame from DataStore.get_news(). If provided,
            computes Group 6 news sentiment features (9 features).
        use_crisis: If True, compute Group 7 crisis detection features (4 features).
        use_garch: If True, compute Group 8 GARCH volatility features (7 features).
        use_lstm: If True, compute Group 9 LSTM direction features (5 features).
        primary_signals: Combined primary signals for LSTM agreement feature.
        lstm_model_path: Path to saved/save LSTM model.

    Returns:
        DataFrame with all features, NaN rows from warmup dropped.
    """
    features = pd.DataFrame(index=df.index)
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    # ── Group 1: Technical Indicators ────────────────────

    # Moving averages
    features["sma_10"] = ind.sma(close, 10)
    features["sma_20"] = ind.sma(close, 20)
    features["sma_50"] = ind.sma(close, 50)
    features["ema_9"] = ind.ema(close, 9)
    features["ema_21"] = ind.ema(close, 21)
    features["kama_10"] = ind.kama(close, 10)

    # Price relative to MAs (normalized)
    features["price_vs_sma20"] = (close - features["sma_20"]) / features["sma_20"]
    features["price_vs_sma50"] = (close - features["sma_50"]) / features["sma_50"]
    features["price_vs_kama"] = (close - features["kama_10"]) / features["kama_10"]

    # Oscillators
    features["rsi_14"] = ind.rsi(close, 14)
    features["rsi_7"] = ind.rsi(close, 7)
    macd_line, macd_sig, macd_hist = ind.macd(close)
    features["macd"] = macd_line
    features["macd_signal"] = macd_sig
    features["macd_hist"] = macd_hist
    stoch_k, stoch_d = ind.stochastic(high, low, close)
    features["stoch_k"] = stoch_k
    features["stoch_d"] = stoch_d

    # Volatility
    features["atr_14"] = ind.atr(high, low, close, 14)
    features["atr_norm"] = features["atr_14"] / close  # normalized ATR
    upper, middle, lower = ind.bollinger_bands(close)
    features["bb_position"] = (close - lower) / (upper - lower)  # 0=lower, 1=upper
    features["bb_width"] = ind.bollinger_bandwidth(close)
    features["hvol_20"] = ind.historical_volatility(close, 20)
    features["hvol_10"] = ind.historical_volatility(close, 10)

    # Trend strength
    features["adx_14"] = ind.adx(high, low, close, 14)
    features["er_10"] = ind.efficiency_ratio(close, 10)
    features["er_20"] = ind.efficiency_ratio(close, 20)

    # Volume features
    features["obv"] = ind.obv(close, volume)
    features["volume_ratio"] = ind.volume_ratio(volume, 20)
    features["volume_ratio_5"] = ind.volume_ratio(volume, 5)

    # ── Group 2: Returns at Multiple Horizons ────────────

    features["ret_1"] = close.pct_change(1)
    features["ret_3"] = close.pct_change(3)
    features["ret_5"] = close.pct_change(5)
    features["ret_10"] = close.pct_change(10)
    features["ret_20"] = close.pct_change(20)

    # Return volatility
    features["ret_std_5"] = close.pct_change().rolling(5).std()
    features["ret_std_20"] = close.pct_change().rolling(20).std()

    # Skewness and kurtosis (Mandelbrot: fat tails matter)
    features["ret_skew_20"] = close.pct_change().rolling(20).skew()
    features["ret_kurt_20"] = close.pct_change().rolling(20).kurt()

    # ── Group 3: Regime Features ─────────────────────────

    # Volatility regime (Mandelbrot: clustering)
    features["vol_regime"] = (features["hvol_20"] > features["hvol_20"].rolling(60).median()).astype(int)

    # Trend regime (Kaufman: efficiency)
    features["trend_regime"] = ((features["adx_14"] > 25) & (features["er_10"] > 0.3)).astype(int)

    # Mean-reversion regime
    features["range_regime"] = (features["adx_14"] < 20).astype(int)

    # Volatility compression (breakout setup)
    features["squeeze"] = (features["bb_width"] < features["bb_width"].rolling(60).quantile(0.1)).astype(int)

    # ── Group 4: Fractionally Differentiated Price ───────
    # (De Prado Ch. 5: preserve memory while achieving stationarity)

    features["frac_diff_close"] = fractional_diff(close, d=frac_diff_d)
    features["frac_diff_volume"] = fractional_diff(volume.astype(float), d=frac_diff_d)

    # ── Group 5: Strategy Signal Features ────────────────

    if strategy_signals:
        for strat_name, sig_df in strategy_signals.items():
            prefix = strat_name[:12]
            # Binary: did this strategy fire?
            features[f"sig_{prefix}"] = 0
            # Strength and confidence
            features[f"str_{prefix}"] = 0.0
            features[f"conf_{prefix}"] = 0.0

            for idx in sig_df.index:
                if idx in features.index:
                    features.loc[idx, f"sig_{prefix}"] = (
                        1 if sig_df.loc[idx, "signal_type"] == "long"
                        else -1 if sig_df.loc[idx, "signal_type"] == "short"
                        else 0
                    )
                    features.loc[idx, f"str_{prefix}"] = sig_df.loc[idx, "strength"]
                    features.loc[idx, f"conf_{prefix}"] = sig_df.loc[idx, "confidence"]

            # Rolling signal count (how many signals in last N bars)
            features[f"cnt_{prefix}"] = (features[f"sig_{prefix}"] != 0).rolling(10).sum()

    # ── Group 6: News Sentiment Features ──────────────────
    # (Finnhub/FinBERT sentiment aligned via event_time)

    if news_df is not None and not news_df.empty:
        from abacus.features.news_features import compute_news_features
        news_feats = compute_news_features(df, news_df, lookback_hours=24)
        for col in news_feats.columns:
            features[col] = news_feats[col]
        logger.info("Added %d news sentiment features (Group 6)", len(news_feats.columns))
    else:
        logger.info("No news data provided — Group 6 features skipped")

    # ── Group 7: Crisis Detection Features ──────────────
    # (Historical crisis fingerprint similarity)

    if use_crisis:
        from abacus.features.crisis_features import compute_crisis_features
        crisis_feats = compute_crisis_features(df)
        for col in crisis_feats.columns:
            features[col] = crisis_feats[col]
        logger.info("Added %d crisis detection features (Group 7)", len(crisis_feats.columns))
    else:
        logger.info("Crisis detection disabled — Group 7 features skipped")

    # ── Group 8: GARCH Volatility Features ──────────────
    # (Forward-looking conditional volatility from GARCH/GJR/EGARCH)

    if use_garch:
        from abacus.features.garch_features import compute_garch_features
        garch_feats = compute_garch_features(df)
        for col in garch_feats.columns:
            features[col] = garch_feats[col]
        logger.info("Added %d GARCH volatility features (Group 8)", len(garch_feats.columns))
    else:
        logger.info("GARCH forecasting disabled — Group 8 features skipped")

    # ── Group 9: LSTM Direction Features ───────────────────
    # (Neural price direction, magnitude, confidence)

    if use_lstm:
        from abacus.features.lstm_features import compute_lstm_features
        returns = df["close"].pct_change().shift(-1)  # forward 1-bar return
        lstm_feats = compute_lstm_features(
            features, returns,
            primary_signals=primary_signals,
            model_path=lstm_model_path,
        )
        for col in lstm_feats.columns:
            features[col] = lstm_feats[col]
        logger.info("Added %d LSTM direction features (Group 9)", len(lstm_feats.columns))
    else:
        logger.info("LSTM forecasting disabled — Group 9 features skipped")

    # ── Cleanup ──────────────────────────────────────────

    # Drop warmup rows
    features = features.iloc[50:].copy()  # first 50 bars are warmup for indicators

    logger.info("Feature matrix: %d rows x %d columns", len(features), len(features.columns))
    return features


def build_labels(
    df: pd.DataFrame,
    primary_signals: Optional[pd.Series] = None,
    pt_sl: tuple[float, float] = (2.0, 2.0),
    num_days: int = 10,
    min_ret: float = 0.0,
) -> pd.DataFrame:
    """Build triple-barrier labels for training.

    If primary_signals provided, labels only at signal events (meta-labeling).
    Otherwise, labels every bar (standard supervised learning).

    Args:
        df: OHLCV data.
        primary_signals: Series of 1 (long), -1 (short) at signal times.
            If None, samples every bar.
        pt_sl: (profit-take multiplier, stop-loss multiplier) in terms of daily vol.
        num_days: Vertical barrier in bars.
        min_ret: Minimum return threshold.

    Returns:
        DataFrame with columns: label (0/1), ret, barrier, side.
    """
    close = df["close"]
    volatility = get_daily_volatility(close)

    if primary_signals is not None:
        # Meta-labeling: only at signal events
        events = primary_signals != 0
    else:
        # Sample every bar
        events = pd.Series(True, index=close.index)

    # Apply triple barrier
    labels_df = triple_barrier_labels(
        close=close,
        events=events,
        pt_sl=pt_sl,
        min_ret=min_ret,
        num_days=num_days,
        volatility=volatility,
    )

    if labels_df.empty:
        return labels_df

    # For meta-labeling: convert to binary (1 = correct, 0 = wrong)
    if primary_signals is not None:
        # The primary model said direction, did the price agree?
        meta_labels = pd.Series(0, index=labels_df.index)
        for idx in labels_df.index:
            if idx not in primary_signals.index:
                continue
            direction = primary_signals[idx]
            ret = labels_df.loc[idx, "ret"]
            # Correct if: long and positive return, or short and negative return
            if (direction > 0 and ret > 0) or (direction < 0 and ret < 0):
                meta_labels[idx] = 1
        labels_df["meta_label"] = meta_labels
    else:
        # Standard label: 1 = up, 0 = down/flat
        labels_df["meta_label"] = (labels_df["label"] > 0).astype(int)

    return labels_df


def generate_strategy_signals(
    df: pd.DataFrame,
    symbol: str = "UNKNOWN",
) -> tuple[dict[str, pd.DataFrame], pd.Series]:
    """Run all strategies and collect their signals as features.

    Returns:
        (strategy_signals_dict, combined_primary_signal)
        - strategy_signals_dict: {name: DataFrame(signal_type, strength, confidence)}
        - combined_primary_signal: Series of 1/-1/0 from majority vote
    """
    from abacus.strategy.registry import STRATEGY_REGISTRY, get_strategy

    all_signals: dict[str, pd.DataFrame] = {}
    # Track signal counts per bar for majority vote
    long_counts = pd.Series(0, index=df.index, dtype=int)
    short_counts = pd.Series(0, index=df.index, dtype=int)

    for name in STRATEGY_REGISTRY:
        try:
            strat = get_strategy(name, params={"symbol": symbol})
            signals = strat.generate_signals(df)

            if not signals:
                continue

            rows = []
            for s in signals:
                sig_type = "long" if s.signal_type.value == "long" else (
                    "short" if s.signal_type.value == "short" else "exit")
                rows.append({
                    "time": s.time,
                    "signal_type": sig_type,
                    "strength": s.strength,
                    "confidence": s.confidence,
                })

            sig_df = pd.DataFrame(rows).set_index("time")
            all_signals[name] = sig_df

            # Count for majority vote
            for s in signals:
                if s.time in df.index:
                    if s.signal_type.value == "long":
                        long_counts[s.time] += 1
                    elif s.signal_type.value == "short":
                        short_counts[s.time] += 1

        except Exception as e:
            logger.warning("Strategy %s failed: %s", name, e)

    # Combined primary signal: majority vote with window
    # Use a 3-bar window for aggregation
    long_rolling = long_counts.rolling(3, min_periods=1).sum()
    short_rolling = short_counts.rolling(3, min_periods=1).sum()

    primary = pd.Series(0, index=df.index, dtype=int)
    # Signal where at least 2 strategies agree within 3 bars
    primary[long_rolling >= 2] = 1
    primary[short_rolling >= 2] = -1
    # If both, take the stronger side
    both = (long_rolling >= 2) & (short_rolling >= 2)
    primary[both & (long_rolling > short_rolling)] = 1
    primary[both & (short_rolling > long_rolling)] = -1
    primary[both & (long_rolling == short_rolling)] = 0

    logger.info("Generated signals from %d strategies. Primary signals: %d long, %d short",
                len(all_signals), (primary == 1).sum(), (primary == -1).sum())

    return all_signals, primary


def prepare_training_data(
    df: pd.DataFrame,
    symbol: str = "UNKNOWN",
    pt_sl: tuple[float, float] = (2.0, 2.0),
    num_days: int = 10,
    frac_diff_d: float = 0.4,
    news_df: Optional[pd.DataFrame] = None,
    use_crisis: bool = False,
    use_garch: bool = False,
    use_lstm: bool = False,
    lstm_model_path: Optional[str] = None,
) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    """Full pipeline: OHLCV → features + labels ready for training.

    Returns:
        (X, y, info)
        - X: Feature matrix
        - y: Binary labels (1 = take the trade, 0 = skip)
        - info: Additional columns (return, barrier type, side)
    """
    logger.info("Step 1/4: Generating strategy signals...")
    strategy_signals, primary = generate_strategy_signals(df, symbol)

    news_info = f" + {9 if news_df is not None and not news_df.empty else 0} news" if news_df is not None else ""
    logger.info("Step 2/4: Building feature matrix (%d indicators + %d strategy features%s)...",
                45, len(strategy_signals) * 4, news_info)
    X = build_feature_matrix(df, strategy_signals, frac_diff_d, news_df=news_df,
                             use_crisis=use_crisis, use_garch=use_garch,
                             use_lstm=use_lstm, primary_signals=primary,
                             lstm_model_path=lstm_model_path)

    logger.info("Step 3/4: Building triple-barrier labels...")
    labels = build_labels(df, primary, pt_sl=pt_sl, num_days=num_days)

    logger.info("Step 4/4: Aligning features and labels...")

    # Align: only keep rows that have both features and labels
    common_idx = X.index.intersection(labels.index)
    X = X.loc[common_idx]
    y = labels.loc[common_idx, "meta_label"]
    info = labels.loc[common_idx, ["ret", "label", "barrier"]]

    # Handle NaN features intelligently instead of dropping all rows
    # Step 1: Drop columns that are mostly NaN (> 50% missing)
    # EXCEPT structurally sparse features (news_*, crisis_*, garch_*, lstm_*)
    # — these are NaN when no data exists, which is informative for tree models
    _SPARSE_PREFIXES = ("news_", "crisis_", "garch_", "lstm_")
    nan_frac = X.isna().mean()
    bad_cols = [
        col for col in nan_frac[nan_frac > 0.5].index
        if not col.startswith(_SPARSE_PREFIXES)
    ]
    if bad_cols:
        logger.info("Dropping %d columns with >50%% NaN: %s", len(bad_cols), bad_cols)
        X = X.drop(columns=bad_cols)

    # Step 2: Forward-fill then fill remaining NaN with 0
    # Forward-fill is appropriate for features that are just "warming up"
    # News/crisis/GARCH/LSTM features keep NaN — LightGBM handles natively
    sparse_cols = [c for c in X.columns if c.startswith(_SPARSE_PREFIXES)]
    dense_cols = [c for c in X.columns if c not in sparse_cols]

    nan_before = X[dense_cols].isna().sum().sum()
    X[dense_cols] = X[dense_cols].ffill().fillna(0)
    nan_after = X[dense_cols].isna().sum().sum()
    logger.info("Filled %d NaN values in dense features (%d remaining)", nan_before - nan_after, nan_after)
    if sparse_cols:
        sparse_coverage = X[sparse_cols].notna().mean().mean() * 100
        logger.info("Sparse features (%d cols): %.1f%% coverage (NaN = no data, handled by tree models)",
                    len(sparse_cols), sparse_coverage)

    # Step 3: Drop any rows that still have NaN in labels
    valid = y.notna()
    X = X[valid]
    y = y[valid]
    info = info[valid]

    logger.info("Training data ready: %d samples, %d features, %.1f%% positive",
                len(X), len(X.columns), y.mean() * 100 if len(y) > 0 else 0)

    return X, y, info
