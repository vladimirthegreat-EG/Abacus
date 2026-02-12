"""Technical indicator library for bar-level analysis.

Draws from:
  - Kaufman "Trading Systems and Methods" — adaptive moving averages, efficiency ratio
  - Person "Candlestick and Pivot Point Trading Triggers" — pivot points, candlestick patterns
  - Bodie "Investments" — standard deviation, Sharpe-related measures
  - Hull "Options, Futures" — historical volatility
  - De Prado "Advances in Financial ML" — CUSUM filter, entropy
"""

from __future__ import annotations

import math
from typing import Optional

import numpy as np
import pandas as pd


# ── Moving Averages ────────────────────────────────────────


def sma(series: pd.Series, period: int) -> pd.Series:
    """Simple Moving Average."""
    return series.rolling(window=period, min_periods=period).mean()


def ema(series: pd.Series, period: int) -> pd.Series:
    """Exponential Moving Average."""
    return series.ewm(span=period, adjust=False).mean()


def kama(series: pd.Series, period: int = 10,
         fast_sc: int = 2, slow_sc: int = 30) -> pd.Series:
    """Kaufman Adaptive Moving Average (KAMA).

    From Kaufman's "Trading Systems and Methods" — adapts smoothing
    based on the efficiency ratio (direction / volatility).
    """
    er = efficiency_ratio(series, period)
    fast_alpha = 2.0 / (fast_sc + 1)
    slow_alpha = 2.0 / (slow_sc + 1)
    sc = (er * (fast_alpha - slow_alpha) + slow_alpha) ** 2

    result = pd.Series(np.nan, index=series.index)
    start = series.first_valid_index()
    if start is None:
        return result

    loc = series.index.get_loc(start)
    first_valid = loc + period - 1
    if first_valid >= len(series):
        return result

    result.iloc[first_valid] = series.iloc[first_valid]
    for i in range(first_valid + 1, len(series)):
        result.iloc[i] = result.iloc[i - 1] + sc.iloc[i] * (series.iloc[i] - result.iloc[i - 1])

    return result


def efficiency_ratio(series: pd.Series, period: int = 10) -> pd.Series:
    """Kaufman's Efficiency Ratio — direction / volatility.

    ER = abs(close - close[n]) / sum(abs(close - close[1])) over n bars.
    Values near 1.0 indicate strong trend, near 0.0 indicate noise.
    """
    direction = (series - series.shift(period)).abs()
    volatility = series.diff().abs().rolling(window=period).sum()
    return (direction / volatility.replace(0, np.nan)).fillna(0)


# ── Oscillators ────────────────────────────────────────────


def rsi(series: pd.Series, period: int = 14) -> pd.Series:
    """Relative Strength Index."""
    delta = series.diff()
    gain = delta.where(delta > 0, 0.0)
    loss = (-delta).where(delta < 0, 0.0)
    avg_gain = gain.ewm(alpha=1 / period, min_periods=period).mean()
    avg_loss = loss.ewm(alpha=1 / period, min_periods=period).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    return 100.0 - (100.0 / (1.0 + rs))


def stochastic(high: pd.Series, low: pd.Series, close: pd.Series,
               k_period: int = 14, d_period: int = 3) -> tuple[pd.Series, pd.Series]:
    """Stochastic Oscillator (%K and %D)."""
    lowest_low = low.rolling(window=k_period).min()
    highest_high = high.rolling(window=k_period).max()
    k = 100.0 * (close - lowest_low) / (highest_high - lowest_low).replace(0, np.nan)
    d = k.rolling(window=d_period).mean()
    return k, d


def macd(series: pd.Series, fast: int = 12, slow: int = 26,
         signal: int = 9) -> tuple[pd.Series, pd.Series, pd.Series]:
    """MACD line, Signal line, Histogram."""
    fast_ema = ema(series, fast)
    slow_ema = ema(series, slow)
    macd_line = fast_ema - slow_ema
    signal_line = ema(macd_line, signal)
    histogram = macd_line - signal_line
    return macd_line, signal_line, histogram


# ── Volatility ─────────────────────────────────────────────


def atr(high: pd.Series, low: pd.Series, close: pd.Series,
        period: int = 14) -> pd.Series:
    """Average True Range."""
    prev_close = close.shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / period, min_periods=period).mean()


def bollinger_bands(series: pd.Series, period: int = 20,
                    num_std: float = 2.0) -> tuple[pd.Series, pd.Series, pd.Series]:
    """Bollinger Bands — upper, middle, lower.

    From Bodie's framework of mean ± standard deviation bands.
    """
    middle = sma(series, period)
    std = series.rolling(window=period).std()
    upper = middle + num_std * std
    lower = middle - num_std * std
    return upper, middle, lower


def bollinger_bandwidth(series: pd.Series, period: int = 20,
                        num_std: float = 2.0) -> pd.Series:
    """Bollinger Bandwidth — (upper - lower) / middle.

    Measures volatility squeeze. Low values suggest upcoming breakout.
    """
    upper, middle, lower = bollinger_bands(series, period, num_std)
    return (upper - lower) / middle.replace(0, np.nan)


def historical_volatility(series: pd.Series, period: int = 20,
                          annualize: int = 252) -> pd.Series:
    """Annualized historical volatility (Hull)."""
    log_returns = np.log(series / series.shift(1))
    return log_returns.rolling(window=period).std() * math.sqrt(annualize)


# ── Pivot Points (Person) ─────────────────────────────────


def pivot_points(high: pd.Series, low: pd.Series,
                 close: pd.Series) -> dict[str, pd.Series]:
    """Classic Pivot Points from Person's methodology.

    Returns dict with pivot, s1, s2, s3, r1, r2, r3.
    """
    pivot = (high + low + close) / 3
    r1 = 2 * pivot - low
    s1 = 2 * pivot - high
    r2 = pivot + (high - low)
    s2 = pivot - (high - low)
    r3 = high + 2 * (pivot - low)
    s3 = low - 2 * (high - pivot)
    return {"pivot": pivot, "r1": r1, "r2": r2, "r3": r3,
            "s1": s1, "s2": s2, "s3": s3}


# ── Trend Strength ─────────────────────────────────────────


def adx(high: pd.Series, low: pd.Series, close: pd.Series,
        period: int = 14) -> pd.Series:
    """Average Directional Index — trend strength (0-100)."""
    plus_dm = high.diff()
    minus_dm = -low.diff()
    plus_dm = plus_dm.where((plus_dm > minus_dm) & (plus_dm > 0), 0.0)
    minus_dm = minus_dm.where((minus_dm > plus_dm) & (minus_dm > 0), 0.0)

    atr_val = atr(high, low, close, period)
    plus_di = 100 * (plus_dm.ewm(alpha=1 / period).mean() / atr_val.replace(0, np.nan))
    minus_di = 100 * (minus_dm.ewm(alpha=1 / period).mean() / atr_val.replace(0, np.nan))

    dx = 100 * ((plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan))
    return dx.ewm(alpha=1 / period).mean()


# ── De Prado Filters ──────────────────────────────────────


def cusum_filter(series: pd.Series, threshold: float) -> pd.Series:
    """CUSUM filter from de Prado — detects structural breaks.

    Returns a boolean series where True marks a new event.
    Events are triggered when cumulative deviation exceeds threshold.
    """
    events = pd.Series(False, index=series.index)
    s_pos = 0.0
    s_neg = 0.0
    diff = series.diff().fillna(0)

    for i in range(1, len(series)):
        s_pos = max(0, s_pos + diff.iloc[i])
        s_neg = min(0, s_neg + diff.iloc[i])
        if s_pos > threshold:
            events.iloc[i] = True
            s_pos = 0.0
        elif s_neg < -threshold:
            events.iloc[i] = True
            s_neg = 0.0

    return events


def shannon_entropy(series: pd.Series, bins: int = 10) -> float:
    """Shannon entropy of a price series — information content measure.

    From de Prado: higher entropy = more random/efficient market.
    """
    counts, _ = np.histogram(series.dropna(), bins=bins)
    probs = counts / counts.sum()
    probs = probs[probs > 0]
    return -np.sum(probs * np.log2(probs))


# ── Volume Indicators ─────────────────────────────────────


def obv(close: pd.Series, volume: pd.Series) -> pd.Series:
    """On-Balance Volume."""
    direction = np.sign(close.diff()).fillna(0)
    return (direction * volume).cumsum()


def vwap(high: pd.Series, low: pd.Series, close: pd.Series,
         volume: pd.Series) -> pd.Series:
    """Volume Weighted Average Price."""
    typical = (high + low + close) / 3
    cum_tp_vol = (typical * volume).cumsum()
    cum_vol = volume.cumsum()
    return cum_tp_vol / cum_vol.replace(0, np.nan)


def volume_ratio(volume: pd.Series, period: int = 20) -> pd.Series:
    """Current volume / average volume — spike detection."""
    avg_vol = volume.rolling(window=period).mean()
    return volume / avg_vol.replace(0, np.nan)


# ── Composite Feature Builder ─────────────────────────────


def compute_all_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Compute a full suite of indicators on an OHLCV DataFrame.

    Expects columns: open, high, low, close, volume.
    Returns DataFrame with all indicator columns added.
    """
    result = df.copy()
    c = result["close"]
    h = result["high"]
    l = result["low"]
    v = result["volume"]

    # Moving averages
    result["sma_20"] = sma(c, 20)
    result["sma_50"] = sma(c, 50)
    result["ema_9"] = ema(c, 9)
    result["ema_21"] = ema(c, 21)
    result["kama_10"] = kama(c, 10)

    # Oscillators
    result["rsi_14"] = rsi(c, 14)
    macd_line, signal_line, hist = macd(c)
    result["macd"] = macd_line
    result["macd_signal"] = signal_line
    result["macd_hist"] = hist
    k, d = stochastic(h, l, c)
    result["stoch_k"] = k
    result["stoch_d"] = d

    # Volatility
    result["atr_14"] = atr(h, l, c, 14)
    upper, middle, lower = bollinger_bands(c)
    result["bb_upper"] = upper
    result["bb_middle"] = middle
    result["bb_lower"] = lower
    result["bb_width"] = bollinger_bandwidth(c)
    result["hvol_20"] = historical_volatility(c)

    # Trend
    result["adx_14"] = adx(h, l, c, 14)
    result["efficiency_ratio"] = efficiency_ratio(c)

    # Volume
    result["obv"] = obv(c, v)
    result["vwap"] = vwap(h, l, c, v)
    result["volume_ratio"] = volume_ratio(v)

    return result
