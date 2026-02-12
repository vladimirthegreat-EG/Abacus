"""Volatility breakout strategies informed by Mandelbrot and Taleb.

Mandelbrot showed markets have fat tails and fractal scaling — volatility
clusters and breakouts carry more information than normal distribution assumes.
Taleb's work on convexity means we structure trades to benefit from
volatility expansion rather than mean reversion.

Books:
  - Mandelbrot "Misbehavior of Markets" — fractal markets, fat tails
  - Taleb "Dynamic Hedging" — volatility regimes, convexity
  - Hull "Options, Futures" — volatility modeling
  - De Prado "Advances in Financial ML" — entropy, information theory
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from abacus.core.types import Signal, SignalType
from abacus.features import indicators as ind
from abacus.strategy.base import BaseStrategy, StrategyMeta


class VolatilityBreakoutStrategy(BaseStrategy):
    """Bollinger squeeze breakout with volume confirmation.

    When Bollinger Bandwidth compresses below threshold (low volatility),
    a subsequent expansion signals a breakout. Direction determined by
    price relative to the middle band.

    From Mandelbrot: volatility clusters — periods of low volatility
    are followed by high volatility. This strategy exploits that clustering.
    """

    @property
    def meta(self) -> StrategyMeta:
        return StrategyMeta(
            name="volatility_breakout",
            description="Bollinger squeeze breakout with Mandelbrot's volatility clustering",
            books=["mandelbrot_2004", "taleb_1997", "hull_2022"],
            domains=["breakout", "volatility"],
            timeframes=["1d", "4h"],
            asset_classes=["crypto", "equity"],
        )

    def _default_params(self) -> dict:
        return {
            "bb_period": 20,
            "bb_std": 2.0,
            "squeeze_threshold": 0.03,   # bandwidth below this = squeeze
            "breakout_threshold": 0.05,  # bandwidth above this = expansion
            "volume_spike": 1.5,         # volume must be 1.5x average
            "lookback_squeeze": 5,       # minimum bars in squeeze
            "symbol": "UNKNOWN",
        }

    def generate_signals(self, df: pd.DataFrame) -> list[Signal]:
        p = self.params
        signals: list[Signal] = []

        close = df["close"]
        upper, middle, lower = ind.bollinger_bands(close, p["bb_period"], p["bb_std"])
        bandwidth = ind.bollinger_bandwidth(close, p["bb_period"], p["bb_std"])
        vol_ratio = ind.volume_ratio(df["volume"])

        # Track squeeze state
        squeeze_bars = 0

        for i in range(1, len(df)):
            if pd.isna(bandwidth.iloc[i]):
                continue

            # Count consecutive squeeze bars
            if bandwidth.iloc[i] < p["squeeze_threshold"]:
                squeeze_bars += 1
                continue
            else:
                was_squeezed = squeeze_bars >= p["lookback_squeeze"]
                squeeze_bars = 0

            if not was_squeezed:
                continue

            # Squeeze just ended — look for breakout direction
            if bandwidth.iloc[i] < p["breakout_threshold"]:
                continue

            # Volume confirmation (Mandelbrot: breakouts on volume are real)
            has_volume = not pd.isna(vol_ratio.iloc[i]) and vol_ratio.iloc[i] >= p["volume_spike"]
            if not has_volume:
                continue

            time = df.index[i] if isinstance(df.index, pd.DatetimeIndex) else df["time"].iloc[i]
            price = close.iloc[i]

            strength = min(1.0, bandwidth.iloc[i] / 0.10)
            confidence = 0.5 + 0.3 * min(1.0, vol_ratio.iloc[i] / 3.0)

            if price > upper.iloc[i]:
                signals.append(self._make_signal(
                    time=time,
                    symbol=p["symbol"],
                    signal_type=SignalType.LONG,
                    strength=strength,
                    confidence=confidence + 0.1,
                    bandwidth=bandwidth.iloc[i],
                    volume_ratio=vol_ratio.iloc[i],
                ))
            elif price < lower.iloc[i]:
                signals.append(self._make_signal(
                    time=time,
                    symbol=p["symbol"],
                    signal_type=SignalType.SHORT,
                    strength=strength,
                    confidence=confidence + 0.1,
                    bandwidth=bandwidth.iloc[i],
                    volume_ratio=vol_ratio.iloc[i],
                ))

        return signals


class ChannelBreakoutStrategy(BaseStrategy):
    """Donchian channel breakout (turtle-trading inspired).

    Buy when price breaks above N-day high, sell when breaks below N-day low.
    Enhanced with ATR-based position sizing and volatility regime filter.

    From Kaufman: channel breakouts are the simplest trend-following system
    and form the basis of the famous Turtle Trading system.
    ATR normalization from Hull ensures position sizing adapts to volatility.
    """

    @property
    def meta(self) -> StrategyMeta:
        return StrategyMeta(
            name="channel_breakout",
            description="Donchian channel breakout with ATR volatility filter",
            books=["kaufman_2013", "hull_2022", "mandelbrot_2004"],
            domains=["breakout", "trend_following"],
            timeframes=["1d", "4h"],
            asset_classes=["crypto", "equity"],
        )

    def _default_params(self) -> dict:
        return {
            "entry_period": 20,   # breakout lookback
            "exit_period": 10,    # exit lookback (shorter = tighter)
            "atr_period": 14,
            "hvol_period": 20,
            "hvol_max": 0.80,     # skip if annualized vol > 80%
            "symbol": "UNKNOWN",
        }

    def generate_signals(self, df: pd.DataFrame) -> list[Signal]:
        p = self.params
        signals: list[Signal] = []

        close = df["close"]
        high = df["high"]
        low = df["low"]

        entry_high = high.rolling(p["entry_period"]).max()
        entry_low = low.rolling(p["entry_period"]).min()
        exit_high = high.rolling(p["exit_period"]).max()
        exit_low = low.rolling(p["exit_period"]).min()
        atr_vals = ind.atr(high, low, close, p["atr_period"])
        hvol = ind.historical_volatility(close, p["hvol_period"])

        position = 0  # 1 = long, -1 = short, 0 = flat

        for i in range(p["entry_period"] + 1, len(df)):
            if pd.isna(entry_high.iloc[i - 1]) or pd.isna(atr_vals.iloc[i]):
                continue

            # Volatility regime filter (Mandelbrot: respect extreme vol regimes)
            if not pd.isna(hvol.iloc[i]) and hvol.iloc[i] > p["hvol_max"]:
                continue

            time = df.index[i] if isinstance(df.index, pd.DatetimeIndex) else df["time"].iloc[i]
            price = close.iloc[i]

            # Entry signals
            if position <= 0 and price > entry_high.iloc[i - 1]:
                strength = min(1.0, atr_vals.iloc[i] / (price * 0.02 + 1e-10))
                signals.append(self._make_signal(
                    time=time,
                    symbol=p["symbol"],
                    signal_type=SignalType.LONG,
                    strength=strength,
                    confidence=0.65,
                    channel_high=entry_high.iloc[i - 1],
                    atr=atr_vals.iloc[i],
                ))
                position = 1

            elif position >= 0 and price < entry_low.iloc[i - 1]:
                strength = min(1.0, atr_vals.iloc[i] / (price * 0.02 + 1e-10))
                signals.append(self._make_signal(
                    time=time,
                    symbol=p["symbol"],
                    signal_type=SignalType.SHORT,
                    strength=strength,
                    confidence=0.65,
                    channel_low=entry_low.iloc[i - 1],
                    atr=atr_vals.iloc[i],
                ))
                position = -1

            # Exit signals
            elif position == 1 and price < exit_low.iloc[i - 1]:
                signals.append(self._make_signal(
                    time=time,
                    symbol=p["symbol"],
                    signal_type=SignalType.EXIT,
                    strength=0.8,
                    confidence=0.7,
                    reason="exit_channel_low",
                ))
                position = 0

            elif position == -1 and price > exit_high.iloc[i - 1]:
                signals.append(self._make_signal(
                    time=time,
                    symbol=p["symbol"],
                    signal_type=SignalType.EXIT,
                    strength=0.8,
                    confidence=0.7,
                    reason="exit_channel_high",
                ))
                position = 0

        return signals
