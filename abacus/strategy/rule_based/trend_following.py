"""Trend following strategies informed by Kaufman and de Prado.

Kaufman's Adaptive Moving Average (KAMA) adapts speed to market conditions.
De Prado's CUSUM filter provides event-based sampling.
Combined: trade only when both trend and structural break agree.

Books:
  - Kaufman "Trading Systems and Methods" — KAMA, efficiency ratio
  - De Prado "Advances in Financial ML" — CUSUM filter, event sampling
  - Person "Candlestick and Pivot Point" — confirmation via pivot levels
"""

from __future__ import annotations

import pandas as pd

from abacus.core.types import Signal, SignalType
from abacus.features import indicators as ind
from abacus.strategy.base import BaseStrategy, StrategyMeta


class KAMATrendStrategy(BaseStrategy):
    """Kaufman Adaptive Moving Average trend-following.

    KAMA accelerates in trending markets and decelerates in choppy markets.
    Entry: price crosses above/below KAMA + efficiency ratio confirms trend.
    Exit: reverse cross or efficiency ratio drops below threshold.

    From Kaufman Ch. 9: "The adaptive technique changes the smoothing
    constant based on noise" — this makes it inherently regime-aware.
    """

    @property
    def meta(self) -> StrategyMeta:
        return StrategyMeta(
            name="kama_trend",
            description="Kaufman Adaptive Moving Average with efficiency ratio filter",
            books=["kaufman_2013", "de_prado_2018"],
            domains=["trend_following"],
            timeframes=["1d", "4h"],
            asset_classes=["crypto", "equity"],
        )

    def _default_params(self) -> dict:
        return {
            "kama_period": 10,
            "fast_sc": 2,
            "slow_sc": 30,
            "er_threshold": 0.3,  # minimum efficiency ratio to trade
            "atr_period": 14,
            "cusum_threshold": 0.02,  # CUSUM filter threshold
            "symbol": "UNKNOWN",
        }

    def generate_signals(self, df: pd.DataFrame) -> list[Signal]:
        p = self.params
        signals: list[Signal] = []

        close = df["close"]
        kama_vals = ind.kama(close, p["kama_period"], p["fast_sc"], p["slow_sc"])
        er = ind.efficiency_ratio(close, p["kama_period"])
        atr_vals = ind.atr(df["high"], df["low"], close, p["atr_period"])

        # CUSUM events — only trade at structural breaks
        cusum_events = ind.cusum_filter(close, p["cusum_threshold"] * close.mean())

        for i in range(2, len(df)):
            if pd.isna(kama_vals.iloc[i]) or pd.isna(er.iloc[i]):
                continue

            # Only generate signals at CUSUM events (de Prado)
            if not cusum_events.iloc[i]:
                continue

            # Efficiency ratio must show trend (Kaufman)
            if er.iloc[i] < p["er_threshold"]:
                continue

            price = close.iloc[i]
            kama_val = kama_vals.iloc[i]
            prev_price = close.iloc[i - 1]
            prev_kama = kama_vals.iloc[i - 1]

            time = df.index[i] if isinstance(df.index, pd.DatetimeIndex) else df["time"].iloc[i]

            # Bullish: price crosses above KAMA
            if prev_price <= prev_kama and price > kama_val:
                strength = min(1.0, er.iloc[i])
                signals.append(self._make_signal(
                    time=time,
                    symbol=p["symbol"],
                    signal_type=SignalType.LONG,
                    strength=strength,
                    confidence=er.iloc[i],
                    kama=kama_val, er=er.iloc[i], atr=atr_vals.iloc[i],
                ))

            # Bearish: price crosses below KAMA
            elif prev_price >= prev_kama and price < kama_val:
                strength = min(1.0, er.iloc[i])
                signals.append(self._make_signal(
                    time=time,
                    symbol=p["symbol"],
                    signal_type=SignalType.SHORT,
                    strength=strength,
                    confidence=er.iloc[i],
                    kama=kama_val, er=er.iloc[i], atr=atr_vals.iloc[i],
                ))

        return signals


class DualMomentumStrategy(BaseStrategy):
    """Dual-timeframe momentum with ADX confirmation.

    Fast EMA vs Slow EMA for direction, ADX for trend strength.
    Only enters when both timeframes agree and trend is strong.

    From Kaufman: "Multiple time frames provide confirmation that
    reduces false signals in trending markets."
    """

    @property
    def meta(self) -> StrategyMeta:
        return StrategyMeta(
            name="dual_momentum",
            description="Dual EMA crossover with ADX trend strength filter",
            books=["kaufman_2013", "bodie_2024"],
            domains=["trend_following", "momentum"],
            timeframes=["1d", "4h"],
            asset_classes=["crypto", "equity"],
        )

    def _default_params(self) -> dict:
        return {
            "fast_ema": 9,
            "slow_ema": 21,
            "trend_ema": 50,
            "adx_period": 14,
            "adx_threshold": 25,  # ADX > 25 = trending
            "symbol": "UNKNOWN",
        }

    def generate_signals(self, df: pd.DataFrame) -> list[Signal]:
        p = self.params
        signals: list[Signal] = []

        close = df["close"]
        fast = ind.ema(close, p["fast_ema"])
        slow = ind.ema(close, p["slow_ema"])
        trend = ind.ema(close, p["trend_ema"])
        adx_vals = ind.adx(df["high"], df["low"], close, p["adx_period"])

        for i in range(2, len(df)):
            if any(pd.isna(v.iloc[i]) for v in [fast, slow, trend, adx_vals]):
                continue

            # ADX must confirm trending market
            if adx_vals.iloc[i] < p["adx_threshold"]:
                continue

            time = df.index[i] if isinstance(df.index, pd.DatetimeIndex) else df["time"].iloc[i]

            prev_fast = fast.iloc[i - 1]
            prev_slow = slow.iloc[i - 1]
            cur_fast = fast.iloc[i]
            cur_slow = slow.iloc[i]

            # Bullish crossover + above trend
            if prev_fast <= prev_slow and cur_fast > cur_slow and close.iloc[i] > trend.iloc[i]:
                strength = min(1.0, adx_vals.iloc[i] / 50.0)
                signals.append(self._make_signal(
                    time=time,
                    symbol=p["symbol"],
                    signal_type=SignalType.LONG,
                    strength=strength,
                    confidence=0.6 + 0.4 * (adx_vals.iloc[i] / 100.0),
                    adx=adx_vals.iloc[i],
                ))

            # Bearish crossover + below trend
            elif prev_fast >= prev_slow and cur_fast < cur_slow and close.iloc[i] < trend.iloc[i]:
                strength = min(1.0, adx_vals.iloc[i] / 50.0)
                signals.append(self._make_signal(
                    time=time,
                    symbol=p["symbol"],
                    signal_type=SignalType.SHORT,
                    strength=strength,
                    confidence=0.6 + 0.4 * (adx_vals.iloc[i] / 100.0),
                    adx=adx_vals.iloc[i],
                ))

        return signals
