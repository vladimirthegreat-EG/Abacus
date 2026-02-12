"""Volatility regime detection strategy from Mandelbrot and Taleb.

Markets alternate between regimes — trending, mean-reverting, and chaotic.
This strategy detects the current regime and selects the appropriate
sub-strategy. Mandelbrot's fractal scaling and Taleb's volatility regime
concepts inform the regime detection logic.

Books:
  - Mandelbrot "Misbehavior of Markets" — fractal scaling, Hurst exponent proxy
  - Taleb "Dynamic Hedging" — volatility regimes, gamma scalping
  - De Prado "Advances in Financial ML" — entropy, structural breaks
  - Bodie "Investments" — efficient market periods vs anomalies
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from abacus.core.types import Signal, SignalType
from abacus.features import indicators as ind
from abacus.strategy.base import BaseStrategy, StrategyMeta


class RegimeFilterStrategy(BaseStrategy):
    """Regime-adaptive strategy that switches behavior based on market state.

    Detects three regimes:
      1. Trending: ADX > 25, efficiency ratio > 0.3 → trade breakouts
      2. Mean-reverting: ADX < 20, bandwidth narrow → trade BB reversion
      3. Chaotic: high entropy, extreme vol → stay flat or reduce size

    From Mandelbrot: "Markets are neither efficient nor irrational — they
    switch between states." This strategy respects that switching.
    """

    @property
    def meta(self) -> StrategyMeta:
        return StrategyMeta(
            name="regime_filter",
            description="Regime-adaptive strategy: trend/reversion/chaos detection",
            books=["mandelbrot_2004", "taleb_1997", "de_prado_2018", "bodie_2024"],
            domains=["regime_detection", "adaptive"],
            timeframes=["1d", "4h"],
            asset_classes=["crypto", "equity"],
        )

    def _default_params(self) -> dict:
        return {
            "adx_period": 14,
            "adx_trend": 25,
            "adx_range": 20,
            "er_period": 10,
            "er_trend": 0.3,
            "bb_period": 20,
            "bb_std": 2.0,
            "rsi_period": 14,
            "hvol_period": 20,
            "hvol_chaos": 0.60,  # annualized vol above 60% = chaotic
            "ema_fast": 9,
            "ema_slow": 21,
            "symbol": "UNKNOWN",
        }

    def generate_signals(self, df: pd.DataFrame) -> list[Signal]:
        p = self.params
        signals: list[Signal] = []

        close = df["close"]
        high = df["high"]
        low = df["low"]

        # Regime detection indicators
        adx_vals = ind.adx(high, low, close, p["adx_period"])
        er = ind.efficiency_ratio(close, p["er_period"])
        hvol = ind.historical_volatility(close, p["hvol_period"])
        bandwidth = ind.bollinger_bandwidth(close, p["bb_period"], p["bb_std"])

        # Sub-strategy indicators
        fast_ema = ind.ema(close, p["ema_fast"])
        slow_ema = ind.ema(close, p["ema_slow"])
        upper, middle, lower = ind.bollinger_bands(close, p["bb_period"], p["bb_std"])
        rsi_vals = ind.rsi(close, p["rsi_period"])

        for i in range(2, len(df)):
            if any(pd.isna(v.iloc[i]) for v in [adx_vals, er, fast_ema, slow_ema]):
                continue

            time = df.index[i] if isinstance(df.index, pd.DatetimeIndex) else df["time"].iloc[i]
            price = close.iloc[i]

            # Determine regime
            is_chaotic = not pd.isna(hvol.iloc[i]) and hvol.iloc[i] > p["hvol_chaos"]
            is_trending = adx_vals.iloc[i] > p["adx_trend"] and er.iloc[i] > p["er_trend"]
            is_ranging = adx_vals.iloc[i] < p["adx_range"]

            if is_chaotic:
                # Chaos regime: exit any positions, don't enter
                continue

            if is_trending:
                # Trending regime: EMA crossover
                prev_fast = fast_ema.iloc[i - 1]
                prev_slow = slow_ema.iloc[i - 1]
                cur_fast = fast_ema.iloc[i]
                cur_slow = slow_ema.iloc[i]

                if prev_fast <= prev_slow and cur_fast > cur_slow:
                    signals.append(self._make_signal(
                        time=time,
                        symbol=p["symbol"],
                        signal_type=SignalType.LONG,
                        strength=min(1.0, er.iloc[i]),
                        confidence=0.7,
                        regime="trending",
                        adx=adx_vals.iloc[i],
                        er=er.iloc[i],
                    ))
                elif prev_fast >= prev_slow and cur_fast < cur_slow:
                    signals.append(self._make_signal(
                        time=time,
                        symbol=p["symbol"],
                        signal_type=SignalType.SHORT,
                        strength=min(1.0, er.iloc[i]),
                        confidence=0.7,
                        regime="trending",
                        adx=adx_vals.iloc[i],
                        er=er.iloc[i],
                    ))

            elif is_ranging:
                # Mean-reversion regime: Bollinger bounce
                if not pd.isna(rsi_vals.iloc[i]) and not pd.isna(lower.iloc[i]):
                    if price <= lower.iloc[i] and rsi_vals.iloc[i] < 30:
                        signals.append(self._make_signal(
                            time=time,
                            symbol=p["symbol"],
                            signal_type=SignalType.LONG,
                            strength=0.7,
                            confidence=0.6,
                            regime="ranging",
                            adx=adx_vals.iloc[i],
                            rsi=rsi_vals.iloc[i],
                        ))
                    elif price >= upper.iloc[i] and rsi_vals.iloc[i] > 70:
                        signals.append(self._make_signal(
                            time=time,
                            symbol=p["symbol"],
                            signal_type=SignalType.SHORT,
                            strength=0.7,
                            confidence=0.6,
                            regime="ranging",
                            adx=adx_vals.iloc[i],
                            rsi=rsi_vals.iloc[i],
                        ))

        return signals
