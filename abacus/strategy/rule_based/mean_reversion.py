"""Mean reversion strategies informed by Bodie, Hull, and statistical theory.

Prices oscillate around a mean — these strategies exploit deviations.
Bollinger Bands provide the statistical framework (mean ± σ),
RSI catches oversold/overbought extremes, and Stochastic confirms timing.

Books:
  - Bodie "Investments" — efficient market deviations, mean-variance framework
  - Hull "Options, Futures, and Other Derivatives" — volatility mean reversion
  - Mandelbrot "Misbehavior of Markets" — fat tails awareness (risk mgmt)
"""

from __future__ import annotations

import pandas as pd

from abacus.core.types import Signal, SignalType
from abacus.features import indicators as ind
from abacus.strategy.base import BaseStrategy, StrategyMeta


class BollingerReversionStrategy(BaseStrategy):
    """Bollinger Band mean reversion.

    Enter when price touches the outer band and RSI confirms oversold/overbought.
    Exit at the middle band (mean). Bollinger bandwidth filters for low-vol
    squeeze conditions where breakouts (not reversion) are more likely.

    From Bodie: prices revert to fair value when deviations exceed
    2 standard deviations — the statistical basis for this strategy.
    """

    @property
    def meta(self) -> StrategyMeta:
        return StrategyMeta(
            name="bollinger_reversion",
            description="Bollinger Band mean reversion with RSI confirmation",
            books=["bodie_2024", "hull_2022", "mandelbrot_2004"],
            domains=["mean_reversion", "volatility"],
            timeframes=["1d", "4h", "1h"],
            asset_classes=["crypto", "equity", "forex"],
        )

    def _default_params(self) -> dict:
        return {
            "bb_period": 20,
            "bb_std": 2.0,
            "rsi_period": 14,
            "rsi_oversold": 30,
            "rsi_overbought": 70,
            "bandwidth_min": 0.02,  # minimum bandwidth to avoid squeezes
            "symbol": "UNKNOWN",
        }

    def generate_signals(self, df: pd.DataFrame) -> list[Signal]:
        p = self.params
        signals: list[Signal] = []

        close = df["close"]
        upper, middle, lower = ind.bollinger_bands(close, p["bb_period"], p["bb_std"])
        rsi_vals = ind.rsi(close, p["rsi_period"])
        bandwidth = ind.bollinger_bandwidth(close, p["bb_period"], p["bb_std"])

        for i in range(1, len(df)):
            if any(pd.isna(v.iloc[i]) for v in [upper, middle, lower, rsi_vals, bandwidth]):
                continue

            # Skip during volatility squeeze — breakout more likely than reversion
            if bandwidth.iloc[i] < p["bandwidth_min"]:
                continue

            time = df.index[i] if isinstance(df.index, pd.DatetimeIndex) else df["time"].iloc[i]
            price = close.iloc[i]

            # Oversold: price at/below lower band + RSI oversold
            if price <= lower.iloc[i] and rsi_vals.iloc[i] < p["rsi_oversold"]:
                # How far below the band — stronger signal = deeper deviation
                deviation = (middle.iloc[i] - price) / (middle.iloc[i] - lower.iloc[i] + 1e-10)
                strength = min(1.0, deviation)
                confidence = min(1.0, (p["rsi_oversold"] - rsi_vals.iloc[i]) / p["rsi_oversold"])

                signals.append(self._make_signal(
                    time=time,
                    symbol=p["symbol"],
                    signal_type=SignalType.LONG,
                    strength=strength,
                    confidence=confidence,
                    rsi=rsi_vals.iloc[i],
                    bb_lower=lower.iloc[i],
                    bandwidth=bandwidth.iloc[i],
                ))

            # Overbought: price at/above upper band + RSI overbought
            elif price >= upper.iloc[i] and rsi_vals.iloc[i] > p["rsi_overbought"]:
                deviation = (price - middle.iloc[i]) / (upper.iloc[i] - middle.iloc[i] + 1e-10)
                strength = min(1.0, deviation)
                confidence = min(1.0, (rsi_vals.iloc[i] - p["rsi_overbought"]) / (100 - p["rsi_overbought"]))

                signals.append(self._make_signal(
                    time=time,
                    symbol=p["symbol"],
                    signal_type=SignalType.SHORT,
                    strength=strength,
                    confidence=confidence,
                    rsi=rsi_vals.iloc[i],
                    bb_upper=upper.iloc[i],
                    bandwidth=bandwidth.iloc[i],
                ))

        return signals


class RSIReversionStrategy(BaseStrategy):
    """RSI-based mean reversion with stochastic confirmation.

    Classic oversold/overbought strategy enhanced with Stochastic K/D
    crossover for timing and volume ratio for confirmation.

    From Person: "RSI divergences at extreme levels provide the
    highest-probability reversal setups."
    """

    @property
    def meta(self) -> StrategyMeta:
        return StrategyMeta(
            name="rsi_reversion",
            description="RSI extremes with stochastic crossover confirmation",
            books=["person_2007", "bodie_2024"],
            domains=["mean_reversion", "oscillator"],
            timeframes=["1d", "4h", "1h"],
            asset_classes=["crypto", "equity"],
        )

    def _default_params(self) -> dict:
        return {
            "rsi_period": 14,
            "rsi_oversold": 25,
            "rsi_overbought": 75,
            "stoch_k": 14,
            "stoch_d": 3,
            "stoch_oversold": 20,
            "stoch_overbought": 80,
            "volume_ratio_min": 1.2,  # require above-average volume
            "symbol": "UNKNOWN",
        }

    def generate_signals(self, df: pd.DataFrame) -> list[Signal]:
        p = self.params
        signals: list[Signal] = []

        close = df["close"]
        rsi_vals = ind.rsi(close, p["rsi_period"])
        stoch_k, stoch_d = ind.stochastic(df["high"], df["low"], close, p["stoch_k"], p["stoch_d"])
        vol_ratio = ind.volume_ratio(df["volume"])

        for i in range(2, len(df)):
            if any(pd.isna(v.iloc[i]) for v in [rsi_vals, stoch_k, stoch_d]):
                continue

            time = df.index[i] if isinstance(df.index, pd.DatetimeIndex) else df["time"].iloc[i]

            # Bullish: RSI oversold + Stochastic K crosses above D from below
            if (rsi_vals.iloc[i] < p["rsi_oversold"]
                    and stoch_k.iloc[i] < p["stoch_oversold"]
                    and stoch_k.iloc[i - 1] < stoch_d.iloc[i - 1]
                    and stoch_k.iloc[i] > stoch_d.iloc[i]):

                vol_conf = vol_ratio.iloc[i] >= p["volume_ratio_min"] if not pd.isna(vol_ratio.iloc[i]) else False
                strength = (p["rsi_oversold"] - rsi_vals.iloc[i]) / p["rsi_oversold"]
                confidence = 0.6 + (0.2 if vol_conf else 0.0) + 0.2 * strength

                signals.append(self._make_signal(
                    time=time,
                    symbol=p["symbol"],
                    signal_type=SignalType.LONG,
                    strength=strength,
                    confidence=confidence,
                    rsi=rsi_vals.iloc[i],
                    stoch_k=stoch_k.iloc[i],
                    volume_confirmed=vol_conf,
                ))

            # Bearish: RSI overbought + Stochastic K crosses below D from above
            elif (rsi_vals.iloc[i] > p["rsi_overbought"]
                  and stoch_k.iloc[i] > p["stoch_overbought"]
                  and stoch_k.iloc[i - 1] > stoch_d.iloc[i - 1]
                  and stoch_k.iloc[i] < stoch_d.iloc[i]):

                vol_conf = vol_ratio.iloc[i] >= p["volume_ratio_min"] if not pd.isna(vol_ratio.iloc[i]) else False
                strength = (rsi_vals.iloc[i] - p["rsi_overbought"]) / (100 - p["rsi_overbought"])
                confidence = 0.6 + (0.2 if vol_conf else 0.0) + 0.2 * strength

                signals.append(self._make_signal(
                    time=time,
                    symbol=p["symbol"],
                    signal_type=SignalType.SHORT,
                    strength=strength,
                    confidence=confidence,
                    rsi=rsi_vals.iloc[i],
                    stoch_k=stoch_k.iloc[i],
                    volume_confirmed=vol_conf,
                ))

        return signals
