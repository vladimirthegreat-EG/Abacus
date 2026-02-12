"""Pivot point reversal strategy from Person's methodology.

Person's "Candlestick and Pivot Point Trading Triggers" provides a
systematic framework for identifying support/resistance levels that
institutional traders watch. Combined with MACD for momentum timing.

Books:
  - Person "Candlestick and Pivot Point Trading Triggers" — pivot levels, candlestick
  - Kaufman "Trading Systems and Methods" — systematic entry/exit rules
  - Bodie "Investments" — support/resistance as equilibrium levels
"""

from __future__ import annotations

import pandas as pd

from abacus.core.types import Signal, SignalType
from abacus.features import indicators as ind
from abacus.strategy.base import BaseStrategy, StrategyMeta


class PivotPointStrategy(BaseStrategy):
    """Pivot point bounce/breakout strategy.

    Uses prior bar's high/low/close to compute pivot levels (Person).
    Buys at support (S1/S2) when MACD is positive,
    sells at resistance (R1/R2) when MACD is negative.

    From Person: "Pivot points represent the consensus of the previous
    session's activity and provide a roadmap for the current session."
    """

    @property
    def meta(self) -> StrategyMeta:
        return StrategyMeta(
            name="pivot_reversal",
            description="Person's pivot point levels with MACD momentum filter",
            books=["person_2007", "kaufman_2013", "bodie_2024"],
            domains=["mean_reversion", "support_resistance"],
            timeframes=["1d", "4h"],
            asset_classes=["crypto", "equity", "forex"],
        )

    def _default_params(self) -> dict:
        return {
            "macd_fast": 12,
            "macd_slow": 26,
            "macd_signal": 9,
            "proximity_pct": 0.003,  # within 0.3% of pivot level
            "atr_period": 14,
            "symbol": "UNKNOWN",
        }

    def generate_signals(self, df: pd.DataFrame) -> list[Signal]:
        p = self.params
        signals: list[Signal] = []

        close = df["close"]
        high = df["high"]
        low = df["low"]

        macd_line, macd_signal, macd_hist = ind.macd(close, p["macd_fast"], p["macd_slow"], p["macd_signal"])

        for i in range(2, len(df)):
            if pd.isna(macd_hist.iloc[i]):
                continue

            # Compute pivot levels from previous bar
            prev_h = high.iloc[i - 1]
            prev_l = low.iloc[i - 1]
            prev_c = close.iloc[i - 1]

            pivots = ind.pivot_points(
                pd.Series([prev_h]),
                pd.Series([prev_l]),
                pd.Series([prev_c]),
            )
            pivot = pivots["pivot"].iloc[0]
            s1 = pivots["s1"].iloc[0]
            s2 = pivots["s2"].iloc[0]
            r1 = pivots["r1"].iloc[0]
            r2 = pivots["r2"].iloc[0]

            time = df.index[i] if isinstance(df.index, pd.DatetimeIndex) else df["time"].iloc[i]
            price = close.iloc[i]
            prox = p["proximity_pct"]

            # Long: price near S1 or S2 + MACD turning positive
            if macd_hist.iloc[i] > 0 and macd_hist.iloc[i - 1] <= 0:
                # MACD just turned positive — look for support bounce
                near_s1 = abs(price - s1) / price < prox
                near_s2 = abs(price - s2) / price < prox
                near_pivot = abs(price - pivot) / price < prox and price >= pivot

                if near_s1 or near_s2 or near_pivot:
                    level = "s2" if near_s2 else ("s1" if near_s1 else "pivot")
                    strength = 0.7 + (0.15 if near_s2 else 0.0)  # deeper = stronger
                    signals.append(self._make_signal(
                        time=time,
                        symbol=p["symbol"],
                        signal_type=SignalType.LONG,
                        strength=strength,
                        confidence=0.6 + 0.1 * abs(macd_hist.iloc[i]),
                        pivot_level=level,
                        pivot=pivot, s1=s1, s2=s2, r1=r1, r2=r2,
                    ))

            # Short: price near R1 or R2 + MACD turning negative
            elif macd_hist.iloc[i] < 0 and macd_hist.iloc[i - 1] >= 0:
                near_r1 = abs(price - r1) / price < prox
                near_r2 = abs(price - r2) / price < prox
                near_pivot = abs(price - pivot) / price < prox and price <= pivot

                if near_r1 or near_r2 or near_pivot:
                    level = "r2" if near_r2 else ("r1" if near_r1 else "pivot")
                    strength = 0.7 + (0.15 if near_r2 else 0.0)
                    signals.append(self._make_signal(
                        time=time,
                        symbol=p["symbol"],
                        signal_type=SignalType.SHORT,
                        strength=strength,
                        confidence=0.6 + 0.1 * abs(macd_hist.iloc[i]),
                        pivot_level=level,
                        pivot=pivot, s1=s1, s2=s2, r1=r1, r2=r2,
                    ))

        return signals
