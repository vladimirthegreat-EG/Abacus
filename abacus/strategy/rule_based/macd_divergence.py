"""MACD divergence strategy with volume confirmation.

Divergence between price and MACD is one of the most reliable reversal signals.
When price makes a new high but MACD doesn't (bearish divergence), or price
makes a new low but MACD doesn't (bullish divergence), a reversal is likely.

Books:
  - Person "Candlestick and Pivot Point Trading Triggers" — MACD divergence rules
  - Kaufman "Trading Systems and Methods" — divergence as a systematic signal
  - Hull "Options, Futures" — signal confirmation via derivatives pricing
"""

from __future__ import annotations

import pandas as pd

from abacus.core.types import Signal, SignalType
from abacus.features import indicators as ind
from abacus.strategy.base import BaseStrategy, StrategyMeta


class MACDDivergenceStrategy(BaseStrategy):
    """MACD divergence with OBV confirmation.

    Detects when price and MACD histogram diverge — a sign that momentum
    is weakening. On-Balance Volume confirms whether the divergence
    has institutional backing.

    From Person: "Divergences between price and MACD are the single
    most reliable setup for catching trend reversals."
    """

    @property
    def meta(self) -> StrategyMeta:
        return StrategyMeta(
            name="macd_divergence",
            description="MACD histogram divergence with OBV volume confirmation",
            books=["person_2007", "kaufman_2013", "hull_2022"],
            domains=["momentum", "divergence"],
            timeframes=["1d", "4h", "1h"],
            asset_classes=["crypto", "equity", "forex"],
        )

    def _default_params(self) -> dict:
        return {
            "macd_fast": 12,
            "macd_slow": 26,
            "macd_signal": 9,
            "lookback": 10,       # bars to look back for divergence
            "atr_period": 14,
            "symbol": "UNKNOWN",
        }

    def generate_signals(self, df: pd.DataFrame) -> list[Signal]:
        p = self.params
        signals: list[Signal] = []

        close = df["close"]
        macd_line, macd_sig, macd_hist = ind.macd(close, p["macd_fast"], p["macd_slow"], p["macd_signal"])
        obv_vals = ind.obv(close, df["volume"])

        lookback = p["lookback"]

        for i in range(lookback + 1, len(df)):
            if pd.isna(macd_hist.iloc[i]):
                continue

            time = df.index[i] if isinstance(df.index, pd.DatetimeIndex) else df["time"].iloc[i]
            price = close.iloc[i]

            # Window for divergence detection
            price_window = close.iloc[i - lookback:i + 1]
            macd_window = macd_hist.iloc[i - lookback:i + 1]

            # Bullish divergence: price makes lower low, MACD makes higher low
            price_new_low = price <= price_window.min()
            macd_higher_low = macd_hist.iloc[i] > macd_window.min() and macd_hist.iloc[i] < 0

            if price_new_low and macd_higher_low:
                # Confirm with MACD histogram turning positive
                if macd_hist.iloc[i] > macd_hist.iloc[i - 1]:
                    # OBV confirmation: volume supporting the reversal
                    obv_rising = obv_vals.iloc[i] > obv_vals.iloc[i - 3] if i >= 3 else True

                    strength = 0.7 + (0.2 if obv_rising else 0.0)
                    signals.append(self._make_signal(
                        time=time,
                        symbol=p["symbol"],
                        signal_type=SignalType.LONG,
                        strength=strength,
                        confidence=0.55 + (0.15 if obv_rising else 0.0),
                        divergence="bullish",
                        macd_hist=macd_hist.iloc[i],
                        obv_confirmed=obv_rising,
                    ))

            # Bearish divergence: price makes higher high, MACD makes lower high
            price_new_high = price >= price_window.max()
            macd_lower_high = macd_hist.iloc[i] < macd_window.max() and macd_hist.iloc[i] > 0

            if price_new_high and macd_lower_high:
                if macd_hist.iloc[i] < macd_hist.iloc[i - 1]:
                    obv_falling = obv_vals.iloc[i] < obv_vals.iloc[i - 3] if i >= 3 else True

                    strength = 0.7 + (0.2 if obv_falling else 0.0)
                    signals.append(self._make_signal(
                        time=time,
                        symbol=p["symbol"],
                        signal_type=SignalType.SHORT,
                        strength=strength,
                        confidence=0.55 + (0.15 if obv_falling else 0.0),
                        divergence="bearish",
                        macd_hist=macd_hist.iloc[i],
                        obv_confirmed=obv_falling,
                    ))

        return signals
