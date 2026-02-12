"""VWAP institutional strategy informed by de Prado's microstructure work.

VWAP is the benchmark institutional traders use. When price deviates
significantly from VWAP and volume supports a reversion, institutions
are likely to push price back. This strategy trades that institutional flow.

Books:
  - De Prado "Advances in Financial ML" — microstructure, VPIN, order flow
  - De Prado "Machine Learning for Asset Managers" — feature importance
  - Bodie "Investments" — institutional trading, transaction costs
"""

from __future__ import annotations

import pandas as pd

from abacus.core.types import Signal, SignalType
from abacus.features import indicators as ind
from abacus.strategy.base import BaseStrategy, StrategyMeta


class VWAPReversionStrategy(BaseStrategy):
    """VWAP deviation reversion with volume profile confirmation.

    When price deviates > threshold from VWAP with declining volume,
    expect reversion. When deviation occurs with rising volume,
    expect continuation (breakout).

    From de Prado: "VWAP represents the fair value as determined by
    actual traded volume — deviations are temporary."
    """

    @property
    def meta(self) -> StrategyMeta:
        return StrategyMeta(
            name="vwap_reversion",
            description="VWAP deviation reversion with institutional volume analysis",
            books=["de_prado_2018", "de_prado_2020", "bodie_2024"],
            domains=["microstructure", "mean_reversion"],
            timeframes=["1h", "4h", "1d"],
            asset_classes=["crypto", "equity"],
        )

    def _default_params(self) -> dict:
        return {
            "vwap_dev_threshold": 0.02,  # 2% deviation from VWAP
            "volume_ratio_period": 20,
            "rsi_period": 14,
            "rsi_filter": True,
            "atr_period": 14,
            "symbol": "UNKNOWN",
        }

    def generate_signals(self, df: pd.DataFrame) -> list[Signal]:
        p = self.params
        signals: list[Signal] = []

        close = df["close"]
        vwap_vals = ind.vwap(df["high"], df["low"], close, df["volume"])
        vol_ratio = ind.volume_ratio(df["volume"], p["volume_ratio_period"])
        rsi_vals = ind.rsi(close, p["rsi_period"])

        for i in range(1, len(df)):
            if pd.isna(vwap_vals.iloc[i]) or vwap_vals.iloc[i] == 0:
                continue

            time = df.index[i] if isinstance(df.index, pd.DatetimeIndex) else df["time"].iloc[i]
            price = close.iloc[i]
            deviation = (price - vwap_vals.iloc[i]) / vwap_vals.iloc[i]

            if abs(deviation) < p["vwap_dev_threshold"]:
                continue

            # Volume analysis: declining vol = reversion, rising = continuation
            declining_volume = not pd.isna(vol_ratio.iloc[i]) and vol_ratio.iloc[i] < 0.8

            # RSI filter for confirmation
            rsi_ok = True
            if p["rsi_filter"] and not pd.isna(rsi_vals.iloc[i]):
                if deviation < 0:
                    rsi_ok = rsi_vals.iloc[i] < 40  # oversold supports long
                else:
                    rsi_ok = rsi_vals.iloc[i] > 60  # overbought supports short

            # Reversion trade: price below VWAP + declining volume
            if deviation < -p["vwap_dev_threshold"] and declining_volume and rsi_ok:
                strength = min(1.0, abs(deviation) / 0.05)
                signals.append(self._make_signal(
                    time=time,
                    symbol=p["symbol"],
                    signal_type=SignalType.LONG,
                    strength=strength,
                    confidence=0.6 + 0.2 * strength,
                    vwap_deviation=deviation,
                    volume_ratio=vol_ratio.iloc[i] if not pd.isna(vol_ratio.iloc[i]) else 0,
                ))

            elif deviation > p["vwap_dev_threshold"] and declining_volume and rsi_ok:
                strength = min(1.0, abs(deviation) / 0.05)
                signals.append(self._make_signal(
                    time=time,
                    symbol=p["symbol"],
                    signal_type=SignalType.SHORT,
                    strength=strength,
                    confidence=0.6 + 0.2 * strength,
                    vwap_deviation=deviation,
                    volume_ratio=vol_ratio.iloc[i] if not pd.isna(vol_ratio.iloc[i]) else 0,
                ))

        return signals
