"""Abstract strategy base class and shared strategy infrastructure.

Every strategy in the library inherits from BaseStrategy and implements
generate_signals(). Each strategy declares which books informed its logic,
creating a traceable link between academic knowledge and trading decisions.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Optional

import pandas as pd

from abacus.core.types import Signal, SignalType


@dataclass
class StrategyMeta:
    """Metadata about a strategy — what books informed it and why."""
    name: str
    description: str
    books: list[str]        # book IDs from book_registry
    domains: list[str]      # e.g. ["trend_following", "mean_reversion", "ml"]
    timeframes: list[str]   # e.g. ["1d", "4h", "1h"]
    asset_classes: list[str]  # e.g. ["crypto", "equity"]


class BaseStrategy(ABC):
    """Abstract base for all trading strategies.

    Strategies receive a DataFrame of OHLCV + indicators and produce
    a list of Signals. The backtester and live engine both call
    generate_signals() — same interface for backtest and production.
    """

    def __init__(self, params: Optional[dict] = None):
        self.params = params or {}
        self._apply_defaults()

    @property
    @abstractmethod
    def meta(self) -> StrategyMeta:
        """Strategy metadata — name, books, description."""
        ...

    @abstractmethod
    def _default_params(self) -> dict:
        """Default parameter values."""
        ...

    @abstractmethod
    def generate_signals(self, df: pd.DataFrame) -> list[Signal]:
        """Generate trading signals from OHLCV + indicator data.

        Args:
            df: DataFrame with at minimum: time, open, high, low, close, volume.
                May also contain pre-computed indicators.

        Returns:
            List of Signal objects.
        """
        ...

    def _apply_defaults(self):
        """Merge user params over defaults."""
        defaults = self._default_params()
        for key, value in defaults.items():
            if key not in self.params:
                self.params[key] = value

    def _make_signal(self, time: datetime, symbol: str,
                     signal_type: SignalType, strength: float,
                     confidence: float, **meta) -> Signal:
        """Helper to create a Signal with this strategy's name."""
        return Signal(
            time=time,
            symbol=symbol,
            signal_type=signal_type,
            strength=min(1.0, max(0.0, strength)),
            confidence=min(1.0, max(0.0, confidence)),
            strategy=self.meta.name,
            metadata=meta,
        )

    def __repr__(self) -> str:
        return f"{self.meta.name}({self.params})"
