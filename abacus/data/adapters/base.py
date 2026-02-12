"""Abstract base class for all data source adapters."""

from __future__ import annotations

from abc import ABC, abstractmethod
from datetime import datetime
from typing import Callable, Optional

import pandas as pd

from abacus.core.types import AssetClass, Interval


class DataAdapter(ABC):
    """Every data source (Binance, Yahoo, Polygon, etc.) implements this interface.

    Adapters are responsible for:
    - Fetching historical OHLCV data and returning it as a standardized DataFrame
    - Optionally streaming live data via a callback
    - Normalizing symbols to a canonical format
    """

    @property
    @abstractmethod
    def name(self) -> str:
        """Unique adapter identifier, e.g. 'binance', 'yahoo'."""

    @property
    @abstractmethod
    def asset_class(self) -> AssetClass:
        """Primary asset class this adapter serves."""

    @abstractmethod
    def fetch_historical(
        self,
        symbol: str,
        interval: Interval,
        start: Optional[datetime] = None,
        end: Optional[datetime] = None,
        limit: int = 1000,
    ) -> pd.DataFrame:
        """Fetch historical OHLCV data.

        Must return a DataFrame with columns:
        time, symbol, exchange, asset_class, interval,
        open, high, low, close, volume, quote_volume, trades_count
        """

    def stream_live(self, symbols: list[str], callback: Callable) -> None:
        """Stream real-time data (optional — not all adapters support it)."""
        raise NotImplementedError(f"{self.name} does not support live streaming")

    def get_supported_intervals(self) -> list[Interval]:
        """Return intervals this adapter can provide."""
        return list(Interval)

    @abstractmethod
    def normalize_symbol(self, symbol: str) -> str:
        """Convert exchange-specific symbol to canonical format.

        Canonical format: 'BTC/USDT' for crypto, 'AAPL' for equity, 'EUR/USD' for forex.
        """

    def _make_df(
        self,
        records: list[dict],
        symbol: str,
        interval: Interval,
    ) -> pd.DataFrame:
        """Helper to build a standardized DataFrame from raw records."""
        df = pd.DataFrame(records)
        df["symbol"] = symbol
        df["exchange"] = self.name
        df["asset_class"] = self.asset_class.value
        df["interval"] = interval.value
        return df
