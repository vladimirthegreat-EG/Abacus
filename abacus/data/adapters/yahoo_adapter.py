"""Yahoo Finance data adapter for equities and ETFs."""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Optional

import pandas as pd

from abacus.core.types import AssetClass, Interval
from abacus.data.adapters.base import DataAdapter

logger = logging.getLogger(__name__)

# Map our Interval enum to yfinance interval strings
_INTERVAL_MAP = {
    Interval.M1: "1m",
    Interval.M5: "5m",
    Interval.M15: "15m",
    Interval.H1: "1h",
    Interval.D1: "1d",
    Interval.W1: "1wk",
}

# yfinance limits intraday history
_MAX_PERIOD = {
    Interval.M1: "7d",
    Interval.M5: "60d",
    Interval.M15: "60d",
    Interval.H1: "730d",
    Interval.D1: "max",
    Interval.W1: "max",
}


class YahooAdapter(DataAdapter):
    """Adapter for Yahoo Finance (equities, ETFs, indices, forex pairs)."""

    @property
    def name(self) -> str:
        return "yahoo"

    @property
    def asset_class(self) -> AssetClass:
        return AssetClass.EQUITY

    def normalize_symbol(self, symbol: str) -> str:
        # Yahoo uses plain tickers: AAPL, MSFT, ^SPX, EURUSD=X
        return symbol.upper()

    def get_supported_intervals(self) -> list[Interval]:
        return list(_INTERVAL_MAP.keys())

    def fetch_historical(
        self,
        symbol: str,
        interval: Interval,
        start: Optional[datetime] = None,
        end: Optional[datetime] = None,
        limit: int = 1000,
    ) -> pd.DataFrame:
        """Fetch historical OHLCV from Yahoo Finance."""
        import yfinance as yf

        yf_interval = _INTERVAL_MAP.get(interval)
        if yf_interval is None:
            raise ValueError(f"Unsupported interval for Yahoo: {interval}")

        ticker = yf.Ticker(symbol)

        kwargs: dict = {"interval": yf_interval}

        if start and end:
            kwargs["start"] = start.strftime("%Y-%m-%d")
            kwargs["end"] = end.strftime("%Y-%m-%d")
        elif start:
            kwargs["start"] = start.strftime("%Y-%m-%d")
        else:
            kwargs["period"] = _MAX_PERIOD.get(interval, "1y")

        try:
            df = ticker.history(**kwargs)
        except Exception:
            logger.exception("Error fetching Yahoo data for %s", symbol)
            return pd.DataFrame()

        if df.empty:
            return pd.DataFrame()

        # Standardize to our schema
        df = df.reset_index()

        # Handle different index names (Date vs Datetime)
        time_col = "Datetime" if "Datetime" in df.columns else "Date"
        records = []
        for _, row in df.iterrows():
            t = row[time_col]
            if hasattr(t, "to_pydatetime"):
                t = t.to_pydatetime()
            if t.tzinfo is None:
                t = t.replace(tzinfo=timezone.utc)

            records.append({
                "time": t,
                "open": float(row["Open"]),
                "high": float(row["High"]),
                "low": float(row["Low"]),
                "close": float(row["Close"]),
                "volume": float(row.get("Volume", 0)),
                "quote_volume": 0.0,
                "trades_count": 0,
            })

        return self._make_df(records, symbol, interval)
