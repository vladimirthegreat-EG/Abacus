"""EGX (Egyptian Exchange) data adapter.

Layered approach:
  1. Primary: yfinance with .CA suffix (free, covers major EGX stocks)
  2. Fallback: EODHD API (broader coverage, requires API key)

EGX trading hours: Sun-Thu, 10:00-14:15 Cairo time (EET/EEST).
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Optional

import pandas as pd

from abacus.core.types import AssetClass, Interval
from abacus.data.adapters.base import DataAdapter

logger = logging.getLogger(__name__)

# yfinance interval mapping
_INTERVAL_MAP = {
    Interval.D1: "1d",
    Interval.W1: "1wk",
    Interval.H1: "1h",
}

# EGX 30 components (yfinance .CA suffix)
EGX_30 = [
    "COMI.CA", "HRHO.CA", "SWDY.CA", "TMGH.CA", "EFIH.CA",
    "EAST.CA", "ORAS.CA", "ETEL.CA", "PHDC.CA", "MNHD.CA",
    "ABUK.CA", "CLHO.CA", "EKHO.CA", "AMOC.CA", "ESRS.CA",
    "OCDI.CA", "JUFO.CA", "ACGC.CA", "ISPH.CA", "HELI.CA",
    "ORWE.CA", "CIEB.CA", "AUTO.CA", "EGAL.CA", "MFPC.CA",
    "FWRY.CA", "SKPC.CA", "PHAR.CA", "SAIB.CA", "CCAP.CA",
]


class EGXAdapter(DataAdapter):
    """Adapter for Egyptian Exchange via yfinance (.CA suffix) with EODHD fallback."""

    def __init__(self, eodhd_api_key: str = "") -> None:
        self._eodhd_key = eodhd_api_key

    @property
    def name(self) -> str:
        return "egx"

    @property
    def asset_class(self) -> AssetClass:
        return AssetClass.EQUITY

    def normalize_symbol(self, symbol: str) -> str:
        symbol = symbol.upper()
        if not symbol.endswith(".CA"):
            symbol = f"{symbol}.CA"
        return symbol

    def get_supported_intervals(self) -> list[Interval]:
        return [Interval.D1, Interval.W1]

    def fetch_historical(
        self,
        symbol: str,
        interval: Interval,
        start: Optional[datetime] = None,
        end: Optional[datetime] = None,
        limit: int = 1000,
    ) -> pd.DataFrame:
        """Fetch EGX historical data, trying yfinance first then EODHD."""
        # Try yfinance
        df = self._fetch_yfinance(symbol, interval, start, end)
        if not df.empty:
            return df

        # Fallback to EODHD if API key available
        if self._eodhd_key:
            df = self._fetch_eodhd(symbol, interval, start, end)
            if not df.empty:
                return df

        logger.warning("No data for EGX symbol %s from any source", symbol)
        return pd.DataFrame()

    def _fetch_yfinance(
        self,
        symbol: str,
        interval: Interval,
        start: Optional[datetime] = None,
        end: Optional[datetime] = None,
    ) -> pd.DataFrame:
        """Fetch from yfinance using .CA suffix."""
        import yfinance as yf

        yf_symbol = self.normalize_symbol(symbol)
        yf_interval = _INTERVAL_MAP.get(interval)
        if yf_interval is None:
            return pd.DataFrame()

        ticker = yf.Ticker(yf_symbol)
        kwargs: dict = {"interval": yf_interval}

        if start and end:
            kwargs["start"] = start.strftime("%Y-%m-%d")
            kwargs["end"] = end.strftime("%Y-%m-%d")
        elif start:
            kwargs["start"] = start.strftime("%Y-%m-%d")
        else:
            kwargs["period"] = "max"

        try:
            df = ticker.history(**kwargs)
        except Exception:
            logger.debug("yfinance failed for %s", yf_symbol)
            return pd.DataFrame()

        if df.empty:
            return pd.DataFrame()

        df = df.reset_index()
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

        logger.info("Fetched %d bars for %s from yfinance", len(records), yf_symbol)
        return self._make_df(records, symbol.replace(".CA", ""), interval)

    def _fetch_eodhd(
        self,
        symbol: str,
        interval: Interval,
        start: Optional[datetime] = None,
        end: Optional[datetime] = None,
    ) -> pd.DataFrame:
        """Fetch from EODHD API as fallback."""
        import requests

        clean_symbol = symbol.replace(".CA", "").upper()
        eodhd_symbol = f"{clean_symbol}.CA"

        period_map = {Interval.D1: "d", Interval.W1: "w"}
        period = period_map.get(interval, "d")

        url = f"https://eodhd.com/api/eod/{eodhd_symbol}"
        params = {
            "api_token": self._eodhd_key,
            "fmt": "json",
            "period": period,
        }
        if start:
            params["from"] = start.strftime("%Y-%m-%d")
        if end:
            params["to"] = end.strftime("%Y-%m-%d")

        try:
            resp = requests.get(url, params=params, timeout=30)
            resp.raise_for_status()
            data = resp.json()
        except Exception:
            logger.debug("EODHD failed for %s", eodhd_symbol)
            return pd.DataFrame()

        if not data:
            return pd.DataFrame()

        records = []
        for row in data:
            records.append({
                "time": datetime.strptime(row["date"], "%Y-%m-%d").replace(tzinfo=timezone.utc),
                "open": float(row["open"]),
                "high": float(row["high"]),
                "low": float(row["low"]),
                "close": float(row["close"]),
                "volume": float(row.get("volume", 0)),
                "quote_volume": 0.0,
                "trades_count": 0,
            })

        logger.info("Fetched %d bars for %s from EODHD", len(records), clean_symbol)
        return self._make_df(records, clean_symbol, interval)

    @staticmethod
    def get_egx_symbols() -> list[str]:
        """Return list of EGX 30 components."""
        return list(EGX_30)
