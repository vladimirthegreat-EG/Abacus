"""Ingestion orchestrator — fetches data from adapters and stores in DuckDB."""

from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone
from typing import Optional

import pandas as pd

from abacus.core.types import AssetClass, Interval
from abacus.data.adapters.base import DataAdapter
from abacus.data.store import DataStore

logger = logging.getLogger(__name__)


class Ingester:
    """Orchestrates data ingestion from multiple adapters into a unified store."""

    def __init__(self, store: DataStore) -> None:
        self.store = store
        self._adapters: dict[str, DataAdapter] = {}

    def register_adapter(self, adapter: DataAdapter) -> None:
        self._adapters[adapter.name] = adapter
        logger.info("Registered adapter: %s (%s)", adapter.name, adapter.asset_class.value)

    def get_adapter(self, name: str) -> DataAdapter:
        if name not in self._adapters:
            raise KeyError(f"No adapter registered with name '{name}'")
        return self._adapters[name]

    @property
    def adapters(self) -> dict[str, DataAdapter]:
        return dict(self._adapters)

    def backfill(
        self,
        symbol: str,
        adapter_name: str,
        interval: Interval,
        start: datetime,
        end: Optional[datetime] = None,
        chunk_days: int = 30,
    ) -> int:
        """Backfill historical data in chunks to handle API limits.

        Returns total number of bars inserted.
        """
        adapter = self.get_adapter(adapter_name)
        end = end or datetime.now(timezone.utc)
        total_inserted = 0
        current = start

        logger.info(
            "Backfilling %s from %s [%s] %s -> %s",
            symbol, adapter_name, interval.value,
            start.strftime("%Y-%m-%d"), end.strftime("%Y-%m-%d"),
        )

        while current < end:
            chunk_end = min(current + timedelta(days=chunk_days), end)

            df = adapter.fetch_historical(
                symbol=symbol,
                interval=interval,
                start=current,
                end=chunk_end,
                limit=1500,
            )

            if not df.empty:
                count = self.store.insert_bars(df)
                total_inserted += count
                logger.debug(
                    "  chunk %s -> %s: %d bars",
                    current.strftime("%Y-%m-%d"),
                    chunk_end.strftime("%Y-%m-%d"),
                    count,
                )

            current = chunk_end

        logger.info("Backfill complete: %d total bars for %s", total_inserted, symbol)
        return total_inserted

    def backfill_multiple(
        self,
        symbols: list[dict],
        interval: Interval,
        start: datetime,
        end: Optional[datetime] = None,
    ) -> dict[str, int]:
        """Backfill multiple symbols.

        symbols: list of {"symbol": "BTC/USDT", "adapter": "binance"} dicts.
        Returns {symbol: count} mapping.
        """
        results = {}
        for entry in symbols:
            sym = entry["symbol"]
            adapter_name = entry["adapter"]
            count = self.backfill(sym, adapter_name, interval, start, end)
            results[sym] = count
        return results

    def refresh(
        self,
        symbol: str,
        adapter_name: str,
        interval: Interval = Interval.D1,
        exchange: Optional[str] = None,
    ) -> int:
        """Incremental update — fetch only new bars since last stored timestamp.

        Returns count of new bars inserted.
        """
        adapter = self.get_adapter(adapter_name)
        exchange = exchange or adapter_name

        # Find latest bar in DB
        result = self.store.conn.execute("""
            SELECT MAX(time) FROM ohlcv
            WHERE symbol = ? AND exchange = ? AND interval = ?
        """, [symbol, exchange, interval.value]).fetchone()

        last_time = result[0] if result and result[0] else None

        if last_time:
            start = last_time + timedelta(minutes=1)
            logger.info("Refreshing %s from %s", symbol, start.strftime("%Y-%m-%d"))
        else:
            # No data — fetch last 2 years
            start = datetime.now(timezone.utc) - timedelta(days=730)
            logger.info("No existing data for %s, fetching from %s", symbol, start.strftime("%Y-%m-%d"))

        df = adapter.fetch_historical(
            symbol=symbol,
            interval=interval,
            start=start,
            end=datetime.now(timezone.utc),
        )

        if df.empty:
            logger.info("No new data for %s", symbol)
            return 0

        count = self.store.insert_bars(df)
        logger.info("Refreshed %s: %d new bars", symbol, count)
        return count

    def refresh_multiple(
        self,
        symbols: list[dict],
        interval: Interval = Interval.D1,
    ) -> dict[str, int]:
        """Refresh multiple symbols incrementally.

        symbols: list of {"symbol": "SPY", "adapter": "yahoo"} dicts.
        """
        results = {}
        for entry in symbols:
            sym = entry["symbol"]
            adapter_name = entry["adapter"]
            try:
                count = self.refresh(sym, adapter_name, interval)
                results[sym] = count
            except Exception as e:
                logger.error("Failed to refresh %s: %s", sym, e)
                results[sym] = -1
        return results
