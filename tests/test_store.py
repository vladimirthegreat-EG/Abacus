"""Smoke test for the DuckDB data store."""

import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd

from abacus.data.store import DataStore


def test_insert_and_query_bars():
    """Insert sample OHLCV data and query it back."""
    store = DataStore(":memory:")

    df = pd.DataFrame([
        {
            "time": datetime(2024, 1, 1, tzinfo=timezone.utc),
            "symbol": "BTC/USDT",
            "exchange": "binance",
            "asset_class": "crypto",
            "interval": "1d",
            "open": 42000.0,
            "high": 43000.0,
            "low": 41500.0,
            "close": 42500.0,
            "volume": 1000.0,
            "quote_volume": 42500000.0,
            "trades_count": 5000,
        },
        {
            "time": datetime(2024, 1, 2, tzinfo=timezone.utc),
            "symbol": "BTC/USDT",
            "exchange": "binance",
            "asset_class": "crypto",
            "interval": "1d",
            "open": 42500.0,
            "high": 44000.0,
            "low": 42000.0,
            "close": 43800.0,
            "volume": 1200.0,
            "quote_volume": 52560000.0,
            "trades_count": 6000,
        },
    ])

    count = store.insert_bars(df)
    assert count == 2

    result = store.get_bars("BTC/USDT", "binance", "1d")
    assert len(result) == 2
    assert result.iloc[0]["close"] == 42500.0
    assert result.iloc[1]["close"] == 43800.0

    symbols = store.get_symbols()
    assert "BTC/USDT" in symbols

    bar_count = store.count_bars("BTC/USDT", "binance", "1d")
    assert bar_count == 2

    store.close()
    print("All store tests passed!")


if __name__ == "__main__":
    test_insert_and_query_bars()
