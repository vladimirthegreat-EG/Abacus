#!/usr/bin/env python3
"""Backfill historical data from multiple sources into DuckDB.

Usage:
    python scripts/backfill_data.py
    python scripts/backfill_data.py --symbols BTC/USDT,ETH/USDT --adapter binance
    python scripts/backfill_data.py --symbols AAPL,MSFT,SPY --adapter yahoo
"""

from __future__ import annotations

import argparse
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from abacus.core.types import Interval
from abacus.data.ingestion import Ingester
from abacus.data.store import DataStore
from config.settings import settings

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

# Default symbols to backfill
DEFAULT_SYMBOLS = [
    # Crypto (Binance Futures)
    {"symbol": "BTC/USDT", "adapter": "binance"},
    {"symbol": "ETH/USDT", "adapter": "binance"},
    # Equities (Yahoo Finance)
    {"symbol": "AAPL", "adapter": "yahoo"},
    {"symbol": "MSFT", "adapter": "yahoo"},
    {"symbol": "SPY", "adapter": "yahoo"},
    # Forex via Yahoo
    {"symbol": "EURUSD=X", "adapter": "yahoo"},
]


def create_ingester() -> Ingester:
    """Set up the ingester with all available adapters."""
    store = DataStore(settings.db_path)
    ingester = Ingester(store)

    # Binance adapter
    from abacus.data.adapters.binance_adapter import BinanceAdapter

    binance = BinanceAdapter(
        api_key=settings.binance.api_key,
        api_secret=settings.binance.api_secret,
        testnet=settings.binance.testnet,
    )
    ingester.register_adapter(binance)

    # Yahoo adapter
    from abacus.data.adapters.yahoo_adapter import YahooAdapter

    ingester.register_adapter(YahooAdapter())

    return ingester


def main():
    parser = argparse.ArgumentParser(description="Backfill historical market data")
    parser.add_argument(
        "--symbols",
        type=str,
        default=None,
        help="Comma-separated symbols (e.g., BTC/USDT,ETH/USDT)",
    )
    parser.add_argument(
        "--adapter",
        type=str,
        default=None,
        help="Adapter to use (binance, yahoo)",
    )
    parser.add_argument(
        "--interval",
        type=str,
        default="1d",
        help="Bar interval: 1m, 5m, 15m, 1h, 4h, 1d, 1w",
    )
    parser.add_argument(
        "--start",
        type=str,
        default="2024-01-01",
        help="Start date YYYY-MM-DD",
    )
    parser.add_argument(
        "--end",
        type=str,
        default=None,
        help="End date YYYY-MM-DD (default: now)",
    )
    args = parser.parse_args()

    # Parse interval
    interval_map = {i.value: i for i in Interval if i != Interval.TICK}
    interval = interval_map.get(args.interval)
    if interval is None:
        print(f"Invalid interval: {args.interval}. Valid: {list(interval_map.keys())}")
        sys.exit(1)

    # Parse dates
    start = datetime.strptime(args.start, "%Y-%m-%d").replace(tzinfo=timezone.utc)
    end = (
        datetime.strptime(args.end, "%Y-%m-%d").replace(tzinfo=timezone.utc)
        if args.end
        else datetime.now(timezone.utc)
    )

    # Build symbol list
    if args.symbols and args.adapter:
        symbols = [
            {"symbol": s.strip(), "adapter": args.adapter}
            for s in args.symbols.split(",")
        ]
    else:
        symbols = DEFAULT_SYMBOLS

    # Run backfill
    ingester = create_ingester()

    logger.info("=" * 60)
    logger.info("ABACUS ENGINE - Data Backfill")
    logger.info("Interval: %s | Range: %s -> %s", interval.value, args.start, args.end or "now")
    logger.info("Symbols: %d", len(symbols))
    logger.info("=" * 60)

    results = ingester.backfill_multiple(symbols, interval, start, end)

    logger.info("-" * 60)
    logger.info("RESULTS:")
    for sym, count in results.items():
        logger.info("  %s: %d bars", sym, count)
    logger.info("Total: %d bars", sum(results.values()))
    logger.info("Database: %s", settings.db_path)

    ingester.store.close()


if __name__ == "__main__":
    main()
