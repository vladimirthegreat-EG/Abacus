#!/usr/bin/env python3
"""Ingest news articles from Finnhub into DuckDB.

Backfills historical news for given symbols, with optional FinBERT re-scoring.

Usage:
    python scripts/ingest_news.py --symbol SPY
    python scripts/ingest_news.py --symbol SPY AAPL QQQ --days 90
    python scripts/ingest_news.py --symbol SPY --rescore-finbert
    python scripts/ingest_news.py --market-news
"""

from __future__ import annotations

import argparse
import logging
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description="Ingest news from Finnhub into DuckDB")
    parser.add_argument("--symbol", nargs="+", default=["SPY"], help="Symbols to fetch news for")
    parser.add_argument("--days", type=int, default=30, help="Days of history to backfill (default 30)")
    parser.add_argument("--market-news", action="store_true", help="Also fetch general market news")
    parser.add_argument("--rescore-finbert", action="store_true", help="Re-score articles with FinBERT")
    parser.add_argument("--rescore-vader", action="store_true", help="Re-score articles with VADER (lightweight)")
    parser.add_argument("--batch-size", type=int, default=64, help="FinBERT batch size")
    args = parser.parse_args()

    print("=" * 60)
    print("  ABACUS ENGINE — NEWS INGESTION (Finnhub)")
    print("=" * 60)

    # Load settings
    from config.settings import Settings
    settings = Settings()

    if not settings.finnhub.api_key:
        print("\n  ERROR: FINNHUB_API_KEY not set in .env")
        print("  Get a free key at https://finnhub.io/")
        return

    # Initialize adapter and store
    from abacus.data.adapters.finnhub_adapter import FinnhubAdapter
    from abacus.data.store import DataStore

    adapter = FinnhubAdapter(
        api_key=settings.finnhub.api_key,
        max_requests_per_minute=settings.finnhub.max_requests_per_minute,
        retry_max_attempts=settings.finnhub.retry_max_attempts,
        retry_base_delay=settings.finnhub.retry_base_delay,
    )
    store = DataStore(db_path=settings.db_path)

    end = datetime.now(tz=timezone.utc)
    start = end - timedelta(days=args.days)
    total_articles = 0

    # Fetch company news for each symbol, paginating by week to maximize coverage
    # (Finnhub caps ~250 results per request; high-volume symbols like SPY
    #  need weekly chunks to get historical depth)
    chunk_days = 7
    for symbol in args.symbol:
        print(f"\n  Fetching news for {symbol} ({args.days} days, {chunk_days}-day chunks)...")
        symbol_articles = 0
        chunk_start = start

        while chunk_start < end:
            chunk_end = min(chunk_start + timedelta(days=chunk_days), end)
            articles = adapter.fetch_news(symbol, start=chunk_start, end=chunk_end, limit=500)

            if articles:
                df = adapter.articles_to_df(articles)
                inserted = store.insert_news(df)
                symbol_articles += len(articles)

            chunk_start = chunk_end

        total_articles += symbol_articles
        count_in_db = store.count_news(symbol)
        print(f"    {symbol_articles} articles fetched, {count_in_db} total in database")

    # Fetch market news if requested
    if args.market_news:
        print(f"\n  Fetching general market news...")
        articles = adapter.fetch_market_news(category="general", limit=100)
        if articles:
            df = adapter.articles_to_df(articles)
            inserted = store.insert_news(df)
            total_articles += len(articles)
            print(f"    {len(articles)} market articles fetched, {inserted} new rows inserted")

    # Sentiment re-scoring
    if args.rescore_vader:
        print(f"\n  Re-scoring articles with VADER (lightweight)...")
        from abacus.nlp.sentiment import rescore_news_with_vader

        for symbol in args.symbol:
            count = rescore_news_with_vader(store, symbol=symbol)
            print(f"    {symbol}: {count} articles scored with VADER")

    if args.rescore_finbert:
        print(f"\n  Re-scoring articles with FinBERT...")
        from abacus.nlp.sentiment import rescore_news_with_finbert

        for symbol in args.symbol:
            count = rescore_news_with_finbert(store, symbol=symbol, batch_size=args.batch_size)
            print(f"    {symbol}: {count} articles re-scored with FinBERT")

    # Summary
    print(f"\n{'=' * 60}")
    print(f"  Total articles fetched: {total_articles}")
    for symbol in args.symbol:
        count = store.count_news(symbol)
        print(f"  {symbol}: {count} articles in database")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()
