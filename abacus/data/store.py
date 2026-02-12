"""DuckDB-backed data store for OHLCV bars, ticks, and order books."""

from __future__ import annotations

import logging
from datetime import datetime
from pathlib import Path
from typing import Optional

import duckdb
import pandas as pd

from abacus.core.types import AssetClass, Bar, Interval

logger = logging.getLogger(__name__)

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS ohlcv (
    time        TIMESTAMP NOT NULL,
    symbol      VARCHAR NOT NULL,
    exchange    VARCHAR NOT NULL,
    asset_class VARCHAR NOT NULL,
    interval    VARCHAR NOT NULL,
    open        DOUBLE,
    high        DOUBLE,
    low         DOUBLE,
    close       DOUBLE,
    volume      DOUBLE,
    quote_volume DOUBLE DEFAULT 0,
    trades_count INTEGER DEFAULT 0,
    PRIMARY KEY (time, symbol, exchange, interval)
);

CREATE TABLE IF NOT EXISTS ticks (
    time        TIMESTAMP NOT NULL,
    symbol      VARCHAR NOT NULL,
    exchange    VARCHAR NOT NULL,
    price       DOUBLE,
    quantity    DOUBLE,
    side        VARCHAR,
    trade_id    BIGINT,
    quote_quantity DOUBLE DEFAULT 0
);

CREATE TABLE IF NOT EXISTS news (
    time            TIMESTAMP NOT NULL,
    headline        VARCHAR NOT NULL,
    summary         VARCHAR,
    source          VARCHAR,
    url             VARCHAR,
    symbol          VARCHAR,
    category        VARCHAR,
    sentiment_score DOUBLE DEFAULT 0,
    finbert_score   DOUBLE,
    sentiment_label VARCHAR DEFAULT 'neutral',
    provider        VARCHAR NOT NULL,
    event_time      TIMESTAMP,
    ingested_at     TIMESTAMP,
    PRIMARY KEY (time, headline, provider)
);

CREATE TABLE IF NOT EXISTS trades (
    id          INTEGER PRIMARY KEY,
    time        TIMESTAMP NOT NULL,
    symbol      VARCHAR NOT NULL,
    exchange    VARCHAR NOT NULL,
    side        VARCHAR NOT NULL,
    quantity    DOUBLE,
    price       DOUBLE,
    commission  DOUBLE DEFAULT 0,
    strategy    VARCHAR NOT NULL,
    signal_id   VARCHAR,
    metadata    VARCHAR
);

CREATE TABLE IF NOT EXISTS live_signals (
    signal_id   VARCHAR PRIMARY KEY,
    time        TIMESTAMP NOT NULL,
    symbol      VARCHAR NOT NULL,
    direction   VARCHAR NOT NULL,
    strength    DOUBLE,
    ml_probability DOUBLE,
    bet_size    DOUBLE,
    regime      VARCHAR,
    contributing_strategies VARCHAR,
    status      VARCHAR DEFAULT 'pending',
    executed_at TIMESTAMP,
    executed_price DOUBLE,
    notes       VARCHAR
);

CREATE TABLE IF NOT EXISTS trade_journal (
    entry_id    VARCHAR PRIMARY KEY,
    signal_id   VARCHAR,
    symbol      VARCHAR NOT NULL,
    direction   VARCHAR NOT NULL,
    entry_time  TIMESTAMP NOT NULL,
    entry_price DOUBLE NOT NULL,
    quantity    DOUBLE NOT NULL,
    exit_time   TIMESTAMP,
    exit_price  DOUBLE,
    exit_reason VARCHAR,
    pnl         DOUBLE,
    pnl_pct     DOUBLE,
    notes       VARCHAR,
    created_at  TIMESTAMP NOT NULL
);
"""


class DataStore:
    """Unified read/write interface to the DuckDB database."""

    def __init__(self, db_path: str | Path = ":memory:") -> None:
        self.db_path = str(db_path)
        self._conn: Optional[duckdb.DuckDBPyConnection] = None

    @property
    def conn(self) -> duckdb.DuckDBPyConnection:
        if self._conn is None:
            self._conn = duckdb.connect(self.db_path)
            self._conn.execute(_SCHEMA_SQL)
            logger.info("Connected to DuckDB at %s", self.db_path)
        return self._conn

    def close(self) -> None:
        if self._conn is not None:
            self._conn.close()
            self._conn = None

    # ── Writes ──────────────────────────────────────────────

    def insert_bars(self, df: pd.DataFrame) -> int:
        """Insert OHLCV bars from a DataFrame.

        Expected columns: time, symbol, exchange, asset_class, interval,
        open, high, low, close, volume.  Optional: quote_volume, trades_count.
        """
        required = {"time", "symbol", "exchange", "asset_class", "interval",
                     "open", "high", "low", "close", "volume"}
        missing = required - set(df.columns)
        if missing:
            raise ValueError(f"Missing columns: {missing}")

        for col in ("quote_volume", "trades_count"):
            if col not in df.columns:
                df[col] = 0

        # Ensure column order matches the table schema exactly
        col_order = [
            "time", "symbol", "exchange", "asset_class", "interval",
            "open", "high", "low", "close", "volume", "quote_volume", "trades_count",
        ]
        df = df[col_order]

        # Upsert: INSERT OR REPLACE via DuckDB
        self.conn.execute("""
            INSERT OR REPLACE INTO ohlcv
            SELECT * FROM df
        """)
        count = len(df)
        logger.debug("Inserted %d bars", count)
        return count

    def insert_ticks(self, df: pd.DataFrame) -> int:
        """Insert tick data from a DataFrame."""
        self.conn.execute("INSERT INTO ticks SELECT * FROM df")
        count = len(df)
        logger.debug("Inserted %d ticks", count)
        return count

    def insert_news(self, df: pd.DataFrame) -> int:
        """Insert news articles from a DataFrame.

        Expected columns: time, headline, summary, source, url, symbol,
        category, sentiment_score, sentiment_label, provider.
        Optional: finbert_score, event_time, ingested_at.
        """
        if df.empty:
            return 0

        for col in ("finbert_score", "event_time", "ingested_at"):
            if col not in df.columns:
                df[col] = None

        col_order = [
            "time", "headline", "summary", "source", "url", "symbol",
            "category", "sentiment_score", "finbert_score", "sentiment_label",
            "provider", "event_time", "ingested_at",
        ]
        df = df[[c for c in col_order if c in df.columns]]

        self.conn.execute("""
            INSERT OR REPLACE INTO news
            SELECT * FROM df
        """)
        count = len(df)
        logger.debug("Inserted %d news articles", count)
        return count

    def update_finbert_scores(self, updates: list[tuple[float, datetime, str, str]]) -> int:
        """Batch update FinBERT scores for existing articles.

        Args:
            updates: list of (finbert_score, time, headline, provider) tuples.
        """
        count = 0
        for score, t, headline, provider in updates:
            self.conn.execute(
                "UPDATE news SET finbert_score = ? WHERE time = ? AND headline = ? AND provider = ?",
                [score, t, headline, provider],
            )
            count += 1
        return count

    # ── Reads ───────────────────────────────────────────────

    def get_bars(
        self,
        symbol: str,
        exchange: str,
        interval: str | Interval,
        start: Optional[datetime] = None,
        end: Optional[datetime] = None,
        limit: Optional[int] = None,
    ) -> pd.DataFrame:
        """Retrieve OHLCV bars as a DataFrame."""
        interval_str = interval.value if isinstance(interval, Interval) else interval

        query = """
            SELECT * FROM ohlcv
            WHERE symbol = ? AND exchange = ? AND interval = ?
        """
        params: list = [symbol, exchange, interval_str]

        if start:
            query += " AND time >= ?"
            params.append(start)
        if end:
            query += " AND time <= ?"
            params.append(end)

        query += " ORDER BY time ASC"

        if limit:
            query += f" LIMIT {int(limit)}"

        return self.conn.execute(query, params).fetchdf()

    def get_ticks(
        self,
        symbol: str,
        exchange: str,
        start: Optional[datetime] = None,
        end: Optional[datetime] = None,
        limit: Optional[int] = None,
    ) -> pd.DataFrame:
        query = "SELECT * FROM ticks WHERE symbol = ? AND exchange = ?"
        params: list = [symbol, exchange]

        if start:
            query += " AND time >= ?"
            params.append(start)
        if end:
            query += " AND time <= ?"
            params.append(end)

        query += " ORDER BY time ASC"

        if limit:
            query += f" LIMIT {int(limit)}"

        return self.conn.execute(query, params).fetchdf()

    def get_news(
        self,
        symbol: Optional[str] = None,
        start: Optional[datetime] = None,
        end: Optional[datetime] = None,
        provider: Optional[str] = None,
        limit: Optional[int] = None,
        use_event_time: bool = True,
    ) -> pd.DataFrame:
        """Retrieve news articles as a DataFrame.

        Args:
            symbol: Filter by symbol. None for all.
            start: Start time.
            end: End time.
            provider: Filter by provider.
            limit: Max articles.
            use_event_time: If True, filter by event_time instead of time.
        """
        time_col = "event_time" if use_event_time else "time"
        query = "SELECT * FROM news WHERE 1=1"
        params: list = []

        if symbol:
            query += " AND symbol = ?"
            params.append(symbol)
        if provider:
            query += " AND provider = ?"
            params.append(provider)
        if start:
            query += f" AND {time_col} >= ?"
            params.append(start)
        if end:
            query += f" AND {time_col} <= ?"
            params.append(end)

        query += f" ORDER BY {time_col} ASC"

        if limit:
            query += f" LIMIT {int(limit)}"

        return self.conn.execute(query, params).fetchdf()

    def count_news(self, symbol: Optional[str] = None) -> int:
        if symbol:
            result = self.conn.execute(
                "SELECT COUNT(*) FROM news WHERE symbol = ?", [symbol]
            ).fetchone()
        else:
            result = self.conn.execute("SELECT COUNT(*) FROM news").fetchone()
        return result[0] if result else 0

    def get_symbols(self, exchange: Optional[str] = None) -> list[str]:
        """List all symbols in the database."""
        if exchange:
            result = self.conn.execute(
                "SELECT DISTINCT symbol FROM ohlcv WHERE exchange = ? ORDER BY symbol",
                [exchange],
            ).fetchall()
        else:
            result = self.conn.execute(
                "SELECT DISTINCT symbol FROM ohlcv ORDER BY symbol"
            ).fetchall()
        return [row[0] for row in result]

    def count_bars(self, symbol: str, exchange: str, interval: str) -> int:
        result = self.conn.execute(
            "SELECT COUNT(*) FROM ohlcv WHERE symbol = ? AND exchange = ? AND interval = ?",
            [symbol, exchange, interval],
        ).fetchone()
        return result[0] if result else 0

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
