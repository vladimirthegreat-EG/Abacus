"""Abstract base class for news data source adapters."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Optional

import re

import pandas as pd


# Earnings-related keywords for event-time estimation
_EARNINGS_KEYWORDS = re.compile(
    r"\b(earnings|revenue|profit|loss|EPS|quarterly results|fiscal|guidance|"
    r"beats estimates|misses estimates|reports Q[1-4])\b",
    re.IGNORECASE,
)
_PREMARKET_KEYWORDS = re.compile(
    r"\b(pre-market|premarket|before the bell)\b",
    re.IGNORECASE,
)

# US market hours in ET
_MARKET_CLOSE_HOUR = 16  # 4 PM ET
_MARKET_OPEN_HOUR = 9
_MARKET_OPEN_MIN = 30


@dataclass(frozen=True, slots=True)
class NewsArticle:
    """Standardized news article from any source."""

    time: datetime              # publication timestamp (UTC)
    headline: str
    summary: str
    source: str                 # e.g. "Reuters", "CNBC"
    url: str
    symbols: tuple[str, ...]    # related tickers
    category: str               # "general", "company", "forex", "crypto", "merger"
    sentiment_score: float      # -1.0 to +1.0 (provider-supplied)
    sentiment_label: str        # "positive", "negative", "neutral"
    provider: str               # "finnhub", "newsapi", "alphavantage"
    event_time: datetime        # estimated time the event actually happened
    raw_metadata: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "time": self.time,
            "headline": self.headline,
            "summary": self.summary,
            "source": self.source,
            "url": self.url,
            "symbol": self.symbols[0] if self.symbols else "",
            "category": self.category,
            "sentiment_score": self.sentiment_score,
            "sentiment_label": self.sentiment_label,
            "provider": self.provider,
            "event_time": self.event_time,
            "ingested_at": datetime.now(tz=timezone.utc),
        }


def estimate_event_time(
    pub_time: datetime,
    headline: str,
) -> datetime:
    """Estimate when the underlying event occurred based on publication time and headline.

    Publication timestamps != event timestamps. Heuristic rules:
    1. Earnings-related after 4pm ET -> event = same day 4pm ET (close)
    2. "Pre-market" before 9:30 ET -> event = publication time
    3. Default: event = publication - 30min buffer (conservative)
    """
    # Ensure we're working with timezone-aware UTC
    if pub_time.tzinfo is None:
        pub_time = pub_time.replace(tzinfo=timezone.utc)

    # Convert to approximate ET (UTC-5, ignoring DST for simplicity)
    et_offset = timedelta(hours=-5)
    pub_et = pub_time + et_offset
    pub_hour = pub_et.hour
    pub_min = pub_et.minute

    # Rule 1: Earnings after market close -> event at 4pm ET
    if _EARNINGS_KEYWORDS.search(headline) and pub_hour >= _MARKET_CLOSE_HOUR:
        event_et = pub_et.replace(hour=_MARKET_CLOSE_HOUR, minute=0, second=0, microsecond=0)
        return event_et - et_offset  # back to UTC

    # Rule 2: Pre-market article before open -> keep publication time
    if _PREMARKET_KEYWORDS.search(headline):
        if pub_hour < _MARKET_OPEN_HOUR or (
            pub_hour == _MARKET_OPEN_HOUR and pub_min < _MARKET_OPEN_MIN
        ):
            return pub_time

    # Rule 3: Default conservative buffer
    return pub_time - timedelta(minutes=30)


class NewsAdapter(ABC):
    """Every news source implements this interface."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Unique adapter identifier, e.g. 'finnhub', 'newsapi'."""

    @abstractmethod
    def fetch_news(
        self,
        symbol: str,
        start: Optional[datetime] = None,
        end: Optional[datetime] = None,
        limit: int = 100,
    ) -> list[NewsArticle]:
        """Fetch news articles for a symbol within a date range."""

    @abstractmethod
    def fetch_market_news(
        self,
        category: str = "general",
        limit: int = 50,
    ) -> list[NewsArticle]:
        """Fetch general market news (not symbol-specific)."""

    def articles_to_df(self, articles: list[NewsArticle]) -> pd.DataFrame:
        """Convert articles to a DataFrame suitable for DuckDB insertion."""
        if not articles:
            return pd.DataFrame()
        return pd.DataFrame([a.to_dict() for a in articles])
