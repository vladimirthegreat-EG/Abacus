"""Finnhub news adapter with rate limiting and circuit breaker.

Finnhub provides:
  - Company news with built-in sentiment
  - Market-wide news by category
  - Free tier: 60 requests/minute

Rate limiting uses a token bucket. Circuit breaker pauses after
5 consecutive failures to avoid hammering a degraded API.
"""

from __future__ import annotations

import logging
import time
from datetime import datetime, timedelta, timezone
from threading import Lock
from typing import Optional

from abacus.data.adapters.news_base import NewsAdapter, NewsArticle, estimate_event_time

logger = logging.getLogger(__name__)


class _TokenBucket:
    """Simple token bucket rate limiter."""

    def __init__(self, rate: float, capacity: int):
        self._rate = rate  # tokens per second
        self._capacity = capacity
        self._tokens = float(capacity)
        self._last = time.monotonic()
        self._lock = Lock()

    def acquire(self) -> None:
        """Block until a token is available."""
        while True:
            with self._lock:
                now = time.monotonic()
                elapsed = now - self._last
                self._tokens = min(self._capacity, self._tokens + elapsed * self._rate)
                self._last = now
                if self._tokens >= 1:
                    self._tokens -= 1
                    return
            time.sleep(0.1)


class _CircuitBreaker:
    """Circuit breaker that opens after N consecutive failures."""

    def __init__(self, failure_threshold: int = 5, recovery_timeout: float = 60.0):
        self._failure_count = 0
        self._threshold = failure_threshold
        self._recovery_timeout = recovery_timeout
        self._last_failure: float = 0
        self._is_open = False

    def record_success(self) -> None:
        self._failure_count = 0
        self._is_open = False

    def record_failure(self) -> None:
        self._failure_count += 1
        self._last_failure = time.monotonic()
        if self._failure_count >= self._threshold:
            self._is_open = True
            logger.warning(
                "Circuit breaker OPEN after %d failures. Pausing for %.0fs.",
                self._failure_count,
                self._recovery_timeout,
            )

    def is_available(self) -> bool:
        if not self._is_open:
            return True
        # Check if recovery timeout has elapsed
        if time.monotonic() - self._last_failure > self._recovery_timeout:
            self._is_open = False
            self._failure_count = 0
            logger.info("Circuit breaker CLOSED — resuming requests.")
            return True
        return False


class FinnhubAdapter(NewsAdapter):
    """Finnhub news adapter with resilience features.

    Usage:
        adapter = FinnhubAdapter(api_key="your_key")
        articles = adapter.fetch_news("AAPL", start=..., end=...)
    """

    def __init__(
        self,
        api_key: str,
        max_requests_per_minute: int = 60,
        retry_max_attempts: int = 3,
        retry_base_delay: float = 1.0,
    ):
        if not api_key:
            raise ValueError("Finnhub API key is required")
        self._api_key = api_key
        self._retry_max = retry_max_attempts
        self._retry_base_delay = retry_base_delay

        # Rate limiter: tokens per second = max_rpm / 60
        self._limiter = _TokenBucket(
            rate=max_requests_per_minute / 60.0,
            capacity=max_requests_per_minute,
        )
        self._breaker = _CircuitBreaker(failure_threshold=5, recovery_timeout=60.0)
        self._client = None

    @property
    def name(self) -> str:
        return "finnhub"

    def _get_client(self):
        if self._client is None:
            import finnhub
            self._client = finnhub.Client(api_key=self._api_key)
        return self._client

    def _request_with_retry(self, func, *args, **kwargs):
        """Execute a Finnhub API call with rate limiting, retries, and circuit breaker."""
        if not self._breaker.is_available():
            logger.warning("Circuit breaker open — skipping request")
            return None

        last_error = None
        for attempt in range(self._retry_max):
            try:
                self._limiter.acquire()
                result = func(*args, **kwargs)
                self._breaker.record_success()
                return result
            except Exception as e:
                last_error = e
                self._breaker.record_failure()
                if attempt < self._retry_max - 1:
                    delay = self._retry_base_delay * (2 ** attempt)
                    logger.warning(
                        "Finnhub request failed (attempt %d/%d): %s. Retrying in %.1fs",
                        attempt + 1, self._retry_max, e, delay,
                    )
                    time.sleep(delay)

        logger.error("Finnhub request failed after %d attempts: %s", self._retry_max, last_error)
        return None

    def _classify_sentiment(self, score: float) -> str:
        """Convert numeric sentiment to label."""
        if score > 0.2:
            return "positive"
        elif score < -0.2:
            return "negative"
        return "neutral"

    def _parse_article(self, item: dict, symbol: str = "") -> Optional[NewsArticle]:
        """Parse a Finnhub news item into a NewsArticle."""
        try:
            pub_time = datetime.fromtimestamp(item.get("datetime", 0), tz=timezone.utc)
            headline = item.get("headline", "").strip()
            summary = item.get("summary", "").strip()

            if not headline:
                return None

            # Finnhub sentiment: some endpoints include it, others don't
            sentiment = item.get("sentiment", 0.0)
            if isinstance(sentiment, dict):
                # Structured sentiment from news-sentiment endpoint
                sentiment = sentiment.get("score", 0.0)
            elif sentiment is None:
                sentiment = 0.0

            # Determine related symbols
            related = item.get("related", "")
            if related and isinstance(related, str):
                syms = tuple(s.strip() for s in related.split(",") if s.strip())
            elif symbol:
                syms = (symbol,)
            else:
                syms = ()

            event_time = estimate_event_time(pub_time, headline)

            return NewsArticle(
                time=pub_time,
                headline=headline,
                summary=summary[:2000] if summary else "",
                source=item.get("source", "unknown"),
                url=item.get("url", ""),
                symbols=syms,
                category=item.get("category", "company"),
                sentiment_score=float(sentiment),
                sentiment_label=self._classify_sentiment(float(sentiment)),
                provider="finnhub",
                event_time=event_time,
                raw_metadata={"finnhub_id": item.get("id", "")},
            )
        except Exception as e:
            logger.debug("Failed to parse article: %s", e)
            return None

    def fetch_news(
        self,
        symbol: str,
        start: Optional[datetime] = None,
        end: Optional[datetime] = None,
        limit: int = 100,
    ) -> list[NewsArticle]:
        """Fetch company news for a symbol."""
        if end is None:
            end = datetime.now(tz=timezone.utc)
        if start is None:
            start = end - timedelta(days=30)

        date_from = start.strftime("%Y-%m-%d")
        date_to = end.strftime("%Y-%m-%d")

        client = self._get_client()
        raw = self._request_with_retry(
            client.company_news, symbol, _from=date_from, to=date_to
        )

        if raw is None:
            return []

        articles = []
        for item in raw[:limit]:
            article = self._parse_article(item, symbol=symbol)
            if article is not None:
                articles.append(article)

        logger.info("Finnhub: fetched %d articles for %s (%s to %s)",
                     len(articles), symbol, date_from, date_to)
        return articles

    def fetch_market_news(
        self,
        category: str = "general",
        limit: int = 50,
    ) -> list[NewsArticle]:
        """Fetch general market news."""
        client = self._get_client()
        raw = self._request_with_retry(client.general_news, category, min_id=0)

        if raw is None:
            return []

        articles = []
        for item in raw[:limit]:
            article = self._parse_article(item)
            if article is not None:
                articles.append(article)

        logger.info("Finnhub: fetched %d market news articles (category=%s)",
                     len(articles), category)
        return articles

    def fetch_sentiment(self, symbol: str) -> Optional[dict]:
        """Fetch Finnhub's news sentiment aggregate for a symbol.

        Returns dict with buzzScore, companyNewsScore, sectorAvg, etc.
        """
        client = self._get_client()
        return self._request_with_retry(client.news_sentiment, symbol)
