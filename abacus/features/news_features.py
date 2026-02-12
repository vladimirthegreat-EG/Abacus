"""News sentiment feature engineering — Group 6 features for ML pipeline.

Computes 9 features from news articles, aligned to OHLCV bar timestamps.
Each bar looks back over a configurable window (default 24h) using event_time
to avoid publication-delay lookahead bias.

Features capture:
  - Average sentiment (what's the tone?)
  - Sentiment dispersion (is there disagreement?)
  - Article volume (high count precedes moves)
  - Sentiment momentum (is tone improving or declining?)
  - Extreme counts (how many very bullish/bearish articles?)
  - Buzz ratio (like volume ratio — is news volume unusual?)
  - Sentiment skew (one-sided narratives)
  - Recency-weighted sentiment (recent articles matter more)
"""

from __future__ import annotations

import logging
from typing import Optional

import numpy as np
import pandas as pd
from scipy import stats as scipy_stats

logger = logging.getLogger(__name__)


def compute_news_features(
    ohlcv_df: pd.DataFrame,
    news_df: pd.DataFrame,
    lookback_hours: int = 24,
    avg_window_days: int = 20,
) -> pd.DataFrame:
    """Compute news-derived features aligned to OHLCV bar timestamps.

    Args:
        ohlcv_df: OHLCV DataFrame with DatetimeIndex (the bar timestamps).
        news_df: News DataFrame with columns including event_time, sentiment_score,
                 and optionally finbert_score. From DataStore.get_news().
        lookback_hours: How far back to look for news per bar (default 24h).
        avg_window_days: Window for computing average article count (buzz ratio).

    Returns:
        DataFrame indexed like ohlcv_df with 9 news features.
        Bars with no news get NaN values (LightGBM handles natively).
    """
    features = pd.DataFrame(index=ohlcv_df.index)

    if news_df.empty:
        # Return all-NaN features — missingness is informative
        for col in _FEATURE_NAMES:
            features[col] = np.nan
        logger.info("No news data — all news features set to NaN")
        return features

    # Use finbert_score if available, else sentinel_score
    score_col = "finbert_score" if "finbert_score" in news_df.columns and news_df["finbert_score"].notna().any() else "sentiment_score"

    # Ensure event_time is the time column, and it's a proper datetime
    if "event_time" in news_df.columns:
        time_col = "event_time"
    else:
        time_col = "time"

    news = news_df.copy()
    news["_time"] = pd.to_datetime(news[time_col], utc=True)
    news["_score"] = news[score_col].astype(float).fillna(0)

    # Sort news by time
    news = news.sort_values("_time")

    lookback = pd.Timedelta(hours=lookback_hours)

    # Pre-compute arrays for efficiency
    news_times = news["_time"].values
    news_scores = news["_score"].values

    # For each bar, find articles in the lookback window
    results = []
    for bar_time in ohlcv_df.index:
        bar_ts = pd.Timestamp(bar_time, tz="UTC") if bar_time.tzinfo is None else pd.Timestamp(bar_time)

        # Remove timezone for comparison if needed
        try:
            window_start = bar_ts - lookback
            mask = (news["_time"] >= window_start) & (news["_time"] <= bar_ts)
        except TypeError:
            # Timezone mismatch — try naive comparison
            bar_naive = bar_ts.tz_localize(None) if bar_ts.tzinfo else bar_ts
            news_naive = news["_time"].dt.tz_localize(None) if news["_time"].dt.tz is not None else news["_time"]
            window_start = bar_naive - lookback
            mask = (news_naive >= window_start) & (news_naive <= bar_naive)

        window = news_scores[mask.values] if hasattr(mask, 'values') else news_scores[mask]

        if len(window) == 0:
            results.append(_empty_row())
            continue

        results.append(_compute_window_features(window))

    feat_df = pd.DataFrame(results, index=ohlcv_df.index, columns=_FEATURE_NAMES)

    # Compute buzz ratio: current count / rolling average count
    if feat_df["news_count"].notna().any():
        avg_count = feat_df["news_count"].rolling(avg_window_days, min_periods=1).mean()
        feat_df["news_buzz_ratio"] = feat_df["news_count"] / avg_count.replace(0, np.nan)

    # Compute sentiment momentum: delta vs prior bar
    if feat_df["news_sentiment_mean"].notna().any():
        feat_df["news_sentiment_momentum"] = feat_df["news_sentiment_mean"].diff()

    logger.info("Computed %d news features across %d bars (%.0f%% have news)",
                len(_FEATURE_NAMES), len(feat_df),
                feat_df["news_count"].notna().mean() * 100)

    return feat_df


_FEATURE_NAMES = [
    "news_sentiment_mean",
    "news_sentiment_std",
    "news_count",
    "news_sentiment_momentum",
    "news_extreme_neg",
    "news_extreme_pos",
    "news_buzz_ratio",
    "news_sentiment_skew",
    "news_recency_weighted_sent",
]


def _empty_row() -> list:
    """Return NaN values for a bar with no news."""
    return [np.nan] * len(_FEATURE_NAMES)


def _compute_window_features(scores: np.ndarray) -> list:
    """Compute features from an array of sentiment scores in a window."""
    n = len(scores)

    mean_sent = float(np.mean(scores))
    std_sent = float(np.std(scores)) if n > 1 else 0.0
    count = float(n)

    # Extreme counts
    extreme_neg = float(np.sum(scores < -0.5))
    extreme_pos = float(np.sum(scores > 0.5))

    # Skewness (detect one-sided narratives)
    if n >= 3:
        skew = float(scipy_stats.skew(scores))
    else:
        skew = 0.0

    # Recency-weighted: exponential weights (most recent = highest)
    weights = np.exp(np.linspace(-1, 0, n))  # decay from oldest to newest
    weights /= weights.sum()
    recency_sent = float(np.dot(weights, scores))

    # Momentum and buzz_ratio are computed after the loop (rolling)
    momentum = np.nan  # placeholder, filled later
    buzz = np.nan  # placeholder, filled later

    return [mean_sent, std_sent, count, momentum, extreme_neg, extreme_pos,
            buzz, skew, recency_sent]
