"""Financial sentiment analysis using FinBERT or VADER fallback.

FinBERT (ProsusAI/finbert) is pre-trained on financial text and outperforms
general-purpose sentiment models on financial news.

This module:
  1. Scores individual headlines/articles with 3-class sentiment
  2. Provides batch processing for historical backfill
  3. Caches results via DuckDB finbert_score column
  4. Falls back to VADER if torch/transformers unavailable

Score calibration:
  FinBERT outputs softmax probabilities over [negative, neutral, positive].
  Composite score = P(positive) - P(negative), range [-1, 1].
  VADER outputs compound score in [-1, 1] (used directly as fallback).
"""

from __future__ import annotations

import logging
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)


class FinancialSentimentAnalyzer:
    """Lazy-loading FinBERT sentiment analyzer.

    Usage:
        analyzer = FinancialSentimentAnalyzer()
        score, label = analyzer.score("Apple beats earnings expectations")
        # score=0.85, label="positive"

        results = analyzer.score_batch(["headline1", "headline2", ...])
    """

    def __init__(self, model_name: str = "ProsusAI/finbert", device: int = -1):
        """
        Args:
            model_name: HuggingFace model identifier.
            device: -1 for CPU (default), 0+ for GPU.
        """
        self.model_name = model_name
        self.device = device
        self._pipeline = None
        self._available: Optional[bool] = None

    @property
    def available(self) -> bool:
        """Check if transformers/torch are installed."""
        if self._available is None:
            try:
                import transformers  # noqa: F401
                import torch  # noqa: F401
                self._available = True
            except ImportError:
                self._available = False
                logger.info("FinBERT unavailable (transformers/torch not installed). "
                            "Using Finnhub sentiment scores only.")
        return self._available

    @property
    def pipeline(self):
        """Lazy-load the FinBERT pipeline."""
        if self._pipeline is None:
            if not self.available:
                raise RuntimeError("transformers/torch not installed")
            from transformers import pipeline
            logger.info("Loading FinBERT model: %s (this may take a moment)...", self.model_name)
            self._pipeline = pipeline(
                "sentiment-analysis",
                model=self.model_name,
                tokenizer=self.model_name,
                device=self.device,
                top_k=None,  # return all class probabilities
            )
            logger.info("FinBERT loaded successfully.")
        return self._pipeline

    def score(self, text: str) -> tuple[float, str]:
        """Score a single text.

        Returns:
            (composite_score, label)
            composite_score: P(positive) - P(negative), range [-1, 1]
            label: "positive", "negative", or "neutral"
        """
        if not text or not text.strip():
            return 0.0, "neutral"

        results = self.pipeline(text[:512])  # FinBERT max 512 tokens
        return self._parse_result(results[0] if isinstance(results[0], list) else results)

    def score_batch(
        self,
        texts: list[str],
        batch_size: int = 32,
    ) -> list[tuple[float, str]]:
        """Score a batch of texts efficiently.

        Args:
            texts: List of headlines/summaries.
            batch_size: Processing batch size.

        Returns:
            List of (composite_score, label) tuples.
        """
        if not texts:
            return []

        # Truncate long texts and filter empty
        clean_texts = [t[:512] if t and t.strip() else "neutral" for t in texts]

        results = []
        for i in range(0, len(clean_texts), batch_size):
            batch = clean_texts[i:i + batch_size]
            batch_results = self.pipeline(batch)
            for r in batch_results:
                parsed = self._parse_result(r if isinstance(r, list) else [r])
                results.append(parsed)

        logger.info("FinBERT scored %d texts", len(results))
        return results

    def _parse_result(self, probs: list[dict]) -> tuple[float, str]:
        """Convert FinBERT output to composite score.

        FinBERT returns: [{"label": "positive", "score": 0.8}, ...]
        Composite = P(positive) - P(negative)
        """
        p_pos = 0.0
        p_neg = 0.0
        p_neu = 0.0

        for item in probs:
            label = item["label"].lower()
            score = item["score"]
            if label == "positive":
                p_pos = score
            elif label == "negative":
                p_neg = score
            elif label == "neutral":
                p_neu = score

        composite = p_pos - p_neg  # range [-1, 1]

        # Determine label from highest probability
        if p_pos > p_neg and p_pos > p_neu:
            label = "positive"
        elif p_neg > p_pos and p_neg > p_neu:
            label = "negative"
        else:
            label = "neutral"

        return float(composite), label


def rescore_news_with_finbert(
    store,
    symbol: Optional[str] = None,
    batch_size: int = 64,
) -> int:
    """Re-score all unscored news articles with FinBERT.

    Only processes articles where finbert_score IS NULL.
    Updates scores directly in DuckDB.

    Returns:
        Number of articles re-scored.
    """
    analyzer = FinancialSentimentAnalyzer()
    if not analyzer.available:
        logger.warning("FinBERT not available — skipping re-scoring")
        return 0

    # Get unscored articles
    query = "SELECT time, headline, provider FROM news WHERE finbert_score IS NULL"
    params = []
    if symbol:
        query += " AND symbol = ?"
        params.append(symbol)
    query += " ORDER BY time ASC"

    df = store.conn.execute(query, params).fetchdf()
    if df.empty:
        logger.info("No unscored articles found")
        return 0

    logger.info("Re-scoring %d articles with FinBERT...", len(df))

    headlines = df["headline"].tolist()
    scores = analyzer.score_batch(headlines, batch_size=batch_size)

    updates = []
    for i, (score, label) in enumerate(scores):
        updates.append((
            score,
            df.iloc[i]["time"],
            df.iloc[i]["headline"],
            df.iloc[i]["provider"],
        ))

    count = store.update_finbert_scores(updates)
    logger.info("Re-scored %d articles with FinBERT", count)
    return count


class VaderSentimentScorer:
    """Lightweight VADER-based sentiment scorer (fallback when FinBERT unavailable).

    VADER (Valence Aware Dictionary for Sentiment Reasoning) is a lexicon-based
    sentiment analyzer. Less accurate than FinBERT for financial text, but fast
    and requires no GPU/torch.

    Compound score range: [-1, 1] (compatible with FinBERT composite).
    """

    def __init__(self):
        self._analyzer = None

    @property
    def analyzer(self):
        if self._analyzer is None:
            from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
            self._analyzer = SentimentIntensityAnalyzer()
        return self._analyzer

    def score(self, text: str) -> tuple[float, str]:
        if not text or not text.strip():
            return 0.0, "neutral"
        scores = self.analyzer.polarity_scores(text)
        compound = scores["compound"]
        if compound >= 0.05:
            label = "positive"
        elif compound <= -0.05:
            label = "negative"
        else:
            label = "neutral"
        return float(compound), label

    def score_batch(self, texts: list[str]) -> list[tuple[float, str]]:
        return [self.score(t) for t in texts]


def rescore_news_with_vader(
    store,
    symbol: Optional[str] = None,
) -> int:
    """Re-score news articles with VADER (lightweight fallback).

    Updates the sentiment_score column (not finbert_score) for articles
    where sentiment_score is 0.0 (Finnhub default for company_news).
    """
    scorer = VaderSentimentScorer()

    query = "SELECT time, headline, provider FROM news WHERE sentiment_score = 0.0"
    params = []
    if symbol:
        query += " AND symbol = ?"
        params.append(symbol)
    query += " ORDER BY time ASC"

    df = store.conn.execute(query, params).fetchdf()
    if df.empty:
        logger.info("No articles need VADER scoring")
        return 0

    logger.info("VADER scoring %d articles...", len(df))
    headlines = df["headline"].tolist()
    scores = scorer.score_batch(headlines)

    count = 0
    for i, (score, label) in enumerate(scores):
        store.conn.execute(
            "UPDATE news SET sentiment_score = ?, sentiment_label = ? "
            "WHERE time = ? AND headline = ? AND provider = ?",
            [score, label, df.iloc[i]["time"], df.iloc[i]["headline"], df.iloc[i]["provider"]],
        )
        count += 1

    logger.info("VADER scored %d articles", count)
    return count
