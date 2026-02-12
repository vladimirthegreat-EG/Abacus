"""Extract structured trading patterns and rules from the book knowledge base.

Queries the RAG engine with targeted questions to mine all 14 books for:
  - Entry/exit rules and conditions
  - Risk management principles
  - Market regime indicators
  - Position sizing formulas
  - Pattern recognition rules
  - Statistical relationships

The extracted patterns become machine-readable rules that the ensemble
engine and optimizer can use to weight strategies and adapt to conditions.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from abacus.knowledge.rag_engine import RAGEngine

logger = logging.getLogger(__name__)


@dataclass
class TradingPattern:
    """A structured trading pattern extracted from books."""
    pattern_id: str
    name: str
    source_book: str
    source_author: str
    category: str          # "entry", "exit", "risk", "regime", "sizing", "filter"
    description: str
    conditions: list[str]  # human-readable conditions
    indicators: list[str]  # which indicators are involved
    domains: list[str]     # "trend", "reversion", "breakout", etc.
    confidence: float      # extraction confidence (from RAG score)
    raw_text: str          # original book excerpt


@dataclass
class PatternLibrary:
    """Collection of all extracted trading patterns."""
    patterns: list[TradingPattern] = field(default_factory=list)

    def by_category(self, category: str) -> list[TradingPattern]:
        return [p for p in self.patterns if p.category == category]

    def by_domain(self, domain: str) -> list[TradingPattern]:
        return [p for p in self.patterns if domain in p.domains]

    def by_book(self, book_id: str) -> list[TradingPattern]:
        return [p for p in self.patterns if p.source_book == book_id]

    def by_indicator(self, indicator: str) -> list[TradingPattern]:
        indicator_lower = indicator.lower()
        return [p for p in self.patterns if any(indicator_lower in ind.lower() for ind in p.indicators)]

    @property
    def summary(self) -> dict:
        categories = {}
        for p in self.patterns:
            categories[p.category] = categories.get(p.category, 0) + 1
        books = {}
        for p in self.patterns:
            books[p.source_book] = books.get(p.source_book, 0) + 1
        return {"total": len(self.patterns), "by_category": categories, "by_book": books}

    def to_dict(self) -> list[dict]:
        return [
            {
                "id": p.pattern_id,
                "name": p.name,
                "book": p.source_book,
                "author": p.source_author,
                "category": p.category,
                "description": p.description,
                "conditions": p.conditions,
                "indicators": p.indicators,
                "domains": p.domains,
                "confidence": p.confidence,
            }
            for p in self.patterns
        ]

    def save(self, path: str | Path):
        Path(path).write_text(
            json.dumps(self.to_dict(), indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path: str | Path) -> PatternLibrary:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        lib = cls()
        for d in data:
            lib.patterns.append(TradingPattern(
                pattern_id=d["id"], name=d["name"],
                source_book=d["book"], source_author=d["author"],
                category=d["category"], description=d["description"],
                conditions=d["conditions"], indicators=d["indicators"],
                domains=d["domains"], confidence=d["confidence"],
                raw_text="",
            ))
        return lib


# ── Targeted queries to mine each book's knowledge ────────


EXTRACTION_QUERIES = [
    # De Prado — ML-driven trading
    {
        "query": "triple barrier labeling method entry exit rules profit taking stop loss",
        "category": "entry",
        "domains": ["ml", "labeling"],
        "indicators": ["volatility", "returns"],
        "book": "de_prado_2018",
    },
    {
        "query": "meta-labeling bet sizing confidence signal filtering",
        "category": "sizing",
        "domains": ["ml", "bet_sizing"],
        "indicators": ["meta_model", "confidence"],
        "book": "de_prado_2018",
    },
    {
        "query": "CUSUM filter structural breaks event sampling regime change",
        "category": "filter",
        "domains": ["regime", "event_detection"],
        "indicators": ["cusum", "structural_break"],
        "book": "de_prado_2018",
    },
    {
        "query": "fractional differentiation stationarity memory preservation features",
        "category": "entry",
        "domains": ["features", "stationarity"],
        "indicators": ["frac_diff", "adf_test"],
        "book": "de_prado_2018",
    },
    {
        "query": "purged cross validation combinatorial backtesting overfitting",
        "category": "risk",
        "domains": ["validation", "overfitting"],
        "indicators": ["cross_validation"],
        "book": "de_prado_2018",
    },
    {
        "query": "microstructure features VPIN tick imbalance volume clock bars",
        "category": "entry",
        "domains": ["microstructure", "order_flow"],
        "indicators": ["vpin", "tick_bars", "volume_bars"],
        "book": "de_prado_2018",
    },
    {
        "query": "feature importance mean decrease impurity substitution effects",
        "category": "filter",
        "domains": ["ml", "feature_selection"],
        "indicators": ["mdi", "mda", "sfi"],
        "book": "de_prado_2018",
    },

    # Kaufman — Systematic trading
    {
        "query": "adaptive moving average efficiency ratio smoothing constant",
        "category": "entry",
        "domains": ["trend", "adaptive"],
        "indicators": ["kama", "efficiency_ratio"],
        "book": "kaufman_1998",
    },
    {
        "query": "trend following moving average crossover system rules entry exit",
        "category": "entry",
        "domains": ["trend", "moving_average"],
        "indicators": ["sma", "ema", "crossover"],
        "book": "kaufman_1998",
    },
    {
        "query": "breakout channel system entry highest high lowest low",
        "category": "entry",
        "domains": ["breakout", "channel"],
        "indicators": ["donchian", "channel"],
        "book": "kaufman_1998",
    },
    {
        "query": "momentum oscillator rate of change relative strength",
        "category": "entry",
        "domains": ["momentum"],
        "indicators": ["rsi", "roc", "momentum"],
        "book": "kaufman_1998",
    },
    {
        "query": "risk control position sizing stop loss money management drawdown",
        "category": "risk",
        "domains": ["risk", "money_management"],
        "indicators": ["stop_loss", "position_size"],
        "book": "kaufman_1998",
    },

    # Vince — Position sizing
    {
        "query": "optimal f position sizing geometric growth terminal wealth",
        "category": "sizing",
        "domains": ["sizing", "optimal_f"],
        "indicators": ["optimal_f", "twr", "ghpr"],
        "book": "vince_2009",
    },
    {
        "query": "Kelly criterion fraction edge odds bankroll growth",
        "category": "sizing",
        "domains": ["sizing", "kelly"],
        "indicators": ["kelly", "half_kelly"],
        "book": "vince_2009",
    },
    {
        "query": "drawdown probability risk of ruin permutation simulation",
        "category": "risk",
        "domains": ["risk", "drawdown"],
        "indicators": ["drawdown", "risk_of_ruin"],
        "book": "vince_2009",
    },
    {
        "query": "leverage space multiple simultaneous positions portfolio optimal",
        "category": "sizing",
        "domains": ["portfolio", "leverage"],
        "indicators": ["leverage_space", "portfolio_f"],
        "book": "vince_2009",
    },

    # Mandelbrot — Fat tails and fractals
    {
        "query": "fat tails distribution power law extreme events Black Monday",
        "category": "risk",
        "domains": ["risk", "fat_tails"],
        "indicators": ["tail_risk", "kurtosis"],
        "book": "mandelbrot_2006",
    },
    {
        "query": "volatility clustering long memory persistence autocorrelation",
        "category": "regime",
        "domains": ["volatility", "regime"],
        "indicators": ["volatility", "autocorrelation", "hurst"],
        "book": "mandelbrot_2006",
    },
    {
        "query": "multifractal model scaling self-similarity Hurst exponent",
        "category": "regime",
        "domains": ["fractals", "scaling"],
        "indicators": ["hurst", "fractal_dimension"],
        "book": "mandelbrot_1997",
    },
    {
        "query": "Levy stable distribution concentration discontinuity jumps",
        "category": "risk",
        "domains": ["risk", "distribution"],
        "indicators": ["levy", "stable_distribution"],
        "book": "mandelbrot_1997",
    },

    # Person — Technical analysis
    {
        "query": "pivot point support resistance calculation levels trading",
        "category": "entry",
        "domains": ["support_resistance", "pivot"],
        "indicators": ["pivot", "support", "resistance"],
        "book": "person_2013",
    },
    {
        "query": "candlestick patterns reversal continuation doji hammer engulfing",
        "category": "entry",
        "domains": ["patterns", "candlestick"],
        "indicators": ["doji", "hammer", "engulfing", "morning_star"],
        "book": "person_2013",
    },
    {
        "query": "MACD divergence signal confirmation momentum histogram",
        "category": "entry",
        "domains": ["momentum", "divergence"],
        "indicators": ["macd", "histogram", "divergence"],
        "book": "person_2013",
    },
    {
        "query": "volume analysis confirmation breakout accumulation distribution",
        "category": "filter",
        "domains": ["volume", "confirmation"],
        "indicators": ["volume", "obv", "accumulation"],
        "book": "person_2013",
    },

    # Bodie — Investments fundamentals
    {
        "query": "CAPM capital asset pricing model beta expected return market risk",
        "category": "regime",
        "domains": ["portfolio", "capm"],
        "indicators": ["beta", "market_return", "risk_free"],
        "book": "bodie_2003",
    },
    {
        "query": "efficient frontier portfolio optimization mean variance Markowitz",
        "category": "sizing",
        "domains": ["portfolio", "optimization"],
        "indicators": ["sharpe", "variance", "covariance"],
        "book": "bodie_2003",
    },
    {
        "query": "asset allocation diversification correlation risk reduction",
        "category": "sizing",
        "domains": ["portfolio", "allocation"],
        "indicators": ["correlation", "diversification"],
        "book": "bodie_2003",
    },
    {
        "query": "market efficiency anomalies momentum value contrarian",
        "category": "entry",
        "domains": ["anomaly", "efficiency"],
        "indicators": ["momentum", "value", "size"],
        "book": "bodie_2003",
    },

    # Hull — Derivatives and volatility
    {
        "query": "Black-Scholes option pricing volatility implied historical",
        "category": "regime",
        "domains": ["options", "volatility"],
        "indicators": ["implied_vol", "historical_vol", "black_scholes"],
        "book": "mcdonald_2013",
    },
    {
        "query": "Greeks delta gamma vega theta hedging sensitivity",
        "category": "risk",
        "domains": ["options", "hedging"],
        "indicators": ["delta", "gamma", "vega", "theta"],
        "book": "mcdonald_2013",
    },

    # Chiarella — Dynamic portfolio
    {
        "query": "dynamic programming optimal control consumption investment",
        "category": "sizing",
        "domains": ["dynamic", "optimal_control"],
        "indicators": ["bellman", "value_function"],
        "book": "chiarella_2016",
    },

    # Everitt — Multivariate analysis
    {
        "query": "PCA principal component analysis variance explained dimensionality",
        "category": "filter",
        "domains": ["features", "dimensionality"],
        "indicators": ["pca", "eigenvalue", "variance_explained"],
        "book": "everitt_2011",
    },
    {
        "query": "cluster analysis k-means hierarchical market regime grouping",
        "category": "regime",
        "domains": ["regime", "clustering"],
        "indicators": ["kmeans", "hierarchical", "silhouette"],
        "book": "everitt_2011",
    },
]


def extract_patterns(
    rag: Optional[RAGEngine] = None,
    top_k: int = 3,
    min_score: float = 0.25,
) -> PatternLibrary:
    """Run all extraction queries against the knowledge base.

    Queries each book for specific trading concepts, then structures
    the results into a PatternLibrary of actionable rules.
    """
    if rag is None:
        rag = RAGEngine()

    if rag.vector_store.count == 0:
        logger.warning("Knowledge base is empty. Run 'abacus knowledge ingest' first.")
        return PatternLibrary()

    library = PatternLibrary()
    pattern_count = 0

    for q in EXTRACTION_QUERIES:
        results = rag.query(
            q["query"],
            top_k=top_k,
            book_id=q.get("book"),
        )

        for r in results:
            if r.score < min_score:
                continue

            pattern_count += 1
            pattern = TradingPattern(
                pattern_id=f"pat_{pattern_count:04d}",
                name=f"{q['category']}_{q['domains'][0]}_{r.book_id}",
                source_book=r.book_id,
                source_author=r.author,
                category=q["category"],
                description=_summarize_pattern(r.text, q["query"]),
                conditions=_extract_conditions(r.text),
                indicators=q["indicators"],
                domains=q["domains"],
                confidence=r.score,
                raw_text=r.text[:500],
            )
            library.patterns.append(pattern)

    logger.info("Extracted %d patterns from %d queries", len(library.patterns), len(EXTRACTION_QUERIES))
    return library


def _summarize_pattern(text: str, query: str) -> str:
    """Create a concise description from the raw book text."""
    # Take the first meaningful sentence
    sentences = text.replace("\n", " ").split(".")
    meaningful = [s.strip() for s in sentences if len(s.strip()) > 30]
    if meaningful:
        return meaningful[0][:200] + "."
    return text[:200].strip()


def _extract_conditions(text: str) -> list[str]:
    """Extract actionable conditions from book text.

    Looks for conditional language patterns: "when", "if", "above", "below",
    "greater than", "less than", "exceeds", "crosses".
    """
    import re

    conditions = []
    text_clean = text.replace("\n", " ")

    # Find sentences with conditional keywords
    condition_patterns = [
        r"(?:when|if|whenever)\s+[^.]{10,80}\.",
        r"(?:above|below|exceeds?|crosses?)\s+[^.]{10,60}\.",
        r"(?:greater|less|higher|lower)\s+than\s+[^.]{10,60}\.",
        r"(?:buy|sell|enter|exit|long|short)\s+(?:when|if|signal)\s+[^.]{10,80}\.",
    ]

    for pattern in condition_patterns:
        matches = re.findall(pattern, text_clean, re.IGNORECASE)
        for m in matches[:2]:  # max 2 per pattern
            cleaned = m.strip().rstrip(".")
            if len(cleaned) > 15:
                conditions.append(cleaned)

    return conditions[:5]  # max 5 conditions per pattern


def extract_and_save(output_path: str | Path = "data/patterns.json") -> PatternLibrary:
    """Extract all patterns and save to disk."""
    logger.info("Starting pattern extraction from knowledge base...")
    library = extract_patterns()

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    library.save(output_path)

    logger.info("Saved %d patterns to %s", len(library.patterns), output_path)
    return library
