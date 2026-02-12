"""RAG-powered strategy advisor — queries books based on market conditions.

The advisor observes the current market state (regime, volatility, trend),
formulates targeted queries to the knowledge base, and returns book-backed
recommendations for which strategies to weight higher and what parameters
to adjust.

This is the bridge between academic knowledge and live trading decisions:
  "Given THIS market condition, what do the books say we should do?"

Books contributing to advisor logic:
  - All 14 books are queryable — the advisor dynamically selects which
    book knowledge is most relevant to the current market state
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd

from abacus.features import indicators as ind

logger = logging.getLogger(__name__)


@dataclass
class MarketState:
    """Current market conditions snapshot."""
    regime: str              # "trending", "ranging", "volatile", "quiet"
    trend_direction: str     # "bullish", "bearish", "neutral"
    volatility_level: str    # "low", "normal", "high", "extreme"
    momentum_state: str      # "strong_up", "up", "neutral", "down", "strong_down"
    volume_state: str        # "high", "normal", "low"

    # Numeric values
    adx: float
    rsi: float
    hvol: float              # historical volatility (annualized)
    efficiency_ratio: float
    bb_bandwidth: float
    volume_ratio: float

    def describe(self) -> str:
        """Natural language description for RAG queries."""
        parts = [
            f"The market is in a {self.regime} regime",
            f"with {self.trend_direction} trend direction",
            f"and {self.volatility_level} volatility ({self.hvol:.1%} annualized).",
        ]
        if self.regime == "trending":
            parts.append(f"ADX is {self.adx:.0f} (strong trend), efficiency ratio {self.efficiency_ratio:.2f}.")
        if self.volatility_level in ("high", "extreme"):
            parts.append(f"Bollinger bandwidth is {self.bb_bandwidth:.3f} (wide).")
        if self.volume_state == "high":
            parts.append(f"Volume is {self.volume_ratio:.1f}x above average.")
        return " ".join(parts)


@dataclass
class StrategyAdvice:
    """Book-backed recommendation for strategy configuration."""
    recommended_strategies: list[str]    # ordered by relevance
    weight_adjustments: dict[str, float] # strategy -> multiplier
    parameter_hints: dict[str, dict]     # strategy -> {param: suggested_value}
    reasoning: list[str]                 # book-backed explanations
    market_state: MarketState
    relevant_patterns: list[str]         # pattern descriptions from books


# Regime → RAG queries mapping
# These queries are designed to retrieve the most relevant book passages
# for each market condition
REGIME_QUERIES = {
    "trending": [
        "trend following moving average when to enter strong trend ADX above 25",
        "adaptive moving average efficiency ratio trending market",
        "momentum persistence autocorrelation trend continuation",
        "position sizing during trending markets increase exposure trend",
    ],
    "ranging": [
        "mean reversion Bollinger Band oversold overbought range bound market",
        "pivot point support resistance bouncing between levels",
        "RSI divergence reversal signals ranging market",
        "reduce position size choppy market avoid false breakouts",
    ],
    "volatile": [
        "volatility clustering extreme moves fat tails risk management",
        "drawdown protection position sizing volatile markets reduce exposure",
        "breakout signals after volatility compression squeeze expansion",
        "regime change structural break CUSUM filter volatile transition",
    ],
    "quiet": [
        "low volatility compression squeeze breakout preparation",
        "mean reversion small range opportunities narrow Bollinger bands",
        "reducing trading frequency during low volatility quiet market",
        "accumulation distribution volume analysis before breakout",
    ],
}

# Strategy affinity to regimes — baseline from book knowledge
STRATEGY_REGIME_AFFINITY = {
    "kama_trend":           {"trending": 1.6, "ranging": 0.3, "volatile": 0.7, "quiet": 0.5},
    "dual_momentum":        {"trending": 1.5, "ranging": 0.4, "volatile": 0.6, "quiet": 0.5},
    "bollinger_reversion":  {"trending": 0.4, "ranging": 1.5, "volatile": 0.5, "quiet": 1.0},
    "rsi_reversion":        {"trending": 0.5, "ranging": 1.4, "volatile": 0.4, "quiet": 0.9},
    "volatility_breakout":  {"trending": 0.8, "ranging": 0.3, "volatile": 1.5, "quiet": 0.4},
    "channel_breakout":     {"trending": 1.4, "ranging": 0.3, "volatile": 0.8, "quiet": 0.5},
    "pivot_reversal":       {"trending": 0.7, "ranging": 1.3, "volatile": 0.5, "quiet": 1.0},
    "regime_filter":        {"trending": 1.2, "ranging": 1.2, "volatile": 1.3, "quiet": 0.8},
    "macd_divergence":      {"trending": 0.8, "ranging": 1.1, "volatile": 0.6, "quiet": 0.7},
    "vwap_reversion":       {"trending": 0.5, "ranging": 1.2, "volatile": 0.6, "quiet": 0.9},
}


class RAGAdvisor:
    """Queries the knowledge base for market-condition-specific guidance.

    Usage:
        advisor = RAGAdvisor()
        state = advisor.analyze_market(df)
        advice = advisor.get_advice(state)
        print(advice.reasoning)
    """

    def __init__(self, rag_engine=None):
        self._rag = rag_engine
        self._rag_available = None

    @property
    def rag(self):
        if self._rag is None:
            try:
                from abacus.knowledge.rag_engine import RAGEngine
                self._rag = RAGEngine()
                self._rag_available = self._rag.vector_store.count > 0
            except Exception:
                self._rag_available = False
        return self._rag

    def analyze_market(self, df: pd.DataFrame) -> MarketState:
        """Analyze current market conditions from OHLCV data."""
        close = df["close"]
        high = df["high"]
        low = df["low"]
        volume = df["volume"]

        # Compute indicators
        adx_vals = ind.adx(high, low, close, 14)
        rsi_vals = ind.rsi(close, 14)
        hvol = ind.historical_volatility(close, 20)
        er = ind.efficiency_ratio(close, 10)
        bw = ind.bollinger_bandwidth(close, 20)
        vr = ind.volume_ratio(volume, 20)

        # Get latest values
        i = len(df) - 1
        adx_v = adx_vals.iloc[i] if not pd.isna(adx_vals.iloc[i]) else 20
        rsi_v = rsi_vals.iloc[i] if not pd.isna(rsi_vals.iloc[i]) else 50
        hvol_v = hvol.iloc[i] if not pd.isna(hvol.iloc[i]) else 0.2
        er_v = er.iloc[i] if not pd.isna(er.iloc[i]) else 0.3
        bw_v = bw.iloc[i] if not pd.isna(bw.iloc[i]) else 0.05
        vr_v = vr.iloc[i] if not pd.isna(vr.iloc[i]) else 1.0

        # Classify regime
        if hvol_v > 0.50:
            regime = "volatile"
        elif adx_v > 25 and er_v > 0.3:
            regime = "trending"
        elif adx_v < 20:
            regime = "ranging"
        else:
            regime = "quiet"

        # Trend direction
        sma_50 = ind.sma(close, min(50, len(close) // 2))
        if not pd.isna(sma_50.iloc[i]):
            if close.iloc[i] > sma_50.iloc[i] * 1.02:
                trend_dir = "bullish"
            elif close.iloc[i] < sma_50.iloc[i] * 0.98:
                trend_dir = "bearish"
            else:
                trend_dir = "neutral"
        else:
            trend_dir = "neutral"

        # Volatility level
        if hvol_v > 0.60:
            vol_level = "extreme"
        elif hvol_v > 0.40:
            vol_level = "high"
        elif hvol_v > 0.15:
            vol_level = "normal"
        else:
            vol_level = "low"

        # Momentum
        if rsi_v > 70:
            mom = "strong_up"
        elif rsi_v > 55:
            mom = "up"
        elif rsi_v > 45:
            mom = "neutral"
        elif rsi_v > 30:
            mom = "down"
        else:
            mom = "strong_down"

        # Volume
        vol_state = "high" if vr_v > 1.5 else ("low" if vr_v < 0.7 else "normal")

        return MarketState(
            regime=regime,
            trend_direction=trend_dir,
            volatility_level=vol_level,
            momentum_state=mom,
            volume_state=vol_state,
            adx=adx_v, rsi=rsi_v, hvol=hvol_v,
            efficiency_ratio=er_v, bb_bandwidth=bw_v,
            volume_ratio=vr_v,
        )

    def get_advice(self, state: MarketState) -> StrategyAdvice:
        """Get book-backed strategy recommendations for current market state."""
        reasoning = []
        relevant_patterns = []

        # Get weight adjustments from regime affinity
        weights = {}
        for strat_name, affinity in STRATEGY_REGIME_AFFINITY.items():
            weights[strat_name] = affinity.get(state.regime, 1.0)

        # Query RAG if available
        if self._rag_available:
            queries = REGIME_QUERIES.get(state.regime, [])
            for query in queries[:3]:  # top 3 queries per regime
                try:
                    results = self.rag.query(query, top_k=2)
                    for r in results:
                        if r.score > 0.3:
                            relevant_patterns.append(
                                f"[{r.book_title} by {r.author}] {r.text[:150].strip()}..."
                            )
                            reasoning.append(
                                f"From {r.author}: {r.text[:100].strip()}... (score: {r.score:.2f})"
                            )
                except Exception as e:
                    logger.debug("RAG query failed: %s", e)

        # Book-backed reasoning for regime
        if state.regime == "trending":
            reasoning.insert(0,
                "Kaufman: 'Adaptive moving averages with high efficiency ratio "
                "provide the highest-quality signals in trending markets.'")
            reasoning.insert(1,
                "De Prado: 'CUSUM filter detects structural breaks that confirm "
                "regime transitions — enter early, not late.'")
        elif state.regime == "ranging":
            reasoning.insert(0,
                "Person: 'Pivot points and RSI extremes offer the highest-probability "
                "setups when markets trade within defined ranges.'")
            reasoning.insert(1,
                "Bodie: 'Mean reversion to fair value — prices deviate > 2 sigma "
                "only 5% of the time, providing a statistical edge.'")
        elif state.regime == "volatile":
            reasoning.insert(0,
                "Mandelbrot: 'Volatility clusters — after extreme moves, expect more "
                "extreme moves. Fat tails make normal-distribution stops inadequate.'")
            reasoning.insert(1,
                "Vince: 'Reduce position sizing during high volatility to maintain "
                "constant risk. Optimal f adapts to the current trade distribution.'")
        else:
            reasoning.insert(0,
                "Kaufman: 'Low volatility periods precede breakouts. Reduce trading "
                "frequency and wait for the next directional move.'")

        # Adjust weights based on momentum and volume
        if state.momentum_state in ("strong_up", "strong_down"):
            for name in ["kama_trend", "dual_momentum", "channel_breakout"]:
                if name in weights:
                    weights[name] *= 1.2
            reasoning.append(
                f"Strong momentum ({state.momentum_state}) — boosting trend strategies.")

        if state.volume_state == "high":
            for name in ["vwap_reversion", "volatility_breakout"]:
                if name in weights:
                    weights[name] *= 1.3
            reasoning.append(
                "High volume confirms institutional participation — boosting volume-based strategies.")

        # Parameter hints
        param_hints = {}
        if state.volatility_level in ("high", "extreme"):
            param_hints["all"] = {"risk_per_trade": 0.01}  # reduce from 2% to 1%
            reasoning.append(
                "Vince/Mandelbrot: Halving position size in high-vol regimes "
                "to preserve capital against fat-tailed events.")
        if state.regime == "ranging":
            param_hints["bollinger_reversion"] = {"bb_std": 2.5}  # wider bands in range
            param_hints["rsi_reversion"] = {"rsi_oversold": 20, "rsi_overbought": 80}

        # Rank strategies by weight
        ranked = sorted(weights.items(), key=lambda x: -x[1])
        recommended = [name for name, _ in ranked if weights[name] > 0.8]

        return StrategyAdvice(
            recommended_strategies=recommended,
            weight_adjustments=weights,
            parameter_hints=param_hints,
            reasoning=reasoning,
            market_state=state,
            relevant_patterns=relevant_patterns,
        )
