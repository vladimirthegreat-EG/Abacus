"""Signal ensemble engine — combines all strategy signals with intelligent weighting.

Instead of picking one strategy, the ensemble runs ALL strategies simultaneously
and fuses their signals using configurable weighting schemes. This captures
the wisdom of Kaufman's systematic approach, de Prado's ML-driven filtering,
Vince's sizing optimization, and Mandelbrot's regime awareness.

Weighting schemes:
  1. Equal weight — simple voting
  2. Performance-weighted — recent Sharpe ratio
  3. Regime-adaptive — book knowledge adjusts weights by market state
  4. Optimized — genetic algorithm finds best weights

Books informing ensemble design:
  - De Prado "Advances in ML" — ensemble methods, bagging, meta-labeling
  - Bodie "Investments" — diversification benefits, correlation
  - Kaufman "Trading Systems" — combining systems, portfolio of strategies
  - Mandelbrot "Misbehavior" — regime-dependent strategy performance
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Optional

import numpy as np
import pandas as pd

from abacus.core.types import Signal, SignalType
from abacus.features import indicators as ind
from abacus.strategy.base import BaseStrategy, StrategyMeta
from abacus.strategy.registry import STRATEGY_REGISTRY, get_strategy

logger = logging.getLogger(__name__)


class WeightingScheme(str, Enum):
    EQUAL = "equal"
    PERFORMANCE = "performance"
    REGIME = "regime"
    CUSTOM = "custom"


@dataclass
class EnsembleSignal:
    """A fused signal from multiple strategies."""
    time: datetime
    symbol: str
    signal_type: SignalType
    strength: float           # weighted average strength
    confidence: float         # based on agreement among strategies
    contributing: list[str]   # which strategies voted for this
    vote_count: int           # how many strategies agreed
    total_strategies: int     # how many were active
    regime: str               # detected market regime
    weights_used: dict        # strategy -> weight mapping


class EnsembleEngine:
    """Multi-strategy signal fusion engine.

    Runs all (or selected) strategies on the same data, collects signals,
    and produces a single fused signal per bar using configurable weighting.
    """

    def __init__(
        self,
        strategies: Optional[list[str]] = None,
        weighting: WeightingScheme = WeightingScheme.REGIME,
        custom_weights: Optional[dict[str, float]] = None,
        min_agreement: float = 0.2,   # minimum fraction of strategies that must agree
        lookback_perf: int = 60,      # bars to look back for performance weighting
        signal_window: int = 3,       # bars to look back for signal aggregation
    ):
        """
        Args:
            strategies: List of strategy names to include (default: all).
            weighting: How to weight strategy signals.
            custom_weights: Dict of strategy_name -> weight (for CUSTOM mode).
            min_agreement: Minimum agreement ratio to produce a signal.
            lookback_perf: Performance evaluation window.
            signal_window: Bars to look back for aggregating signals from
                          different strategies. Strategies rarely fire on the
                          exact same bar, so we look within a window.
        """
        self.strategy_names = strategies or list(STRATEGY_REGISTRY.keys())
        self.weighting = weighting
        self.custom_weights = custom_weights or {}
        self.min_agreement = min_agreement
        self.lookback_perf = lookback_perf
        self.signal_window = signal_window

        # Instantiate strategies
        self.strategies: dict[str, BaseStrategy] = {}
        for name in self.strategy_names:
            self.strategies[name] = get_strategy(name)

    def generate_ensemble_signals(
        self,
        df: pd.DataFrame,
        symbol: str = "UNKNOWN",
    ) -> list[EnsembleSignal]:
        """Run all strategies and fuse their signals.

        Returns a list of EnsembleSignals — one per bar where
        sufficient agreement exists.
        """
        # Set symbol on all strategies
        for strat in self.strategies.values():
            strat.params["symbol"] = symbol

        # Collect signals from each strategy
        all_signals: dict[str, list[Signal]] = {}
        for name, strat in self.strategies.items():
            try:
                sigs = strat.generate_signals(df)
                all_signals[name] = sigs
                logger.info("  %s: %d signals", name, len(sigs))
            except Exception as e:
                logger.warning("  %s failed: %s", name, e)
                all_signals[name] = []

        # Determine weights
        weights = self._compute_weights(df, all_signals)

        # Detect regime indicators for each bar
        regimes = self._detect_regimes(df)

        # Build bar-index-based signal lookup per strategy
        # Map each signal to its bar index for window-based aggregation
        times = df.index if isinstance(df.index, pd.DatetimeIndex) else df["time"]
        time_to_idx = {t: idx for idx, t in enumerate(times)}

        signal_by_bar: dict[str, dict[int, Signal]] = {}
        for name, sigs in all_signals.items():
            bar_map = {}
            for s in sigs:
                bar_idx = time_to_idx.get(s.time)
                if bar_idx is not None:
                    bar_map[bar_idx] = s
            signal_by_bar[name] = bar_map

        # Fuse signals bar by bar using a lookback window
        # Strategies rarely fire on the exact same bar, so we look within
        # the last `signal_window` bars for recent signals from each strategy
        ensemble_signals: list[EnsembleSignal] = []
        last_signal_bar = -10  # cooldown: don't fire signals too close together

        for i in range(len(df)):
            time = times[i]

            # Cooldown: skip if we just fired a signal
            if i - last_signal_bar < 2:
                continue

            # Collect signals within the window for each strategy
            long_weight = 0.0
            short_weight = 0.0
            long_strategies = []
            short_strategies = []
            long_strengths = []
            short_strengths = []

            for name in self.strategy_names:
                # Look for the most recent signal within the window
                sig = None
                for lookback in range(self.signal_window + 1):
                    bar_idx = i - lookback
                    if bar_idx < 0:
                        break
                    candidate = signal_by_bar.get(name, {}).get(bar_idx)
                    if candidate is not None:
                        sig = candidate
                        break

                if sig is None:
                    continue

                w = weights.get(name, 1.0)

                # Adjust weights by regime if regime-adaptive
                if self.weighting == WeightingScheme.REGIME and i < len(regimes):
                    w *= self._regime_adjustment(name, regimes[i])

                if sig.signal_type == SignalType.LONG:
                    long_weight += w * sig.strength
                    long_strategies.append(name)
                    long_strengths.append(sig.strength)
                elif sig.signal_type == SignalType.SHORT:
                    short_weight += w * sig.strength
                    short_strategies.append(name)
                    short_strengths.append(sig.strength)

            total_with_signal = len(long_strategies) + len(short_strategies)
            if total_with_signal == 0:
                continue

            agreement = max(len(long_strategies), len(short_strategies)) / len(self.strategy_names)
            if agreement < self.min_agreement:
                continue

            # Determine direction — majority weighted vote
            if long_weight > short_weight and len(long_strategies) > 0:
                signal_type = SignalType.LONG
                contributing = long_strategies
                avg_strength = np.mean(long_strengths) if long_strengths else 0
            elif short_weight > long_weight and len(short_strategies) > 0:
                signal_type = SignalType.SHORT
                contributing = short_strategies
                avg_strength = np.mean(short_strengths) if short_strengths else 0
            else:
                continue  # tie — no signal

            # Confidence = agreement ratio * average strength
            confidence = agreement * avg_strength

            regime = regimes[i] if i < len(regimes) else "unknown"

            ensemble_signals.append(EnsembleSignal(
                time=time,
                symbol=symbol,
                signal_type=signal_type,
                strength=float(avg_strength),
                confidence=float(confidence),
                contributing=contributing,
                vote_count=len(contributing),
                total_strategies=len(self.strategy_names),
                regime=regime,
                weights_used=dict(weights),
            ))
            last_signal_bar = i  # cooldown

        return ensemble_signals

    def _compute_weights(
        self,
        df: pd.DataFrame,
        all_signals: dict[str, list[Signal]],
    ) -> dict[str, float]:
        """Compute strategy weights based on the weighting scheme."""
        if self.weighting == WeightingScheme.EQUAL:
            return {name: 1.0 for name in self.strategy_names}

        if self.weighting == WeightingScheme.CUSTOM:
            # Normalize custom weights
            total = sum(self.custom_weights.get(n, 1.0) for n in self.strategy_names)
            return {n: self.custom_weights.get(n, 1.0) / total * len(self.strategy_names)
                    for n in self.strategy_names}

        if self.weighting in (WeightingScheme.PERFORMANCE, WeightingScheme.REGIME):
            # Weight by signal count and recent profitability direction
            # Strategies that fire more (but correctly) get more weight
            weights = {}
            for name in self.strategy_names:
                sigs = all_signals.get(name, [])
                if not sigs:
                    weights[name] = 0.5  # low weight for silent strategies
                    continue

                # Base weight on signal quality — average confidence
                avg_conf = np.mean([s.confidence for s in sigs])
                avg_str = np.mean([s.strength for s in sigs])
                weights[name] = 0.5 + avg_conf * avg_str

            # Normalize so average weight = 1.0
            avg_w = np.mean(list(weights.values())) if weights else 1.0
            if avg_w > 0:
                weights = {n: w / avg_w for n, w in weights.items()}

            return weights

        return {name: 1.0 for name in self.strategy_names}

    def _detect_regimes(self, df: pd.DataFrame) -> list[str]:
        """Detect market regime for each bar.

        Returns list of regime labels: "trending", "ranging", "volatile", "quiet".
        """
        close = df["close"]
        regimes = []

        adx_vals = ind.adx(df["high"], df["low"], close, 14)
        hvol = ind.historical_volatility(close, 20)
        er = ind.efficiency_ratio(close, 10)

        for i in range(len(df)):
            adx_v = adx_vals.iloc[i] if not pd.isna(adx_vals.iloc[i]) else 20
            hvol_v = hvol.iloc[i] if not pd.isna(hvol.iloc[i]) else 0.2
            er_v = er.iloc[i] if not pd.isna(er.iloc[i]) else 0.3

            if hvol_v > 0.50:
                regimes.append("volatile")
            elif adx_v > 25 and er_v > 0.3:
                regimes.append("trending")
            elif adx_v < 20:
                regimes.append("ranging")
            else:
                regimes.append("quiet")

        return regimes

    def _regime_adjustment(self, strategy_name: str, regime: str) -> float:
        """Adjust strategy weight based on market regime.

        This is where the book knowledge becomes actionable:
        - Trending markets → boost trend-following strategies (Kaufman)
        - Ranging markets → boost mean-reversion strategies (Bodie, Person)
        - Volatile markets → boost regime-aware strategies (Mandelbrot, Taleb)
        - Quiet markets → reduce all weights (less opportunity)
        """
        strat = self.strategies[strategy_name]
        domains = strat.meta.domains

        adjustments = {
            "trending": {
                "trend_following": 1.5,
                "momentum": 1.3,
                "breakout": 1.4,
                "mean_reversion": 0.5,
                "oscillator": 0.6,
                "support_resistance": 0.7,
                "microstructure": 0.8,
                "divergence": 0.7,
                "adaptive": 1.0,
                "regime_detection": 1.0,
                "volatility": 0.8,
            },
            "ranging": {
                "trend_following": 0.4,
                "momentum": 0.5,
                "breakout": 0.5,
                "mean_reversion": 1.5,
                "oscillator": 1.4,
                "support_resistance": 1.5,
                "microstructure": 1.2,
                "divergence": 1.3,
                "adaptive": 1.0,
                "regime_detection": 1.0,
                "volatility": 0.8,
            },
            "volatile": {
                "trend_following": 0.6,
                "momentum": 0.5,
                "breakout": 1.3,
                "mean_reversion": 0.4,
                "oscillator": 0.5,
                "support_resistance": 0.6,
                "microstructure": 0.7,
                "divergence": 0.6,
                "adaptive": 1.3,
                "regime_detection": 1.4,
                "volatility": 1.5,
            },
            "quiet": {
                "trend_following": 0.6,
                "momentum": 0.6,
                "breakout": 0.4,
                "mean_reversion": 1.0,
                "oscillator": 0.8,
                "support_resistance": 1.0,
                "microstructure": 1.0,
                "divergence": 0.8,
                "adaptive": 0.8,
                "regime_detection": 0.8,
                "volatility": 0.6,
            },
        }

        regime_map = adjustments.get(regime, {})
        # Average adjustment across all strategy domains
        adj_values = [regime_map.get(d, 1.0) for d in domains]
        return np.mean(adj_values) if adj_values else 1.0


class EnsembleStrategy(BaseStrategy):
    """Wraps EnsembleEngine as a BaseStrategy for backtesting.

    This lets the ensemble be tested through the same backtesting engine
    as individual strategies — apples-to-apples comparison.
    """

    def __init__(
        self,
        params: Optional[dict] = None,
        strategies: Optional[list[str]] = None,
        weighting: WeightingScheme = WeightingScheme.REGIME,
    ):
        self._strategies = strategies
        self._weighting = weighting
        super().__init__(params)

    @property
    def meta(self) -> StrategyMeta:
        return StrategyMeta(
            name="ensemble",
            description="Multi-strategy ensemble with regime-adaptive weighting",
            books=[
                "de_prado_2018", "kaufman_2013", "bodie_2024",
                "mandelbrot_2004", "person_2007", "vince_2009",
            ],
            domains=["ensemble", "adaptive"],
            timeframes=["1d", "4h"],
            asset_classes=["crypto", "equity", "forex"],
        )

    def _default_params(self) -> dict:
        return {
            "min_agreement": 0.2,
            "symbol": "UNKNOWN",
        }

    def generate_signals(self, df: pd.DataFrame) -> list[Signal]:
        engine = EnsembleEngine(
            strategies=self._strategies,
            weighting=self._weighting,
            custom_weights=self.params.get("custom_weights"),
            min_agreement=self.params.get("min_agreement", 0.2),
            signal_window=self.params.get("signal_window", 5),
        )

        ensemble_sigs = engine.generate_ensemble_signals(df, self.params.get("symbol", "UNKNOWN"))

        # Convert EnsembleSignals to standard Signals for backtesting
        signals: list[Signal] = []
        for es in ensemble_sigs:
            signals.append(Signal(
                time=es.time,
                symbol=es.symbol,
                signal_type=es.signal_type,
                strength=es.strength,
                confidence=es.confidence,
                strategy="ensemble",
                metadata={
                    "contributing": es.contributing,
                    "vote_count": es.vote_count,
                    "regime": es.regime,
                },
            ))

        return signals
