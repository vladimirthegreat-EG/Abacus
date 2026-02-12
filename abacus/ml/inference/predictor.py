"""ML-filtered signal predictor — applies trained model to live signals.

This is where everything converges:
  1. Strategies generate signals (WHAT direction)
  2. Feature matrix captures market state (context)
  3. Meta-labeler predicts probability of success (WHEN to trade)
  4. Bet sizing scales position by confidence (HOW MUCH — Vince)
  5. Only signals that pass the ML filter become trades

The result: fewer but higher-quality trades, because the model has
learned from all 14 books' worth of patterns which conditions
make strategy signals profitable.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from abacus.core.types import Signal, SignalType
from abacus.ml.data_prep import build_feature_matrix, generate_strategy_signals
from abacus.ml.training.models import MetaLabeler

logger = logging.getLogger(__name__)


@dataclass
class FilteredSignal:
    """A strategy signal that passed ML filtering."""
    time: datetime
    symbol: str
    signal_type: SignalType
    strength: float
    confidence: float        # from strategy
    ml_probability: float    # from meta-labeler (0-1)
    bet_size: float          # recommended position fraction (0-1)
    source_strategies: list[str]
    regime: str
    top_features: dict[str, float]  # top features driving this prediction


class MLPredictor:
    """Applies trained meta-labeler to filter strategy signals.

    Usage:
        predictor = MLPredictor.from_saved("models/meta_labeler.pkl")
        filtered = predictor.filter_signals(df, symbol="SPY")
        for sig in filtered:
            if sig.ml_probability > 0.6:
                execute_trade(sig)
    """

    def __init__(self, labeler: MetaLabeler, threshold: float = 0.5):
        """
        Args:
            labeler: Trained MetaLabeler instance.
            threshold: Minimum probability to pass the filter.
        """
        self.labeler = labeler
        self.threshold = threshold

    @classmethod
    def from_saved(cls, model_path: str | Path, threshold: float = 0.5) -> MLPredictor:
        """Load predictor from saved model file."""
        labeler = MetaLabeler.load(model_path)
        return cls(labeler, threshold)

    def filter_signals(
        self,
        df: pd.DataFrame,
        symbol: str = "UNKNOWN",
    ) -> list[FilteredSignal]:
        """Run strategies, apply ML filter, return only high-probability signals.

        Args:
            df: OHLCV data.
            symbol: Asset symbol.

        Returns:
            List of FilteredSignal — only signals with ml_probability >= threshold.
        """
        # Generate strategy signals
        strategy_signals, primary = generate_strategy_signals(df, symbol)

        # Build feature matrix
        features = build_feature_matrix(df, strategy_signals)

        # Find bars with primary signals
        signal_bars = primary[primary != 0]
        signal_bars = signal_bars[signal_bars.index.isin(features.index)]

        if len(signal_bars) == 0:
            logger.info("No primary signals found.")
            return []

        # Get ML predictions at signal bars
        X_signals = features.loc[signal_bars.index]
        # Handle NaN: forward-fill then fill 0 (same as training pipeline)
        X_signals = X_signals.ffill().fillna(0)
        probabilities = self.labeler.predict_proba(X_signals)
        bet_sizes = self.labeler.bet_size(X_signals)

        # Get feature importance for explanations
        feature_imp = self.labeler.training_result.feature_importance if self.labeler.training_result else {}

        # Detect regimes
        from abacus.features import indicators as ind
        adx_vals = ind.adx(df["high"], df["low"], df["close"], 14)
        er_vals = ind.efficiency_ratio(df["close"], 10)
        hvol_vals = ind.historical_volatility(df["close"], 20)

        # Filter and build output
        filtered: list[FilteredSignal] = []

        for i, (time, direction) in enumerate(signal_bars.items()):
            prob = probabilities[i]
            if prob < self.threshold:
                continue

            signal_type = SignalType.LONG if direction > 0 else SignalType.SHORT

            # Identify contributing strategies
            contributors = []
            for name, sig_df in strategy_signals.items():
                if time in sig_df.index:
                    contributors.append(name)

            # Determine regime
            if time in adx_vals.index:
                loc = adx_vals.index.get_loc(time)
                adx_v = adx_vals.iloc[loc] if not pd.isna(adx_vals.iloc[loc]) else 20
                er_v = er_vals.iloc[loc] if not pd.isna(er_vals.iloc[loc]) else 0.3
                hvol_v = hvol_vals.iloc[loc] if not pd.isna(hvol_vals.iloc[loc]) else 0.2

                if hvol_v > 0.50:
                    regime = "volatile"
                elif adx_v > 25 and er_v > 0.3:
                    regime = "trending"
                elif adx_v < 20:
                    regime = "ranging"
                else:
                    regime = "quiet"
            else:
                regime = "unknown"

            # Top features for this prediction
            row = X_signals.loc[time]
            top_feat = {}
            sorted_imp = sorted(feature_imp.items(), key=lambda x: -x[1])
            for fname, imp in sorted_imp[:5]:
                if fname in row.index:
                    top_feat[fname] = float(row[fname])

            filtered.append(FilteredSignal(
                time=time,
                symbol=symbol,
                signal_type=signal_type,
                strength=float(prob),
                confidence=float(prob),
                ml_probability=float(prob),
                bet_size=float(bet_sizes[i]),
                source_strategies=contributors,
                regime=regime,
                top_features=top_feat,
            ))

        logger.info("ML filter: %d raw signals -> %d passed (threshold=%.2f)",
                     len(signal_bars), len(filtered), self.threshold)

        return filtered

    def evaluate_backtest(
        self,
        df: pd.DataFrame,
        symbol: str = "UNKNOWN",
    ) -> dict:
        """Backtest the ML-filtered signals and compare to unfiltered.

        Returns dict with comparison metrics.
        """
        from abacus.backtest.engine import BacktestEngine

        # Get filtered signals
        filtered = self.filter_signals(df, symbol)

        if not filtered:
            return {"filtered_trades": 0, "message": "No signals passed filter"}

        # Convert to standard signals for backtesting
        signals = [
            Signal(
                time=fs.time,
                symbol=fs.symbol,
                signal_type=fs.signal_type,
                strength=fs.strength,
                confidence=fs.confidence,
                strategy="ml_filtered",
                metadata={"ml_prob": fs.ml_probability, "bet_size": fs.bet_size},
            )
            for fs in filtered
        ]

        # Backtest filtered signals
        class _MLStrategy:
            def __init__(self, sigs):
                self._sigs = sigs
                self.params = {"symbol": symbol}
            @property
            def meta(self):
                return type("M", (), {
                    "name": "ml_meta_labeler",
                    "books": ["de_prado_2018", "all_14_books"],
                    "domains": ["ml", "meta_labeling"],
                })()
            def generate_signals(self, df):
                return self._sigs

        engine = BacktestEngine(initial_capital=100_000)
        result = engine.run(_MLStrategy(signals), df, symbol)

        return {
            "filtered_trades": len(filtered),
            "total_return": result.total_return,
            "sharpe_ratio": result.sharpe_ratio,
            "max_drawdown": result.max_drawdown,
            "win_rate": result.win_rate,
            "profit_factor": result.profit_factor,
            "avg_ml_probability": np.mean([f.ml_probability for f in filtered]),
            "regimes": {r: sum(1 for f in filtered if f.regime == r)
                        for r in set(f.regime for f in filtered)},
        }
