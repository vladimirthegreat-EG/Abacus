"""Walk-forward optimizer with genetic algorithm.

Finds optimal strategy weights and parameters by evolving a population
of configurations through in-sample / out-of-sample validation windows.

This avoids overfitting by design: parameters optimized on one period
must prove themselves on the next unseen period.

Books informing this approach:
  - De Prado "Advances in ML" — purged cross-validation, overfitting risk
  - Kaufman "Trading Systems" — walk-forward analysis, system optimization
  - Vince "Leverage Space" — geometric growth as fitness function
  - Bodie "Investments" — Sharpe ratio as risk-adjusted performance
"""

from __future__ import annotations

import logging
import random
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd

from abacus.backtest.engine import BacktestEngine, BacktestResult
from abacus.strategy.ensemble import EnsembleStrategy, WeightingScheme
from abacus.strategy.registry import STRATEGY_REGISTRY

logger = logging.getLogger(__name__)


@dataclass
class Individual:
    """A single organism in the genetic population — a set of strategy weights."""
    weights: dict[str, float]
    min_agreement: float
    fitness: float = 0.0
    sharpe: float = 0.0
    total_return: float = 0.0
    max_drawdown: float = 0.0
    trades: int = 0

    def to_params(self) -> dict:
        return {"weights": self.weights, "min_agreement": self.min_agreement}


@dataclass
class OptimizationResult:
    """Output of the walk-forward optimization."""
    best_weights: dict[str, float]
    best_min_agreement: float
    best_fitness: float
    in_sample_sharpe: float
    out_sample_sharpe: float
    in_sample_return: float
    out_sample_return: float
    generations: int
    population_size: int
    windows: list[dict] = field(default_factory=list)

    def summary(self) -> str:
        lines = [
            "=== Walk-Forward Optimization Results ===",
            f"Generations: {self.generations}, Population: {self.population_size}",
            f"Best fitness: {self.best_fitness:.4f}",
            f"In-sample Sharpe: {self.in_sample_sharpe:.2f}, Return: {self.in_sample_return:+.1f}%",
            f"Out-sample Sharpe: {self.out_sample_sharpe:.2f}, Return: {self.out_sample_return:+.1f}%",
            f"Min agreement: {self.best_min_agreement:.2f}",
            "",
            "Strategy weights:",
        ]
        for name, w in sorted(self.best_weights.items(), key=lambda x: -x[1]):
            bar = "#" * int(w * 20)
            lines.append(f"  {name:<24} {w:.3f}  {bar}")
        return "\n".join(lines)


class GeneticOptimizer:
    """Genetic algorithm optimizer for ensemble strategy weights.

    Evolves a population of weight vectors to maximize risk-adjusted
    returns (Sharpe ratio * sqrt(profit_factor)) while penalizing
    overfitting via walk-forward out-of-sample testing.
    """

    def __init__(
        self,
        population_size: int = 30,
        generations: int = 20,
        mutation_rate: float = 0.15,
        crossover_rate: float = 0.7,
        elite_count: int = 3,
        capital: float = 100_000,
        strategy_names: Optional[list[str]] = None,
    ):
        self.population_size = population_size
        self.generations = generations
        self.mutation_rate = mutation_rate
        self.crossover_rate = crossover_rate
        self.elite_count = elite_count
        self.capital = capital
        self.strategy_names = strategy_names or list(STRATEGY_REGISTRY.keys())

    def optimize(
        self,
        df: pd.DataFrame,
        symbol: str = "UNKNOWN",
        in_sample_ratio: float = 0.7,
    ) -> OptimizationResult:
        """Run genetic optimization with in-sample/out-of-sample split.

        Args:
            df: Full OHLCV dataset.
            symbol: Asset symbol.
            in_sample_ratio: Fraction of data for optimization (rest for validation).
        """
        # Split data
        split_idx = int(len(df) * in_sample_ratio)
        in_sample = df.iloc[:split_idx].copy()
        out_sample = df.iloc[split_idx:].copy()

        logger.info("Optimization: %d in-sample bars, %d out-of-sample bars",
                     len(in_sample), len(out_sample))

        # Initialize population
        population = self._initialize_population()

        # Evolve
        best_individual = None
        for gen in range(self.generations):
            # Evaluate fitness on in-sample data
            for ind in population:
                if ind.fitness == 0:  # not yet evaluated
                    self._evaluate(ind, in_sample, symbol)

            # Sort by fitness
            population.sort(key=lambda x: x.fitness, reverse=True)

            if best_individual is None or population[0].fitness > best_individual.fitness:
                best_individual = population[0]

            avg_fitness = np.mean([ind.fitness for ind in population])
            logger.info(
                "  Gen %d/%d: best=%.4f avg=%.4f (Sharpe=%.2f, return=%.1f%%, trades=%d)",
                gen + 1, self.generations,
                population[0].fitness, avg_fitness,
                population[0].sharpe, population[0].total_return, population[0].trades,
            )

            # Create next generation
            next_gen = []

            # Elite selection
            for i in range(self.elite_count):
                next_gen.append(population[i])

            # Fill rest via crossover and mutation
            while len(next_gen) < self.population_size:
                parent1 = self._tournament_select(population)
                parent2 = self._tournament_select(population)

                if random.random() < self.crossover_rate:
                    child = self._crossover(parent1, parent2)
                else:
                    child = Individual(
                        weights=dict(parent1.weights),
                        min_agreement=parent1.min_agreement,
                    )

                if random.random() < self.mutation_rate:
                    self._mutate(child)

                next_gen.append(child)

            population = next_gen

        # Validate best on out-of-sample
        best = best_individual
        oos_result = self._backtest_weights(best.weights, best.min_agreement, out_sample, symbol)

        return OptimizationResult(
            best_weights=best.weights,
            best_min_agreement=best.min_agreement,
            best_fitness=best.fitness,
            in_sample_sharpe=best.sharpe,
            out_sample_sharpe=oos_result.sharpe_ratio,
            in_sample_return=best.total_return,
            out_sample_return=oos_result.total_return,
            generations=self.generations,
            population_size=self.population_size,
        )

    def walk_forward(
        self,
        df: pd.DataFrame,
        symbol: str = "UNKNOWN",
        n_windows: int = 4,
        train_ratio: float = 0.7,
    ) -> OptimizationResult:
        """Walk-forward optimization — optimize on rolling windows.

        Splits data into n_windows segments. For each window,
        trains on train_ratio and tests on the remainder.
        Returns average performance across all out-of-sample periods.
        """
        window_size = len(df) // n_windows
        all_oos_sharpes = []
        all_oos_returns = []
        all_weights = []
        windows_info = []

        for w in range(n_windows):
            start = w * window_size
            end = min(start + window_size, len(df))
            window_df = df.iloc[start:end].copy()

            if len(window_df) < 60:
                continue

            split = int(len(window_df) * train_ratio)
            train_df = window_df.iloc[:split]
            test_df = window_df.iloc[split:]

            logger.info("Window %d/%d: train=%d bars, test=%d bars",
                        w + 1, n_windows, len(train_df), len(test_df))

            # Quick optimization on training window
            mini_opt = GeneticOptimizer(
                population_size=max(15, self.population_size // 2),
                generations=max(8, self.generations // 2),
                strategy_names=self.strategy_names,
                capital=self.capital,
            )

            # Initialize and evolve
            population = mini_opt._initialize_population()
            for gen in range(mini_opt.generations):
                for ind in population:
                    if ind.fitness == 0:
                        mini_opt._evaluate(ind, train_df, symbol)
                population.sort(key=lambda x: x.fitness, reverse=True)

                next_gen = population[:mini_opt.elite_count]
                while len(next_gen) < mini_opt.population_size:
                    p1 = mini_opt._tournament_select(population)
                    p2 = mini_opt._tournament_select(population)
                    child = mini_opt._crossover(p1, p2) if random.random() < 0.7 else Individual(
                        weights=dict(p1.weights), min_agreement=p1.min_agreement)
                    if random.random() < 0.15:
                        mini_opt._mutate(child)
                    next_gen.append(child)
                population = next_gen

            best = max(population, key=lambda x: x.fitness)

            # Test on out-of-sample
            oos = self._backtest_weights(best.weights, best.min_agreement, test_df, symbol)
            all_oos_sharpes.append(oos.sharpe_ratio)
            all_oos_returns.append(oos.total_return)
            all_weights.append(best.weights)

            windows_info.append({
                "window": w + 1,
                "train_sharpe": best.sharpe,
                "test_sharpe": oos.sharpe_ratio,
                "test_return": oos.total_return,
                "trades": oos.total_trades,
            })

            logger.info("  Window %d result: train_sharpe=%.2f, test_sharpe=%.2f, test_return=%.1f%%",
                        w + 1, best.sharpe, oos.sharpe_ratio, oos.total_return)

        # Average weights across windows
        avg_weights = {}
        for name in self.strategy_names:
            avg_weights[name] = np.mean([w.get(name, 0.5) for w in all_weights]) if all_weights else 0.5

        # Normalize
        total_w = sum(avg_weights.values())
        if total_w > 0:
            avg_weights = {n: v / total_w * len(avg_weights) for n, v in avg_weights.items()}

        return OptimizationResult(
            best_weights=avg_weights,
            best_min_agreement=0.2,
            best_fitness=np.mean(all_oos_sharpes) if all_oos_sharpes else 0,
            in_sample_sharpe=0,
            out_sample_sharpe=np.mean(all_oos_sharpes) if all_oos_sharpes else 0,
            in_sample_return=0,
            out_sample_return=np.mean(all_oos_returns) if all_oos_returns else 0,
            generations=self.generations,
            population_size=self.population_size,
            windows=windows_info,
        )

    def _initialize_population(self) -> list[Individual]:
        """Create initial random population."""
        population = []
        for _ in range(self.population_size):
            weights = {}
            for name in self.strategy_names:
                weights[name] = random.uniform(0.1, 2.0)
            min_agreement = random.uniform(0.1, 0.3)
            population.append(Individual(weights=weights, min_agreement=min_agreement))

        return population

    def _evaluate(self, individual: Individual, df: pd.DataFrame, symbol: str):
        """Evaluate an individual's fitness via backtesting."""
        try:
            result = self._backtest_weights(
                individual.weights, individual.min_agreement, df, symbol
            )
            individual.sharpe = result.sharpe_ratio
            individual.total_return = result.total_return
            individual.max_drawdown = result.max_drawdown
            individual.trades = result.total_trades

            # Fitness: Sharpe * sqrt(profit_factor) with penalties
            pf = max(result.profit_factor, 0.01)
            sharpe = result.sharpe_ratio

            # Penalize too few trades (not statistically significant)
            trade_penalty = min(1.0, result.total_trades / 10.0)

            # Penalize extreme drawdowns
            dd_penalty = max(0.0, 1.0 - result.max_drawdown / 50.0)

            individual.fitness = sharpe * (pf ** 0.5) * trade_penalty * dd_penalty

        except Exception as e:
            logger.debug("Evaluation failed: %s", e)
            individual.fitness = -10.0

    def _backtest_weights(
        self,
        weights: dict[str, float],
        min_agreement: float,
        df: pd.DataFrame,
        symbol: str,
    ) -> BacktestResult:
        """Backtest with specific ensemble weights."""
        strategy = EnsembleStrategy(
            params={"symbol": symbol, "min_agreement": min_agreement},
            strategies=self.strategy_names,
            weighting=WeightingScheme.CUSTOM,
        )
        # Override the ensemble engine's custom weights
        strategy._weighting = WeightingScheme.CUSTOM

        # Generate signals using custom weights with signal window
        from abacus.strategy.ensemble import EnsembleEngine
        ens_engine = EnsembleEngine(
            strategies=self.strategy_names,
            weighting=WeightingScheme.CUSTOM,
            custom_weights=weights,
            min_agreement=min_agreement,
            signal_window=5,
        )
        ens_sigs = ens_engine.generate_ensemble_signals(df, symbol)

        # Convert to standard signals
        from abacus.core.types import Signal
        signals = []
        for es in ens_sigs:
            signals.append(Signal(
                time=es.time, symbol=es.symbol,
                signal_type=es.signal_type,
                strength=es.strength, confidence=es.confidence,
                strategy="ensemble", metadata={},
            ))

        # Run backtest with pre-generated signals
        return self._backtest_with_signals(signals, df, symbol)

    def _backtest_with_signals(
        self,
        signals: list,
        df: pd.DataFrame,
        symbol: str,
    ) -> BacktestResult:
        """Run backtest engine with pre-generated signals."""
        from abacus.backtest.engine import BacktestEngine
        from abacus.features.indicators import atr as calc_atr
        from abacus.backtest.engine import Trade

        engine = BacktestEngine(initial_capital=self.capital)

        # Build a minimal strategy wrapper
        class _PrecomputedStrategy:
            def __init__(self, sigs):
                self._signals = sigs
                self.params = {"symbol": symbol}
            @property
            def meta(self):
                return type("M", (), {
                    "name": "ensemble_optimized",
                    "books": ["de_prado_2018", "kaufman_2013"],
                    "domains": ["ensemble"],
                })()
            def generate_signals(self, df):
                return self._signals

        strat = _PrecomputedStrategy(signals)
        return engine.run(strat, df, symbol)

    def _tournament_select(self, population: list[Individual], k: int = 3) -> Individual:
        """Tournament selection — pick best of k random individuals."""
        tournament = random.sample(population, min(k, len(population)))
        return max(tournament, key=lambda x: x.fitness)

    def _crossover(self, parent1: Individual, parent2: Individual) -> Individual:
        """Uniform crossover — randomly pick each weight from either parent."""
        weights = {}
        for name in self.strategy_names:
            if random.random() < 0.5:
                weights[name] = parent1.weights.get(name, 1.0)
            else:
                weights[name] = parent2.weights.get(name, 1.0)

        min_agreement = (parent1.min_agreement + parent2.min_agreement) / 2.0

        return Individual(weights=weights, min_agreement=min_agreement)

    def _mutate(self, individual: Individual):
        """Gaussian mutation on random weights."""
        for name in self.strategy_names:
            if random.random() < 0.3:  # mutate ~30% of weights
                individual.weights[name] += random.gauss(0, 0.3)
                individual.weights[name] = max(0.0, min(3.0, individual.weights[name]))

        if random.random() < 0.2:
            individual.min_agreement += random.gauss(0, 0.05)
            individual.min_agreement = max(0.05, min(0.5, individual.min_agreement))

        individual.fitness = 0  # mark for re-evaluation
