#!/usr/bin/env python3
"""Find optimum strategy combination using ensemble + optimizer + RAG advisor.

Runs the full pipeline:
  1. Analyze market state
  2. Extract patterns from books (RAG)
  3. Get book-backed strategy advice
  4. Run individual strategies for baseline
  5. Run ensemble (equal, regime-adaptive)
  6. Optimize ensemble weights via genetic algorithm
  7. Compare all approaches

Usage:
    python scripts/optimize_ensemble.py
    python scripts/optimize_ensemble.py --symbol AAPL --period 5y
    python scripts/optimize_ensemble.py --symbol BTC-USD --optimize
    python scripts/optimize_ensemble.py --walk-forward --windows 5
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd

logging.basicConfig(level=logging.WARNING, format="%(message)s")


def load_data(symbol: str, period: str) -> pd.DataFrame:
    import yfinance as yf
    ticker = yf.Ticker(symbol)
    df = ticker.history(period=period)
    if df.empty:
        return df
    df.columns = [c.lower() for c in df.columns]
    required = ["open", "high", "low", "close", "volume"]
    return df[[c for c in required if c in df.columns]]


def run_market_analysis(df: pd.DataFrame, symbol: str):
    """Step 1: Analyze current market conditions."""
    from abacus.strategy.rag_advisor import RAGAdvisor

    print("\n" + "=" * 80)
    print("  STEP 1: MARKET STATE ANALYSIS")
    print("=" * 80)

    advisor = RAGAdvisor()
    state = advisor.analyze_market(df)

    print(f"\n  Market:        {symbol}")
    print(f"  Regime:        {state.regime.upper()}")
    print(f"  Trend:         {state.trend_direction}")
    print(f"  Volatility:    {state.volatility_level} ({state.hvol:.1%} annualized)")
    print(f"  Momentum:      {state.momentum_state} (RSI: {state.rsi:.0f})")
    print(f"  Volume:        {state.volume_state} ({state.volume_ratio:.1f}x avg)")
    print(f"  ADX:           {state.adx:.0f}")
    print(f"  Efficiency:    {state.efficiency_ratio:.2f}")
    print(f"  BB Width:      {state.bb_bandwidth:.4f}")

    return advisor, state


def run_rag_advice(advisor, state):
    """Step 2: Get book-backed strategy recommendations."""
    print("\n" + "=" * 80)
    print("  STEP 2: BOOK KNOWLEDGE RECOMMENDATIONS")
    print("=" * 80)

    advice = advisor.get_advice(state)

    print(f"\n  Recommended strategies for {state.regime} regime:")
    for i, name in enumerate(advice.recommended_strategies[:5], 1):
        weight = advice.weight_adjustments.get(name, 1.0)
        print(f"    {i}. {name:<24} weight: {weight:.2f}")

    print(f"\n  Book-backed reasoning:")
    for r in advice.reasoning[:5]:
        print(f"    - {r[:100]}")

    if advice.relevant_patterns:
        print(f"\n  Relevant patterns from knowledge base ({len(advice.relevant_patterns)}):")
        for p in advice.relevant_patterns[:3]:
            print(f"    - {p[:120]}")

    if advice.parameter_hints:
        print(f"\n  Parameter adjustments:")
        for strat, hints in advice.parameter_hints.items():
            print(f"    {strat}: {hints}")

    return advice


def run_individual_strategies(df: pd.DataFrame, symbol: str, capital: float):
    """Step 3: Baseline — run all individual strategies."""
    from abacus.backtest.engine import BacktestEngine
    from abacus.strategy.registry import STRATEGY_REGISTRY, get_strategy

    print("\n" + "=" * 80)
    print("  STEP 3: INDIVIDUAL STRATEGY BASELINES")
    print("=" * 80)

    engine = BacktestEngine(initial_capital=capital)
    results = {}

    for name in STRATEGY_REGISTRY:
        try:
            strat = get_strategy(name, params={"symbol": symbol})
            result = engine.run(strat, df, symbol=symbol)
            results[name] = result
        except Exception as e:
            print(f"    [FAIL] {name}: {e}")

    # Print results
    sorted_results = sorted(results.values(), key=lambda r: r.sharpe_ratio, reverse=True)
    print(f"\n  {'Strategy':<24} {'Return':>8} {'Sharpe':>7} {'MaxDD':>7} {'Trades':>7} {'WinRate':>8}")
    print("  " + "-" * 65)
    for r in sorted_results:
        print(f"  {r.strategy_name:<24} {r.total_return:>+7.1f}% {r.sharpe_ratio:>6.2f} "
              f"{r.max_drawdown:>6.1f}% {r.total_trades:>6} {r.win_rate:>6.1f}%")

    return results


def run_ensemble_comparison(df: pd.DataFrame, symbol: str, capital: float):
    """Step 4: Run ensemble strategies with different weighting schemes."""
    from abacus.backtest.engine import BacktestEngine
    from abacus.strategy.ensemble import EnsembleStrategy, WeightingScheme

    print("\n" + "=" * 80)
    print("  STEP 4: ENSEMBLE STRATEGY COMPARISON")
    print("=" * 80)

    engine = BacktestEngine(initial_capital=capital)
    ensemble_results = {}

    schemes = [
        ("equal_weight", WeightingScheme.EQUAL),
        ("performance_weighted", WeightingScheme.PERFORMANCE),
        ("regime_adaptive", WeightingScheme.REGIME),
    ]

    for scheme_name, scheme in schemes:
        try:
            strat = EnsembleStrategy(
                params={"symbol": symbol, "min_agreement": 0.2},
                weighting=scheme,
            )
            result = engine.run(strat, df, symbol=symbol)
            ensemble_results[scheme_name] = result
            print(f"\n  {scheme_name}:")
            print(f"    Return: {result.total_return:+.2f}%  Sharpe: {result.sharpe_ratio:.2f}  "
                  f"MaxDD: {result.max_drawdown:.1f}%  Trades: {result.total_trades}  "
                  f"Win Rate: {result.win_rate:.0f}%  PF: {result.profit_factor:.2f}")
        except Exception as e:
            print(f"  [FAIL] {scheme_name}: {e}")

    return ensemble_results


def run_genetic_optimization(df: pd.DataFrame, symbol: str, capital: float,
                              walk_forward: bool = False, n_windows: int = 4):
    """Step 5: Genetic algorithm optimization of ensemble weights."""
    from abacus.strategy.optimizer import GeneticOptimizer

    print("\n" + "=" * 80)
    if walk_forward:
        print("  STEP 5: WALK-FORWARD GENETIC OPTIMIZATION")
    else:
        print("  STEP 5: GENETIC ALGORITHM OPTIMIZATION")
    print("=" * 80)

    optimizer = GeneticOptimizer(
        population_size=25,
        generations=15,
        capital=capital,
    )

    # Enable logging for optimizer
    opt_logger = logging.getLogger("abacus.strategy.optimizer")
    opt_logger.setLevel(logging.INFO)

    if walk_forward:
        print(f"\n  Running walk-forward with {n_windows} windows...")
        result = optimizer.walk_forward(df, symbol=symbol, n_windows=n_windows)

        if result.windows:
            print(f"\n  Window results:")
            for w in result.windows:
                print(f"    Window {w['window']}: train_sharpe={w['train_sharpe']:.2f} "
                      f"test_sharpe={w['test_sharpe']:.2f} test_return={w['test_return']:+.1f}% "
                      f"trades={w['trades']}")
    else:
        print(f"\n  Running in-sample/out-of-sample optimization...")
        result = optimizer.optimize(df, symbol=symbol)

    print(f"\n{result.summary()}")

    # Final backtest with optimized weights on full data
    from abacus.backtest.engine import BacktestEngine
    from abacus.strategy.ensemble import EnsembleStrategy, WeightingScheme

    strat = EnsembleStrategy(
        params={"symbol": symbol, "min_agreement": result.best_min_agreement},
        weighting=WeightingScheme.CUSTOM,
    )
    strat._weighting = WeightingScheme.CUSTOM

    # Backtest optimized ensemble on full data for display
    from abacus.strategy.ensemble import EnsembleEngine
    ens_engine = EnsembleEngine(
        weighting=WeightingScheme.CUSTOM,
        custom_weights=result.best_weights,
        min_agreement=result.best_min_agreement,
    )
    ens_sigs = ens_engine.generate_ensemble_signals(df, symbol)

    from abacus.core.types import Signal
    signals = [Signal(time=es.time, symbol=es.symbol, signal_type=es.signal_type,
                      strength=es.strength, confidence=es.confidence,
                      strategy="optimized_ensemble", metadata={}) for es in ens_sigs]

    engine = BacktestEngine(initial_capital=capital)

    class _OptStrat:
        def __init__(self, sigs):
            self._sigs = sigs
            self.params = {"symbol": symbol}
        @property
        def meta(self):
            return type("M", (), {
                "name": "optimized_ensemble",
                "books": ["all_14_books"],
                "domains": ["ensemble", "optimized"],
            })()
        def generate_signals(self, df):
            return self._sigs

    final_result = engine.run(_OptStrat(signals), df, symbol)

    print(f"\n  OPTIMIZED ENSEMBLE on full data:")
    print(f"    Return: {final_result.total_return:+.2f}%  Sharpe: {final_result.sharpe_ratio:.2f}")
    print(f"    MaxDD: {final_result.max_drawdown:.1f}%  Trades: {final_result.total_trades}")
    print(f"    Win Rate: {final_result.win_rate:.0f}%  Profit Factor: {final_result.profit_factor:.2f}")

    return result, final_result


def run_pattern_extraction():
    """Step 6: Extract trading patterns from books."""
    print("\n" + "=" * 80)
    print("  STEP 6: BOOK PATTERN EXTRACTION")
    print("=" * 80)

    try:
        from abacus.knowledge.pattern_extractor import extract_patterns
        library = extract_patterns(min_score=0.3)

        summary = library.summary
        print(f"\n  Total patterns extracted: {summary['total']}")
        print(f"\n  By category:")
        for cat, count in sorted(summary["by_category"].items(), key=lambda x: -x[1]):
            print(f"    {cat:<15} {count} patterns")
        print(f"\n  By book:")
        for book, count in sorted(summary["by_book"].items(), key=lambda x: -x[1]):
            print(f"    {book:<25} {count} patterns")

        # Show top patterns
        print(f"\n  Sample patterns:")
        for p in library.patterns[:5]:
            print(f"    [{p.category}] {p.name} (from {p.source_book}, confidence: {p.confidence:.2f})")
            if p.conditions:
                for c in p.conditions[:2]:
                    print(f"      - {c[:80]}")

        # Save patterns
        output_path = Path("data/patterns.json")
        output_path.parent.mkdir(parents=True, exist_ok=True)
        library.save(output_path)
        print(f"\n  Patterns saved to {output_path}")

        return library

    except Exception as e:
        print(f"\n  Pattern extraction skipped: {e}")
        print("  (Run 'python scripts/ingest_books.py' first to populate the knowledge base)")
        return None


def main():
    parser = argparse.ArgumentParser(description="Find optimum strategy combination")
    parser.add_argument("--symbol", default="SPY", help="Symbol to analyze")
    parser.add_argument("--period", default="2y", help="Data period")
    parser.add_argument("--capital", type=float, default=100_000, help="Starting capital")
    parser.add_argument("--optimize", action="store_true", help="Run genetic optimization")
    parser.add_argument("--walk-forward", action="store_true", help="Walk-forward optimization")
    parser.add_argument("--windows", type=int, default=4, help="Walk-forward windows")
    parser.add_argument("--patterns", action="store_true", help="Extract book patterns")
    parser.add_argument("--full", action="store_true", help="Run everything")
    args = parser.parse_args()

    print(f"\n{'='*80}")
    print(f"  ABACUS ENGINE — STRATEGY OPTIMIZER")
    print(f"  Finding optimum combination from 10 strategies x 14 books")
    print(f"{'='*80}")

    # Load data
    print(f"\n  Loading {args.symbol} ({args.period})...")
    df = load_data(args.symbol, args.period)
    if df.empty:
        print(f"  No data for {args.symbol}")
        return

    print(f"  {len(df)} bars: {df.index[0]:%Y-%m-%d} to {df.index[-1]:%Y-%m-%d}")
    buy_hold = (df['close'].iloc[-1] / df['close'].iloc[0] - 1) * 100
    print(f"  Buy & Hold: {buy_hold:+.1f}%")

    # Step 1: Market analysis
    advisor, state = run_market_analysis(df, args.symbol)

    # Step 2: RAG advice
    advice = run_rag_advice(advisor, state)

    # Step 3: Individual baselines
    individual = run_individual_strategies(df, args.symbol, args.capital)

    # Step 4: Ensemble comparison
    ensemble = run_ensemble_comparison(df, args.symbol, args.capital)

    # Step 5: Optimization (if requested)
    if args.optimize or args.walk_forward or args.full:
        opt_result, final = run_genetic_optimization(
            df, args.symbol, args.capital,
            walk_forward=args.walk_forward or args.full,
            n_windows=args.windows,
        )

    # Step 6: Pattern extraction (if requested)
    if args.patterns or args.full:
        patterns = run_pattern_extraction()

    # Final summary
    print("\n" + "=" * 80)
    print("  FINAL COMPARISON")
    print("=" * 80)

    best_individual = max(individual.values(), key=lambda r: r.sharpe_ratio) if individual else None
    best_ensemble = max(ensemble.values(), key=lambda r: r.sharpe_ratio) if ensemble else None

    print(f"\n  {'Approach':<30} {'Return':>8} {'Sharpe':>7} {'MaxDD':>7} {'Trades':>7}")
    print("  " + "-" * 60)
    print(f"  {'Buy & Hold':<30} {buy_hold:>+7.1f}% {'N/A':>7} {'N/A':>7} {'N/A':>7}")

    if best_individual:
        print(f"  {'Best Individual':<30} {best_individual.total_return:>+7.1f}% "
              f"{best_individual.sharpe_ratio:>6.2f} {best_individual.max_drawdown:>6.1f}% "
              f"{best_individual.total_trades:>6}")
        print(f"    ({best_individual.strategy_name})")

    if best_ensemble:
        print(f"  {'Best Ensemble':<30} {best_ensemble.total_return:>+7.1f}% "
              f"{best_ensemble.sharpe_ratio:>6.2f} {best_ensemble.max_drawdown:>6.1f}% "
              f"{best_ensemble.total_trades:>6}")

    print("=" * 80)


if __name__ == "__main__":
    main()
