#!/usr/bin/env python3
"""Test all strategies independently on historical data.

Runs every strategy in the registry against the same dataset,
producing a comparative leaderboard. Each strategy's book references
are shown alongside its performance.

Usage:
    python scripts/run_strategies.py
    python scripts/run_strategies.py --symbol AAPL --strategy kama_trend
    python scripts/run_strategies.py --symbol BTC/USDT --adapter binance
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd

logging.basicConfig(level=logging.WARNING, format="%(message)s")


def get_data_from_store(symbol: str, adapter: str, interval: str) -> pd.DataFrame:
    """Load data from DuckDB store."""
    from abacus.data.store import DataStore
    from config.settings import settings

    store = DataStore(settings.db_path)
    df = store.get_bars(symbol, adapter, interval, limit=10000)
    store.close()

    if df.empty:
        return df

    # Ensure datetime index
    if "time" in df.columns:
        df["time"] = pd.to_datetime(df["time"])
        df = df.set_index("time")

    return df


def get_data_from_yahoo(symbol: str, period: str = "2y") -> pd.DataFrame:
    """Fetch data directly from Yahoo Finance."""
    import yfinance as yf

    ticker = yf.Ticker(symbol)
    df = ticker.history(period=period)

    if df.empty:
        return df

    df.columns = [c.lower() for c in df.columns]
    # Ensure we have the right columns
    rename = {}
    for col in df.columns:
        if "open" in col.lower():
            rename[col] = "open"
        elif "high" in col.lower():
            rename[col] = "high"
        elif "low" in col.lower():
            rename[col] = "low"
        elif "close" in col.lower():
            rename[col] = "close"
        elif "volume" in col.lower():
            rename[col] = "volume"
    df = df.rename(columns=rename)

    required = {"open", "high", "low", "close", "volume"}
    if not required.issubset(df.columns):
        return pd.DataFrame()

    return df[list(required)]


def run_all_strategies(df: pd.DataFrame, symbol: str, capital: float = 100_000):
    """Run every strategy and collect results."""
    from abacus.backtest.engine import BacktestEngine
    from abacus.strategy.registry import STRATEGY_REGISTRY, get_strategy

    engine = BacktestEngine(initial_capital=capital)
    results = []

    for name in STRATEGY_REGISTRY:
        try:
            strategy = get_strategy(name, params={"symbol": symbol})
            result = engine.run(strategy, df, symbol=symbol)
            results.append(result)
            print(f"  [OK] {name}: {result.total_trades} trades, {result.total_return:+.2f}% return")
        except Exception as e:
            print(f"  [FAIL] {name}: {e}")

    return results


def print_leaderboard(results):
    """Print a ranked leaderboard of all strategy results."""
    if not results:
        print("\nNo results to display.")
        return

    # Sort by Sharpe ratio
    results.sort(key=lambda r: r.sharpe_ratio, reverse=True)

    print("\n" + "=" * 100)
    print(f"{'STRATEGY LEADERBOARD':^100}")
    print("=" * 100)
    print(f"{'Rank':<5} {'Strategy':<22} {'Return':>8} {'Annual':>8} {'Sharpe':>7} {'Sortino':>8} {'MaxDD':>7} {'Trades':>7} {'WinRate':>8} {'PF':>6} {'Books'}")
    print("-" * 100)

    for i, r in enumerate(results, 1):
        books = ", ".join(b.split("_")[0] for b in r.book_references[:3])
        print(
            f"{i:<5} {r.strategy_name:<22} "
            f"{r.total_return:>+7.1f}% "
            f"{r.annual_return:>+7.1f}% "
            f"{r.sharpe_ratio:>6.2f} "
            f"{r.sortino_ratio:>7.2f} "
            f"{r.max_drawdown:>6.1f}% "
            f"{r.total_trades:>6} "
            f"{r.win_rate:>6.1f}% "
            f"{r.profit_factor:>5.2f} "
            f"{books}"
        )

    print("=" * 100)

    # Best strategy summary
    best = results[0]
    print(f"\nBest strategy: {best.strategy_name} (Sharpe: {best.sharpe_ratio:.2f})")
    print(f"  ${best.initial_capital:,.0f} -> ${best.final_equity:,.0f} ({best.total_return:+.2f}%)")
    print(f"  Books: {', '.join(best.book_references)}")

    # Strategy domain breakdown
    print("\n--- Performance by Domain ---")
    from abacus.strategy.registry import get_strategy
    domain_results: dict[str, list] = {}
    for r in results:
        strat = get_strategy(r.strategy_name)
        for d in strat.meta.domains:
            domain_results.setdefault(d, []).append(r.sharpe_ratio)

    for domain, sharpes in sorted(domain_results.items(), key=lambda x: -max(x[1])):
        avg = sum(sharpes) / len(sharpes)
        best_sharpe = max(sharpes)
        print(f"  {domain:<25} avg Sharpe: {avg:+.2f}  best: {best_sharpe:+.2f}  ({len(sharpes)} strategies)")


def print_detailed_results(results):
    """Print detailed results for each strategy."""
    for r in results:
        print(f"\n{'='*60}")
        print(r.summary())
        if r.trades:
            print(f"\nRecent trades (last 5):")
            for t in r.trades[-5:]:
                arrow = "LONG" if t.side == "long" else "SHORT"
                print(f"  {arrow} {t.entry_time:%Y-%m-%d} -> {t.exit_time:%Y-%m-%d} "
                      f"${t.entry_price:.2f} -> ${t.exit_price:.2f} "
                      f"PnL: ${t.pnl:+,.0f} ({t.pnl_pct:+.1f}%) [{t.exit_reason}]")


def main():
    parser = argparse.ArgumentParser(description="Test all strategies on historical data")
    parser.add_argument("--symbol", default="SPY", help="Symbol to test (default: SPY)")
    parser.add_argument("--adapter", default="yahoo", help="Data adapter (default: yahoo)")
    parser.add_argument("--interval", default="1d", help="Bar interval")
    parser.add_argument("--period", default="2y", help="Yahoo data period (e.g., 1y, 2y, 5y)")
    parser.add_argument("--strategy", default=None, help="Test single strategy by name")
    parser.add_argument("--capital", type=float, default=100_000, help="Starting capital")
    parser.add_argument("--detailed", action="store_true", help="Show detailed per-strategy results")
    parser.add_argument("--from-store", action="store_true", help="Load data from DuckDB instead of Yahoo")
    args = parser.parse_args()

    print(f"\nLoading data for {args.symbol}...")

    if args.from_store:
        df = get_data_from_store(args.symbol, args.adapter, args.interval)
    else:
        df = get_data_from_yahoo(args.symbol, args.period)

    if df.empty:
        print(f"No data found for {args.symbol}. Try:")
        print(f"  python scripts/run_strategies.py --symbol AAPL")
        print(f"  python scripts/run_strategies.py --symbol BTC/USDT --from-store")
        return

    print(f"Loaded {len(df)} bars: {df.index[0]:%Y-%m-%d} to {df.index[-1]:%Y-%m-%d}")
    print(f"Price range: ${df['close'].min():.2f} - ${df['close'].max():.2f}")
    buy_hold = (df['close'].iloc[-1] / df['close'].iloc[0] - 1) * 100
    print(f"Buy & Hold return: {buy_hold:+.2f}%")

    if args.strategy:
        # Test single strategy
        from abacus.backtest.engine import BacktestEngine
        from abacus.strategy.registry import get_strategy

        print(f"\nRunning {args.strategy}...")
        strategy = get_strategy(args.strategy, params={"symbol": args.symbol})
        engine = BacktestEngine(initial_capital=args.capital)
        result = engine.run(strategy, df, symbol=args.symbol)
        print(f"\n{result.summary()}")
        if result.trades:
            print(f"\nAll {len(result.trades)} trades:")
            for t in result.trades:
                arrow = "LONG" if t.side == "long" else "SHORT"
                print(f"  {arrow} {t.entry_time:%Y-%m-%d} -> {t.exit_time:%Y-%m-%d} "
                      f"${t.entry_price:.2f} -> ${t.exit_price:.2f} "
                      f"PnL: ${t.pnl:+,.0f} ({t.pnl_pct:+.1f}%) [{t.exit_reason}]")
    else:
        # Test all strategies
        print(f"\nRunning all 10 strategies on {args.symbol}...")
        print("-" * 50)
        results = run_all_strategies(df, args.symbol, args.capital)
        print_leaderboard(results)

        if args.detailed:
            print_detailed_results(results)


if __name__ == "__main__":
    main()
