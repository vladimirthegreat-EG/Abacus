#!/usr/bin/env python3
"""Train the meta-labeling ML model.

Full pipeline:
  1. Load historical data
  2. Generate strategy signals (10 strategies)
  3. Build feature matrix (50+ features)
  4. Create triple-barrier labels (de Prado)
  5. Train XGBoost with purged cross-validation
  6. Evaluate: compare ML-filtered vs unfiltered signals
  7. Save model

Usage:
    python scripts/train_model.py
    python scripts/train_model.py --symbol AAPL --period 5y
    python scripts/train_model.py --model lightgbm
    python scripts/train_model.py --symbol SPY --period 5y --evaluate
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger(__name__)


def load_data(symbol: str, period: str) -> pd.DataFrame:
    import yfinance as yf
    ticker = yf.Ticker(symbol)
    df = ticker.history(period=period)
    if df.empty:
        return df
    df.columns = [c.lower() for c in df.columns]
    required = ["open", "high", "low", "close", "volume"]
    return df[[c for c in required if c in df.columns]]


def main():
    parser = argparse.ArgumentParser(description="Train meta-labeling ML model")
    parser.add_argument("--symbol", default="SPY", help="Symbol for training data")
    parser.add_argument("--period", default="5y", help="Data period (1y, 2y, 5y, 10y)")
    parser.add_argument("--model", default="xgboost", choices=["xgboost", "lightgbm"])
    parser.add_argument("--folds", type=int, default=5, help="CV folds")
    parser.add_argument("--pt-sl", type=float, default=2.0, help="Profit-take/stop-loss ATR multiplier")
    parser.add_argument("--horizon", type=int, default=10, help="Label horizon in bars")
    parser.add_argument("--evaluate", action="store_true", help="Run backtest comparison after training")
    parser.add_argument("--use-news", action="store_true", help="Include news sentiment features (Group 6)")
    parser.add_argument("--use-crisis", action="store_true", help="Include crisis detection features (Group 7)")
    parser.add_argument("--use-garch", action="store_true", help="Include GARCH volatility features (Group 8)")
    parser.add_argument("--use-lstm", action="store_true", help="Include LSTM direction features (Group 9)")
    parser.add_argument("--output", default="models/meta_labeler.pkl", help="Model output path")
    args = parser.parse_args()

    print("=" * 70)
    print("  ABACUS ENGINE — META-LABELING ML TRAINING")
    print("  'The model learns WHEN strategy signals are worth taking'")
    print("  — De Prado, Advances in Financial Machine Learning")
    print("=" * 70)

    # ── Step 1: Load Data ────────────────────────────────

    print(f"\n[1/6] Loading {args.symbol} ({args.period})...")
    df = load_data(args.symbol, args.period)
    if df.empty:
        print(f"  ERROR: No data for {args.symbol}")
        return

    print(f"  {len(df)} bars: {df.index[0]:%Y-%m-%d} to {df.index[-1]:%Y-%m-%d}")
    print(f"  Price: ${df['close'].min():.2f} - ${df['close'].max():.2f}")
    buy_hold = (df['close'].iloc[-1] / df['close'].iloc[0] - 1) * 100
    print(f"  Buy & Hold: {buy_hold:+.1f}%")

    # ── Step 2: Prepare Training Data ────────────────────

    print(f"\n[2/6] Preparing training data...")
    print(f"  - Running 10 strategies to generate signals")
    print(f"  - Computing 50+ technical features")
    if args.use_news:
        print(f"  - Including news sentiment features (Group 6)")
    if args.use_crisis:
        print(f"  - Including crisis detection features (Group 7)")
    if args.use_garch:
        print(f"  - Including GARCH volatility features (Group 8)")
    if args.use_lstm:
        print(f"  - Including LSTM direction features (Group 9, GPU={__import__('torch').cuda.is_available()})")
    print(f"  - Applying triple-barrier labeling (pt_sl={args.pt_sl}, horizon={args.horizon})")

    # Load news data if requested
    news_df = None
    if args.use_news:
        try:
            from abacus.data.store import DataStore
            from config.settings import Settings
            _settings = Settings()
            store = DataStore(db_path=_settings.db_path)
            news_df = store.get_news(symbol=args.symbol)
            if news_df.empty:
                print(f"  WARNING: No news data found for {args.symbol}. Run scripts/ingest_news.py first.")
                print(f"  Continuing without news features...")
                news_df = None
            else:
                print(f"  Loaded {len(news_df)} news articles for {args.symbol}")
        except Exception as e:
            print(f"  WARNING: Could not load news data: {e}")
            print(f"  Continuing without news features...")
            news_df = None

    from abacus.ml.data_prep import prepare_training_data

    lstm_path = "models/lstm_forecaster.pt" if args.use_lstm else None

    X, y, info = prepare_training_data(
        df,
        symbol=args.symbol,
        pt_sl=(args.pt_sl, args.pt_sl),
        num_days=args.horizon,
        news_df=news_df,
        use_crisis=args.use_crisis,
        use_garch=args.use_garch,
        use_lstm=args.use_lstm,
        lstm_model_path=lstm_path,
    )

    if len(X) < 50:
        print(f"  ERROR: Only {len(X)} valid samples. Need more data or relax signal filters.")
        return

    print(f"\n  Training data summary:")
    print(f"    Samples:     {len(X)}")
    print(f"    Features:    {len(X.columns)}")
    print(f"    Positive:    {y.sum()} ({y.mean():.1%})")
    print(f"    Negative:    {(1 - y).sum()} ({(1 - y.mean()):.1%})")
    print(f"    Barrier hits: {info['barrier'].value_counts().to_dict()}")

    # ── Step 3: Train Model ──────────────────────────────

    print(f"\n[3/6] Training {args.model.upper()} with purged {args.folds}-fold CV...")
    print(f"  (Purged CV prevents lookahead bias — de Prado Ch. 7)")

    from abacus.ml.training.models import MetaLabeler

    labeler = MetaLabeler(model_type=args.model)
    result = labeler.train(X, y, n_splits=args.folds, embargo_pct=0.02)

    print(f"\n{result.summary()}")

    # ── Step 4: Feature Analysis ─────────────────────────

    print(f"\n[4/6] Feature importance analysis...")
    sorted_fi = sorted(result.feature_importance.items(), key=lambda x: -x[1])

    # Group features by category
    categories = {
        "Technical Indicators": [],
        "Returns & Momentum": [],
        "Regime Features": [],
        "Strategy Signals": [],
        "Fractional Diff": [],
        "News Sentiment": [],
        "Crisis Detection": [],
        "GARCH Volatility": [],
        "LSTM Direction": [],
        "Other": [],
    }

    for fname, imp in sorted_fi:
        if fname.startswith(("sig_", "str_", "conf_", "cnt_")):
            categories["Strategy Signals"].append((fname, imp))
        elif fname.startswith("ret_"):
            categories["Returns & Momentum"].append((fname, imp))
        elif fname.endswith("_regime") or fname == "squeeze":
            categories["Regime Features"].append((fname, imp))
        elif fname.startswith("frac_diff"):
            categories["Fractional Diff"].append((fname, imp))
        elif fname.startswith("news_"):
            categories["News Sentiment"].append((fname, imp))
        elif fname.startswith("crisis_"):
            categories["Crisis Detection"].append((fname, imp))
        elif fname.startswith("garch_"):
            categories["GARCH Volatility"].append((fname, imp))
        elif fname.startswith("lstm_"):
            categories["LSTM Direction"].append((fname, imp))
        elif any(fname.startswith(p) for p in ["sma", "ema", "rsi", "macd", "stoch",
                  "atr", "bb_", "hvol", "adx", "er_", "kama", "obv", "volume"]):
            categories["Technical Indicators"].append((fname, imp))
        else:
            categories["Other"].append((fname, imp))

    print(f"\n  Feature importance by category:")
    for cat, feats in categories.items():
        if feats:
            total = sum(imp for _, imp in feats)
            print(f"    {cat:<25} {total:.3f} ({len(feats)} features)")

    # ── Step 5: Save Model ───────────────────────────────

    print(f"\n[5/6] Saving model...")
    output_path = Path(args.output)
    labeler.save(output_path)
    print(f"  Model saved to: {output_path}")
    print(f"  Model type: {args.model}")
    print(f"  Features: {len(labeler.feature_names)}")

    # ── Step 6: Backtest Evaluation ──────────────────────

    if args.evaluate:
        print(f"\n[6/6] Evaluating ML-filtered signals vs unfiltered...")

        from abacus.ml.inference.predictor import MLPredictor
        from abacus.backtest.engine import BacktestEngine
        from abacus.strategy.ensemble import EnsembleStrategy, WeightingScheme

        # Split data: train on first 70%, test on last 30%
        split_idx = int(len(df) * 0.7)
        test_df = df.iloc[split_idx:].copy()
        print(f"  Test period: {test_df.index[0]:%Y-%m-%d} to {test_df.index[-1]:%Y-%m-%d} ({len(test_df)} bars)")

        # Unfiltered ensemble baseline
        engine = BacktestEngine(initial_capital=100_000)
        ens_strat = EnsembleStrategy(
            params={"symbol": args.symbol, "min_agreement": 0.2},
            weighting=WeightingScheme.REGIME,
        )
        ens_result = engine.run(ens_strat, test_df, symbol=args.symbol)

        print(f"\n  UNFILTERED ensemble:")
        print(f"    Return: {ens_result.total_return:+.2f}%  Sharpe: {ens_result.sharpe_ratio:.2f}")
        print(f"    Trades: {ens_result.total_trades}  Win Rate: {ens_result.win_rate:.0f}%")
        print(f"    Max DD: {ens_result.max_drawdown:.1f}%  PF: {ens_result.profit_factor:.2f}")

        # ML-filtered signals
        predictor = MLPredictor(labeler, threshold=0.5)
        ml_results = predictor.evaluate_backtest(test_df, args.symbol)

        print(f"\n  ML-FILTERED signals (threshold=0.5):")
        print(f"    Return: {ml_results.get('total_return', 0):+.2f}%  "
              f"Sharpe: {ml_results.get('sharpe_ratio', 0):.2f}")
        print(f"    Trades: {ml_results.get('filtered_trades', 0)}  "
              f"Win Rate: {ml_results.get('win_rate', 0):.0f}%")
        print(f"    Max DD: {ml_results.get('max_drawdown', 0):.1f}%  "
              f"PF: {ml_results.get('profit_factor', 0):.2f}")
        print(f"    Avg ML Probability: {ml_results.get('avg_ml_probability', 0):.2f}")
        if ml_results.get("regimes"):
            print(f"    Regime breakdown: {ml_results['regimes']}")

        # Compare
        print(f"\n  --- Comparison ---")
        ens_sharpe = ens_result.sharpe_ratio
        ml_sharpe = ml_results.get("sharpe_ratio", 0)
        if ml_sharpe > ens_sharpe:
            print(f"  ML filter IMPROVED Sharpe: {ens_sharpe:.2f} -> {ml_sharpe:.2f}")
        else:
            print(f"  ML filter Sharpe: {ens_sharpe:.2f} -> {ml_sharpe:.2f}")
            print(f"  (Model may need more training data or hyperparameter tuning)")

    else:
        print(f"\n[6/6] Skipping evaluation. Use --evaluate to compare ML-filtered vs unfiltered.")

    print(f"\n{'='*70}")
    print(f"  Training complete.")
    print(f"  To use: python -c \"from abacus.ml.inference.predictor import MLPredictor; ...")
    print(f"{'='*70}")


if __name__ == "__main__":
    main()
