#!/usr/bin/env python3
"""Feature ablation study — evaluate each group's contribution.

Trains multiple models, each adding one feature group, to measure
the marginal contribution of news, crisis, GARCH, and LSTM features.

Usage:
    python scripts/evaluate_features.py
    python scripts/evaluate_features.py --symbol SPY --period 5y
    python scripts/evaluate_features.py --symbol SPY --period 5y --include-lstm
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
    level=logging.WARNING,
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


def train_and_evaluate(df, symbol, news_df, use_news, use_crisis, use_garch,
                       use_lstm=False, model_type="lightgbm", config_id=0):
    """Train a model and return metrics."""
    from abacus.ml.data_prep import prepare_training_data
    from abacus.ml.training.models import MetaLabeler

    # Each config gets its own LSTM model (different input dimensions)
    lstm_path = f"models/lstm_ablation_{config_id}.pt" if use_lstm else None

    X, y, info = prepare_training_data(
        df, symbol=symbol,
        pt_sl=(2.0, 2.0), num_days=10,
        news_df=news_df if use_news else None,
        use_crisis=use_crisis,
        use_garch=use_garch,
        use_lstm=use_lstm,
        lstm_model_path=lstm_path,
    )

    if len(X) < 50:
        return None

    labeler = MetaLabeler(model_type=model_type)
    result = labeler.train(X, y, n_splits=5, embargo_pct=0.02)

    # Feature group importances
    fi = result.feature_importance
    groups = {
        "news": sum(v for k, v in fi.items() if k.startswith("news_")),
        "crisis": sum(v for k, v in fi.items() if k.startswith("crisis_")),
        "garch": sum(v for k, v in fi.items() if k.startswith("garch_")),
        "lstm": sum(v for k, v in fi.items() if k.startswith("lstm_")),
    }

    return {
        "features": len(X.columns),
        "samples": len(X),
        "accuracy": result.mean_accuracy,
        "precision": result.mean_precision,
        "recall": result.mean_recall,
        "f1": result.mean_f1,
        "news_importance": groups["news"],
        "crisis_importance": groups["crisis"],
        "garch_importance": groups["garch"],
        "lstm_importance": groups["lstm"],
        "top_features": sorted(fi.items(), key=lambda x: -x[1])[:5],
    }


def main():
    parser = argparse.ArgumentParser(description="Feature ablation study")
    parser.add_argument("--symbol", default="SPY", help="Symbol for evaluation")
    parser.add_argument("--period", default="5y", help="Data period")
    parser.add_argument("--model", default="lightgbm", choices=["xgboost", "lightgbm"])
    parser.add_argument("--include-lstm", action="store_true", help="Include LSTM configs (slower, uses GPU)")
    args = parser.parse_args()

    print("=" * 80)
    print("  ABACUS ENGINE — FEATURE ABLATION STUDY")
    print("  Measuring marginal contribution of each feature group")
    print("=" * 80)

    # Load data
    print(f"\n  Loading {args.symbol} ({args.period})...")
    df = load_data(args.symbol, args.period)
    if df.empty:
        print("  ERROR: No data")
        return

    print(f"  {len(df)} bars: {df.index[0]:%Y-%m-%d} to {df.index[-1]:%Y-%m-%d}")

    # Load news
    news_df = None
    try:
        from abacus.data.store import DataStore
        from config.settings import Settings
        settings = Settings()
        store = DataStore(db_path=settings.db_path)
        news_df = store.get_news(symbol=args.symbol)
        if news_df.empty:
            news_df = None
        else:
            print(f"  {len(news_df)} news articles available")
    except Exception:
        pass

    # Define ablation configurations: (name, use_news, use_crisis, use_garch, use_lstm)
    configs = [
        ("Base (G1-5)",       False, False, False, False),
        ("+ News (G6)",       True,  False, False, False),
        ("+ Crisis (G7)",     False, True,  False, False),
        ("+ GARCH (G8)",      False, False, True,  False),
        ("+ News+Crisis",     True,  True,  False, False),
        ("+ News+GARCH",      True,  False, True,  False),
        ("+ Crisis+GARCH",    False, True,  True,  False),
        ("All (G1-8)",        True,  True,  True,  False),
    ]

    if args.include_lstm:
        configs.extend([
            ("+ LSTM (G9)",       False, False, False, True),
            ("+ GARCH+LSTM",      False, False, True,  True),
            ("All (G1-9)",        True,  True,  True,  True),
        ])

    results = []
    base_f1 = None

    print(f"\n  Running {len(configs)} configurations...")
    header = (f"  {'Config':<22} {'Feat':>5} {'Acc':>6} {'Prec':>6} {'Rec':>6} {'F1':>6} {'dF1':>6}  "
              f"{'News':>5} {'Crisis':>6} {'GARCH':>6}")
    if args.include_lstm:
        header += f" {'LSTM':>5}"
    print(header)
    print("  " + "-" * (100 if args.include_lstm else 95))

    for cfg_idx, (name, use_news, use_crisis, use_garch, use_lstm) in enumerate(configs):
        r = train_and_evaluate(df, args.symbol, news_df, use_news, use_crisis, use_garch,
                               use_lstm=use_lstm, model_type=args.model, config_id=cfg_idx)

        if r is None:
            print(f"  {name:<22} FAILED (insufficient samples)")
            continue

        if base_f1 is None:
            base_f1 = r["f1"]

        delta_f1 = r["f1"] - base_f1

        line = (f"  {name:<22} {r['features']:>5} {r['accuracy']:>6.3f} {r['precision']:>6.3f} "
                f"{r['recall']:>6.3f} {r['f1']:>6.3f} {delta_f1:>+6.3f}  "
                f"{r['news_importance']:>5.3f} {r['crisis_importance']:>6.3f} {r['garch_importance']:>6.3f}")
        if args.include_lstm:
            line += f" {r.get('lstm_importance', 0):>5.3f}"
        print(line)

        results.append({"name": name, **r, "delta_f1": delta_f1})

    # Summary
    print(f"\n  {'='*80}")
    print(f"  ABLATION SUMMARY")
    print(f"  {'='*80}")

    if results:
        best = max(results, key=lambda x: x["f1"])
        print(f"  Best config:    {best['name']} (F1={best['f1']:.3f})")
        print(f"  Baseline:       Base (G1-5) (F1={base_f1:.3f})")
        print(f"  Best delta:     {best['delta_f1']:+.3f}")

        # Individual group contributions (from single-addition configs)
        for r in results:
            if r["name"].startswith("+ ") and r["name"].count("+") == 1:
                group_name = (r["name"].replace("+ ", "")
                              .replace(" (G6)", "").replace(" (G7)", "")
                              .replace(" (G8)", "").replace(" (G9)", ""))
                print(f"  {group_name:<15} marginal: dF1={r['delta_f1']:+.3f}")

    print(f"\n  Gate criteria:")
    if results:
        # Find the most inclusive config
        all_config = next((r for r in results if r["name"] == "All (G1-9)"), None)
        if all_config is None:
            all_config = next((r for r in results if r["name"] == "All (G1-8)"), None)
        if all_config and base_f1:
            total_delta = all_config["f1"] - base_f1
            crisis_imp = all_config.get("crisis_importance", 0)
            garch_imp = all_config.get("garch_importance", 0)
            lstm_imp = all_config.get("lstm_importance", 0)
            print(f"    Total dF1 (all vs base):  {total_delta:+.3f}")
            print(f"    Crisis importance in all:  {crisis_imp:.3f} ({'PASS' if crisis_imp > 0.01 else 'MARGINAL'})")
            print(f"    GARCH importance in all:   {garch_imp:.3f} ({'PASS' if garch_imp > 0.01 else 'MARGINAL'})")
            if lstm_imp > 0:
                print(f"    LSTM importance in all:    {lstm_imp:.3f} ({'PASS' if lstm_imp > 0.01 else 'MARGINAL'})")
            print(f"    F1 not degraded:          {'PASS' if total_delta >= -0.02 else 'FAIL'}")

    print(f"\n{'='*80}")


if __name__ == "__main__":
    main()
