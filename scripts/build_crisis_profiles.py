#!/usr/bin/env python3
"""Build crisis fingerprint profiles from historical SPY data.

Downloads long-term SPY data via yfinance, extracts phased fingerprints
for all crisis events in the catalog, and saves the library to JSON.

Usage:
    python scripts/build_crisis_profiles.py
    python scripts/build_crisis_profiles.py --output data/crisis_profiles.json
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description="Build crisis fingerprint profiles")
    parser.add_argument("--output", default="data/crisis_profiles.json", help="Output file")
    parser.add_argument("--symbol", default="SPY", help="Symbol for historical data")
    args = parser.parse_args()

    print("=" * 60)
    print("  ABACUS ENGINE — CRISIS PROFILE BUILDER")
    print("=" * 60)

    # Load long-term historical data
    import yfinance as yf
    print(f"\n  Loading {args.symbol} historical data (max period)...")
    ticker = yf.Ticker(args.symbol)
    df = ticker.history(period="max")
    if df.empty:
        print("  ERROR: No data available")
        return

    df.columns = [c.lower() for c in df.columns]
    required = ["open", "high", "low", "close", "volume"]
    df = df[[c for c in required if c in df.columns]]
    print(f"  {len(df)} bars: {df.index[0]:%Y-%m-%d} to {df.index[-1]:%Y-%m-%d}")

    # Extract fingerprints for all events within data range
    from abacus.risk.crisis_catalog import CRISIS_CATALOG
    from abacus.risk.crisis_fingerprint import build_fingerprint_library

    print(f"\n  Extracting fingerprints for {len(CRISIS_CATALOG)} crisis events...")
    library = build_fingerprint_library(CRISIS_CATALOG, df)

    print(f"\n  Crisis fingerprints extracted: {len(library)}")
    for key, fp in library.items():
        print(f"    {fp.event_name:<35} drawdown={fp.cross_total_drawdown*100:+.1f}%  "
              f"shock_ret={fp.shock_ret_mean*100:+.2f}%/day  "
              f"recovery={fp.cross_recovery_ratio:.2f}")

    # Save to JSON
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    profiles = {}
    for key, fp in library.items():
        profiles[key] = {
            "event_name": fp.event_name,
            "event_start": str(fp.event_start),
            "vector": fp.to_vector().tolist(),
            "shock_vector": fp.shock_vector().tolist(),
            "panic_vector": fp.panic_vector().tolist(),
            "stabilization_vector": fp.stabilization_vector().tolist(),
            "cross_total_drawdown": fp.cross_total_drawdown,
            "shock_ret_mean": fp.shock_ret_mean,
            "cross_recovery_ratio": fp.cross_recovery_ratio,
        }

    with open(output_path, "w") as f:
        json.dump(profiles, f, indent=2, default=str)

    print(f"\n  Saved to: {output_path}")

    # Also compute z-score statistics for the detector
    vectors = np.array([fp.to_vector() for fp in library.values()])
    z_stats = {
        "mean": vectors.mean(axis=0).tolist(),
        "std": vectors.std(axis=0).tolist(),
    }
    z_path = output_path.parent / "crisis_z_stats.json"
    with open(z_path, "w") as f:
        json.dump(z_stats, f, indent=2)
    print(f"  Z-score stats saved to: {z_path}")

    print(f"\n{'=' * 60}")
    print(f"  Done. {len(library)} crisis profiles ready for detection.")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()
