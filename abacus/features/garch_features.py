"""GARCH volatility feature engineering — Group 8 features for ML pipeline.

Computes 7 features from rolling GARCH forecasts:
  - Conditional volatility (forward-looking)
  - GARCH vs realized vol ratio (over/under-pricing vol?)
  - Persistence (how sticky is current vol regime?)
  - Vol regime classification (low/normal/high/extreme)
  - Vol forecast change (is vol expanding or contracting?)
  - Leverage effect (does bad news amplify vol more?)
  - Vol-of-vol (uncertainty in the forecast itself)
"""

from __future__ import annotations

import logging
from typing import Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# Minimum bars before we can fit GARCH
MIN_GARCH_WINDOW = 252


def compute_garch_features(
    df: pd.DataFrame,
    refit_interval: int = 20,
) -> pd.DataFrame:
    """Compute GARCH-derived features for each bar using rolling forecasts.

    Args:
        df: OHLCV DataFrame with DatetimeIndex.
        refit_interval: How often to refit the GARCH model (in bars).

    Returns:
        DataFrame with 7 GARCH features, indexed like df.
    """
    from abacus.ml.forecasting.volatility import GARCHForecaster

    feature_cols = [
        "garch_cond_vol", "garch_vs_realized", "garch_persistence",
        "garch_vol_regime", "garch_vol_forecast_change",
        "garch_leverage_effect", "garch_vol_of_vol",
    ]

    close = df["close"]
    returns = close.pct_change().dropna()

    forecaster = GARCHForecaster(min_obs=MIN_GARCH_WINDOW, refit_interval=refit_interval)

    results = []
    prev_cond_vol_5d = 0.0

    for i in range(len(df)):
        if i < MIN_GARCH_WINDOW:
            results.append({col: np.nan for col in feature_cols})
            continue

        # Use returns up to current bar
        ret_window = returns.iloc[:i]

        # Trailing realized vol (20-day)
        trailing_vol = float(ret_window.iloc[-20:].std() * np.sqrt(252)) if len(ret_window) >= 20 else 0.0

        forecast = forecaster.fit_predict(ret_window, horizon=20)
        features = GARCHForecaster.get_features(forecast, trailing_vol, prev_cond_vol_5d)

        if forecast is not None:
            prev_cond_vol_5d = forecast.cond_vol_5d

        results.append(features)

    feat_df = pd.DataFrame(results, index=df.index)
    non_nan = feat_df["garch_cond_vol"].notna().sum()
    logger.info("Computed GARCH features for %d/%d bars", non_nan, len(df))

    return feat_df
