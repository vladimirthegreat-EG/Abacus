"""LSTM direction forecast feature engineering — Group 9 features for ML pipeline.

Computes 5 features from a pre-trained LSTM forecaster:
  - Predicted direction P(up)
  - Predicted magnitude (expected |return|)
  - Model confidence
  - Signal agreement (does LSTM agree with rule-based signal?)
  - Confidence trend (is the model becoming more or less certain?)

The LSTM is a *feature source* — the meta-labeler keeps final authority.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def compute_lstm_features(
    base_features: pd.DataFrame,
    returns: pd.Series,
    primary_signals: Optional[pd.Series] = None,
    model_path: Optional[str | Path] = None,
    retrain: bool = False,
) -> pd.DataFrame:
    """Compute LSTM-derived features for each bar.

    Args:
        base_features: Feature matrix from Groups 1-8 (used as LSTM input).
        returns: Forward 1-bar returns aligned to base_features index.
        primary_signals: Series of 1/-1/0 from rule-based strategies.
            Used for signal_agreement feature.
        model_path: Path to saved LSTM model. If None, trains from scratch.
        retrain: Force retrain even if model_path exists.

    Returns:
        DataFrame with 5 LSTM features, indexed like base_features.
    """
    from abacus.ml.forecasting.neural_ts import LSTMForecaster

    feature_cols = [
        "lstm_pred_direction",
        "lstm_pred_magnitude",
        "lstm_confidence",
        "lstm_signal_agreement",
        "lstm_confidence_trend",
    ]

    # Default: return NaN if we can't produce predictions
    nan_df = pd.DataFrame(
        {col: np.nan for col in feature_cols},
        index=base_features.index,
    )

    if len(base_features) < 100:
        logger.warning("Insufficient data for LSTM (%d bars)", len(base_features))
        return nan_df

    # Drop any all-NaN columns before feeding to LSTM
    valid_cols = base_features.columns[base_features.notna().any()]
    feat_clean = base_features[valid_cols].copy()

    # Fill NaN for LSTM input (it can't handle NaN unlike tree models)
    feat_clean = feat_clean.ffill().fillna(0)

    forecaster = LSTMForecaster()

    # Load or train
    loaded = False
    if model_path and Path(model_path).exists() and not retrain:
        try:
            forecaster.load(model_path)
            # Dimension check: model must match current features
            if forecaster._input_dim != len(feat_clean.columns):
                logger.warning("LSTM dimension mismatch: model=%d, features=%d — retraining",
                               forecaster._input_dim, len(feat_clean.columns))
                forecaster = LSTMForecaster()  # reset
            else:
                loaded = True
                logger.info("Loaded LSTM model from %s", model_path)
        except Exception as e:
            logger.warning("Failed to load LSTM model: %s — retraining", e)

    if not loaded:
        logger.info("Training LSTM on %d bars, %d features...", len(feat_clean), len(feat_clean.columns))
        result = forecaster.train(feat_clean, returns)
        if result.get("status") != "ok":
            logger.warning("LSTM training failed: %s", result)
            return nan_df

        if model_path:
            forecaster.save(model_path)

    # Generate rolling predictions
    preds = forecaster.predict_series(feat_clean)

    # Build output DataFrame
    out = pd.DataFrame(index=base_features.index)
    out["lstm_pred_direction"] = preds["lstm_pred_direction"]
    out["lstm_pred_magnitude"] = preds["lstm_pred_magnitude"]
    out["lstm_confidence"] = preds["lstm_confidence"]

    # Signal agreement: does LSTM direction agree with rule-based signal?
    if primary_signals is not None:
        aligned_sig = primary_signals.reindex(base_features.index).fillna(0)
        lstm_dir = (preds["lstm_pred_direction"] > 0.5).astype(float)  # 1 = up
        rule_dir = (aligned_sig > 0).astype(float)  # 1 = long signal

        # Agreement: both bullish, both bearish, or no signal
        agreement = np.where(
            aligned_sig == 0,
            np.nan,  # no signal -> no agreement measure
            (lstm_dir == rule_dir).astype(float),
        )
        out["lstm_signal_agreement"] = agreement
    else:
        out["lstm_signal_agreement"] = np.nan

    # Confidence trend: 5-bar rolling delta
    out["lstm_confidence_trend"] = (
        preds["lstm_confidence"]
        - preds["lstm_confidence"].shift(5)
    )

    non_nan = out["lstm_pred_direction"].notna().sum()
    logger.info("Computed LSTM features for %d/%d bars", non_nan, len(base_features))
    return out
