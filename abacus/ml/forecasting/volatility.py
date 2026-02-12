"""GARCH volatility forecasting with model selection via BIC.

Fits three GARCH variants and selects the best by BIC:
  - GARCH(1,1): Symmetric volatility clustering
  - GJR-GARCH(1,1): Asymmetric leverage effect (bad news -> more vol)
  - EGARCH(1,1): Log-space asymmetry, no positivity constraints

All with Student-t distribution (fat tails).

Rolling refit: Every 20 bars with 252-bar minimum window.
Cache fitted params — refit only if necessary.
"""

from __future__ import annotations

import logging
import warnings
from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# Suppress arch convergence warnings during model selection
warnings.filterwarnings("ignore", category=RuntimeWarning, module="arch")


@dataclass
class VolatilityForecast:
    """GARCH volatility forecast output."""

    cond_vol_1d: float          # 1-day ahead conditional vol (annualized)
    cond_vol_5d: float          # 5-day ahead (annualized)
    cond_vol_20d: float         # 20-day ahead (annualized)
    vol_regime: str             # "low" / "normal" / "high" / "extreme"
    persistence: float          # alpha + beta (near 1.0 = highly persistent)
    vol_of_vol: float           # forecast uncertainty
    model_type: str             # which GARCH variant was selected
    leverage_effect: float      # asymmetry parameter (0 = symmetric)
    forecast_cone_upper: float  # 95th percentile vol forecast
    forecast_cone_lower: float  # 5th percentile vol forecast


class GARCHForecaster:
    """Multi-model GARCH forecaster with BIC selection.

    Usage:
        forecaster = GARCHForecaster()
        forecast = forecaster.fit_predict(returns_series)
        features = forecaster.get_features(forecast, trailing_vol)
    """

    def __init__(
        self,
        min_obs: int = 252,
        refit_interval: int = 20,
    ):
        self.min_obs = min_obs
        self.refit_interval = refit_interval
        self._fitted_model = None
        self._fitted_type: str = ""
        self._bars_since_refit: int = 0
        self._vol_history: list[float] = []

    def fit_predict(
        self,
        returns: pd.Series,
        horizon: int = 20,
    ) -> Optional[VolatilityForecast]:
        """Fit GARCH and forecast conditional volatility.

        Args:
            returns: Series of log returns (or simple returns).
            horizon: Max forecast horizon in days.

        Returns:
            VolatilityForecast or None if insufficient data.
        """
        if len(returns) < self.min_obs:
            return None

        # Refit if needed
        if self._fitted_model is None or self._bars_since_refit >= self.refit_interval:
            self._fit_best_model(returns)
            self._bars_since_refit = 0
        else:
            self._bars_since_refit += 1

        if self._fitted_model is None:
            return None

        try:
            return self._forecast(returns, horizon)
        except Exception as e:
            logger.debug("GARCH forecast failed: %s", e)
            return None

    def _fit_best_model(self, returns: pd.Series) -> None:
        """Fit GARCH, GJR-GARCH, and EGARCH, select best by BIC."""
        from arch import arch_model

        # Scale returns to percentage for numerical stability
        scaled = returns * 100

        models = {
            "GARCH": {"vol": "GARCH", "p": 1, "q": 1},
            "GJR-GARCH": {"vol": "GARCH", "p": 1, "o": 1, "q": 1},
            "EGARCH": {"vol": "EGARCH", "p": 1, "q": 1},
        }

        best_bic = np.inf
        best_result = None
        best_type = ""

        for name, params in models.items():
            try:
                am = arch_model(
                    scaled,
                    mean="Constant",
                    dist="t",  # Student-t for fat tails
                    **params,
                )
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    result = am.fit(disp="off", show_warning=False)

                if result.bic < best_bic:
                    best_bic = result.bic
                    best_result = result
                    best_type = name

            except Exception as e:
                logger.debug("Failed to fit %s: %s", name, e)

        if best_result is not None:
            self._fitted_model = best_result
            self._fitted_type = best_type
            logger.debug("Selected %s (BIC=%.1f)", best_type, best_bic)
        else:
            logger.warning("All GARCH models failed to fit")

    def _forecast(self, returns: pd.Series, horizon: int) -> VolatilityForecast:
        """Generate forecast from fitted model."""
        result = self._fitted_model

        # Forecast conditional variance
        fcast = result.forecast(horizon=horizon)
        cond_var = fcast.variance.iloc[-1].values  # array of horizon forecasts

        # Convert from percentage^2 back to decimal and annualize
        cond_vol_1d = np.sqrt(cond_var[0]) / 100 * np.sqrt(252)
        cond_vol_5d = np.sqrt(np.mean(cond_var[:min(5, len(cond_var))])) / 100 * np.sqrt(252)
        cond_vol_20d = np.sqrt(np.mean(cond_var[:min(20, len(cond_var))])) / 100 * np.sqrt(252)

        # Track vol history for regime detection
        self._vol_history.append(cond_vol_1d)
        if len(self._vol_history) > 500:
            self._vol_history = self._vol_history[-500:]

        # Vol regime based on percentiles of historical forecasts
        vol_regime = self._classify_regime(cond_vol_1d)

        # Persistence: alpha + beta
        params = result.params
        persistence = self._get_persistence(params)

        # Leverage effect
        leverage = self._get_leverage(params)

        # Vol-of-vol: std of recent conditional vol forecasts
        vol_of_vol = np.std(self._vol_history[-20:]) if len(self._vol_history) >= 20 else 0.0

        # Forecast cone (approximate 95% CI)
        forecast_cone_upper = cond_vol_1d * 1.5
        forecast_cone_lower = cond_vol_1d * 0.5

        return VolatilityForecast(
            cond_vol_1d=float(cond_vol_1d),
            cond_vol_5d=float(cond_vol_5d),
            cond_vol_20d=float(cond_vol_20d),
            vol_regime=vol_regime,
            persistence=float(persistence),
            vol_of_vol=float(vol_of_vol),
            model_type=self._fitted_type,
            leverage_effect=float(leverage),
            forecast_cone_upper=float(forecast_cone_upper),
            forecast_cone_lower=float(forecast_cone_lower),
        )

    def _classify_regime(self, vol: float) -> str:
        """Classify volatility regime based on historical distribution."""
        if len(self._vol_history) < 50:
            return "normal"

        pctl = np.percentile(self._vol_history, [25, 75, 95])
        if vol < pctl[0]:
            return "low"
        elif vol < pctl[1]:
            return "normal"
        elif vol < pctl[2]:
            return "high"
        else:
            return "extreme"

    def _get_persistence(self, params: pd.Series) -> float:
        """Extract persistence (alpha + beta) from model parameters."""
        alpha = 0.0
        beta = 0.0
        for key in params.index:
            if "alpha" in key.lower() and "gamma" not in key.lower():
                alpha += abs(params[key])
            elif "beta" in key.lower():
                beta += abs(params[key])
        return alpha + beta

    def _get_leverage(self, params: pd.Series) -> float:
        """Extract leverage/asymmetry effect from model parameters."""
        for key in params.index:
            if "gamma" in key.lower() or key.lower() in ("o[1]",):
                return float(params[key])
        return 0.0

    @staticmethod
    def get_features(
        forecast: Optional[VolatilityForecast],
        trailing_realized_vol: float = 0.0,
        prev_cond_vol_5d: float = 0.0,
    ) -> dict[str, float]:
        """Extract Group 8 features for the ML pipeline.

        Returns:
            Dict with 7 GARCH-derived features.
        """
        if forecast is None:
            return {
                "garch_cond_vol": np.nan,
                "garch_vs_realized": np.nan,
                "garch_persistence": np.nan,
                "garch_vol_regime": np.nan,
                "garch_vol_forecast_change": np.nan,
                "garch_leverage_effect": np.nan,
                "garch_vol_of_vol": np.nan,
            }

        regime_encoding = {"low": 0.0, "normal": 1.0, "high": 2.0, "extreme": 3.0}

        garch_vs_realized = (
            forecast.cond_vol_1d / trailing_realized_vol
            if trailing_realized_vol > 0
            else 1.0
        )

        vol_change = (
            forecast.cond_vol_5d - prev_cond_vol_5d
            if prev_cond_vol_5d > 0
            else 0.0
        )

        return {
            "garch_cond_vol": forecast.cond_vol_1d,
            "garch_vs_realized": garch_vs_realized,
            "garch_persistence": forecast.persistence,
            "garch_vol_regime": regime_encoding.get(forecast.vol_regime, 1.0),
            "garch_vol_forecast_change": vol_change,
            "garch_leverage_effect": forecast.leverage_effect,
            "garch_vol_of_vol": forecast.vol_of_vol,
        }
