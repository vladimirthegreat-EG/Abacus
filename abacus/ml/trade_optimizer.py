"""Adaptive Trade Optimizer — learns optimal trade parameters from data.

Instead of hardcoded stops, take-profits, leverage, and position sizing,
this module trains ML models on historical backtest sweeps to predict
what parameters work best for each market context.

Architecture:
  1. TradeOptDataGenerator — runs backtest parameter sweeps to generate
     training data (features + optimal params per context)
  2. SafetyGuardrails — 4-layer cap system that clamps all predictions
  3. TradeOptimizer — 4 XGBoost regressors predicting stop/TP/risk/leverage

The optimizer plugs into SignalEngine._build_trade_plan() as an optional
layer. If no optimizer model exists, the engine falls back to hardcoded
defaults (fully backward compatible).

Books:
  - De Prado "Advances in Financial ML" — feature importance, walk-forward
  - Vince "Mathematics of Money Management" — optimal position sizing
  - Kaufman "Trading Systems and Methods" — parameter optimization
"""

from __future__ import annotations

import logging
import pickle
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Safety Guardrails
# ---------------------------------------------------------------------------

class SafetyGuardrails:
    """4-layer safety system that clamps model predictions.

    Layer 1: Absolute caps (never exceeded, period)
    Layer 2: Per-asset-class caps
    Layer 3: Regime caps (crisis/volatile → conservative)
    Layer 4: Confidence scaling (low ML prob → force conservative)
    """

    # Layer 1: Absolute limits
    MAX_LEVERAGE: float = 20.0
    MIN_LEVERAGE: float = 1.0
    MAX_RISK_PER_TRADE: float = 0.10     # 10%
    MIN_RISK_PER_TRADE: float = 0.005    # 0.5%
    MIN_STOP_ATR: float = 0.3
    MAX_STOP_ATR: float = 6.0
    MIN_TP_ATR: float = 0.5
    MAX_TP_ATR: float = 12.0

    # Layer 2: Per-asset-class leverage caps
    ASSET_CLASS_CAPS: dict[str, dict] = {
        "equity": {"max_leverage": 4.0, "max_risk": 0.05},
        "egx": {"max_leverage": 3.0, "max_risk": 0.04},
        "crypto": {"max_leverage": 20.0, "max_risk": 0.08},
        "futures": {"max_leverage": 10.0, "max_risk": 0.06},
        "commodities": {"max_leverage": 10.0, "max_risk": 0.06},
    }

    # Layer 3: Regime caps
    REGIME_CAPS: dict[str, dict] = {
        "crisis": {"max_leverage": 2.0, "max_risk": 0.02, "stop_mult": 1.3},
        "volatile": {"max_leverage": 5.0, "max_risk": 0.03, "stop_mult": 1.15},
        "mean_reverting": {"max_leverage": 6.0, "max_risk": 0.04, "stop_mult": 1.0},
        "trending": {"max_leverage": 15.0, "max_risk": 0.08, "stop_mult": 1.0},
    }

    def classify_asset(self, symbol: str) -> str:
        """Determine asset class from symbol."""
        if ".CA" in symbol:
            return "egx"
        elif "-USD" in symbol:
            return "crypto"
        elif symbol.endswith("=F") or symbol.endswith("=X"):
            return "commodities"
        else:
            return "equity"

    def apply(
        self,
        raw_params: dict,
        ml_probability: float,
        regime: str,
        symbol: str,
    ) -> dict:
        """Apply all 4 guardrail layers to raw model predictions.

        Args:
            raw_params: Model predictions {stop_atr, tp_atr, risk_pct, leverage}
            ml_probability: ML filter probability (0-1)
            regime: Current market regime string
            symbol: Trading symbol

        Returns:
            Clamped params dict with same keys.
        """
        stop_atr = raw_params.get("stop_atr", 2.0)
        tp_atr = raw_params.get("tp_atr", 3.0)
        risk_pct = raw_params.get("risk_pct", 0.02)
        leverage = raw_params.get("leverage", 1.0)

        asset_class = self.classify_asset(symbol)

        # --- Layer 1: Absolute clamps ---
        stop_atr = np.clip(stop_atr, self.MIN_STOP_ATR, self.MAX_STOP_ATR)
        tp_atr = np.clip(tp_atr, self.MIN_TP_ATR, self.MAX_TP_ATR)
        risk_pct = np.clip(risk_pct, self.MIN_RISK_PER_TRADE, self.MAX_RISK_PER_TRADE)
        leverage = np.clip(leverage, self.MIN_LEVERAGE, self.MAX_LEVERAGE)

        # --- Layer 2: Asset class caps ---
        ac_caps = self.ASSET_CLASS_CAPS.get(asset_class, {})
        leverage = min(leverage, ac_caps.get("max_leverage", self.MAX_LEVERAGE))
        risk_pct = min(risk_pct, ac_caps.get("max_risk", self.MAX_RISK_PER_TRADE))

        # --- Layer 3: Regime caps ---
        regime_caps = self.REGIME_CAPS.get(regime, {})
        if regime_caps:
            leverage = min(leverage, regime_caps.get("max_leverage", leverage))
            risk_pct = min(risk_pct, regime_caps.get("max_risk", risk_pct))
            # Widen stop in dangerous regimes
            stop_mult = regime_caps.get("stop_mult", 1.0)
            stop_atr = stop_atr * stop_mult

        # --- Layer 4: Confidence scaling ---
        # Low confidence → force conservative
        if ml_probability < 0.55:
            leverage = self.MIN_LEVERAGE
            risk_pct = self.MIN_RISK_PER_TRADE
            stop_atr = max(stop_atr, 2.5)  # wider stop
        elif ml_probability < 0.65:
            # Moderate — scale down aggressiveness
            scale = (ml_probability - 0.55) / 0.10  # 0.0 to 1.0
            leverage = self.MIN_LEVERAGE + (leverage - self.MIN_LEVERAGE) * scale * 0.5
            risk_pct = self.MIN_RISK_PER_TRADE + (risk_pct - self.MIN_RISK_PER_TRADE) * scale * 0.5
        # High confidence (>0.85) → allow full model output (already clamped above)

        # Ensure TP > stop (minimum 1.2 R:R)
        tp_atr = max(tp_atr, stop_atr * 1.2)

        return {
            "stop_atr": round(float(stop_atr), 3),
            "tp_atr": round(float(tp_atr), 3),
            "risk_pct": round(float(risk_pct), 4),
            "leverage": round(float(leverage), 2),
        }


# ---------------------------------------------------------------------------
# Training Data Generator
# ---------------------------------------------------------------------------

@dataclass
class SweepResult:
    """Result from one backtest parameter trial."""
    stop_loss_atr: float
    take_profit_atr: float
    risk_per_trade: float
    leverage: float
    sharpe: float
    total_return: float
    max_drawdown: float
    profit_factor: float
    win_rate: float
    total_trades: int
    score: float  # composite objective


class TradeOptDataGenerator:
    """Generates training data by sweeping backtest parameters.

    For each symbol, runs the BacktestEngine with many random parameter
    combinations and records which ones produced the best outcomes.
    The resulting dataset maps feature contexts to optimal parameters.
    """

    def __init__(
        self,
        n_trials: int = 500,
        objective: str = "sharpe_dd",
        seed: int = 42,
    ) -> None:
        self.n_trials = n_trials
        self.objective = objective
        self.rng = np.random.default_rng(seed)

    def _sample_params(self, asset_class: str) -> dict:
        """Sample random parameter combination."""
        # Asset-class-aware leverage range
        max_lev = {
            "equity": 4.0, "egx": 3.0, "crypto": 20.0,
            "futures": 10.0, "commodities": 10.0,
        }.get(asset_class, 4.0)

        return {
            "stop_loss_atr": self.rng.uniform(0.5, 5.0),
            "take_profit_atr": self.rng.uniform(1.0, 10.0),
            "risk_per_trade": self.rng.uniform(0.005, 0.08),
            "leverage": self.rng.uniform(1.0, max_lev),
        }

    def _compute_score(self, result) -> float:
        """Compute composite objective from backtest result."""
        if result.total_trades < 5:
            return -999.0

        sharpe = result.sharpe_ratio
        dd = result.max_drawdown  # already in percentage
        pf = result.profit_factor

        if self.objective == "sharpe_dd":
            # Sharpe minus drawdown penalty
            return sharpe - 0.5 * (dd / 100.0)
        elif self.objective == "sharpe":
            return sharpe
        elif self.objective == "return_dd":
            return result.total_return / max(dd, 1.0)
        else:
            return sharpe - 0.5 * (dd / 100.0)

    def generate(
        self,
        symbol: str,
        df: pd.DataFrame,
        strategy,
        features_df: Optional[pd.DataFrame] = None,
    ) -> pd.DataFrame:
        """Run parameter sweep and build training dataset.

        Args:
            symbol: Trading symbol.
            df: OHLCV DataFrame.
            strategy: Strategy instance for BacktestEngine.
            features_df: Pre-computed feature matrix (102 features).
                If None, will build features internally.

        Returns:
            DataFrame with columns:
              - All feature columns (102+)
              - ml_probability (if available)
              - regime_encoded
              - optimal_stop_atr, optimal_tp_atr, optimal_risk_pct, optimal_leverage
              - best_sharpe, best_score
        """
        from abacus.backtest.engine import BacktestEngine

        if features_df is None:
            features_df = self._build_features(df, symbol)

        if features_df is None or features_df.empty:
            logger.warning("No features for %s, cannot generate sweep data", symbol)
            return pd.DataFrame()

        # Determine asset class
        guardrails = SafetyGuardrails()
        asset_class = guardrails.classify_asset(symbol)

        # Run sweep: try n_trials parameter combos
        sweep_results: list[tuple[dict, SweepResult]] = []

        logger.info("Running %d backtest trials for %s...", self.n_trials, symbol)

        for trial in range(self.n_trials):
            params = self._sample_params(asset_class)

            try:
                engine = BacktestEngine(
                    initial_capital=100_000.0,
                    stop_loss_atr=params["stop_loss_atr"],
                    take_profit_atr=params["take_profit_atr"],
                    risk_per_trade=params["risk_per_trade"],
                )

                result = engine.run(strategy, df, symbol=symbol)
                score = self._compute_score(result)

                sweep_results.append((params, SweepResult(
                    stop_loss_atr=params["stop_loss_atr"],
                    take_profit_atr=params["take_profit_atr"],
                    risk_per_trade=params["risk_per_trade"],
                    leverage=params["leverage"],
                    sharpe=result.sharpe_ratio,
                    total_return=result.total_return,
                    max_drawdown=result.max_drawdown,
                    profit_factor=result.profit_factor,
                    win_rate=result.win_rate,
                    total_trades=result.total_trades,
                    score=score,
                )))

            except Exception as e:
                logger.debug("Trial %d failed: %s", trial, e)
                continue

            if (trial + 1) % 100 == 0:
                logger.info("  %d/%d trials complete", trial + 1, self.n_trials)

        if not sweep_results:
            logger.warning("All trials failed for %s", symbol)
            return pd.DataFrame()

        # Find top parameter set (best score)
        sweep_results.sort(key=lambda x: x[1].score, reverse=True)
        best_params, best_result = sweep_results[0]

        logger.info(
            "%s sweep complete: best score=%.3f sharpe=%.2f dd=%.1f%% "
            "(stop=%.2f tp=%.2f risk=%.3f lev=%.1f) from %d valid trials",
            symbol, best_result.score, best_result.sharpe,
            best_result.max_drawdown, best_params["stop_loss_atr"],
            best_params["take_profit_atr"], best_params["risk_per_trade"],
            best_params["leverage"], len(sweep_results),
        )

        # Build training rows: each feature row gets the optimal params
        # For walk-forward, we split data into windows and find optimal
        # params per window, but for simplicity we start with global optimal
        training_rows = self._build_training_rows(
            features_df, sweep_results, df, symbol,
        )

        return training_rows

    def _build_training_rows(
        self,
        features_df: pd.DataFrame,
        sweep_results: list[tuple[dict, SweepResult]],
        df: pd.DataFrame,
        symbol: str,
    ) -> pd.DataFrame:
        """Build per-bar training data mapping features to optimal params.

        Uses a windowed approach: split data into overlapping windows,
        find the best params for each window, map each bar to its
        window's optimal params.
        """
        n_bars = len(features_df)
        window_size = min(252, n_bars // 3)  # ~1 year or 1/3 of data
        step = max(63, window_size // 4)     # ~3 months step

        if n_bars < 100:
            # Not enough data for windowing — use global best
            best_params = sweep_results[0][0]
            result_df = features_df.copy()
            result_df["optimal_stop_atr"] = best_params["stop_loss_atr"]
            result_df["optimal_tp_atr"] = best_params["take_profit_atr"]
            result_df["optimal_risk_pct"] = best_params["risk_per_trade"]
            result_df["optimal_leverage"] = best_params["leverage"]
            result_df["best_score"] = sweep_results[0][1].score
            return result_df

        # For each window, run a mini-sweep to find window-specific optimal
        from abacus.backtest.engine import BacktestEngine

        # First, use the global sweep to get top-10 parameter sets
        top_params = [p for p, r in sweep_results[:min(10, len(sweep_results))]]

        # Assign optimal params per bar based on windowed evaluation
        optimal_map: dict[int, dict] = {}  # bar_index -> optimal params

        for start in range(0, n_bars - window_size + 1, step):
            end = start + window_size
            window_df = df.iloc[start:end]

            if len(window_df) < 50:
                continue

            # Test top-10 params on this window
            best_score = -999.0
            best_p = top_params[0]

            for params in top_params:
                try:
                    # Use a lightweight ensemble strategy for window eval
                    from abacus.strategy.ensemble import EnsembleStrategy
                    strat = EnsembleStrategy()

                    eng = BacktestEngine(
                        stop_loss_atr=params["stop_loss_atr"],
                        take_profit_atr=params["take_profit_atr"],
                        risk_per_trade=params["risk_per_trade"],
                    )
                    res = eng.run(strat, window_df, symbol=symbol)
                    score = self._compute_score(res)

                    if score > best_score:
                        best_score = score
                        best_p = params
                except Exception:
                    continue

            # Map bars in this window to the winning params
            for i in range(start, min(end, n_bars)):
                if i not in optimal_map or best_score > optimal_map[i].get("_score", -999):
                    optimal_map[i] = {
                        "optimal_stop_atr": best_p["stop_loss_atr"],
                        "optimal_tp_atr": best_p["take_profit_atr"],
                        "optimal_risk_pct": best_p["risk_per_trade"],
                        "optimal_leverage": best_p["leverage"],
                        "best_score": best_score,
                        "_score": best_score,
                    }

        # Build final training DataFrame
        result_df = features_df.copy()
        fallback = sweep_results[0][0]  # global best as fallback

        opt_cols = {
            "optimal_stop_atr": [], "optimal_tp_atr": [],
            "optimal_risk_pct": [], "optimal_leverage": [],
            "best_score": [],
        }

        for i in range(n_bars):
            row = optimal_map.get(i, {})
            opt_cols["optimal_stop_atr"].append(
                row.get("optimal_stop_atr", fallback["stop_loss_atr"]))
            opt_cols["optimal_tp_atr"].append(
                row.get("optimal_tp_atr", fallback["take_profit_atr"]))
            opt_cols["optimal_risk_pct"].append(
                row.get("optimal_risk_pct", fallback["risk_per_trade"]))
            opt_cols["optimal_leverage"].append(
                row.get("optimal_leverage", fallback["leverage"]))
            opt_cols["best_score"].append(
                row.get("best_score", sweep_results[0][1].score))

        for col, vals in opt_cols.items():
            result_df[col] = vals

        return result_df

    def _build_features(self, df: pd.DataFrame, symbol: str) -> Optional[pd.DataFrame]:
        """Build feature matrix for training data generation."""
        try:
            from abacus.ml.data_prep import build_feature_matrix
            features = build_feature_matrix(
                df, use_crisis=True, use_garch=True, use_lstm=False,
            )
            return features.dropna()
        except Exception as e:
            logger.error("Feature build failed for %s: %s", symbol, e)
            return None


# ---------------------------------------------------------------------------
# Trade Optimizer Model
# ---------------------------------------------------------------------------

@dataclass
class OptimizerMetrics:
    """Training metrics for the trade optimizer."""
    stop_mae: float = 0.0      # mean absolute error for stop model
    tp_mae: float = 0.0        # mean absolute error for TP model
    risk_mae: float = 0.0      # mean absolute error for risk model
    leverage_mae: float = 0.0  # mean absolute error for leverage model
    stop_r2: float = 0.0
    tp_r2: float = 0.0
    risk_r2: float = 0.0
    leverage_r2: float = 0.0
    n_samples: int = 0
    n_features: int = 0

    def to_dict(self) -> dict:
        return {
            "stop_mae": self.stop_mae, "tp_mae": self.tp_mae,
            "risk_mae": self.risk_mae, "leverage_mae": self.leverage_mae,
            "stop_r2": self.stop_r2, "tp_r2": self.tp_r2,
            "risk_r2": self.risk_r2, "leverage_r2": self.leverage_r2,
            "n_samples": self.n_samples, "n_features": self.n_features,
        }

    def summary(self) -> str:
        lines = [
            "=== Trade Optimizer Training Results ===",
            f"Samples: {self.n_samples}, Features: {self.n_features}",
            "",
            f"Stop model:     MAE={self.stop_mae:.3f}  R2={self.stop_r2:.3f}",
            f"TP model:       MAE={self.tp_mae:.3f}  R2={self.tp_r2:.3f}",
            f"Risk model:     MAE={self.risk_mae:.4f}  R2={self.risk_r2:.3f}",
            f"Leverage model: MAE={self.leverage_mae:.2f}  R2={self.leverage_r2:.3f}",
        ]
        return "\n".join(lines)


class TradeOptimizer:
    """Predicts optimal trade parameters from market features.

    Uses 4 independent XGBoost regressors, one per target:
      - stop_model: optimal stop-loss ATR multiplier
      - tp_model: optimal take-profit ATR multiplier
      - risk_model: optimal risk per trade (fraction)
      - leverage_model: optimal leverage multiplier

    Each model specializes on its target's dynamics. Stop placement
    depends on volatility/regime, leverage on confidence + asset class.
    """

    TARGET_COLS = [
        "optimal_stop_atr", "optimal_tp_atr",
        "optimal_risk_pct", "optimal_leverage",
    ]

    def __init__(self) -> None:
        self.stop_model = None
        self.tp_model = None
        self.risk_model = None
        self.leverage_model = None
        self.feature_names: list[str] = []
        self.metrics: Optional[OptimizerMetrics] = None
        self._is_trained = False

    def train(
        self,
        training_data: pd.DataFrame,
        val_fraction: float = 0.2,
    ) -> OptimizerMetrics:
        """Train all 4 sub-models on sweep data.

        Args:
            training_data: DataFrame from TradeOptDataGenerator.generate()
                Must contain feature columns + TARGET_COLS.
            val_fraction: Fraction of data for validation (walk-forward).

        Returns:
            OptimizerMetrics with MAE and R2 per sub-model.
        """
        from xgboost import XGBRegressor
        from sklearn.metrics import mean_absolute_error, r2_score

        # Separate features from targets
        target_cols = [c for c in self.TARGET_COLS if c in training_data.columns]
        meta_cols = target_cols + ["best_score"]
        feature_cols = [c for c in training_data.columns
                        if c not in meta_cols and c != "_score"]

        X = training_data[feature_cols].copy()
        self.feature_names = list(feature_cols)

        # Handle any remaining NaN
        X = X.fillna(0)

        # Walk-forward split: train on early data, validate on recent
        split_idx = int(len(X) * (1 - val_fraction))
        X_train, X_val = X.iloc[:split_idx], X.iloc[split_idx:]

        # Shared XGBoost params
        xgb_params = {
            "n_estimators": 200,
            "max_depth": 6,
            "learning_rate": 0.05,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "min_child_weight": 5,
            "reg_alpha": 0.1,
            "reg_lambda": 1.0,
            "random_state": 42,
        }

        # Sample weights: higher weight for configs with better scores
        scores = training_data["best_score"].iloc[:split_idx].values
        min_score = scores.min()
        weights = scores - min_score + 0.1
        weights = weights / weights.sum() * len(weights)

        models_and_targets = [
            ("stop_model", "optimal_stop_atr"),
            ("tp_model", "optimal_tp_atr"),
            ("risk_model", "optimal_risk_pct"),
            ("leverage_model", "optimal_leverage"),
        ]

        metrics = OptimizerMetrics(
            n_samples=len(X_train),
            n_features=len(feature_cols),
        )

        for attr_name, target_col in models_and_targets:
            if target_col not in training_data.columns:
                logger.warning("Target column %s not found, skipping", target_col)
                continue

            y_train = training_data[target_col].iloc[:split_idx].values
            y_val = training_data[target_col].iloc[split_idx:].values

            model = XGBRegressor(**xgb_params)
            model.fit(X_train, y_train, sample_weight=weights)

            setattr(self, attr_name, model)

            # Validation metrics
            y_pred = model.predict(X_val)
            mae = mean_absolute_error(y_val, y_pred)
            r2 = r2_score(y_val, y_pred) if len(y_val) > 1 else 0.0

            short_name = target_col.replace("optimal_", "")
            setattr(metrics, f"{short_name}_mae", mae)
            setattr(metrics, f"{short_name}_r2", r2)

            logger.info("  %s: MAE=%.4f R2=%.3f", target_col, mae, r2)

        self.metrics = metrics
        self._is_trained = True

        logger.info("Trade optimizer training complete:\n%s", metrics.summary())
        return metrics

    def predict(self, features: pd.DataFrame) -> dict:
        """Predict optimal parameters from features.

        Args:
            features: Single row or multi-row DataFrame with same columns
                as training features.

        Returns:
            Dict with keys: stop_atr, tp_atr, risk_pct, leverage
        """
        if not self._is_trained:
            raise RuntimeError("TradeOptimizer not trained. Call train() first.")

        # Align features with training columns
        X = features.reindex(columns=self.feature_names, fill_value=0)
        if isinstance(X, pd.Series):
            X = X.to_frame().T
        X = X.fillna(0)

        predictions = {}
        model_map = {
            "stop_atr": self.stop_model,
            "tp_atr": self.tp_model,
            "risk_pct": self.risk_model,
            "leverage": self.leverage_model,
        }

        for key, model in model_map.items():
            if model is not None:
                pred = model.predict(X)
                predictions[key] = float(pred[-1]) if len(pred) > 0 else None
            else:
                predictions[key] = None

        return predictions

    def predict_with_guardrails(
        self,
        features: pd.DataFrame,
        ml_probability: float,
        regime: str,
        symbol: str,
    ) -> dict:
        """Predict and apply safety guardrails in one call."""
        raw = self.predict(features)
        guardrails = SafetyGuardrails()
        return guardrails.apply(raw, ml_probability, regime, symbol)

    def save(self, path: str | Path) -> None:
        """Save all models to disk."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        state = {
            "stop_model": self.stop_model,
            "tp_model": self.tp_model,
            "risk_model": self.risk_model,
            "leverage_model": self.leverage_model,
            "feature_names": self.feature_names,
            "metrics": self.metrics,
            "is_trained": self._is_trained,
        }
        with open(path, "wb") as f:
            pickle.dump(state, f)
        logger.info("Trade optimizer saved to %s", path)

    def load(self, path: str | Path) -> None:
        """Load models from disk."""
        path = Path(path)
        with open(path, "rb") as f:
            state = pickle.load(f)
        self.stop_model = state["stop_model"]
        self.tp_model = state["tp_model"]
        self.risk_model = state["risk_model"]
        self.leverage_model = state["leverage_model"]
        self.feature_names = state["feature_names"]
        self.metrics = state["metrics"]
        self._is_trained = state["is_trained"]
        logger.info("Trade optimizer loaded from %s", path)

    @property
    def is_trained(self) -> bool:
        return self._is_trained
