"""ML models for meta-labeling — learns WHEN strategy signals are worth taking.

The meta-labeler sits on top of the strategy ensemble:
  1. Strategies generate directional signals (WHAT)
  2. Meta-labeler predicts probability of success (WHEN)
  3. Probability drives bet sizing (HOW MUCH) via Vince/Kelly

Models:
  - XGBoost: gradient boosting, handles mixed features well
  - LightGBM: faster training, better with categorical features

Training uses purged cross-validation (de Prado Ch. 7) to prevent overfitting.
Feature importance reveals which indicators and book-derived patterns matter most.

Books:
  - De Prado "Advances in ML" — meta-labeling, feature importance, CV
  - Vince "Leverage Space" — bet sizing from probabilities
  - Everitt "Multivariate Analysis" — feature selection, PCA
"""

from __future__ import annotations

import logging
import pickle
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from abacus.ml.training.cross_validation import PurgedKFold

logger = logging.getLogger(__name__)


@dataclass
class TrainingResult:
    """Output of model training."""
    model_type: str
    cv_scores: list[float]           # accuracy per fold
    cv_precision: list[float]        # precision per fold
    cv_recall: list[float]           # recall per fold
    cv_f1: list[float]               # F1 per fold
    mean_accuracy: float
    mean_precision: float
    mean_recall: float
    mean_f1: float
    feature_importance: dict[str, float]
    best_params: dict
    n_samples: int
    n_features: int
    positive_rate: float             # % of positive labels

    def summary(self) -> str:
        lines = [
            f"=== {self.model_type} Training Results ===",
            f"Samples: {self.n_samples}, Features: {self.n_features}",
            f"Positive rate: {self.positive_rate:.1%}",
            f"",
            f"Purged CV Results ({len(self.cv_scores)} folds):",
            f"  Accuracy:  {self.mean_accuracy:.3f} (+/- {np.std(self.cv_scores):.3f})",
            f"  Precision: {self.mean_precision:.3f} (+/- {np.std(self.cv_precision):.3f})",
            f"  Recall:    {self.mean_recall:.3f} (+/- {np.std(self.cv_recall):.3f})",
            f"  F1:        {self.mean_f1:.3f} (+/- {np.std(self.cv_f1):.3f})",
            f"",
            f"Top 15 Features:",
        ]
        sorted_fi = sorted(self.feature_importance.items(), key=lambda x: -x[1])
        for name, imp in sorted_fi[:15]:
            bar = "#" * int(imp * 100)
            lines.append(f"  {name:<30} {imp:.4f}  {bar}")
        return "\n".join(lines)


class MetaLabeler:
    """Meta-labeling model — learns to filter strategy signals.

    Usage:
        labeler = MetaLabeler()
        result = labeler.train(X, y)
        probs = labeler.predict_proba(X_new)
        # probs > 0.5 → take the trade
        # probs * bet_size → scale position by confidence
    """

    def __init__(self, model_type: str = "xgboost"):
        """
        Args:
            model_type: "xgboost" or "lightgbm".
        """
        self.model_type = model_type
        self.model = None
        self.feature_names: list[str] = []
        self.training_result: Optional[TrainingResult] = None

    def train(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        label_end_times: Optional[pd.Series] = None,
        n_splits: int = 5,
        embargo_pct: float = 0.02,
    ) -> TrainingResult:
        """Train the meta-labeling model with purged cross-validation.

        Args:
            X: Feature matrix.
            y: Binary labels (1 = take trade, 0 = skip).
            label_end_times: Label end times for purging (optional).
            n_splits: Number of CV folds.
            embargo_pct: Embargo fraction.

        Returns:
            TrainingResult with CV scores and feature importance.
        """
        self.feature_names = list(X.columns)

        # Create model
        model = self._create_model()

        # Purged cross-validation
        cv = PurgedKFold(n_splits=n_splits, embargo_pct=embargo_pct)

        scores = []
        precisions = []
        recalls = []
        f1s = []
        importances = np.zeros(len(self.feature_names))

        for fold, (train_idx, test_idx) in enumerate(cv.split(X, y, label_end_times)):
            X_train = X.iloc[train_idx]
            y_train = y.iloc[train_idx]
            X_test = X.iloc[test_idx]
            y_test = y.iloc[test_idx]

            # Handle NaN
            X_train = X_train.fillna(0)
            X_test = X_test.fillna(0)

            # Train
            fold_model = self._create_model()
            fold_model.fit(X_train, y_train)

            # Predict
            y_pred = fold_model.predict(X_test)

            # Metrics
            acc = (y_pred == y_test).mean()
            tp = ((y_pred == 1) & (y_test == 1)).sum()
            fp = ((y_pred == 1) & (y_test == 0)).sum()
            fn = ((y_pred == 0) & (y_test == 1)).sum()

            precision = tp / (tp + fp) if (tp + fp) > 0 else 0
            recall = tp / (tp + fn) if (tp + fn) > 0 else 0
            f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0

            scores.append(acc)
            precisions.append(precision)
            recalls.append(recall)
            f1s.append(f1)

            # Feature importance
            importances += self._get_importance(fold_model) / n_splits

            logger.info("  Fold %d: acc=%.3f prec=%.3f rec=%.3f f1=%.3f (train=%d, test=%d)",
                        fold + 1, acc, precision, recall, f1, len(train_idx), len(test_idx))

        # Train final model on all data
        self.model = self._create_model()
        self.model.fit(X.fillna(0), y)

        # Normalize importance
        total_imp = importances.sum()
        if total_imp > 0:
            importances = importances / total_imp

        feature_importance = dict(zip(self.feature_names, importances))

        self.training_result = TrainingResult(
            model_type=self.model_type,
            cv_scores=scores,
            cv_precision=precisions,
            cv_recall=recalls,
            cv_f1=f1s,
            mean_accuracy=np.mean(scores),
            mean_precision=np.mean(precisions),
            mean_recall=np.mean(recalls),
            mean_f1=np.mean(f1s),
            feature_importance=feature_importance,
            best_params=self._get_params(),
            n_samples=len(X),
            n_features=len(self.feature_names),
            positive_rate=y.mean(),
        )

        return self.training_result

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Predict probability of a signal being profitable.

        Returns array of probabilities [0, 1].
        Higher = more confident the trade will work.
        """
        if self.model is None:
            raise RuntimeError("Model not trained. Call train() first.")

        # Align columns with training features — add missing as 0, drop extras
        missing = [c for c in self.feature_names if c not in X.columns]
        X_aligned = X.reindex(columns=self.feature_names, fill_value=0).fillna(0)
        proba = self.model.predict_proba(X_aligned)
        return proba[:, 1]  # probability of positive class

    def predict(self, X: pd.DataFrame, threshold: float = 0.5) -> np.ndarray:
        """Binary prediction: take trade (1) or skip (0)."""
        proba = self.predict_proba(X)
        return (proba >= threshold).astype(int)

    def bet_size(self, X: pd.DataFrame) -> np.ndarray:
        """Compute bet size from predicted probability (de Prado Ch. 10).

        Maps probability to bet size using:
          size = 2 * probability - 1  (centered at 0.5)
          size = max(0, size)  (only bet when > 50% confidence)

        This connects to Vince's optimal f:
        higher ML confidence → larger position.
        """
        proba = self.predict_proba(X)
        sizes = 2 * proba - 1  # maps [0,1] → [-1,1]
        return np.clip(sizes, 0, 1)  # only positive sizes

    def save(self, path: str | Path):
        """Save trained model to disk."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump({
                "model": self.model,
                "model_type": self.model_type,
                "feature_names": self.feature_names,
                "training_result": self.training_result,
            }, f)
        logger.info("Model saved to %s", path)

    @classmethod
    def load(cls, path: str | Path) -> MetaLabeler:
        """Load a trained model from disk."""
        with open(path, "rb") as f:
            data = pickle.load(f)
        labeler = cls(model_type=data["model_type"])
        labeler.model = data["model"]
        labeler.feature_names = data["feature_names"]
        labeler.training_result = data["training_result"]
        return labeler

    def _create_model(self):
        """Create a fresh model instance."""
        if self.model_type == "xgboost":
            from xgboost import XGBClassifier
            return XGBClassifier(
                n_estimators=200,
                max_depth=4,
                learning_rate=0.05,
                subsample=0.8,
                colsample_bytree=0.8,
                min_child_weight=5,
                reg_alpha=0.1,
                reg_lambda=1.0,
                scale_pos_weight=1.0,
                use_label_encoder=False,
                eval_metric="logloss",
                random_state=42,
                verbosity=0,
            )
        elif self.model_type == "lightgbm":
            from lightgbm import LGBMClassifier
            return LGBMClassifier(
                n_estimators=200,
                max_depth=4,
                learning_rate=0.05,
                subsample=0.8,
                colsample_bytree=0.8,
                min_child_samples=20,
                reg_alpha=0.1,
                reg_lambda=1.0,
                random_state=42,
                verbose=-1,
            )
        else:
            raise ValueError(f"Unknown model type: {self.model_type}")

    def _get_importance(self, model) -> np.ndarray:
        """Extract feature importance from a fitted model."""
        if hasattr(model, "feature_importances_"):
            return model.feature_importances_
        return np.zeros(len(self.feature_names))

    def _get_params(self) -> dict:
        """Get model hyperparameters."""
        if self.model is not None:
            return self.model.get_params()
        return {}
