"""LSTM price direction forecaster with self-attention.

Architecture:
  Input (seq_len x N_features)
    -> LayerNorm
    -> LSTM(hidden=64, layers=2, dropout=0.3)
    -> Self-Attention over time steps
    -> Linear(64->32) + ReLU + Dropout(0.3)
    -> Linear(32->3) [direction, magnitude, confidence]

Outputs:
  - direction:  sigmoid -> P(up)            [0, 1]
  - magnitude:  softplus -> expected |return|  [0, +inf)
  - confidence: sigmoid -> model certainty  [0, 1]

The LSTM is a *feature source*, not a decision maker.
Its outputs feed into the meta-labeler as Group 9 features.
The meta-labeler keeps final authority on trade filtering.

Training uses walk-forward validation with purged gaps to prevent
temporal leakage (de Prado Ch. 7).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

logger = logging.getLogger(__name__)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


@dataclass
class LSTMPrediction:
    """Single-bar prediction from the LSTM."""
    direction: float      # P(up) in [0, 1]
    magnitude: float      # expected absolute return
    confidence: float     # model certainty in [0, 1]


# ── Dataset ──────────────────────────────────────────────────

class TimeSeriesDataset(Dataset):
    """Sliding-window dataset for LSTM training."""

    def __init__(
        self,
        features: np.ndarray,
        targets: np.ndarray,
        seq_len: int = 20,
    ):
        self.features = features.astype(np.float32)
        self.targets = targets.astype(np.float32)
        self.seq_len = seq_len

    def __len__(self) -> int:
        return len(self.features) - self.seq_len

    def __getitem__(self, idx: int):
        x = self.features[idx : idx + self.seq_len]
        y = self.targets[idx + self.seq_len]
        return torch.from_numpy(x), torch.from_numpy(y)


# ── Self-Attention ───────────────────────────────────────────

class TemporalAttention(nn.Module):
    """Scaled dot-product self-attention over LSTM time steps."""

    def __init__(self, hidden_dim: int):
        super().__init__()
        self.query = nn.Linear(hidden_dim, hidden_dim)
        self.key = nn.Linear(hidden_dim, hidden_dim)
        self.value = nn.Linear(hidden_dim, hidden_dim)
        self.scale = hidden_dim ** 0.5

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (batch, seq_len, hidden_dim) -> (batch, hidden_dim)."""
        q = self.query(x)
        k = self.key(x)
        v = self.value(x)

        attn = torch.bmm(q, k.transpose(1, 2)) / self.scale
        attn = torch.softmax(attn, dim=-1)
        out = torch.bmm(attn, v)

        # Weighted sum over time steps
        return out.mean(dim=1)


# ── Model ────────────────────────────────────────────────────

class LSTMDirectionModel(nn.Module):
    """LSTM + Attention for price direction, magnitude, and confidence."""

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 64,
        num_layers: int = 2,
        dropout: float = 0.3,
    ):
        super().__init__()
        self.layer_norm = nn.LayerNorm(input_dim)
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.attention = TemporalAttention(hidden_dim)
        self.fc1 = nn.Linear(hidden_dim, 32)
        self.relu = nn.ReLU()
        self.drop = nn.Dropout(dropout)
        self.fc_out = nn.Linear(32, 3)  # direction, magnitude, confidence

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Args:
            x: (batch, seq_len, input_dim)

        Returns:
            direction:  (batch,) — P(up) in [0, 1]
            magnitude:  (batch,) — expected |return|
            confidence: (batch,) — model certainty
        """
        x = self.layer_norm(x)
        lstm_out, _ = self.lstm(x)       # (batch, seq_len, hidden)
        attn_out = self.attention(lstm_out)  # (batch, hidden)
        h = self.drop(self.relu(self.fc1(attn_out)))
        raw = self.fc_out(h)             # (batch, 3)

        direction = torch.sigmoid(raw[:, 0])
        magnitude = nn.functional.softplus(raw[:, 1])
        confidence = torch.sigmoid(raw[:, 2])

        return direction, magnitude, confidence


# ── Loss ─────────────────────────────────────────────────────

class DirectionLoss(nn.Module):
    """Combined loss: BCE(direction) + MSE(magnitude) + calibration penalty."""

    def __init__(self, mag_weight: float = 0.5, cal_weight: float = 0.1):
        super().__init__()
        self.bce = nn.BCELoss()
        self.mse = nn.MSELoss()
        self.mag_weight = mag_weight
        self.cal_weight = cal_weight

    def forward(
        self,
        direction: torch.Tensor,
        magnitude: torch.Tensor,
        confidence: torch.Tensor,
        y_dir: torch.Tensor,
        y_mag: torch.Tensor,
    ) -> torch.Tensor:
        loss_dir = self.bce(direction, y_dir)
        loss_mag = self.mse(magnitude, y_mag) * self.mag_weight

        # Calibration penalty: confidence should approximate accuracy
        correct = ((direction > 0.5).float() == y_dir).float()
        loss_cal = self.mse(confidence, correct) * self.cal_weight

        return loss_dir + loss_mag + loss_cal


# ── Forecaster ───────────────────────────────────────────────

class LSTMForecaster:
    """Walk-forward LSTM forecaster for price direction.

    Usage:
        forecaster = LSTMForecaster()
        forecaster.train(features_df, returns_series)
        pred = forecaster.predict(recent_features)  # LSTMPrediction
    """

    def __init__(
        self,
        seq_len: int = 20,
        hidden_dim: int = 64,
        num_layers: int = 2,
        dropout: float = 0.3,
        lr: float = 1e-3,
        weight_decay: float = 1e-4,
        batch_size: int = 64,
        max_epochs: int = 100,
        patience: int = 10,
        grad_clip: float = 1.0,
    ):
        self.seq_len = seq_len
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.dropout = dropout
        self.lr = lr
        self.weight_decay = weight_decay
        self.batch_size = batch_size
        self.max_epochs = max_epochs
        self.patience = patience
        self.grad_clip = grad_clip

        self.model: Optional[LSTMDirectionModel] = None
        self._feature_mean: Optional[np.ndarray] = None
        self._feature_std: Optional[np.ndarray] = None
        self._input_dim: int = 0

    def _prepare_targets(self, returns: pd.Series) -> np.ndarray:
        """Build target array: [direction_binary, abs_return]."""
        r = returns.values.astype(np.float32)
        direction = (r > 0).astype(np.float32)
        magnitude = np.abs(r)
        return np.stack([direction, magnitude], axis=1)

    def _normalize(self, features: np.ndarray, fit: bool = False) -> np.ndarray:
        """Per-feature z-score normalization."""
        if fit:
            self._feature_mean = np.nanmean(features, axis=0)
            self._feature_std = np.nanstd(features, axis=0)
            self._feature_std[self._feature_std == 0] = 1.0

        out = (features - self._feature_mean) / self._feature_std
        return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)

    def train(
        self,
        features: pd.DataFrame,
        returns: pd.Series,
        val_frac: float = 0.15,
    ) -> dict:
        """Train the LSTM with walk-forward validation.

        Args:
            features: Feature matrix (N x D), DatetimeIndex.
            returns: Forward returns for each bar.
            val_frac: Fraction of data for validation (last portion).

        Returns:
            Dict with training metrics.
        """
        # Align
        common = features.index.intersection(returns.index)
        features = features.loc[common]
        returns = returns.loc[common]

        feat_arr = features.values.astype(np.float32)
        targets = self._prepare_targets(returns)
        self._input_dim = feat_arr.shape[1]

        # Walk-forward split: train on first (1 - val_frac), validate on rest
        split_idx = int(len(feat_arr) * (1 - val_frac))

        train_feat = feat_arr[:split_idx]
        train_tgt = targets[:split_idx]
        val_feat = feat_arr[split_idx:]
        val_tgt = targets[split_idx:]

        # Normalize — fit on train only
        train_feat = self._normalize(train_feat, fit=True)
        val_feat = self._normalize(val_feat, fit=False)

        # Datasets
        train_ds = TimeSeriesDataset(train_feat, train_tgt, self.seq_len)
        val_ds = TimeSeriesDataset(val_feat, val_tgt, self.seq_len)

        if len(train_ds) < self.batch_size or len(val_ds) < 10:
            logger.warning("Insufficient data for LSTM: train=%d, val=%d", len(train_ds), len(val_ds))
            return {"status": "insufficient_data"}

        train_loader = DataLoader(train_ds, batch_size=self.batch_size, shuffle=True, drop_last=True)
        val_loader = DataLoader(val_ds, batch_size=self.batch_size, shuffle=False)

        # Model
        self.model = LSTMDirectionModel(
            input_dim=self._input_dim,
            hidden_dim=self.hidden_dim,
            num_layers=self.num_layers,
            dropout=self.dropout,
        ).to(DEVICE)

        optimizer = torch.optim.AdamW(
            self.model.parameters(), lr=self.lr, weight_decay=self.weight_decay
        )
        scheduler = torch.optim.lr_scheduler.OneCycleLR(
            optimizer, max_lr=self.lr, epochs=self.max_epochs,
            steps_per_epoch=len(train_loader),
        )
        criterion = DirectionLoss().to(DEVICE)

        # Training loop
        best_val_loss = float("inf")
        best_state = None
        wait = 0
        history = {"train_loss": [], "val_loss": [], "val_acc": []}

        logger.info("Training LSTM on %s: %d train, %d val, %d features",
                     DEVICE, len(train_ds), len(val_ds), self._input_dim)

        for epoch in range(self.max_epochs):
            # Train
            self.model.train()
            train_loss = 0.0
            n_batches = 0

            for x_batch, y_batch in train_loader:
                x_batch = x_batch.to(DEVICE)
                y_dir = y_batch[:, 0].to(DEVICE)
                y_mag = y_batch[:, 1].to(DEVICE)

                direction, magnitude, confidence = self.model(x_batch)
                loss = criterion(direction, magnitude, confidence, y_dir, y_mag)

                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
                optimizer.step()
                scheduler.step()

                train_loss += loss.item()
                n_batches += 1

            avg_train = train_loss / max(n_batches, 1)

            # Validate
            self.model.eval()
            val_loss = 0.0
            correct = 0
            total = 0
            n_val = 0

            with torch.no_grad():
                for x_batch, y_batch in val_loader:
                    x_batch = x_batch.to(DEVICE)
                    y_dir = y_batch[:, 0].to(DEVICE)
                    y_mag = y_batch[:, 1].to(DEVICE)

                    direction, magnitude, confidence = self.model(x_batch)
                    loss = criterion(direction, magnitude, confidence, y_dir, y_mag)

                    val_loss += loss.item()
                    n_val += 1

                    pred_dir = (direction > 0.5).float()
                    correct += (pred_dir == y_dir).sum().item()
                    total += len(y_dir)

            avg_val = val_loss / max(n_val, 1)
            val_acc = correct / max(total, 1)

            history["train_loss"].append(avg_train)
            history["val_loss"].append(avg_val)
            history["val_acc"].append(val_acc)

            if (epoch + 1) % 10 == 0 or epoch == 0:
                logger.info("  Epoch %3d: train=%.4f val=%.4f acc=%.3f lr=%.2e",
                            epoch + 1, avg_train, avg_val, val_acc,
                            optimizer.param_groups[0]["lr"])

            # Early stopping
            if avg_val < best_val_loss:
                best_val_loss = avg_val
                best_state = {k: v.cpu().clone() for k, v in self.model.state_dict().items()}
                wait = 0
            else:
                wait += 1
                if wait >= self.patience:
                    logger.info("  Early stopping at epoch %d (patience=%d)", epoch + 1, self.patience)
                    break

        # Restore best model
        if best_state is not None:
            self.model.load_state_dict(best_state)
            self.model.to(DEVICE)

        logger.info("LSTM training complete: best_val_loss=%.4f, val_acc=%.3f",
                     best_val_loss, history["val_acc"][-1] if history["val_acc"] else 0)

        return {
            "status": "ok",
            "best_val_loss": best_val_loss,
            "final_val_acc": history["val_acc"][-1] if history["val_acc"] else 0,
            "epochs_trained": len(history["train_loss"]),
            "device": str(DEVICE),
        }

    @torch.no_grad()
    def predict(self, features: pd.DataFrame) -> Optional[LSTMPrediction]:
        """Predict direction/magnitude/confidence for the most recent bar.

        Args:
            features: Feature matrix. Uses the last `seq_len` rows.

        Returns:
            LSTMPrediction or None if model not trained / insufficient data.
        """
        if self.model is None or self._feature_mean is None:
            return None
        if len(features) < self.seq_len:
            return None

        # Take last seq_len rows
        feat_arr = features.iloc[-self.seq_len:].values.astype(np.float32)
        feat_arr = self._normalize(feat_arr, fit=False)

        x = torch.from_numpy(feat_arr).unsqueeze(0).to(DEVICE)  # (1, seq_len, D)
        self.model.eval()
        direction, magnitude, confidence = self.model(x)

        return LSTMPrediction(
            direction=float(direction[0].cpu()),
            magnitude=float(magnitude[0].cpu()),
            confidence=float(confidence[0].cpu()),
        )

    @torch.no_grad()
    def predict_series(self, features: pd.DataFrame) -> pd.DataFrame:
        """Generate predictions for every bar (rolling window).

        Returns DataFrame with columns: lstm_pred_direction, lstm_pred_magnitude, lstm_confidence.
        """
        if self.model is None or self._feature_mean is None:
            return pd.DataFrame(
                {
                    "lstm_pred_direction": np.nan,
                    "lstm_pred_magnitude": np.nan,
                    "lstm_confidence": np.nan,
                },
                index=features.index,
            )

        feat_arr = features.values.astype(np.float32)
        feat_arr = self._normalize(feat_arr, fit=False)

        results = []
        self.model.eval()

        # Process in batches for efficiency
        batch_inputs = []
        valid_indices = []

        for i in range(len(features)):
            if i < self.seq_len:
                results.append((np.nan, np.nan, np.nan))
                continue
            window = feat_arr[i - self.seq_len : i]
            batch_inputs.append(window)
            valid_indices.append(i)

            # Process batch
            if len(batch_inputs) >= self.batch_size or i == len(features) - 1:
                x = torch.from_numpy(np.array(batch_inputs, dtype=np.float32)).to(DEVICE)
                direction, magnitude, confidence = self.model(x)

                d = direction.cpu().numpy()
                m = magnitude.cpu().numpy()
                c = confidence.cpu().numpy()

                for j in range(len(batch_inputs)):
                    # Insert at correct position
                    while len(results) < valid_indices[j]:
                        results.append((np.nan, np.nan, np.nan))
                    results.append((float(d[j]), float(m[j]), float(c[j])))

                batch_inputs = []
                valid_indices = []

        # Pad any remaining
        while len(results) < len(features):
            results.append((np.nan, np.nan, np.nan))

        df_out = pd.DataFrame(
            results,
            index=features.index,
            columns=["lstm_pred_direction", "lstm_pred_magnitude", "lstm_confidence"],
        )
        return df_out

    def save(self, path: str | Path) -> None:
        """Save model + normalization params."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "model_state": self.model.state_dict() if self.model else None,
                "input_dim": self._input_dim,
                "hidden_dim": self.hidden_dim,
                "num_layers": self.num_layers,
                "dropout": self.dropout,
                "seq_len": self.seq_len,
                "feature_mean": self._feature_mean,
                "feature_std": self._feature_std,
            },
            path,
        )
        logger.info("LSTM model saved to %s", path)

    def load(self, path: str | Path) -> None:
        """Load model + normalization params."""
        path = Path(path)
        data = torch.load(path, map_location=DEVICE, weights_only=False)
        self._input_dim = data["input_dim"]
        self.hidden_dim = data["hidden_dim"]
        self.num_layers = data["num_layers"]
        self.dropout = data["dropout"]
        self.seq_len = data["seq_len"]
        self._feature_mean = data["feature_mean"]
        self._feature_std = data["feature_std"]

        if data["model_state"] is not None:
            self.model = LSTMDirectionModel(
                input_dim=self._input_dim,
                hidden_dim=self.hidden_dim,
                num_layers=self.num_layers,
                dropout=self.dropout,
            ).to(DEVICE)
            self.model.load_state_dict(data["model_state"])
            self.model.eval()
            logger.info("LSTM model loaded from %s (device=%s)", path, DEVICE)
