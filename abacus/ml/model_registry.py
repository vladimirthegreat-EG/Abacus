"""Versioned model registry — makes the machine remember.

Stores trained models with metadata, metrics, and promotion stages.
Each model version is a file on disk with metadata in DuckDB.

Stages:
  dev       → freshly trained, not yet validated
  staging   → passed validation, ready for production
  production → active model used for live signal generation

Usage:
    registry = ModelRegistry(store)
    vid = registry.save_model(labeler, "SPY", metrics={...})
    model = registry.get_production_model("SPY")
    registry.promote(vid, "production")
"""

from __future__ import annotations

import json
import logging
import shutil
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Optional, Union
from uuid import uuid4

import pandas as pd

logger = logging.getLogger(__name__)

REGISTRY_DIR = Path("models/registry")


@dataclass
class ModelVersion:
    """Metadata for a single model version."""
    version_id: str
    symbol: str
    model_type: str
    stage: str
    file_path: str
    created_at: datetime
    metrics: dict
    feature_count: int
    sample_count: int
    training_period: str
    tags: dict


class ModelRegistry:
    """Versioned model store backed by DuckDB + filesystem."""

    def __init__(self, store) -> None:
        """
        Args:
            store: DataStore instance (for DuckDB access).
        """
        self.store = store
        self._ensure_tables()
        REGISTRY_DIR.mkdir(parents=True, exist_ok=True)

    def _ensure_tables(self) -> None:
        self.store.conn.execute("""
            CREATE TABLE IF NOT EXISTS model_registry (
                version_id      VARCHAR PRIMARY KEY,
                symbol          VARCHAR NOT NULL,
                model_type      VARCHAR NOT NULL,
                stage           VARCHAR DEFAULT 'dev',
                file_path       VARCHAR NOT NULL,
                created_at      TIMESTAMP NOT NULL,
                metrics         VARCHAR,
                feature_count   INTEGER,
                sample_count    INTEGER,
                training_period VARCHAR,
                tags            VARCHAR
            )
        """)
        self.store.conn.execute("""
            CREATE TABLE IF NOT EXISTS training_runs (
                run_id          VARCHAR PRIMARY KEY,
                symbol          VARCHAR NOT NULL,
                started_at      TIMESTAMP,
                completed_at    TIMESTAMP,
                trigger         VARCHAR,
                data_range      VARCHAR,
                samples         INTEGER,
                features        INTEGER,
                metrics         VARCHAR,
                feature_importance VARCHAR,
                promoted        BOOLEAN DEFAULT FALSE
            )
        """)

    def save_model(
        self,
        model,
        symbol: str,
        model_type: str = "meta_labeler",
        metrics: Optional[dict] = None,
        feature_count: int = 0,
        sample_count: int = 0,
        training_period: str = "",
        tags: Optional[dict] = None,
    ) -> str:
        """Save a trained model to the registry.

        Args:
            model: MetaLabeler or LSTMForecaster instance.
            symbol: Trading symbol (e.g., "SPY", "COMI.CA").
            model_type: "meta_labeler" or "lstm".
            metrics: Training metrics dict.
            feature_count: Number of features.
            sample_count: Number of training samples.
            training_period: Date range string.
            tags: Optional metadata tags.

        Returns:
            version_id string.
        """
        # Determine next version number
        existing = self.list_versions(symbol, model_type)
        version_num = len(existing) + 1
        version_id = f"{symbol}_{model_type}_v{version_num:03d}"

        # Save file
        symbol_dir = REGISTRY_DIR / symbol.replace("/", "_")
        symbol_dir.mkdir(parents=True, exist_ok=True)

        ext = ".pt" if model_type == "lstm" else ".pkl"
        file_path = symbol_dir / f"{model_type}_v{version_num:03d}{ext}"
        model.save(str(file_path))

        # Insert metadata
        self.store.conn.execute("""
            INSERT INTO model_registry
            (version_id, symbol, model_type, stage, file_path, created_at,
             metrics, feature_count, sample_count, training_period, tags)
            VALUES (?, ?, ?, 'dev', ?, ?, ?, ?, ?, ?, ?)
        """, [
            version_id, symbol, model_type, str(file_path),
            datetime.now(),
            json.dumps(metrics or {}),
            feature_count, sample_count, training_period,
            json.dumps(tags or {}),
        ])

        logger.info("Saved %s version %s to %s", model_type, version_id, file_path)
        return version_id

    def load_model(
        self,
        symbol: str,
        model_type: str = "meta_labeler",
        version: str = "latest",
    ):
        """Load a model from the registry.

        Args:
            symbol: Trading symbol.
            model_type: "meta_labeler" or "lstm".
            version: "latest", "production", or a specific version_id.

        Returns:
            Loaded model instance.
        """
        if version == "production":
            row = self.store.conn.execute("""
                SELECT file_path, model_type FROM model_registry
                WHERE symbol = ? AND model_type = ? AND stage = 'production'
                ORDER BY created_at DESC LIMIT 1
            """, [symbol, model_type]).fetchone()
        elif version == "latest":
            row = self.store.conn.execute("""
                SELECT file_path, model_type FROM model_registry
                WHERE symbol = ? AND model_type = ?
                ORDER BY created_at DESC LIMIT 1
            """, [symbol, model_type]).fetchone()
        else:
            row = self.store.conn.execute("""
                SELECT file_path, model_type FROM model_registry
                WHERE version_id = ?
            """, [version]).fetchone()

        if row is None:
            raise ValueError(f"No model found: symbol={symbol}, type={model_type}, version={version}")

        file_path, mt = row

        if mt == "lstm":
            from abacus.ml.forecasting.neural_ts import LSTMForecaster
            forecaster = LSTMForecaster()
            forecaster.load(file_path)
            return forecaster
        else:
            from abacus.ml.training.models import MetaLabeler
            return MetaLabeler.load(file_path)

    def get_production_model(self, symbol: str, model_type: str = "meta_labeler"):
        """Load the current production model for a symbol."""
        return self.load_model(symbol, model_type, version="production")

    def promote(self, version_id: str, stage: str = "production") -> None:
        """Promote a model version to a new stage.

        When promoting to 'production', demotes the current production model to 'staging'.
        """
        if stage == "production":
            # Get symbol and model_type for this version
            row = self.store.conn.execute(
                "SELECT symbol, model_type FROM model_registry WHERE version_id = ?",
                [version_id],
            ).fetchone()
            if row is None:
                raise ValueError(f"Version {version_id} not found")

            symbol, model_type = row

            # Demote current production model
            self.store.conn.execute("""
                UPDATE model_registry SET stage = 'staging'
                WHERE symbol = ? AND model_type = ? AND stage = 'production'
            """, [symbol, model_type])

        self.store.conn.execute(
            "UPDATE model_registry SET stage = ? WHERE version_id = ?",
            [stage, version_id],
        )
        logger.info("Promoted %s to %s", version_id, stage)

    def list_versions(
        self,
        symbol: str,
        model_type: Optional[str] = None,
    ) -> list[ModelVersion]:
        """List all versions for a symbol."""
        if model_type:
            rows = self.store.conn.execute("""
                SELECT * FROM model_registry
                WHERE symbol = ? AND model_type = ?
                ORDER BY created_at DESC
            """, [symbol, model_type]).fetchall()
        else:
            rows = self.store.conn.execute("""
                SELECT * FROM model_registry WHERE symbol = ?
                ORDER BY created_at DESC
            """, [symbol]).fetchall()

        return [
            ModelVersion(
                version_id=r[0], symbol=r[1], model_type=r[2], stage=r[3],
                file_path=r[4], created_at=r[5],
                metrics=json.loads(r[6]) if r[6] else {},
                feature_count=r[7] or 0, sample_count=r[8] or 0,
                training_period=r[9] or "", tags=json.loads(r[10]) if r[10] else {},
            )
            for r in rows
        ]

    def compare_versions(self, v1_id: str, v2_id: str) -> dict:
        """Compare metrics between two model versions."""
        versions = {}
        for vid in (v1_id, v2_id):
            row = self.store.conn.execute(
                "SELECT metrics FROM model_registry WHERE version_id = ?", [vid]
            ).fetchone()
            if row is None:
                raise ValueError(f"Version {vid} not found")
            versions[vid] = json.loads(row[0]) if row[0] else {}

        m1, m2 = versions[v1_id], versions[v2_id]
        all_keys = set(m1.keys()) | set(m2.keys())

        deltas = {}
        for k in all_keys:
            val1 = m1.get(k, 0)
            val2 = m2.get(k, 0)
            if isinstance(val1, (int, float)) and isinstance(val2, (int, float)):
                deltas[k] = {"v1": val1, "v2": val2, "delta": val2 - val1}

        return {"v1": v1_id, "v2": v2_id, "deltas": deltas}

    def log_training_run(
        self,
        symbol: str,
        trigger: str = "manual",
        started_at: Optional[datetime] = None,
        completed_at: Optional[datetime] = None,
        data_range: str = "",
        samples: int = 0,
        features: int = 0,
        metrics: Optional[dict] = None,
        feature_importance: Optional[dict] = None,
        promoted: bool = False,
    ) -> str:
        """Log a training run to the history table."""
        run_id = f"run_{datetime.now():%Y%m%d_%H%M%S}_{uuid4().hex[:6]}"

        self.store.conn.execute("""
            INSERT INTO training_runs
            (run_id, symbol, started_at, completed_at, trigger, data_range,
             samples, features, metrics, feature_importance, promoted)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, [
            run_id, symbol,
            started_at or datetime.now(),
            completed_at or datetime.now(),
            trigger, data_range, samples, features,
            json.dumps(metrics or {}),
            json.dumps(feature_importance or {}),
            promoted,
        ])

        return run_id

    def get_training_history(self, symbol: str, limit: int = 20) -> pd.DataFrame:
        """Get recent training runs for a symbol."""
        return self.store.conn.execute("""
            SELECT * FROM training_runs
            WHERE symbol = ?
            ORDER BY completed_at DESC
            LIMIT ?
        """, [symbol, limit]).fetchdf()

    def get_latest_training(self, symbol: str) -> Optional[dict]:
        """Get the most recent training run for a symbol."""
        row = self.store.conn.execute("""
            SELECT completed_at, metrics, samples, features FROM training_runs
            WHERE symbol = ?
            ORDER BY completed_at DESC LIMIT 1
        """, [symbol]).fetchone()

        if row is None:
            return None
        return {
            "completed_at": row[0],
            "metrics": json.loads(row[1]) if row[1] else {},
            "samples": row[2],
            "features": row[3],
        }
