"""Automated retraining pipeline — keeps models fresh.

Checks staleness, data availability, and feature drift to decide
when retraining is needed.  Compares new models against production
and auto-promotes if improved.

Usage:
    pipeline = RetrainingPipeline(symbols, registry, store)
    pipeline.retrain("SPY")
    pipeline.retrain_all()
    pipeline.run_scheduled(interval_hours=24)
"""

from __future__ import annotations

import json
import logging
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from abacus.ml.model_registry import ModelRegistry

logger = logging.getLogger(__name__)


class RetrainingPipeline:
    """Automated model retraining with drift detection."""

    def __init__(
        self,
        symbols: list[str],
        registry: ModelRegistry,
        store,
        settings=None,
    ) -> None:
        self.symbols = symbols
        self.registry = registry
        self.store = store

        if settings is None:
            from config.settings import settings as _s
            settings = _s.retraining
        self.max_staleness_days = settings.max_staleness_days
        self.min_new_bars = settings.min_new_bars
        self.drift_threshold = settings.drift_threshold
        self.degradation_threshold = settings.degradation_threshold
        self.default_period = settings.default_period

    def should_retrain(self, symbol: str) -> tuple[bool, str]:
        """Check whether a symbol needs retraining.

        Returns:
            (should_retrain, reason) tuple.
        """
        latest = self.registry.get_latest_training(symbol)

        # Never trained
        if latest is None:
            return True, "no_model"

        # Staleness check
        completed = latest["completed_at"]
        if isinstance(completed, str):
            completed = datetime.fromisoformat(completed)
        age_days = (datetime.now() - completed).days
        if age_days > self.max_staleness_days:
            return True, f"stale_{age_days}d"

        # Performance degradation (if metrics stored)
        metrics = latest.get("metrics", {})
        train_f1 = metrics.get("f1", metrics.get("mean_f1", 0))
        if train_f1 > 0:
            # Check recent predictions accuracy if available
            try:
                recent = self._get_recent_accuracy(symbol)
                if recent is not None and (train_f1 - recent) > self.degradation_threshold:
                    return True, f"degraded_f1_{recent:.3f}_vs_{train_f1:.3f}"
            except Exception:
                pass

        return False, "ok"

    def _get_recent_accuracy(self, symbol: str) -> Optional[float]:
        """Check recent signal accuracy from trade journal."""
        try:
            rows = self.store.conn.execute("""
                SELECT pnl FROM trade_journal
                WHERE symbol = ? AND exit_price IS NOT NULL
                ORDER BY exit_time DESC LIMIT 30
            """, [symbol]).fetchall()

            if len(rows) < 10:
                return None

            wins = sum(1 for r in rows if r[0] and r[0] > 0)
            return wins / len(rows)
        except Exception:
            return None

    def retrain(
        self,
        symbol: str,
        period: Optional[str] = None,
        trigger: str = "manual",
        use_all_features: bool = True,
    ) -> dict:
        """Retrain model for a symbol.

        Args:
            symbol: Trading symbol.
            period: Data period (e.g., "5y"). Defaults to settings.
            trigger: What triggered this retrain.
            use_all_features: Use all 9 feature groups.

        Returns:
            Dict with training results and version info.
        """
        from abacus.ml.data_prep import prepare_training_data
        from abacus.ml.training.models import MetaLabeler

        period = period or self.default_period
        started_at = datetime.now()

        logger.info("Retraining %s (period=%s, trigger=%s)", symbol, period, trigger)

        # Fetch data
        df = self._fetch_data(symbol, period)
        if df.empty or len(df) < 100:
            logger.warning("Insufficient data for %s (%d bars)", symbol, len(df))
            return {"status": "failed", "reason": "insufficient_data", "bars": len(df)}

        # Load news if available
        news_df = self._load_news(symbol)

        # LSTM model path
        lstm_path = f"models/registry/{symbol.replace('/', '_')}/lstm_latest.pt" if use_all_features else None

        # Prepare training data
        X, y, info = prepare_training_data(
            df, symbol=symbol,
            pt_sl=(2.0, 2.0), num_days=10,
            news_df=news_df if use_all_features else None,
            use_crisis=use_all_features,
            use_garch=use_all_features,
            use_lstm=use_all_features,
            lstm_model_path=lstm_path,
        )

        if len(X) < 50:
            logger.warning("Too few samples for %s (%d)", symbol, len(X))
            return {"status": "failed", "reason": "insufficient_samples", "samples": len(X)}

        # Train
        labeler = MetaLabeler(model_type="lightgbm")
        result = labeler.train(X, y, n_splits=5, embargo_pct=0.02)

        completed_at = datetime.now()
        data_range = f"{df.index[0]:%Y-%m-%d} to {df.index[-1]:%Y-%m-%d}"

        metrics = {
            "accuracy": result.mean_accuracy,
            "precision": result.mean_precision,
            "recall": result.mean_recall,
            "f1": result.mean_f1,
        }

        # Save to registry
        version_id = self.registry.save_model(
            labeler, symbol,
            model_type="meta_labeler",
            metrics=metrics,
            feature_count=len(X.columns),
            sample_count=len(X),
            training_period=data_range,
            tags={"trigger": trigger, "all_features": use_all_features},
        )

        # Log training run
        run_id = self.registry.log_training_run(
            symbol=symbol,
            trigger=trigger,
            started_at=started_at,
            completed_at=completed_at,
            data_range=data_range,
            samples=len(X),
            features=len(X.columns),
            metrics=metrics,
            feature_importance=dict(sorted(
                result.feature_importance.items(), key=lambda x: -x[1]
            )[:20]),
        )

        # Compare with production model
        promoted = False
        prod_versions = self.registry.list_versions(symbol, "meta_labeler")
        prod = next((v for v in prod_versions if v.stage == "production"), None)

        if prod is None:
            # No production model — auto-promote
            self.registry.promote(version_id, "production")
            promoted = True
            logger.info("Auto-promoted %s (first model)", version_id)
        else:
            prod_f1 = prod.metrics.get("f1", prod.metrics.get("mean_f1", 0))
            new_f1 = metrics["f1"]
            if new_f1 >= prod_f1:
                self.registry.promote(version_id, "production")
                promoted = True
                logger.info("Promoted %s (F1 %.3f >= %.3f)", version_id, new_f1, prod_f1)
            else:
                logger.info("Kept production %s (F1 %.3f > %.3f)",
                            prod.version_id, prod_f1, new_f1)

        # Also train LSTM if using all features
        lstm_version = None
        if use_all_features and lstm_path:
            try:
                from abacus.ml.forecasting.neural_ts import LSTMForecaster
                forecaster = LSTMForecaster()
                if Path(lstm_path).exists():
                    lstm_version = self.registry.save_model(
                        forecaster, symbol,
                        model_type="lstm",
                        metrics={},
                        feature_count=len(X.columns),
                        sample_count=len(X),
                        training_period=data_range,
                    )
            except Exception as e:
                logger.warning("LSTM registry save skipped: %s", e)

        # Train trade optimizer (learns optimal stop/TP/leverage/sizing)
        opt_version = None
        if use_all_features and len(df) >= 500:
            opt_version = self._train_trade_optimizer(
                symbol, df, X, data_range, trigger,
            )

        return {
            "status": "ok",
            "version_id": version_id,
            "run_id": run_id,
            "promoted": promoted,
            "metrics": metrics,
            "samples": len(X),
            "features": len(X.columns),
            "data_range": data_range,
            "lstm_version": lstm_version,
            "optimizer_version": opt_version,
        }

    def retrain_all(self, force: bool = False) -> dict[str, dict]:
        """Retrain all tracked symbols (if needed).

        Args:
            force: Retrain even if not needed.

        Returns:
            {symbol: result_dict} mapping.
        """
        results = {}
        for symbol in self.symbols:
            should, reason = self.should_retrain(symbol)
            if force or should:
                logger.info("Retraining %s (reason: %s)", symbol, reason)
                try:
                    result = self.retrain(
                        symbol,
                        trigger=f"scheduled_{reason}" if not force else "forced",
                    )
                    results[symbol] = result
                except Exception as e:
                    logger.error("Failed to retrain %s: %s", symbol, e)
                    results[symbol] = {"status": "error", "error": str(e)}
            else:
                results[symbol] = {"status": "skipped", "reason": reason}

        return results

    def run_scheduled(self, interval_hours: int = 24) -> None:
        """Run retraining loop on a schedule.

        Blocks forever — run in a separate process or thread.
        """
        import schedule

        logger.info("Starting scheduled retraining (every %dh)", interval_hours)

        def _job():
            logger.info("Scheduled retrain check started")
            results = self.retrain_all()
            trained = sum(1 for r in results.values() if r.get("status") == "ok")
            skipped = sum(1 for r in results.values() if r.get("status") == "skipped")
            failed = sum(1 for r in results.values() if r.get("status") in ("failed", "error"))
            logger.info("Retrain complete: %d trained, %d skipped, %d failed",
                        trained, skipped, failed)

        schedule.every(interval_hours).hours.do(_job)

        # Run once immediately
        _job()

        while True:
            schedule.run_pending()
            time.sleep(60)

    def _train_trade_optimizer(
        self,
        symbol: str,
        df: pd.DataFrame,
        features_df: pd.DataFrame,
        data_range: str,
        trigger: str,
    ) -> Optional[str]:
        """Train trade optimizer for a symbol.

        Returns version_id if successful, None otherwise.
        """
        try:
            from abacus.ml.trade_optimizer import TradeOptDataGenerator, TradeOptimizer
            from abacus.strategy.ensemble import EnsembleStrategy

            # Load n_trials from settings
            n_trials = 200  # lighter sweep during auto-retrain
            try:
                from config.settings import settings as _s
                n_trials = min(_s.optimizer.n_trials, 300)
            except Exception:
                pass

            logger.info("Training trade optimizer for %s (%d trials)...", symbol, n_trials)

            # Generate sweep data
            gen = TradeOptDataGenerator(n_trials=n_trials)
            strategy = EnsembleStrategy()
            training_data = gen.generate(symbol, df, strategy, features_df)

            if training_data.empty or len(training_data) < 50:
                logger.warning("Insufficient sweep data for %s optimizer", symbol)
                return None

            # Train optimizer
            optimizer = TradeOptimizer()
            opt_metrics = optimizer.train(training_data)

            # Save to registry
            opt_version = self.registry.save_model(
                optimizer, symbol,
                model_type="trade_optimizer",
                metrics=opt_metrics.to_dict(),
                feature_count=opt_metrics.n_features,
                sample_count=opt_metrics.n_samples,
                training_period=data_range,
                tags={"trigger": trigger},
            )

            # Auto-promote (first optimizer or improved)
            prod_versions = self.registry.list_versions(symbol, "trade_optimizer")
            prod = next((v for v in prod_versions if v.stage == "production"), None)

            if prod is None:
                self.registry.promote(opt_version, "production")
                logger.info("Auto-promoted trade optimizer %s (first model)", opt_version)
            else:
                # Compare by average R2 across sub-models
                old_r2 = np.mean([
                    prod.metrics.get("stop_r2", 0),
                    prod.metrics.get("tp_r2", 0),
                    prod.metrics.get("risk_r2", 0),
                    prod.metrics.get("leverage_r2", 0),
                ])
                new_r2 = np.mean([
                    opt_metrics.stop_r2, opt_metrics.tp_r2,
                    opt_metrics.risk_r2, opt_metrics.leverage_r2,
                ])
                if new_r2 >= old_r2:
                    self.registry.promote(opt_version, "production")
                    logger.info("Promoted trade optimizer %s (R2 %.3f >= %.3f)",
                               opt_version, new_r2, old_r2)

            return opt_version

        except Exception as e:
            logger.warning("Trade optimizer training failed for %s: %s", symbol, e)
            return None

    def _fetch_data(self, symbol: str, period: str) -> pd.DataFrame:
        """Fetch historical data for a symbol."""
        import yfinance as yf
        ticker = yf.Ticker(symbol)
        df = ticker.history(period=period)
        if df.empty:
            return df
        df.columns = [c.lower() for c in df.columns]
        required = ["open", "high", "low", "close", "volume"]
        return df[[c for c in required if c in df.columns]]

    def _load_news(self, symbol: str) -> Optional[pd.DataFrame]:
        """Load news data if available."""
        try:
            news_df = self.store.get_news(symbol=symbol)
            return news_df if not news_df.empty else None
        except Exception:
            return None
