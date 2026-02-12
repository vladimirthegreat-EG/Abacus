"""Trade journal — tracks manual executions and feeds outcomes back to retraining.

Since Thndr has no API, executions are recorded manually.  The journal
closes the feedback loop: model → signal → execute → outcome → retrain.

Usage:
    journal = TradeJournal(store)
    journal.record_execution("sig_123", price=45.30, quantity=100)
    journal.record_exit("sig_123", exit_price=48.50, reason="target_hit")
    journal.performance_report()
"""

from __future__ import annotations

import json
import logging
from datetime import datetime
from typing import Optional
from uuid import uuid4

import pandas as pd

logger = logging.getLogger(__name__)


class TradeJournal:
    """Manual trade execution tracking with performance analytics."""

    def __init__(self, store) -> None:
        self.store = store

    def record_execution(
        self,
        signal_id: str,
        price: float,
        quantity: float,
        symbol: Optional[str] = None,
        direction: Optional[str] = None,
        notes: str = "",
    ) -> str:
        """Record that a signal was executed on the broker.

        Args:
            signal_id: The signal that triggered this trade.
            price: Execution price.
            quantity: Number of shares/units.
            symbol: Symbol (auto-detected from signal if None).
            direction: "long" or "short" (auto-detected from signal if None).
            notes: Optional trade notes.

        Returns:
            entry_id string.
        """
        # Look up signal for symbol/direction if not provided
        if symbol is None or direction is None:
            row = self.store.conn.execute(
                "SELECT symbol, direction FROM live_signals WHERE signal_id = ?",
                [signal_id],
            ).fetchone()
            if row:
                symbol = symbol or row[0]
                direction = direction or row[1]
            else:
                raise ValueError(f"Signal {signal_id} not found and symbol/direction not provided")

        entry_id = f"trade_{datetime.now():%Y%m%d_%H%M%S}_{uuid4().hex[:6]}"

        self.store.conn.execute("""
            INSERT INTO trade_journal
            (entry_id, signal_id, symbol, direction, entry_time, entry_price,
             quantity, notes, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, [
            entry_id, signal_id, symbol, direction,
            datetime.now(), price, quantity, notes, datetime.now(),
        ])

        # Update signal status
        self.store.conn.execute("""
            UPDATE live_signals SET status = 'executed', executed_at = ?, executed_price = ?
            WHERE signal_id = ?
        """, [datetime.now(), price, signal_id])

        logger.info("Recorded execution: %s %s %s @ %.2f x %.0f",
                     entry_id, direction, symbol, price, quantity)
        return entry_id

    def record_exit(
        self,
        signal_id: str,
        exit_price: float,
        exit_reason: str = "manual",
        notes: str = "",
    ) -> Optional[dict]:
        """Record trade exit and compute P&L.

        Args:
            signal_id: The original signal ID.
            exit_price: Exit execution price.
            exit_reason: "target_hit" | "stop_hit" | "manual" | "time_exit".
            notes: Optional notes.

        Returns:
            Dict with P&L info, or None if trade not found.
        """
        row = self.store.conn.execute("""
            SELECT entry_id, symbol, direction, entry_price, quantity
            FROM trade_journal
            WHERE signal_id = ? AND exit_price IS NULL
            ORDER BY entry_time DESC LIMIT 1
        """, [signal_id]).fetchone()

        if row is None:
            logger.warning("No open trade found for signal %s", signal_id)
            return None

        entry_id, symbol, direction, entry_price, quantity = row

        # Compute P&L
        if direction == "long":
            pnl = (exit_price - entry_price) * quantity
            pnl_pct = (exit_price / entry_price - 1) * 100
        else:
            pnl = (entry_price - exit_price) * quantity
            pnl_pct = (entry_price / exit_price - 1) * 100

        self.store.conn.execute("""
            UPDATE trade_journal
            SET exit_time = ?, exit_price = ?, exit_reason = ?,
                pnl = ?, pnl_pct = ?, notes = COALESCE(notes, '') || ?
            WHERE entry_id = ?
        """, [
            datetime.now(), exit_price, exit_reason,
            pnl, pnl_pct, f" | Exit: {notes}" if notes else "",
            entry_id,
        ])

        logger.info("Recorded exit: %s %s @ %.2f PnL=%.2f (%.1f%%)",
                     symbol, entry_id, exit_price, pnl, pnl_pct)

        return {
            "entry_id": entry_id,
            "symbol": symbol,
            "direction": direction,
            "entry_price": entry_price,
            "exit_price": exit_price,
            "pnl": pnl,
            "pnl_pct": pnl_pct,
            "exit_reason": exit_reason,
        }

    def get_open_positions(self) -> pd.DataFrame:
        """Get all currently open positions."""
        return self.store.conn.execute("""
            SELECT entry_id, signal_id, symbol, direction, entry_time,
                   entry_price, quantity, notes
            FROM trade_journal
            WHERE exit_price IS NULL
            ORDER BY entry_time DESC
        """).fetchdf()

    def get_closed_trades(self, symbol: Optional[str] = None, limit: int = 50) -> pd.DataFrame:
        """Get closed trades with P&L."""
        query = """
            SELECT entry_id, symbol, direction, entry_time, entry_price,
                   exit_time, exit_price, quantity, pnl, pnl_pct, exit_reason
            FROM trade_journal
            WHERE exit_price IS NOT NULL
        """
        params = []
        if symbol:
            query += " AND symbol = ?"
            params.append(symbol)
        query += " ORDER BY exit_time DESC LIMIT ?"
        params.append(limit)

        return self.store.conn.execute(query, params).fetchdf()

    def performance_report(self, symbol: Optional[str] = None, period: Optional[str] = None) -> dict:
        """Generate performance report from closed trades.

        Args:
            symbol: Filter to specific symbol.
            period: "1w", "1m", "3m", "6m", "1y", or None for all.

        Returns:
            Dict with performance metrics.
        """
        query = """
            SELECT pnl, pnl_pct, direction, exit_reason, symbol
            FROM trade_journal
            WHERE exit_price IS NOT NULL
        """
        params = []
        if symbol:
            query += " AND symbol = ?"
            params.append(symbol)
        if period:
            days_map = {"1w": 7, "1m": 30, "3m": 90, "6m": 180, "1y": 365}
            days = days_map.get(period, 30)
            query += f" AND exit_time >= CURRENT_TIMESTAMP - INTERVAL '{days} days'"

        rows = self.store.conn.execute(query, params).fetchall()

        if not rows:
            return {"total_trades": 0}

        pnls = [r[0] for r in rows]
        pnl_pcts = [r[1] for r in rows]

        wins = [p for p in pnls if p > 0]
        losses = [p for p in pnls if p <= 0]

        return {
            "total_trades": len(rows),
            "winning_trades": len(wins),
            "losing_trades": len(losses),
            "win_rate": len(wins) / len(rows) * 100 if rows else 0,
            "total_pnl": sum(pnls),
            "avg_pnl": sum(pnls) / len(pnls),
            "avg_win": sum(wins) / len(wins) if wins else 0,
            "avg_loss": sum(losses) / len(losses) if losses else 0,
            "profit_factor": abs(sum(wins) / sum(losses)) if losses and sum(losses) != 0 else float("inf"),
            "avg_pnl_pct": sum(pnl_pcts) / len(pnl_pcts),
            "best_trade": max(pnl_pcts),
            "worst_trade": min(pnl_pcts),
            "symbols_traded": len(set(r[4] for r in rows)),
            "by_direction": {
                "long": len([r for r in rows if r[2] == "long"]),
                "short": len([r for r in rows if r[2] == "short"]),
            },
            "by_exit_reason": {},
        }

    def signal_accuracy(self) -> dict:
        """How often ML signals were profitable — the feedback metric."""
        rows = self.store.conn.execute("""
            SELECT s.ml_probability, t.pnl, t.symbol
            FROM trade_journal t
            JOIN live_signals s ON t.signal_id = s.signal_id
            WHERE t.exit_price IS NOT NULL
        """).fetchall()

        if not rows:
            return {"total": 0}

        # Bucket by ML probability
        buckets = {"0.5-0.6": [], "0.6-0.7": [], "0.7-0.8": [], "0.8+": []}
        for prob, pnl, sym in rows:
            if prob >= 0.8:
                buckets["0.8+"].append(pnl)
            elif prob >= 0.7:
                buckets["0.7-0.8"].append(pnl)
            elif prob >= 0.6:
                buckets["0.6-0.7"].append(pnl)
            else:
                buckets["0.5-0.6"].append(pnl)

        result = {"total": len(rows)}
        for bucket, pnls in buckets.items():
            if pnls:
                wins = sum(1 for p in pnls if p > 0)
                result[bucket] = {
                    "trades": len(pnls),
                    "win_rate": wins / len(pnls) * 100,
                    "avg_pnl": sum(pnls) / len(pnls),
                }

        return result
