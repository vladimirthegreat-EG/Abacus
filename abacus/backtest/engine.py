"""Backtesting engine — simulate strategies on historical data.

Draws from:
  - De Prado "Advances in Financial ML" — purged cross-validation awareness
  - Kaufman "Trading Systems and Methods" — systematic backtesting methodology
  - Vince "Mathematics of Money Management" — performance metrics, drawdown

Features:
  - Event-driven: processes bars chronologically
  - Realistic fills: configurable slippage and commissions
  - Position tracking with P&L
  - Comprehensive performance metrics (Sharpe, Sortino, max drawdown, etc.)
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional

import numpy as np
import pandas as pd

from abacus.core.types import Signal, SignalType
from abacus.strategy.base import BaseStrategy


@dataclass
class Trade:
    """A completed round-trip trade."""
    entry_time: datetime
    exit_time: datetime
    side: str              # "long" or "short"
    entry_price: float
    exit_price: float
    size: float            # position size in units
    pnl: float             # profit/loss in dollars
    pnl_pct: float         # percentage return
    bars_held: int
    exit_reason: str       # "signal", "stop_loss", "take_profit", "end_of_data"


@dataclass
class BacktestResult:
    """Complete backtest output with all metrics."""
    strategy_name: str
    symbol: str
    start_date: datetime
    end_date: datetime
    initial_capital: float
    final_equity: float
    total_return: float       # percentage
    annual_return: float      # annualized percentage
    total_trades: int
    winning_trades: int
    losing_trades: int
    win_rate: float
    avg_win: float            # average winning trade %
    avg_loss: float           # average losing trade %
    profit_factor: float      # gross profit / gross loss
    max_drawdown: float       # maximum peak-to-trough %
    sharpe_ratio: float       # annualized Sharpe
    sortino_ratio: float      # downside-only risk
    calmar_ratio: float       # annual return / max drawdown
    avg_bars_held: float
    trades: list[Trade] = field(default_factory=list)
    equity_curve: list[float] = field(default_factory=list)
    book_references: list[str] = field(default_factory=list)

    def summary(self) -> str:
        """Human-readable summary."""
        lines = [
            f"=== {self.strategy_name} on {self.symbol} ===",
            f"Period: {self.start_date:%Y-%m-%d} to {self.end_date:%Y-%m-%d}",
            f"Capital: ${self.initial_capital:,.0f} -> ${self.final_equity:,.0f}",
            f"Return: {self.total_return:+.2f}% (annual: {self.annual_return:+.2f}%)",
            f"Trades: {self.total_trades} (W:{self.winning_trades} L:{self.losing_trades})",
            f"Win Rate: {self.win_rate:.1f}%",
            f"Avg Win: {self.avg_win:+.2f}% | Avg Loss: {self.avg_loss:+.2f}%",
            f"Profit Factor: {self.profit_factor:.2f}",
            f"Max Drawdown: {self.max_drawdown:.2f}%",
            f"Sharpe: {self.sharpe_ratio:.2f} | Sortino: {self.sortino_ratio:.2f} | Calmar: {self.calmar_ratio:.2f}",
            f"Avg Bars Held: {self.avg_bars_held:.1f}",
        ]
        if self.book_references:
            lines.append(f"Books: {', '.join(self.book_references)}")
        return "\n".join(lines)


class BacktestEngine:
    """Event-driven backtesting engine.

    Usage:
        engine = BacktestEngine(initial_capital=100_000)
        result = engine.run(strategy, df, symbol="SPY")
        print(result.summary())
    """

    def __init__(
        self,
        initial_capital: float = 100_000.0,
        commission_pct: float = 0.001,     # 0.1% per trade (10 bps)
        slippage_pct: float = 0.0005,      # 0.05% slippage
        risk_per_trade: float = 0.02,      # 2% risk per trade
        max_positions: int = 1,            # max simultaneous positions
        stop_loss_atr: float = 2.0,        # stop loss at 2x ATR
        take_profit_atr: float = 3.0,      # take profit at 3x ATR
    ):
        self.initial_capital = initial_capital
        self.commission_pct = commission_pct
        self.slippage_pct = slippage_pct
        self.risk_per_trade = risk_per_trade
        self.max_positions = max_positions
        self.stop_loss_atr = stop_loss_atr
        self.take_profit_atr = take_profit_atr

    def run(
        self,
        strategy: BaseStrategy,
        df: pd.DataFrame,
        symbol: str = "UNKNOWN",
    ) -> BacktestResult:
        """Run a full backtest.

        Args:
            strategy: Strategy instance to test.
            df: OHLCV DataFrame with columns: time/index, open, high, low, close, volume.
            symbol: Asset symbol for signal generation.

        Returns:
            BacktestResult with full metrics and trade list.
        """
        # Ensure we have required columns
        required = {"open", "high", "low", "close", "volume"}
        if not required.issubset(df.columns):
            missing = required - set(df.columns)
            raise ValueError(f"Missing columns: {missing}")

        # Set symbol in strategy params
        strategy.params["symbol"] = symbol

        # Generate all signals
        signals = strategy.generate_signals(df)

        # Build signal lookup: time -> signal
        signal_map: dict[datetime, Signal] = {}
        for sig in signals:
            signal_map[sig.time] = sig

        # Compute ATR for stop/TP
        from abacus.features.indicators import atr
        atr_vals = atr(df["high"], df["low"], df["close"], 14)

        # Simulate
        equity = self.initial_capital
        equity_curve = [equity]
        trades: list[Trade] = []

        # Position state
        position_side: Optional[str] = None  # "long" or "short"
        entry_price = 0.0
        entry_time: Optional[datetime] = None
        position_size = 0.0
        stop_price = 0.0
        tp_price = 0.0
        bars_in_trade = 0

        for i in range(len(df)):
            time = df.index[i] if isinstance(df.index, pd.DatetimeIndex) else df["time"].iloc[i]
            price = df["close"].iloc[i]
            high_price = df["high"].iloc[i]
            low_price = df["low"].iloc[i]
            cur_atr = atr_vals.iloc[i] if not pd.isna(atr_vals.iloc[i]) else price * 0.02

            # Check stop loss / take profit for open position
            if position_side is not None:
                bars_in_trade += 1
                exit_reason = None
                exit_price = None

                if position_side == "long":
                    if low_price <= stop_price:
                        exit_price = stop_price
                        exit_reason = "stop_loss"
                    elif high_price >= tp_price:
                        exit_price = tp_price
                        exit_reason = "take_profit"
                elif position_side == "short":
                    if high_price >= stop_price:
                        exit_price = stop_price
                        exit_reason = "stop_loss"
                    elif low_price <= tp_price:
                        exit_price = tp_price
                        exit_reason = "take_profit"

                if exit_reason:
                    # Apply slippage on exit
                    if position_side == "long":
                        exit_price *= (1 - self.slippage_pct)
                    else:
                        exit_price *= (1 + self.slippage_pct)

                    pnl = self._calc_pnl(position_side, entry_price, exit_price, position_size)
                    pnl -= abs(exit_price * position_size * self.commission_pct)
                    pnl_pct = pnl / (entry_price * position_size) * 100 if entry_price * position_size > 0 else 0

                    trades.append(Trade(
                        entry_time=entry_time,
                        exit_time=time,
                        side=position_side,
                        entry_price=entry_price,
                        exit_price=exit_price,
                        size=position_size,
                        pnl=pnl,
                        pnl_pct=pnl_pct,
                        bars_held=bars_in_trade,
                        exit_reason=exit_reason,
                    ))

                    equity += pnl
                    position_side = None
                    bars_in_trade = 0

            # Check for new signal
            signal = signal_map.get(time)
            if signal is not None:
                if signal.signal_type == SignalType.EXIT and position_side is not None:
                    # Exit current position
                    exit_price = price * (1 - self.slippage_pct if position_side == "long" else 1 + self.slippage_pct)
                    pnl = self._calc_pnl(position_side, entry_price, exit_price, position_size)
                    pnl -= abs(exit_price * position_size * self.commission_pct)
                    pnl_pct = pnl / (entry_price * position_size) * 100 if entry_price * position_size > 0 else 0

                    trades.append(Trade(
                        entry_time=entry_time,
                        exit_time=time,
                        side=position_side,
                        entry_price=entry_price,
                        exit_price=exit_price,
                        size=position_size,
                        pnl=pnl,
                        pnl_pct=pnl_pct,
                        bars_held=bars_in_trade,
                        exit_reason="signal",
                    ))
                    equity += pnl
                    position_side = None
                    bars_in_trade = 0

                elif signal.signal_type in (SignalType.LONG, SignalType.SHORT) and position_side is None:
                    # Enter new position
                    side = "long" if signal.signal_type == SignalType.LONG else "short"

                    # Position sizing: risk 2% of equity, stop at 2x ATR
                    risk_amount = equity * self.risk_per_trade
                    stop_distance = cur_atr * self.stop_loss_atr
                    if stop_distance == 0:
                        stop_distance = price * 0.02

                    position_size = risk_amount / stop_distance
                    position_cost = position_size * price

                    # Don't use more than 95% of equity
                    if position_cost > equity * 0.95:
                        position_size = (equity * 0.95) / price

                    # Apply slippage on entry
                    if side == "long":
                        entry_price = price * (1 + self.slippage_pct)
                        stop_price = entry_price - stop_distance
                        tp_price = entry_price + cur_atr * self.take_profit_atr
                    else:
                        entry_price = price * (1 - self.slippage_pct)
                        stop_price = entry_price + stop_distance
                        tp_price = entry_price - cur_atr * self.take_profit_atr

                    # Commission on entry
                    equity -= abs(entry_price * position_size * self.commission_pct)

                    position_side = side
                    entry_time = time
                    bars_in_trade = 0

                elif signal.signal_type in (SignalType.LONG, SignalType.SHORT) and position_side is not None:
                    # Opposite signal — close and reverse
                    new_side = "long" if signal.signal_type == SignalType.LONG else "short"
                    if new_side != position_side:
                        # Close current
                        exit_price = price * (1 - self.slippage_pct if position_side == "long" else 1 + self.slippage_pct)
                        pnl = self._calc_pnl(position_side, entry_price, exit_price, position_size)
                        pnl -= abs(exit_price * position_size * self.commission_pct)
                        pnl_pct = pnl / (entry_price * position_size) * 100 if entry_price * position_size > 0 else 0

                        trades.append(Trade(
                            entry_time=entry_time,
                            exit_time=time,
                            side=position_side,
                            entry_price=entry_price,
                            exit_price=exit_price,
                            size=position_size,
                            pnl=pnl,
                            pnl_pct=pnl_pct,
                            bars_held=bars_in_trade,
                            exit_reason="signal",
                        ))
                        equity += pnl

                        # Open reverse
                        risk_amount = equity * self.risk_per_trade
                        stop_distance = cur_atr * self.stop_loss_atr
                        if stop_distance == 0:
                            stop_distance = price * 0.02
                        position_size = risk_amount / stop_distance
                        if position_size * price > equity * 0.95:
                            position_size = (equity * 0.95) / price

                        if new_side == "long":
                            entry_price = price * (1 + self.slippage_pct)
                            stop_price = entry_price - stop_distance
                            tp_price = entry_price + cur_atr * self.take_profit_atr
                        else:
                            entry_price = price * (1 - self.slippage_pct)
                            stop_price = entry_price + stop_distance
                            tp_price = entry_price - cur_atr * self.take_profit_atr

                        equity -= abs(entry_price * position_size * self.commission_pct)
                        position_side = new_side
                        entry_time = time
                        bars_in_trade = 0

            equity_curve.append(equity)

        # Close any open position at end of data
        if position_side is not None:
            price = df["close"].iloc[-1]
            exit_price = price * (1 - self.slippage_pct if position_side == "long" else 1 + self.slippage_pct)
            pnl = self._calc_pnl(position_side, entry_price, exit_price, position_size)
            pnl -= abs(exit_price * position_size * self.commission_pct)
            pnl_pct = pnl / (entry_price * position_size) * 100 if entry_price * position_size > 0 else 0
            time = df.index[-1] if isinstance(df.index, pd.DatetimeIndex) else df["time"].iloc[-1]

            trades.append(Trade(
                entry_time=entry_time,
                exit_time=time,
                side=position_side,
                entry_price=entry_price,
                exit_price=exit_price,
                size=position_size,
                pnl=pnl,
                pnl_pct=pnl_pct,
                bars_held=bars_in_trade,
                exit_reason="end_of_data",
            ))
            equity += pnl
            equity_curve[-1] = equity

        # Calculate metrics
        return self._build_result(strategy, symbol, df, equity, trades, equity_curve)

    def _calc_pnl(self, side: str, entry: float, exit: float, size: float) -> float:
        if side == "long":
            return (exit - entry) * size
        else:
            return (entry - exit) * size

    def _build_result(
        self,
        strategy: BaseStrategy,
        symbol: str,
        df: pd.DataFrame,
        final_equity: float,
        trades: list[Trade],
        equity_curve: list[float],
    ) -> BacktestResult:
        start = df.index[0] if isinstance(df.index, pd.DatetimeIndex) else df["time"].iloc[0]
        end = df.index[-1] if isinstance(df.index, pd.DatetimeIndex) else df["time"].iloc[-1]

        total_return = (final_equity - self.initial_capital) / self.initial_capital * 100

        # Annualize
        if isinstance(start, pd.Timestamp) and isinstance(end, pd.Timestamp):
            days = max((end - start).days, 1)
        else:
            days = len(df)
        years = days / 365.25
        annual_return = ((final_equity / self.initial_capital) ** (1 / max(years, 0.01)) - 1) * 100 if years > 0 else 0

        # Trade stats
        wins = [t for t in trades if t.pnl > 0]
        losses = [t for t in trades if t.pnl <= 0]
        win_rate = len(wins) / len(trades) * 100 if trades else 0
        avg_win = np.mean([t.pnl_pct for t in wins]) if wins else 0
        avg_loss = np.mean([t.pnl_pct for t in losses]) if losses else 0
        gross_profit = sum(t.pnl for t in wins) if wins else 0
        gross_loss = abs(sum(t.pnl for t in losses)) if losses else 1
        profit_factor = gross_profit / gross_loss if gross_loss > 0 else 0
        avg_bars = np.mean([t.bars_held for t in trades]) if trades else 0

        # Drawdown
        eq = np.array(equity_curve)
        peak = np.maximum.accumulate(eq)
        dd = (peak - eq) / np.where(peak > 0, peak, 1)
        max_drawdown = float(np.max(dd)) * 100

        # Sharpe ratio (from daily equity returns)
        if len(equity_curve) > 2:
            eq_series = pd.Series(equity_curve)
            daily_returns = eq_series.pct_change().dropna()
            if daily_returns.std() > 0:
                sharpe = (daily_returns.mean() / daily_returns.std()) * math.sqrt(252)
            else:
                sharpe = 0.0

            # Sortino (downside deviation only)
            downside = daily_returns[daily_returns < 0]
            if len(downside) > 0 and downside.std() > 0:
                sortino = (daily_returns.mean() / downside.std()) * math.sqrt(252)
            else:
                sortino = 0.0
        else:
            sharpe = 0.0
            sortino = 0.0

        calmar = abs(annual_return / max_drawdown) if max_drawdown > 0 else 0

        return BacktestResult(
            strategy_name=strategy.meta.name,
            symbol=symbol,
            start_date=start,
            end_date=end,
            initial_capital=self.initial_capital,
            final_equity=final_equity,
            total_return=total_return,
            annual_return=annual_return,
            total_trades=len(trades),
            winning_trades=len(wins),
            losing_trades=len(losses),
            win_rate=win_rate,
            avg_win=avg_win,
            avg_loss=avg_loss,
            profit_factor=profit_factor,
            max_drawdown=max_drawdown,
            sharpe_ratio=sharpe,
            sortino_ratio=sortino,
            calmar_ratio=calmar,
            avg_bars_held=avg_bars,
            trades=trades,
            equity_curve=equity_curve,
            book_references=strategy.meta.books,
        )
