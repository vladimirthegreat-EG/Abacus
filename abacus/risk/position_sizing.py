"""Position sizing methods from Vince's "Mathematics of Money Management".

Implements optimal f, Kelly criterion, and fixed fractional sizing —
the mathematical framework for determining how much capital to risk per trade.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import numpy as np


@dataclass
class SizingResult:
    """Position sizing recommendation."""
    method: str
    fraction: float         # fraction of capital to risk (0-1)
    position_size: float    # dollar amount or units
    risk_per_trade: float   # dollar risk
    metadata: dict


def optimal_f(trade_returns: list[float], resolution: float = 0.001) -> tuple[float, float]:
    """Find optimal f via brute-force search (Vince).

    Optimal f maximizes the geometric growth rate of capital.
    It is the Kelly-optimal fraction for the actual distribution of trade returns.

    Args:
        trade_returns: List of trade P&L values (dollars, not percentages).
        resolution: Step size for the search grid.

    Returns:
        (optimal_f_value, terminal_wealth_relative)
    """
    if not trade_returns or len(trade_returns) < 2:
        return 0.0, 1.0

    biggest_loss = abs(min(trade_returns))
    if biggest_loss == 0:
        return 0.0, 1.0

    best_f = 0.0
    best_twr = 0.0

    f = resolution
    while f <= 1.0:
        twr = 1.0
        for ret in trade_returns:
            hpr = 1.0 + f * (-ret / biggest_loss)
            if hpr <= 0:
                twr = 0.0
                break
            twr *= hpr

        if twr > best_twr:
            best_twr = twr
            best_f = f

        f += resolution

    return best_f, best_twr


def kelly_criterion(win_rate: float, avg_win: float, avg_loss: float) -> float:
    """Kelly criterion for two-outcome bets.

    f* = (bp - q) / b where:
      b = avg_win / avg_loss (win/loss ratio)
      p = win probability
      q = 1 - p

    From Vince, referencing Kelly (1956).
    """
    if avg_loss == 0 or win_rate <= 0 or win_rate >= 1:
        return 0.0

    b = avg_win / avg_loss
    p = win_rate
    q = 1 - p
    kelly = (b * p - q) / b
    return max(0.0, kelly)


def half_kelly(win_rate: float, avg_win: float, avg_loss: float) -> float:
    """Conservative half-Kelly sizing.

    Half Kelly provides ~75% of the growth rate with significantly
    less variance — the standard practitioner compromise.
    """
    return kelly_criterion(win_rate, avg_win, avg_loss) / 2.0


def fixed_fractional(
    account_equity: float,
    risk_pct: float,
    entry_price: float,
    stop_price: float,
) -> SizingResult:
    """Fixed fractional position sizing.

    Risk a fixed percentage of equity on each trade.
    Position size = (equity * risk%) / (entry - stop).
    """
    risk_dollars = account_equity * (risk_pct / 100.0)
    price_risk = abs(entry_price - stop_price)

    if price_risk == 0:
        units = 0.0
    else:
        units = risk_dollars / price_risk

    return SizingResult(
        method="fixed_fractional",
        fraction=risk_pct / 100.0,
        position_size=units,
        risk_per_trade=risk_dollars,
        metadata={"entry": entry_price, "stop": stop_price, "price_risk": price_risk},
    )


def atr_sizing(
    account_equity: float,
    risk_pct: float,
    entry_price: float,
    atr_value: float,
    atr_multiplier: float = 2.0,
) -> SizingResult:
    """ATR-based position sizing.

    Stop distance = ATR * multiplier. Position sized to risk a fixed
    fraction of equity at that stop distance.
    """
    risk_dollars = account_equity * (risk_pct / 100.0)
    stop_distance = atr_value * atr_multiplier

    if stop_distance == 0:
        units = 0.0
    else:
        units = risk_dollars / stop_distance

    return SizingResult(
        method="atr_sizing",
        fraction=risk_pct / 100.0,
        position_size=units,
        risk_per_trade=risk_dollars,
        metadata={"atr": atr_value, "multiplier": atr_multiplier,
                  "stop_distance": stop_distance},
    )


def volatility_targeting(
    account_equity: float,
    target_vol: float,
    current_vol: float,
    entry_price: float,
) -> SizingResult:
    """Volatility-targeting position sizing.

    From risk management literature (Bodie, de Prado):
    Scale position inversely with volatility to maintain
    constant portfolio risk regardless of market regime.

    position_value = equity * (target_vol / current_vol)
    """
    if current_vol == 0 or entry_price == 0:
        return SizingResult("vol_target", 0, 0, 0, {})

    scale = target_vol / current_vol
    position_value = account_equity * scale
    units = position_value / entry_price

    return SizingResult(
        method="vol_target",
        fraction=scale,
        position_size=units,
        risk_per_trade=account_equity * target_vol,
        metadata={"target_vol": target_vol, "current_vol": current_vol, "scale": scale},
    )


def drawdown_probability(
    trade_returns: list[float],
    drawdown_level: float = 0.20,
    num_simulations: int = 5000,
    trade_horizon: int = 100,
) -> float:
    """Monte Carlo drawdown probability estimation (Vince).

    Simulates `num_simulations` equity paths of `trade_horizon` trades,
    sampling from actual trade returns. Returns probability of experiencing
    a drawdown >= drawdown_level.
    """
    if not trade_returns or len(trade_returns) < 2:
        return 0.0

    returns = np.array(trade_returns)
    hit_count = 0

    for _ in range(num_simulations):
        sampled = np.random.choice(returns, size=trade_horizon, replace=True)
        equity = np.cumprod(1 + sampled / 100.0)  # assume % returns
        peak = np.maximum.accumulate(equity)
        dd = (peak - equity) / peak
        if np.max(dd) >= drawdown_level:
            hit_count += 1

    return hit_count / num_simulations
