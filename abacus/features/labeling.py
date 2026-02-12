"""Labeling methods from de Prado's "Advances in Financial Machine Learning".

Triple-barrier method, meta-labeling, and fractional differentiation —
the foundation of ML-driven trading strategies.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def triple_barrier_labels(
    close: pd.Series,
    events: pd.Series,
    pt_sl: tuple[float, float] = (1.0, 1.0),
    min_ret: float = 0.0,
    num_days: int = 10,
    volatility: pd.Series | None = None,
) -> pd.DataFrame:
    """Triple-barrier labeling (de Prado Ch. 3).

    For each event, sets three barriers:
      - Upper (profit-taking): entry + pt * daily_vol
      - Lower (stop-loss):     entry - sl * daily_vol
      - Vertical (time):       entry + num_days

    Args:
        close: Price series.
        events: Boolean series — True where we sample.
        pt_sl: (profit-take multiplier, stop-loss multiplier). Use 0 to disable.
        min_ret: Minimum return threshold for labeling.
        num_days: Vertical barrier in bars.
        volatility: Daily volatility series. If None, uses rolling 20-bar std of returns.

    Returns:
        DataFrame with columns: t1 (barrier hit time), ret (return), label (-1, 0, 1),
        barrier (which barrier was hit: 'pt', 'sl', 'vb').
    """
    if volatility is None:
        volatility = close.pct_change().rolling(20).std()

    event_idx = events[events].index
    results = []

    for t0 in event_idx:
        loc = close.index.get_loc(t0)
        horizon = min(loc + num_days, len(close) - 1)
        path = close.iloc[loc:horizon + 1]
        entry_price = close.iloc[loc]

        if entry_price == 0 or pd.isna(entry_price):
            continue

        vol = volatility.iloc[loc] if not pd.isna(volatility.iloc[loc]) else 0.01
        upper = entry_price * (1 + pt_sl[0] * vol) if pt_sl[0] > 0 else np.inf
        lower = entry_price * (1 - pt_sl[1] * vol) if pt_sl[1] > 0 else -np.inf

        # Find first barrier touch
        barrier_type = "vb"  # default: vertical barrier
        exit_time = path.index[-1]
        exit_price = path.iloc[-1]

        for j in range(1, len(path)):
            if path.iloc[j] >= upper:
                barrier_type = "pt"
                exit_time = path.index[j]
                exit_price = path.iloc[j]
                break
            elif path.iloc[j] <= lower:
                barrier_type = "sl"
                exit_time = path.index[j]
                exit_price = path.iloc[j]
                break

        ret = (exit_price - entry_price) / entry_price
        if abs(ret) < min_ret:
            label = 0
        elif ret > 0:
            label = 1
        else:
            label = -1

        results.append({
            "t0": t0,
            "t1": exit_time,
            "ret": ret,
            "label": label,
            "barrier": barrier_type,
        })

    if not results:
        return pd.DataFrame(columns=["t0", "t1", "ret", "label", "barrier"])

    return pd.DataFrame(results).set_index("t0")


def meta_labels(
    primary_signal: pd.Series,
    close: pd.Series,
    num_days: int = 10,
    volatility: pd.Series | None = None,
) -> pd.Series:
    """Meta-labeling (de Prado Ch. 3).

    Given a primary model's directional predictions (1 = long, -1 = short),
    determine whether to take the bet (1) or not (0).

    This is the "size your bet" layer — the primary model says direction,
    the meta model says whether the signal is worth acting on.
    """
    if volatility is None:
        volatility = close.pct_change().rolling(20).std()

    labels = pd.Series(0, index=primary_signal.index)

    for idx in primary_signal.index:
        if primary_signal[idx] == 0:
            continue

        loc = close.index.get_loc(idx)
        horizon = min(loc + num_days, len(close) - 1)
        entry = close.iloc[loc]
        exit_price = close.iloc[horizon]

        if entry == 0:
            continue

        ret = (exit_price - entry) / entry

        # If primary said long and price went up, or short and price went down
        if (primary_signal[idx] > 0 and ret > 0) or (primary_signal[idx] < 0 and ret < 0):
            labels[idx] = 1  # correct prediction — take the bet

    return labels


def fixed_time_horizon_labels(
    close: pd.Series,
    horizon: int = 1,
    threshold: float = 0.0,
) -> pd.Series:
    """Simple fixed-horizon return labels.

    Label based on forward return over `horizon` bars.
    Returns 1 (up), -1 (down), 0 (within threshold).
    """
    fwd_ret = close.pct_change(horizon).shift(-horizon)

    labels = pd.Series(0, index=close.index, dtype=int)
    labels[fwd_ret > threshold] = 1
    labels[fwd_ret < -threshold] = -1

    return labels


def fractional_diff(series: pd.Series, d: float = 0.5,
                    threshold: float = 1e-5) -> pd.Series:
    """Fractionally differentiated series (de Prado Ch. 5).

    Preserves memory (stationarity) while keeping as much information
    as possible from the original series. d=1.0 is standard diff,
    d=0.0 is the original series.

    This is critical for ML features — standard differencing loses
    too much information, while raw prices are non-stationary.
    """
    # Compute weights
    weights = [1.0]
    k = 1
    while True:
        w = -weights[-1] * (d - k + 1) / k
        if abs(w) < threshold:
            break
        weights.append(w)
        k += 1

    weights = np.array(weights[::-1])
    width = len(weights)

    result = pd.Series(np.nan, index=series.index)
    values = series.values

    for i in range(width - 1, len(values)):
        result.iloc[i] = np.dot(weights, values[i - width + 1:i + 1])

    return result


def get_daily_volatility(close: pd.Series, span: int = 20) -> pd.Series:
    """Exponentially weighted daily volatility estimate.

    Used as the scaling factor for triple-barrier thresholds.
    """
    returns = close.pct_change()
    return returns.ewm(span=span).std()
