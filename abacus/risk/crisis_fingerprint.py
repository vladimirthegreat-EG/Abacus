"""Crisis fingerprint extraction — phased market behavior signatures.

Extracts ~30-dimensional fingerprints from historical price data around
crisis events. Each fingerprint captures three phases:

  Phase 1: Shock (days 0-5)     — initial dislocation characteristics
  Phase 2: Panic (days 5-20)    — contagion, forced selling, margin calls
  Phase 3: Stabilization (20-60) — bottoming, recovery attempts

Why phasing matters:
  COVID and GFC look similar in Phase 1 (sharp selloff) but diverge in
  Phase 2 (COVID recovered in weeks; GFC ground lower for months).
  Phase-aware comparison detects "which kind of crisis is this?" not
  just "is this a crisis?".
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import date, timedelta

import numpy as np
import pandas as pd
from scipy import stats as scipy_stats

from abacus.risk.crisis_catalog import CrisisEvent

logger = logging.getLogger(__name__)

# Phase boundaries (trading days from crisis start)
SHOCK_END = 5
PANIC_END = 20
STABILIZATION_END = 60


@dataclass
class CrisisFingerprint:
    """Multi-phase fingerprint of a crisis event."""

    event_name: str
    event_start: date

    # Phase 1: Shock (days 0-5) — 9 dimensions
    shock_ret_mean: float = 0.0
    shock_ret_std: float = 0.0
    shock_ret_skew: float = 0.0
    shock_ret_kurtosis: float = 0.0
    shock_ret_min: float = 0.0
    shock_vol_spike: float = 0.0       # vol ratio vs pre-crisis
    shock_vol_persistence: float = 0.0  # autocorrelation of volume
    shock_range_expansion: float = 0.0  # avg (high-low)/close
    shock_gap_count: int = 0            # number of gap opens

    # Phase 2: Panic (days 5-20) — 8 dimensions
    panic_drawdown_depth: float = 0.0   # max drawdown in phase
    panic_drawdown_speed: float = 0.0   # drawdown / days
    panic_failed_bounces: int = 0       # up days followed by new lows
    panic_vol_level: float = 0.0        # avg realized vol
    panic_vol_acceleration: float = 0.0 # vol trend (increasing/decreasing)
    panic_breadth_proxy: float = 0.0    # % up days (poor breadth = low %)
    panic_ret_mean: float = 0.0
    panic_ret_std: float = 0.0

    # Phase 3: Stabilization (days 20-60) — 8 dimensions
    stab_recovery_speed: float = 0.0    # linear slope of cumulative returns
    stab_false_breakouts: int = 0       # up > 1% followed by down > 1%
    stab_vol_decay_rate: float = 0.0    # rate vol returns to normal
    stab_vol_persistence: float = 0.0   # how long elevated vol lasts
    stab_ret_mean: float = 0.0
    stab_ret_std: float = 0.0
    stab_range_norm_rate: float = 0.0   # how fast range normalizes
    stab_consecutive_down_max: int = 0  # max streak of down days

    # Cross-phase: 5 dimensions
    cross_bb_trajectory: float = 0.0    # Bollinger bandwidth change start->end
    cross_adx_trajectory: float = 0.0   # ADX change (trending -> ranging)
    cross_max_consec_down: int = 0      # max consecutive down days overall
    cross_total_drawdown: float = 0.0   # peak-to-trough over full period
    cross_recovery_ratio: float = 0.0   # how much recovered by day 60

    def to_vector(self) -> np.ndarray:
        """Flatten fingerprint to a numeric array for similarity comparison."""
        return np.array([
            # Shock (9)
            self.shock_ret_mean, self.shock_ret_std, self.shock_ret_skew,
            self.shock_ret_kurtosis, self.shock_ret_min, self.shock_vol_spike,
            self.shock_vol_persistence, self.shock_range_expansion, self.shock_gap_count,
            # Panic (8)
            self.panic_drawdown_depth, self.panic_drawdown_speed, self.panic_failed_bounces,
            self.panic_vol_level, self.panic_vol_acceleration, self.panic_breadth_proxy,
            self.panic_ret_mean, self.panic_ret_std,
            # Stabilization (8)
            self.stab_recovery_speed, self.stab_false_breakouts, self.stab_vol_decay_rate,
            self.stab_vol_persistence, self.stab_ret_mean, self.stab_ret_std,
            self.stab_range_norm_rate, self.stab_consecutive_down_max,
            # Cross-phase (5)
            self.cross_bb_trajectory, self.cross_adx_trajectory,
            self.cross_max_consec_down, self.cross_total_drawdown,
            self.cross_recovery_ratio,
        ], dtype=float)

    def shock_vector(self) -> np.ndarray:
        """Phase 1 sub-vector (9 dimensions)."""
        return self.to_vector()[:9]

    def panic_vector(self) -> np.ndarray:
        """Phase 2 sub-vector (8 dimensions)."""
        return self.to_vector()[9:17]

    def stabilization_vector(self) -> np.ndarray:
        """Phase 3 sub-vector (8 dimensions)."""
        return self.to_vector()[17:25]

    def cross_vector(self) -> np.ndarray:
        """Cross-phase sub-vector (5 dimensions)."""
        return self.to_vector()[25:]


def extract_fingerprint(
    event: CrisisEvent,
    df: pd.DataFrame,
    pre_crisis_days: int = 20,
) -> CrisisFingerprint:
    """Extract a phased fingerprint from OHLCV data around a crisis event.

    Args:
        event: The crisis event definition.
        df: OHLCV DataFrame with DatetimeIndex and columns: open, high, low, close, volume.
        pre_crisis_days: Days before crisis to use as baseline (for vol ratios, etc.).

    Returns:
        CrisisFingerprint with all phases computed.
    """
    fp = CrisisFingerprint(event_name=event.name, event_start=event.start)

    # Locate crisis start in the DataFrame
    start_ts = pd.Timestamp(event.start)
    if df.index.tz is not None:
        start_ts = start_ts.tz_localize(df.index.tz)

    # Find nearest trading day at or after crisis start
    mask = df.index >= start_ts
    if not mask.any():
        logger.warning("No data after %s for %s", event.start, event.name)
        return fp

    start_idx = df.index.get_loc(df.index[mask][0])
    if isinstance(start_idx, slice):
        start_idx = start_idx.start

    close = df["close"].values.astype(float)
    high = df["high"].values.astype(float)
    low = df["low"].values.astype(float)
    opens = df["open"].values.astype(float)
    volume = df["volume"].values.astype(float)

    # Pre-crisis baseline
    pre_start = max(0, start_idx - pre_crisis_days)
    pre_close = close[pre_start:start_idx]
    pre_volume = volume[pre_start:start_idx]
    pre_ret = np.diff(pre_close) / pre_close[:-1] if len(pre_close) > 1 else np.array([0.0])
    pre_vol = np.std(pre_ret) if len(pre_ret) > 1 else 0.01
    pre_vol_avg = np.mean(pre_volume) if len(pre_volume) > 0 else 1.0

    # Phase boundaries
    shock_end = min(start_idx + SHOCK_END, len(close))
    panic_end = min(start_idx + PANIC_END, len(close))
    stab_end = min(start_idx + STABILIZATION_END, len(close))

    # ── Phase 1: Shock (days 0-5) ──────────────────────
    shock_close = close[start_idx:shock_end]
    shock_ret = np.diff(shock_close) / shock_close[:-1] if len(shock_close) > 1 else np.array([0.0])

    if len(shock_ret) > 0:
        fp.shock_ret_mean = float(np.mean(shock_ret))
        fp.shock_ret_std = float(np.std(shock_ret)) if len(shock_ret) > 1 else 0.0
        fp.shock_ret_skew = float(scipy_stats.skew(shock_ret)) if len(shock_ret) >= 3 else 0.0
        fp.shock_ret_kurtosis = float(scipy_stats.kurtosis(shock_ret)) if len(shock_ret) >= 4 else 0.0
        fp.shock_ret_min = float(np.min(shock_ret))

    shock_vol = volume[start_idx:shock_end]
    if len(shock_vol) > 0 and pre_vol_avg > 0:
        fp.shock_vol_spike = float(np.mean(shock_vol) / pre_vol_avg)
    if len(shock_vol) > 1:
        fp.shock_vol_persistence = float(np.corrcoef(shock_vol[:-1], shock_vol[1:])[0, 1]) if len(shock_vol) > 2 else 0.0

    shock_high = high[start_idx:shock_end]
    shock_low = low[start_idx:shock_end]
    if len(shock_high) > 0:
        ranges = (shock_high - shock_low) / shock_close[:len(shock_high)]
        fp.shock_range_expansion = float(np.mean(ranges))

    shock_opens = opens[start_idx:shock_end]
    if len(shock_opens) > 1 and len(shock_close) > 1:
        gaps = np.abs(shock_opens[1:] - shock_close[:len(shock_opens) - 1]) / shock_close[:len(shock_opens) - 1]
        fp.shock_gap_count = int(np.sum(gaps > 0.005))  # >0.5% gap

    # ── Phase 2: Panic (days 5-20) ──────────────────────
    panic_close = close[shock_end:panic_end] if shock_end < len(close) else np.array([])
    panic_ret = np.diff(panic_close) / panic_close[:-1] if len(panic_close) > 1 else np.array([0.0])

    if len(panic_ret) > 0:
        fp.panic_ret_mean = float(np.mean(panic_ret))
        fp.panic_ret_std = float(np.std(panic_ret)) if len(panic_ret) > 1 else 0.0

        # Drawdown within panic phase
        cumret = np.cumprod(1 + panic_ret)
        running_max = np.maximum.accumulate(cumret)
        drawdowns = cumret / running_max - 1
        fp.panic_drawdown_depth = float(np.min(drawdowns))
        fp.panic_drawdown_speed = fp.panic_drawdown_depth / max(len(panic_ret), 1)

        # Failed bounces: up day followed by lower close
        up_days = panic_ret > 0
        next_lower = np.zeros_like(up_days)
        for j in range(len(up_days) - 1):
            if up_days[j] and panic_ret[j + 1] < 0:
                next_lower[j] = True
        fp.panic_failed_bounces = int(np.sum(next_lower))

        # Volatility
        fp.panic_vol_level = float(np.std(panic_ret) * np.sqrt(252))
        if len(panic_ret) >= 6:
            first_half = np.std(panic_ret[:len(panic_ret) // 2])
            second_half = np.std(panic_ret[len(panic_ret) // 2:])
            fp.panic_vol_acceleration = float(second_half - first_half)

        # Breadth proxy: % of up days
        fp.panic_breadth_proxy = float(np.mean(panic_ret > 0))

    # ── Phase 3: Stabilization (days 20-60) ─────────────
    stab_close = close[panic_end:stab_end] if panic_end < len(close) else np.array([])
    stab_ret = np.diff(stab_close) / stab_close[:-1] if len(stab_close) > 1 else np.array([0.0])

    if len(stab_ret) > 0:
        fp.stab_ret_mean = float(np.mean(stab_ret))
        fp.stab_ret_std = float(np.std(stab_ret)) if len(stab_ret) > 1 else 0.0

        # Recovery speed: slope of cumulative returns
        cumret = np.cumsum(stab_ret)
        x = np.arange(len(cumret))
        if len(x) >= 2:
            slope, _, _, _, _ = scipy_stats.linregress(x, cumret)
            fp.stab_recovery_speed = float(slope)

        # False breakouts: >1% up followed by >1% down
        false_breakouts = 0
        for j in range(len(stab_ret) - 1):
            if stab_ret[j] > 0.01 and stab_ret[j + 1] < -0.01:
                false_breakouts += 1
        fp.stab_false_breakouts = false_breakouts

        # Vol decay rate
        if len(stab_ret) >= 10:
            vol_windows = [np.std(stab_ret[max(0, k - 5):k]) for k in range(5, len(stab_ret))]
            if len(vol_windows) >= 2:
                x_vol = np.arange(len(vol_windows))
                slope_vol, _, _, _, _ = scipy_stats.linregress(x_vol, vol_windows)
                fp.stab_vol_decay_rate = float(slope_vol)
                fp.stab_vol_persistence = float(np.mean(vol_windows))

        # Range normalization rate
        stab_high = high[panic_end:stab_end] if panic_end < len(high) else np.array([])
        stab_low = low[panic_end:stab_end] if panic_end < len(low) else np.array([])
        if len(stab_high) > 0 and len(stab_close) > 0:
            ranges = (stab_high - stab_low) / stab_close[:len(stab_high)]
            if len(ranges) >= 2:
                x_r = np.arange(len(ranges))
                slope_r, _, _, _, _ = scipy_stats.linregress(x_r, ranges)
                fp.stab_range_norm_rate = float(slope_r)

        # Max consecutive down days
        max_consec = 0
        current = 0
        for r in stab_ret:
            if r < 0:
                current += 1
                max_consec = max(max_consec, current)
            else:
                current = 0
        fp.stab_consecutive_down_max = max_consec

    # ── Cross-phase Features ────────────────────────────
    full_close = close[start_idx:stab_end]
    full_ret = np.diff(full_close) / full_close[:-1] if len(full_close) > 1 else np.array([0.0])

    if len(full_ret) > 0:
        # Total drawdown
        cumret = np.cumprod(1 + full_ret)
        running_max = np.maximum.accumulate(cumret)
        drawdowns = cumret / running_max - 1
        fp.cross_total_drawdown = float(np.min(drawdowns))

        # Recovery ratio: how much recovered by end of stabilization
        if fp.cross_total_drawdown < 0:
            trough_idx = np.argmin(drawdowns)
            if trough_idx < len(cumret) - 1:
                recovery = cumret[-1] / cumret[trough_idx] - 1
                fp.cross_recovery_ratio = float(recovery / abs(fp.cross_total_drawdown))

        # Max consecutive down days overall
        max_consec = 0
        current = 0
        for r in full_ret:
            if r < 0:
                current += 1
                max_consec = max(max_consec, current)
            else:
                current = 0
        fp.cross_max_consec_down = max_consec

        # Bollinger bandwidth trajectory: comparing first 5 days vs last 5 days
        if len(full_close) > 20:
            early_std = np.std(full_close[:10])
            early_mean = np.mean(full_close[:10])
            late_std = np.std(full_close[-10:])
            late_mean = np.mean(full_close[-10:])
            early_bw = early_std / early_mean if early_mean > 0 else 0
            late_bw = late_std / late_mean if late_mean > 0 else 0
            fp.cross_bb_trajectory = float(late_bw - early_bw)

        # ADX trajectory proxy: trend strength change
        if len(full_ret) > 20:
            early_trend = np.abs(np.mean(full_ret[:10]))
            late_trend = np.abs(np.mean(full_ret[-10:]))
            fp.cross_adx_trajectory = float(late_trend - early_trend)

    logger.debug("Fingerprint extracted for %s: %d dimensions", event.name, len(fp.to_vector()))
    return fp


def build_fingerprint_library(
    events: dict[str, CrisisEvent],
    df: pd.DataFrame,
) -> dict[str, CrisisFingerprint]:
    """Extract fingerprints for all crisis events that fall within the data range.

    Args:
        events: Crisis catalog dictionary.
        df: OHLCV DataFrame spanning the relevant history.

    Returns:
        Dict mapping event key to extracted fingerprint.
    """
    library = {}
    data_start = df.index[0].date() if hasattr(df.index[0], 'date') else df.index[0]
    data_end = df.index[-1].date() if hasattr(df.index[-1], 'date') else df.index[-1]

    for key, event in events.items():
        if event.start < data_start or event.start > data_end:
            logger.debug("Skipping %s — outside data range (%s to %s)", event.name, data_start, data_end)
            continue

        fp = extract_fingerprint(event, df)
        library[key] = fp
        logger.info("Extracted fingerprint for %s (drawdown=%.1f%%)",
                    event.name, fp.cross_total_drawdown * 100)

    logger.info("Built fingerprint library: %d events", len(library))
    return library
