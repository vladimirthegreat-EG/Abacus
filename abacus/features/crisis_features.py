"""Crisis detection feature engineering — Group 7 features for ML pipeline.

Computes 4 features per bar by comparing recent market behavior to
historical crisis fingerprints. Uses a rolling window approach:
  1. Extract a "live" fingerprint from the last 60 bars
  2. Compare against the crisis fingerprint library
  3. Output: max similarity, risk multiplier, best phase, momentum

These features help the model learn "is this starting to look like
a historical crisis?" and adjust accordingly.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# Minimum bars needed before we can extract a fingerprint
MIN_WINDOW = 20


def compute_crisis_features(
    df: pd.DataFrame,
    profiles_path: str | Path = "data/crisis_profiles.json",
    window: int = 60,
) -> pd.DataFrame:
    """Compute crisis detection features for each bar.

    Args:
        df: OHLCV DataFrame with DatetimeIndex.
        profiles_path: Path to crisis_profiles.json from build_crisis_profiles.py.
        window: Rolling window size for live fingerprint extraction.

    Returns:
        DataFrame with 4 crisis features, indexed like df.
    """
    features = pd.DataFrame(index=df.index)
    feature_cols = ["crisis_max_sim", "crisis_risk_multiplier", "crisis_best_phase", "crisis_sim_momentum"]

    # Load crisis profiles
    profiles_path = Path(profiles_path)
    if not profiles_path.exists():
        logger.warning("Crisis profiles not found at %s — returning NaN features", profiles_path)
        for col in feature_cols:
            features[col] = np.nan
        return features

    with open(profiles_path) as f:
        profiles = json.load(f)

    # Load z-score stats
    z_path = profiles_path.parent / "crisis_z_stats.json"
    z_mean = None
    z_std = None
    if z_path.exists():
        with open(z_path) as f:
            z_stats = json.load(f)
            z_mean = np.array(z_stats["mean"])
            z_std = np.array(z_stats["std"])
            z_std[z_std == 0] = 1.0

    # Extract reference vectors from profiles
    ref_vectors = {}
    for key, profile in profiles.items():
        ref_vectors[key] = {
            "name": profile["event_name"],
            "vector": np.array(profile["vector"]),
            "shock": np.array(profile["shock_vector"]),
            "panic": np.array(profile["panic_vector"]),
            "stab": np.array(profile["stabilization_vector"]),
        }

    close = df["close"].values.astype(float)
    high = df["high"].values.astype(float)
    low = df["low"].values.astype(float)
    opens = df["open"].values.astype(float)
    volume = df["volume"].values.astype(float)

    results = []
    prev_max_sim = 0.0

    for i in range(len(df)):
        if i < MIN_WINDOW:
            results.append([np.nan, np.nan, np.nan, np.nan])
            continue

        # Extract a simple live fingerprint from recent bars
        start = max(0, i - window)
        w_close = close[start:i + 1]
        w_high = high[start:i + 1]
        w_low = low[start:i + 1]
        w_opens = opens[start:i + 1]
        w_volume = volume[start:i + 1]

        live_vec = _extract_live_vector(w_close, w_high, w_low, w_opens, w_volume)

        if live_vec is None:
            results.append([np.nan, np.nan, np.nan, np.nan])
            continue

        # Z-score the live vector
        if z_mean is not None:
            live_z = (live_vec - z_mean[:len(live_vec)]) / z_std[:len(live_vec)]
        else:
            live_z = live_vec

        # Compare against all reference fingerprints
        max_sim = 0.0
        best_phase = 0.0
        for key, ref in ref_vectors.items():
            ref_z = (ref["vector"] - z_mean) / z_std if z_mean is not None else ref["vector"]

            # Phase-weighted similarity
            shock_sim = _cosine_sim(live_z[:9], ref_z[:9])
            panic_sim = _cosine_sim(live_z[9:17], ref_z[9:17])
            stab_sim = _cosine_sim(live_z[17:25], ref_z[17:25])

            overall = 0.40 * shock_sim + 0.35 * panic_sim + 0.25 * stab_sim

            if overall > max_sim:
                max_sim = overall
                phase_sims = {"shock": shock_sim, "panic": panic_sim, "stabilization": stab_sim}
                best = max(phase_sims, key=phase_sims.get)
                best_phase = {"shock": 1.0, "panic": 2.0, "stabilization": 3.0}.get(best, 0.0)

        # Risk multiplier
        if max_sim > 0.85:
            multiplier = 0.10
        elif max_sim > 0.80:
            multiplier = 0.25
        elif max_sim > 0.70:
            multiplier = 0.50
        elif max_sim > 0.55:
            multiplier = 0.75
        else:
            multiplier = 1.00

        # Stabilization relaxation
        if best_phase == 3.0 and multiplier < 1.0:
            multiplier = min(1.0, multiplier + (1.0 - multiplier) * 0.5)

        momentum = max_sim - prev_max_sim
        prev_max_sim = max_sim

        results.append([max_sim, multiplier, best_phase, momentum])

    feat_df = pd.DataFrame(results, index=df.index, columns=feature_cols)
    non_nan = feat_df["crisis_max_sim"].notna().sum()
    logger.info("Computed crisis features for %d/%d bars (avg sim=%.3f)",
                non_nan, len(df), feat_df["crisis_max_sim"].mean())
    return feat_df


def _extract_live_vector(
    close: np.ndarray,
    high: np.ndarray,
    low: np.ndarray,
    opens: np.ndarray,
    volume: np.ndarray,
) -> Optional[np.ndarray]:
    """Extract a simplified fingerprint vector from a price window.

    Maps the window to the same 30-dimensional space as CrisisFingerprint.
    Uses the last ~5 bars as "shock", middle as "panic", full window as context.
    """
    from scipy import stats as scipy_stats

    if len(close) < MIN_WINDOW:
        return None

    ret = np.diff(close) / close[:-1]
    n = len(ret)

    # Split window into phases (proportional to crisis phases)
    shock_n = min(5, n)
    panic_n = min(15, n - shock_n)
    stab_n = n - shock_n - panic_n

    shock_ret = ret[-shock_n:] if shock_n > 0 else np.array([0.0])
    panic_ret = ret[-(shock_n + panic_n):-shock_n] if panic_n > 0 else np.array([0.0])
    stab_ret = ret[:stab_n] if stab_n > 0 else np.array([0.0])

    # Pre-crisis baseline (first 10 bars)
    pre_n = min(10, n)
    pre_ret = ret[:pre_n]
    pre_vol = np.std(pre_ret) if len(pre_ret) > 1 else 0.01
    pre_vol_avg = np.mean(volume[:pre_n]) if len(volume) > pre_n else np.mean(volume)

    # ── Shock features (9) ────────────────────
    s_mean = float(np.mean(shock_ret))
    s_std = float(np.std(shock_ret)) if len(shock_ret) > 1 else 0.0
    s_skew = float(scipy_stats.skew(shock_ret)) if len(shock_ret) >= 3 else 0.0
    s_kurt = float(scipy_stats.kurtosis(shock_ret)) if len(shock_ret) >= 4 else 0.0
    s_min = float(np.min(shock_ret))
    s_vol_spike = float(np.mean(volume[-shock_n:]) / pre_vol_avg) if pre_vol_avg > 0 else 1.0
    s_vol_persist = 0.0
    shock_vol = volume[-shock_n:]
    if len(shock_vol) > 2:
        try:
            s_vol_persist = float(np.corrcoef(shock_vol[:-1], shock_vol[1:])[0, 1])
        except:
            pass
    s_range = float(np.mean((high[-shock_n:] - low[-shock_n:]) / close[-shock_n:]))
    s_gaps = 0
    if shock_n > 1:
        gaps = np.abs(opens[-shock_n + 1:] - close[-shock_n:-1]) / close[-shock_n:-1]
        s_gaps = int(np.sum(gaps > 0.005))

    # ── Panic features (8) ────────────────────
    p_mean = float(np.mean(panic_ret))
    p_std = float(np.std(panic_ret)) if len(panic_ret) > 1 else 0.0
    cumret = np.cumprod(1 + panic_ret) if len(panic_ret) > 0 else np.array([1.0])
    running_max = np.maximum.accumulate(cumret)
    dd = cumret / running_max - 1
    p_dd_depth = float(np.min(dd))
    p_dd_speed = p_dd_depth / max(len(panic_ret), 1)
    p_failed = 0
    for j in range(len(panic_ret) - 1):
        if panic_ret[j] > 0 and panic_ret[j + 1] < 0:
            p_failed += 1
    p_vol = float(np.std(panic_ret) * np.sqrt(252)) if len(panic_ret) > 1 else 0.0
    p_vol_accel = 0.0
    if len(panic_ret) >= 6:
        p_vol_accel = float(np.std(panic_ret[len(panic_ret) // 2:]) - np.std(panic_ret[:len(panic_ret) // 2]))
    p_breadth = float(np.mean(panic_ret > 0)) if len(panic_ret) > 0 else 0.5

    # ── Stabilization features (8) ────────────
    st_mean = float(np.mean(stab_ret))
    st_std = float(np.std(stab_ret)) if len(stab_ret) > 1 else 0.0
    st_recovery = 0.0
    if len(stab_ret) >= 2:
        cumret_s = np.cumsum(stab_ret)
        x = np.arange(len(cumret_s))
        slope, _, _, _, _ = scipy_stats.linregress(x, cumret_s)
        st_recovery = float(slope)
    st_false = 0
    for j in range(len(stab_ret) - 1):
        if stab_ret[j] > 0.01 and stab_ret[j + 1] < -0.01:
            st_false += 1
    st_vol_decay = 0.0
    st_vol_persist = 0.0
    if len(stab_ret) >= 10:
        vol_w = [np.std(stab_ret[max(0, k - 5):k]) for k in range(5, len(stab_ret))]
        if len(vol_w) >= 2:
            x_v = np.arange(len(vol_w))
            slope_v, _, _, _, _ = scipy_stats.linregress(x_v, vol_w)
            st_vol_decay = float(slope_v)
            st_vol_persist = float(np.mean(vol_w))
    st_range_norm = 0.0
    if stab_n > 2:
        stab_ranges = (high[:stab_n] - low[:stab_n]) / close[:stab_n]
        if len(stab_ranges) >= 2:
            x_r = np.arange(len(stab_ranges))
            slope_r, _, _, _, _ = scipy_stats.linregress(x_r, stab_ranges)
            st_range_norm = float(slope_r)
    st_consec = 0
    cur = 0
    for r in stab_ret:
        if r < 0:
            cur += 1
            st_consec = max(st_consec, cur)
        else:
            cur = 0

    # ── Cross-phase features (5) ──────────────
    full_cumret = np.cumprod(1 + ret)
    full_max = np.maximum.accumulate(full_cumret)
    full_dd = full_cumret / full_max - 1
    cross_dd = float(np.min(full_dd))
    trough = np.argmin(full_dd)
    cross_recovery = 0.0
    if trough < len(full_cumret) - 1 and cross_dd < 0:
        cross_recovery = float((full_cumret[-1] / full_cumret[trough] - 1) / abs(cross_dd))
    cross_consec = 0
    cur = 0
    for r in ret:
        if r < 0:
            cur += 1
            cross_consec = max(cross_consec, cur)
        else:
            cur = 0
    cross_bb = 0.0
    if len(close) > 20:
        early_bw = np.std(close[:10]) / np.mean(close[:10]) if np.mean(close[:10]) > 0 else 0
        late_bw = np.std(close[-10:]) / np.mean(close[-10:]) if np.mean(close[-10:]) > 0 else 0
        cross_bb = float(late_bw - early_bw)
    cross_adx = 0.0
    if n > 20:
        cross_adx = float(np.abs(np.mean(ret[-10:])) - np.abs(np.mean(ret[:10])))

    return np.array([
        # Shock (9)
        s_mean, s_std, s_skew, s_kurt, s_min, s_vol_spike, s_vol_persist, s_range, s_gaps,
        # Panic (8)
        p_dd_depth, p_dd_speed, p_failed, p_vol, p_vol_accel, p_breadth, p_mean, p_std,
        # Stabilization (8)
        st_recovery, st_false, st_vol_decay, st_vol_persist, st_mean, st_std, st_range_norm, st_consec,
        # Cross (5)
        cross_bb, cross_adx, cross_consec, cross_dd, cross_recovery,
    ], dtype=float)


def _cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine similarity, handling zero vectors."""
    norm_a = np.linalg.norm(a)
    norm_b = np.linalg.norm(b)
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return float(np.dot(a, b) / (norm_a * norm_b))
