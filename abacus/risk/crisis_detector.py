"""Real-time crisis detection via phased fingerprint similarity.

Compares current market conditions to historical crisis fingerprints
using cosine similarity with phase weighting and temporal decay.

Architecture:
  1. Rolling window extracts a "live fingerprint" from recent bars
  2. Compare against library of historical crisis fingerprints
  3. Phase-weighted similarity: shock=0.4, panic=0.35, stabilization=0.25
  4. Temporal decay: similarity fades over time (half-life ~14 days)
  5. Risk multiplier maps similarity to position sizing adjustment

Risk multiplier tiers:
  sim > 0.85 -> 0.10x (circuit breaker — near full stop)
  sim > 0.80 -> 0.25x (extreme caution)
  sim > 0.70 -> 0.50x (significant reduction)
  sim > 0.55 -> 0.75x (moderate reduction)
  sim <= 0.55 -> 1.00x (normal)

If best matching phase is "stabilization" -> relax multiplier by 50%
(crisis is winding down, not ramping up).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import date

import numpy as np
from scipy.spatial.distance import cosine as cosine_distance

from abacus.risk.crisis_fingerprint import (
    CrisisFingerprint,
    SHOCK_END,
    PANIC_END,
    STABILIZATION_END,
)

logger = logging.getLogger(__name__)

# Phase weights for overall similarity
PHASE_WEIGHTS = {
    "shock": 0.40,
    "panic": 0.35,
    "stabilization": 0.25,
}

# Temporal decay parameter: effective_sim = raw_sim * exp(-decay * days_since_peak)
TEMPORAL_DECAY_RATE = 0.05  # half-life ~14 days (ln(2)/0.05 ≈ 13.9)


@dataclass
class CrisisMatch:
    """Result of comparing current conditions to a historical crisis."""

    event_name: str
    overall_similarity: float     # phase-weighted cosine similarity [0, 1]
    shock_similarity: float
    panic_similarity: float
    stabilization_similarity: float
    best_matching_phase: str      # which phase current conditions most resemble
    confidence: float             # how confident we are in the match
    days_since_detection: int = 0  # for temporal decay


class CrisisDetector:
    """Detect crisis-like conditions by comparing to historical fingerprints.

    Usage:
        detector = CrisisDetector(fingerprint_library)
        matches = detector.check(current_fingerprint)
        multiplier = detector.get_risk_multiplier(matches)
    """

    def __init__(
        self,
        fingerprint_library: dict[str, CrisisFingerprint],
        z_score_stats: dict[str, tuple[float, float]] | None = None,
    ):
        """
        Args:
            fingerprint_library: Historical crisis fingerprints keyed by event name.
            z_score_stats: Optional pre-computed (mean, std) per dimension for z-scoring.
                If None, computed from the library itself.
        """
        self.library = fingerprint_library

        if z_score_stats is not None:
            self._mean = np.array([z_score_stats[k][0] for k in sorted(z_score_stats)])
            self._std = np.array([z_score_stats[k][1] for k in sorted(z_score_stats)])
        elif fingerprint_library:
            vectors = np.array([fp.to_vector() for fp in fingerprint_library.values()])
            self._mean = np.mean(vectors, axis=0)
            self._std = np.std(vectors, axis=0)
            self._std[self._std == 0] = 1.0  # avoid division by zero
        else:
            self._mean = np.zeros(30)
            self._std = np.ones(30)

        # Track peak similarities for temporal decay
        self._peak_sims: dict[str, float] = {}
        self._peak_dates: dict[str, int] = {}  # bar index of peak

    def _z_score(self, vector: np.ndarray) -> np.ndarray:
        """Standardize a fingerprint vector using library statistics."""
        return (vector - self._mean[:len(vector)]) / self._std[:len(vector)]

    def _cosine_similarity(self, a: np.ndarray, b: np.ndarray) -> float:
        """Compute cosine similarity between two vectors."""
        norm_a = np.linalg.norm(a)
        norm_b = np.linalg.norm(b)
        if norm_a == 0 or norm_b == 0:
            return 0.0
        return float(1.0 - cosine_distance(a, b))

    def check(
        self,
        current: CrisisFingerprint,
        bar_index: int = 0,
    ) -> dict[str, CrisisMatch]:
        """Compare current conditions against all historical crises.

        Args:
            current: Fingerprint extracted from recent market data.
            bar_index: Current bar index (for temporal decay tracking).

        Returns:
            Dict of event_name -> CrisisMatch, sorted by similarity.
        """
        matches = {}

        # Z-score the current fingerprint
        current_z = self._z_score(current.to_vector())
        current_shock = current_z[:9]
        current_panic = current_z[9:17]
        current_stab = current_z[17:25]

        for key, historical in self.library.items():
            hist_z = self._z_score(historical.to_vector())
            hist_shock = hist_z[:9]
            hist_panic = hist_z[9:17]
            hist_stab = hist_z[17:25]

            # Phase-level similarities
            shock_sim = self._cosine_similarity(current_shock, hist_shock)
            panic_sim = self._cosine_similarity(current_panic, hist_panic)
            stab_sim = self._cosine_similarity(current_stab, hist_stab)

            # Weighted overall similarity
            overall = (
                PHASE_WEIGHTS["shock"] * shock_sim
                + PHASE_WEIGHTS["panic"] * panic_sim
                + PHASE_WEIGHTS["stabilization"] * stab_sim
            )

            # Best matching phase
            phase_sims = {"shock": shock_sim, "panic": panic_sim, "stabilization": stab_sim}
            best_phase = max(phase_sims, key=phase_sims.get)

            # Confidence: how much the best phase stands out
            sorted_sims = sorted(phase_sims.values(), reverse=True)
            confidence = sorted_sims[0] - sorted_sims[1] if len(sorted_sims) > 1 else sorted_sims[0]

            # Apply temporal decay if we've been tracking this match
            days_since = 0
            if key in self._peak_sims:
                if overall > self._peak_sims[key]:
                    self._peak_sims[key] = overall
                    self._peak_dates[key] = bar_index
                days_since = bar_index - self._peak_dates.get(key, bar_index)
            else:
                self._peak_sims[key] = overall
                self._peak_dates[key] = bar_index

            matches[key] = CrisisMatch(
                event_name=historical.event_name,
                overall_similarity=overall,
                shock_similarity=shock_sim,
                panic_similarity=panic_sim,
                stabilization_similarity=stab_sim,
                best_matching_phase=best_phase,
                confidence=confidence,
                days_since_detection=days_since,
            )

        return dict(sorted(matches.items(), key=lambda x: -x[1].overall_similarity))

    def get_risk_multiplier(
        self,
        matches: dict[str, CrisisMatch],
    ) -> float:
        """Convert crisis matches to a position sizing multiplier.

        Returns:
            Float in [0.10, 1.00] — lower = more cautious.
        """
        if not matches:
            return 1.0

        # Use the highest-similarity match
        best = next(iter(matches.values()))
        sim = best.overall_similarity

        # Apply temporal decay: similarity fades over time
        if best.days_since_detection > 0:
            decay = np.exp(-TEMPORAL_DECAY_RATE * best.days_since_detection)
            sim *= decay

        # Map similarity to risk multiplier
        if sim > 0.85:
            multiplier = 0.10  # circuit breaker
        elif sim > 0.80:
            multiplier = 0.25
        elif sim > 0.70:
            multiplier = 0.50
        elif sim > 0.55:
            multiplier = 0.75
        else:
            multiplier = 1.00

        # Relaxation: if best phase is stabilization, crisis is winding down
        if best.best_matching_phase == "stabilization" and multiplier < 1.0:
            multiplier = min(1.0, multiplier + (1.0 - multiplier) * 0.5)
            logger.info("Crisis stabilization detected — relaxing multiplier to %.2f", multiplier)

        if multiplier < 1.0:
            logger.info(
                "Crisis risk multiplier: %.2f (best match: %s, sim=%.3f, phase=%s, decay=%dd)",
                multiplier, best.event_name, sim, best.best_matching_phase,
                best.days_since_detection,
            )

        return multiplier

    def get_features(
        self,
        matches: dict[str, CrisisMatch],
        prev_max_sim: float = 0.0,
    ) -> dict[str, float]:
        """Extract Group 7 features for the ML pipeline.

        Returns:
            Dict with 4 crisis-related features.
        """
        if not matches:
            return {
                "crisis_max_sim": 0.0,
                "crisis_risk_multiplier": 1.0,
                "crisis_best_phase": 0.0,
                "crisis_sim_momentum": 0.0,
            }

        best = next(iter(matches.values()))
        max_sim = best.overall_similarity

        phase_encoding = {
            "shock": 1.0,
            "panic": 2.0,
            "stabilization": 3.0,
        }

        return {
            "crisis_max_sim": max_sim,
            "crisis_risk_multiplier": self.get_risk_multiplier(matches),
            "crisis_best_phase": phase_encoding.get(best.best_matching_phase, 0.0),
            "crisis_sim_momentum": max_sim - prev_max_sim,
        }
