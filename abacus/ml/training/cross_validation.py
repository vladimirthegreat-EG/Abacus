"""Purged K-Fold Cross-Validation from de Prado Ch. 7.

Standard CV leaks future information into training sets because financial
data is serially correlated. De Prado's purged CV:
  1. PURGES training samples that overlap with test labels in time
  2. EMBARGOES a gap after each test set to prevent leakage from lagged features

Without this, backtest results are overly optimistic — the model memorizes
patterns that won't exist in live trading.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


class PurgedKFold:
    """Purged K-Fold cross-validation (de Prado).

    Each fold purges training samples whose label spans overlap
    with test samples, plus an embargo buffer.
    """

    def __init__(self, n_splits: int = 5, embargo_pct: float = 0.01):
        """
        Args:
            n_splits: Number of CV folds.
            embargo_pct: Fraction of total samples to embargo after each test set.
        """
        self.n_splits = n_splits
        self.embargo_pct = embargo_pct

    def split(
        self,
        X: pd.DataFrame,
        y: pd.Series = None,
        label_end_times: pd.Series = None,
    ):
        """Generate purged train/test indices.

        Args:
            X: Feature matrix with DatetimeIndex.
            y: Labels (unused, for sklearn compatibility).
            label_end_times: Series mapping each sample's start time to its
                label's end time (t1 in triple-barrier notation).
                If None, assumes each label spans 1 period.

        Yields:
            (train_indices, test_indices) as integer arrays.
        """
        n_samples = len(X)
        indices = np.arange(n_samples)
        embargo_size = int(n_samples * self.embargo_pct)

        # Build fold boundaries
        fold_sizes = np.full(self.n_splits, n_samples // self.n_splits)
        fold_sizes[:n_samples % self.n_splits] += 1
        fold_starts = np.cumsum(np.concatenate([[0], fold_sizes[:-1]]))

        for fold in range(self.n_splits):
            test_start = fold_starts[fold]
            test_end = test_start + fold_sizes[fold]

            test_idx = indices[test_start:test_end]
            train_idx = np.concatenate([indices[:test_start], indices[test_end:]])

            # Purge: remove training samples whose labels overlap with test period
            if label_end_times is not None:
                test_start_time = X.index[test_start]
                test_end_time = X.index[min(test_end - 1, n_samples - 1)]

                # Training samples that started before test but whose label
                # extends into the test period must be removed
                purge_mask = np.ones(len(train_idx), dtype=bool)
                for j, ti in enumerate(train_idx):
                    sample_time = X.index[ti]
                    if sample_time in label_end_times.index:
                        label_end = label_end_times[sample_time]
                        # Purge if label end time is within test period
                        if label_end >= test_start_time and sample_time <= test_end_time:
                            purge_mask[j] = False

                train_idx = train_idx[purge_mask]

            # Embargo: remove training samples immediately after test set
            embargo_end = min(test_end + embargo_size, n_samples)
            embargo_mask = ~((train_idx >= test_end) & (train_idx < embargo_end))
            train_idx = train_idx[embargo_mask]

            yield train_idx, test_idx

    def get_n_splits(self):
        return self.n_splits


class CombinatorialPurgedCV:
    """Combinatorial Purged Cross-Validation (de Prado Ch. 12).

    Instead of sequential folds, tests all possible combinations of
    N-choose-k test groups, generating many more backtest paths.
    This gives a distribution of backtest results rather than a single number.

    Simplified version: generates multiple purged splits with overlapping test sets.
    """

    def __init__(self, n_splits: int = 6, n_test_groups: int = 2,
                 embargo_pct: float = 0.01):
        self.n_splits = n_splits
        self.n_test_groups = n_test_groups
        self.embargo_pct = embargo_pct

    def split(self, X: pd.DataFrame, y=None, label_end_times=None):
        """Generate combinatorial purged splits."""
        from itertools import combinations

        n_samples = len(X)
        indices = np.arange(n_samples)
        embargo_size = int(n_samples * self.embargo_pct)

        # Divide data into groups
        group_size = n_samples // self.n_splits
        groups = []
        for i in range(self.n_splits):
            start = i * group_size
            end = start + group_size if i < self.n_splits - 1 else n_samples
            groups.append(indices[start:end])

        # Generate all combinations of test groups
        for test_combo in combinations(range(self.n_splits), self.n_test_groups):
            test_idx = np.concatenate([groups[g] for g in test_combo])
            train_groups = [g for g in range(self.n_splits) if g not in test_combo]
            train_idx = np.concatenate([groups[g] for g in train_groups])

            # Apply embargo around each test group boundary
            for g in test_combo:
                group_end = groups[g][-1] + 1
                embargo_end = min(group_end + embargo_size, n_samples)
                train_idx = train_idx[~((train_idx >= group_end) & (train_idx < embargo_end))]

            yield train_idx, test_idx
