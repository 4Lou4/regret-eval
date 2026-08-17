"""Temporal splits and leakage locks.

Random shuffling before splitting a time series puts future rows in the training
set. The model has then already seen what you are asking it to predict, and the
resulting score is excellent and worthless. Every split in this module is
strictly temporal.

The reversed split deserves a word. Training on the future to test the past has
no operational meaning whatsoever. Its purpose is diagnostic: if your advantage
comes from a drift the model learned and then extrapolated, it collapses when
you reverse the arrow of time. If the advantage *survives* reversal, it comes
from structure in the problem, not from the particular period you happened to
sample.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np
import pandas as pd

__all__ = ["chronological", "reversed_split", "rolling_origin", "assert_no_overlap", "Split"]


@dataclass(frozen=True)
class Split:
    name: str
    train: np.ndarray
    test: np.ndarray


def _order(times: pd.Series) -> np.ndarray:
    if not times.is_monotonic_increasing:
        return np.argsort(times.to_numpy(), kind="stable")
    return np.arange(len(times))


def chronological(times: pd.Series, train_frac: float = 0.7) -> Split:
    """Single cut: the first ``train_frac`` of time trains, the rest tests."""
    if not 0 < train_frac < 1:
        raise ValueError("train_frac must be in (0, 1)")
    order = _order(times)
    cut = int(len(order) * train_frac)
    return Split("chronological", order[:cut], order[cut:])


def reversed_split(times: pd.Series, train_frac: float = 0.7) -> Split:
    """Train on the most recent period, test on the oldest. Diagnostic only."""
    order = _order(times)[::-1]
    cut = int(len(order) * train_frac)
    return Split("reversed", order[:cut], order[cut:])


def rolling_origin(
    times: pd.Series, n_folds: int = 4, min_train_frac: float = 0.3
) -> Iterator[Split]:
    """Expanding-window validation: the training set grows, the test set walks forward."""
    if n_folds < 1:
        raise ValueError("n_folds must be >= 1")
    order = _order(times)
    n = len(order)
    start = int(n * min_train_frac)
    step = max(1, (n - start) // n_folds)
    for k in range(n_folds):
        train_end = start + k * step
        test_end = min(n, train_end + step)
        if train_end <= 0 or test_end <= train_end:
            continue
        yield Split(f"rolling_origin_{k + 1}", order[:train_end], order[train_end:test_end])


def assert_no_overlap(times: pd.Series, split: Split) -> None:
    """Property check: no test timestamp precedes the last training timestamp.

    Wire this into CI. A split is a piece of logic like any other and it will
    break silently the day someone reindexes a frame upstream.
    """
    if len(split.train) == 0 or len(split.test) == 0:
        raise AssertionError(f"{split.name}: empty side")
    t = times.to_numpy()
    if split.name == "reversed":
        if t[split.test].max() > t[split.train].min():
            raise AssertionError(f"{split.name}: train/test overlap in time")
        return
    if t[split.test].min() < t[split.train].max():
        raise AssertionError(f"{split.name}: test contains timestamps seen in training")
