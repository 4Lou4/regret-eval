"""Reference policies. Your model has to beat these before it means anything.

Order of difficulty, from the field:

1. ``random_choice`` — a control, not a competitor. Its only job is to prove the
   metric discriminates at all. If a random policy scores near your model, the
   metric is broken and every comparison built on it is void.
2. ``persistence`` — carry forward yesterday's best candidate. No learning, no
   features, three lines of code. It is startlingly hard to beat, and a model
   that loses to it is telling you something exact: you optimised prediction
   error when the task was ordering.
3. ``shrinkage`` — a James-Stein style estimator pulling each candidate's mean
   toward a pooled prior in proportion to how little it was observed. This is
   the right answer wherever exposure is thin, and it is often the right answer
   *in production* on those segments. Knowing when not to use a model is the
   skill being demonstrated here.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

__all__ = ["random_choice", "persistence", "shrinkage"]


def random_choice(
    data: pd.DataFrame,
    *,
    group_col: str = "group",
    candidate_col: str = "candidate",
    seed: int = 0,
) -> pd.Series:
    """Uniform pick among the candidates exercised in each group."""
    rng = np.random.default_rng(seed)
    return data.groupby(group_col)[candidate_col].apply(
        lambda s: s.to_numpy()[rng.integers(len(s))]
    )


def persistence(
    history: pd.DataFrame,
    *,
    group_col: str = "group",
    candidate_col: str = "candidate",
    utility_col: str = "utility",
    time_col: str = "ts",
    window: pd.Timedelta | None = None,
) -> pd.Series:
    """Best candidate observed in the trailing window, carried forward."""
    df = history
    if window is not None:
        cutoff = df[time_col].max() - window
        df = df[df[time_col] >= cutoff]
    agg = df.groupby([group_col, candidate_col])[utility_col].mean().reset_index()
    idx = agg.groupby(group_col)[utility_col].idxmax()
    return agg.loc[idx].set_index(group_col)[candidate_col]


def shrinkage(
    history: pd.DataFrame,
    *,
    group_col: str = "group",
    candidate_col: str = "candidate",
    utility_col: str = "utility",
    exposure_col: str = "exposure",
    prior_strength: float = 30.0,
) -> pd.Series:
    """Pick the candidate with the highest shrunk mean utility.

    ``shrunk = (n * mean + k * prior) / (n + k)`` where ``prior`` is the pooled
    mean over the whole group and ``k`` (``prior_strength``) is the exposure at
    which you trust the candidate's own mean as much as the prior. Set ``k`` to
    the exposure below which your observed means are visibly noisy — measure it,
    do not guess it.
    """
    df = history
    stats = (
        df.groupby([group_col, candidate_col])
        .agg(mean_utility=(utility_col, "mean"), exposure=(exposure_col, "sum"))
        .reset_index()
    )
    prior = df.groupby(group_col)[utility_col].mean().rename("prior")
    stats = stats.merge(prior, left_on=group_col, right_index=True, how="left")
    n = stats["exposure"].to_numpy(dtype=float)
    k = float(prior_strength)
    stats["shrunk"] = (n * stats["mean_utility"] + k * stats["prior"]) / (n + k)
    idx = stats.groupby(group_col)["shrunk"].idxmax()
    return stats.loc[idx].set_index(group_col)[candidate_col]
