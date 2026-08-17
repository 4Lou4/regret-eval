"""Core primitives: decision groups, posterior oracle, regret, aggregation.

The problem this library solves
-------------------------------
You have a system that *recommends* an action but never executes it: a human,
or an existing rule, picks the action that is actually taken. Standard
supervised metrics (RMSE, AUC) do not tell you whether your recommendation was
*better*, because the counterfactual outcome of the action you recommended was
never observed.

The construction used here is a **posterior oracle**: for each decision group
you observe, after the fact, the realised utility of *every* candidate that was
exercised during the evaluation window. The best of those is the oracle choice.
The *regret* of a policy is the utility gap between the oracle choice and the
choice the policy would have made.

This is a deliberately weak but honest device. It only works where at least two
candidates were genuinely exercised (see `decidable_perimeter`), and it inherits
the noise of the realised utilities. What it buys you is a metric that ranks
decision policies against each other on the same footing, which prediction error
cannot do.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

__all__ = [
    "DecisionFrame",
    "posterior_oracle",
    "regret",
    "aggregate_regret",
    "skill",
    "decidable_perimeter",
]


@dataclass(frozen=True)
class DecisionFrame:
    """A long-format table of (group, candidate, realised utility, weight).

    Parameters
    ----------
    data
        One row per (group, candidate) pair that was actually exercised.
    group_col
        Identifies the decision context. Any hashable; a tuple column works.
        A *group* is the unit at which exactly one candidate must be chosen.
    candidate_col
        The action available in that context.
    utility_col
        Realised utility of that candidate in that context. Higher is better.
        Must be on a single, comparable scale across groups if you intend to
        aggregate equal-weighted.
    weight_col
        Exposure of the group (volume, spend, number of events...). Used for
        volume-weighted aggregation. Defaults to 1.0 everywhere.
    """

    data: pd.DataFrame
    group_col: str = "group"
    candidate_col: str = "candidate"
    utility_col: str = "utility"
    weight_col: str | None = None

    def __post_init__(self) -> None:
        missing = [
            c
            for c in (self.group_col, self.candidate_col, self.utility_col)
            if c not in self.data.columns
        ]
        if missing:
            raise ValueError(f"missing columns: {missing}")
        if self.weight_col is not None:
            if self.weight_col not in self.data.columns:
                raise ValueError(f"missing weight column: {self.weight_col}")
            spread = self.data.groupby(self.group_col)[self.weight_col].nunique()
            if (spread > 1).any():
                bad = list(spread[spread > 1].index[:3])
                raise ValueError(
                    f"weight varies between candidates of group(s) {bad}: the weight is "
                    "the exposure of the *group*, not of the candidate. Aggregate it to "
                    "the group level first — picking one candidate's weight would give a "
                    "wrong volume-weighted regret and raise nothing"
                )
        if self.data.duplicated([self.group_col, self.candidate_col]).any():
            raise ValueError(
                "duplicate (group, candidate) rows: aggregate them before "
                "building a DecisionFrame, otherwise the oracle is ill-defined"
            )
        if self.data[self.utility_col].isna().any():
            raise ValueError(
                "NaN utilities: a candidate with an unobserved outcome must be "
                "dropped, not imputed — imputing invents a counterfactual"
            )

    def n_candidates(self) -> pd.Series:
        """Number of exercised candidates per group."""
        return self.data.groupby(self.group_col)[self.candidate_col].nunique()


def decidable_perimeter(frame: DecisionFrame, min_candidates: int = 2) -> pd.Index:
    """Groups where a decision is genuinely possible.

    Where only one candidate was ever exercised, every policy is forced into the
    same choice and scores zero regret. Including those groups inflates every
    policy — including a random one — and destroys the discriminative power of
    the metric. Restricting the perimeter is the *unflattering* choice and the
    only honest one: report the share of groups and the share of volume it
    covers alongside your results.
    """
    counts = frame.n_candidates()
    return counts[counts >= min_candidates].index


def posterior_oracle(frame: DecisionFrame) -> pd.DataFrame:
    """Best realised utility per group, and the candidate that achieved it.

    Returns a frame indexed by group with columns ``oracle_candidate`` and
    ``oracle_utility``.
    """
    df = frame.data
    idx = df.groupby(frame.group_col)[frame.utility_col].idxmax()
    best = df.loc[idx, [frame.group_col, frame.candidate_col, frame.utility_col]]
    return (
        best.rename(
            columns={
                frame.candidate_col: "oracle_candidate",
                frame.utility_col: "oracle_utility",
            }
        )
        .set_index(frame.group_col)
        .sort_index()
    )


def regret(
    frame: DecisionFrame,
    choices: pd.Series,
    *,
    perimeter: pd.Index | None = None,
) -> pd.DataFrame:
    """Per-group regret of a policy.

    Parameters
    ----------
    choices
        Series indexed by group, value = candidate the policy would pick.
        A group whose chosen candidate was never exercised has no observable
        outcome; it is reported with ``observed=False`` and excluded from
        aggregation rather than silently scored.

    Returns
    -------
    DataFrame indexed by group with ``chosen``, ``chosen_utility``,
    ``oracle_utility``, ``regret``, ``weight``, ``observed``.
    """
    oracle = posterior_oracle(frame)
    if perimeter is not None:
        oracle = oracle.loc[oracle.index.intersection(perimeter)]

    lookup = frame.data.set_index([frame.group_col, frame.candidate_col])[frame.utility_col]
    weights = (
        frame.data.groupby(frame.group_col)[frame.weight_col].first().astype(float)
        if frame.weight_col
        else pd.Series(1.0, index=oracle.index)
    )

    out = oracle.copy()
    out["chosen"] = choices.reindex(out.index)
    # strict=True: the two sides are the same column-set by construction, and if a
    # refactor ever breaks that, zip would silently truncate and score the policy on
    # a subset of groups without raising.
    keys = list(zip(out.index, out["chosen"], strict=True))
    out["chosen_utility"] = [lookup.get(k, np.nan) for k in keys]
    out["observed"] = out["chosen_utility"].notna()
    out["regret"] = (out["oracle_utility"] - out["chosen_utility"]).clip(lower=0.0)
    out["weight"] = weights.reindex(out.index).fillna(1.0)
    return out


def aggregate_regret(per_group: pd.DataFrame) -> dict[str, float]:
    """Both aggregations, always reported together.

    Equal-weighted answers "does it decide well on average?".
    Volume-weighted answers "does it decide well *where it costs*?".
    A policy that wins on one and loses on the other is not deployable, and
    reporting only the favourable column is the most common way these
    evaluations mislead.
    """
    obs = per_group[per_group["observed"]]
    if obs.empty:
        return {
            "equal_weighted": float("nan"),
            "volume_weighted": float("nan"),
            "n_groups": 0,
            "coverage": 0.0,
        }
    w = obs["weight"].to_numpy(dtype=float)
    r = obs["regret"].to_numpy(dtype=float)
    return {
        "equal_weighted": float(r.mean()),
        "volume_weighted": float(np.average(r, weights=w)) if w.sum() > 0 else float(r.mean()),
        "n_groups": int(len(obs)),
        "coverage": float(len(obs) / len(per_group)),
    }


def skill(policy: float, reference: float) -> float:
    """Share of the reference policy's regret that was removed.

    ``skill > 0`` means better than the reference. Report it against a
    *deliberately naive* reference (persistence, shrinkage) — beating a strawman
    proves nothing, and being beaten by one is the most useful thing you can
    learn early.
    """
    if reference == 0:
        return float("nan")
    return (reference - policy) / reference
