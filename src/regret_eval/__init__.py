"""regret-eval — offline evaluation of decision policies that were never executed.

from regret_eval import DecisionFrame, compare

frame = DecisionFrame(df, group_col="group", candidate_col="carrier",
                      utility_col="utility", weight_col="volume")
table = compare(frame, {"model": model_choices, "persistence": baseline_choices},
                reference="persistence")
"""

from __future__ import annotations

import pandas as pd

from .baselines import persistence, random_choice, shrinkage
from .core import (
    DecisionFrame,
    aggregate_regret,
    decidable_perimeter,
    posterior_oracle,
    regret,
    skill,
)
from .splits import assert_no_overlap, chronological, reversed_split, rolling_origin

__version__ = "0.1.0"

__all__ = [
    "DecisionFrame",
    "posterior_oracle",
    "regret",
    "aggregate_regret",
    "decidable_perimeter",
    "skill",
    "chronological",
    "reversed_split",
    "rolling_origin",
    "assert_no_overlap",
    "random_choice",
    "persistence",
    "shrinkage",
    "compare",
]


def compare(
    frame: DecisionFrame,
    policies: dict[str, pd.Series],
    *,
    reference: str | None = None,
    min_candidates: int = 2,
) -> pd.DataFrame:
    """Score every policy on the decidable perimeter and report both aggregations.

    Returns one row per policy, sorted by equal-weighted regret (lower is
    better). If ``reference`` names one of the policies, two ``skill_*`` columns
    give the share of that policy's regret removed.
    """
    perimeter = decidable_perimeter(frame, min_candidates=min_candidates)
    rows = {}
    for name, choices in policies.items():
        rows[name] = aggregate_regret(regret(frame, choices, perimeter=perimeter))
    out = pd.DataFrame(rows).T.sort_values("equal_weighted")

    if reference is not None:
        if reference not in out.index:
            raise KeyError(f"reference policy {reference!r} not among {list(out.index)}")
        for col in ("equal_weighted", "volume_weighted"):
            ref = out.loc[reference, col]
            out[f"skill_{col}"] = [skill(v, ref) for v in out[col]]
    return out
