"""Tests for the reference policies.

These baselines are the yardstick every model is measured against, so a silent
bug here does not produce a wrong-looking number — it produces a *flattering*
one. Each test below pins the property that would break quietly.
"""

import pandas as pd
import pytest

from regret_eval import persistence, random_choice, shrinkage


@pytest.fixture
def observations():
    return pd.DataFrame(
        {
            "group": ["g1", "g1", "g1", "g2", "g2"],
            "candidate": ["a", "b", "c", "x", "y"],
            "utility": [0.95, 0.80, 0.20, 0.40, 0.60],
        }
    )


# --- random_choice: the control ---


def test_random_choice_picks_one_candidate_per_group(observations):
    choices = random_choice(observations, seed=0)
    assert set(choices.index) == {"g1", "g2"}


def test_random_choice_only_picks_candidates_that_exist_in_that_group(observations):
    # The control is only a valid control if it stays inside the same action set
    # as the policies it is compared against. A pick from another group's set
    # would land outside the oracle and be dropped as unobserved, which would
    # make the control look artificially good on coverage.
    allowed = observations.groupby("group")["candidate"].agg(set)
    for seed in range(20):
        for group, pick in random_choice(observations, seed=seed).items():
            assert pick in allowed[group]


def test_random_choice_is_reproducible_for_a_given_seed(observations):
    assert random_choice(observations, seed=7).equals(random_choice(observations, seed=7))


# --- persistence: the baseline that is hard to beat ---


@pytest.fixture
def history():
    # Candidate "a" was excellent early and poor lately; "b" is the reverse.
    return pd.DataFrame(
        {
            "ts": pd.to_datetime(["2026-01-01", "2026-01-01", "2026-01-03", "2026-01-03"]),
            "group": ["g1", "g1", "g1", "g1"],
            "candidate": ["a", "b", "a", "b"],
            "utility": [0.95, 0.50, 0.30, 0.70],
        }
    )


def test_persistence_without_a_window_uses_the_whole_history(history):
    # Full-history means: a = 0.625, b = 0.600.
    assert persistence(history)["g1"] == "a"


def test_persistence_window_actually_discards_older_rows(history):
    # Trailing 1 day keeps only 2026-01-03: a = 0.30, b = 0.70.
    # If the cutoff were mis-computed the window would be a no-op and this
    # baseline would silently stop being a *trailing* one.
    assert persistence(history, window=pd.Timedelta(days=1))["g1"] == "b"


# --- shrinkage: the estimator for thin exposure ---


@pytest.fixture
def exposures():
    # "a" looks best but was barely observed; "b" is solid and well observed;
    # "c" is poor and drags the pooled prior down.
    return pd.DataFrame(
        {
            "group": ["g1", "g1", "g1"],
            "candidate": ["a", "b", "c"],
            "utility": [0.95, 0.80, 0.20],
            "exposure": [2, 300, 1],
        }
    )


def test_shrinkage_prefers_the_well_observed_candidate(exposures):
    # prior = (0.95 + 0.80 + 0.20) / 3 = 0.65, k = 30
    #   a: (2*0.95  + 30*0.65) / 32  = 0.6688   <- pulled almost entirely to prior
    #   b: (300*0.80 + 30*0.65) / 330 = 0.7864  <- keeps its own mean
    #   c: (1*0.20  + 30*0.65) / 31  = 0.6355
    assert shrinkage(exposures)["g1"] == "b"


def test_shrinkage_with_no_prior_degenerates_to_the_raw_mean(exposures):
    # With k = 0 the estimator is just the mean, and the mean picks "a".
    # This is what proves the flip above comes from the shrinkage and not from
    # how the fixture happens to be shaped.
    assert shrinkage(exposures, prior_strength=0.0)["g1"] == "a"


def test_shrinkage_never_leaves_the_range_of_the_inputs(exposures):
    # A convex combination of a candidate mean and the prior cannot exceed the
    # best observed utility; if it does, the weights are wrong.
    lo, hi = exposures["utility"].min(), exposures["utility"].max()
    for k in (0.0, 1.0, 30.0, 1e6):
        pick = shrinkage(exposures, prior_strength=k)["g1"]
        assert pick in set(exposures["candidate"])
        assert lo <= exposures.set_index("candidate").loc[pick, "utility"] <= hi
