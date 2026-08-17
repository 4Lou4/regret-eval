import numpy as np
import pandas as pd
import pytest

from regret_eval import (
    DecisionFrame,
    aggregate_regret,
    assert_no_overlap,
    chronological,
    compare,
    decidable_perimeter,
    posterior_oracle,
    regret,
    reversed_split,
    rolling_origin,
    skill,
)


@pytest.fixture
def frame():
    df = pd.DataFrame(
        {
            "group": ["g1", "g1", "g2", "g2", "g3"],
            "candidate": ["a", "b", "a", "b", "a"],
            "utility": [0.80, 0.60, 0.50, 0.90, 0.70],
            "volume": [100, 100, 10, 10, 1000],
        }
    )
    return DecisionFrame(df, weight_col="volume")


def test_oracle_picks_the_best_realised_candidate(frame):
    o = posterior_oracle(frame)
    assert o.loc["g1", "oracle_candidate"] == "a"
    assert o.loc["g2", "oracle_candidate"] == "b"
    assert o.loc["g2", "oracle_utility"] == pytest.approx(0.90)


def test_oracle_has_zero_regret_against_itself(frame):
    o = posterior_oracle(frame)
    per_group = regret(frame, o["oracle_candidate"])
    assert per_group["regret"].max() == pytest.approx(0.0)


def test_single_candidate_group_is_outside_the_perimeter(frame):
    # g3 has one candidate: no policy can differ, so it must not be scored.
    perimeter = decidable_perimeter(frame)
    assert set(perimeter) == {"g1", "g2"}


def test_regret_is_the_utility_gap(frame):
    choices = pd.Series({"g1": "b", "g2": "b"})
    per_group = regret(frame, choices, perimeter=decidable_perimeter(frame))
    assert per_group.loc["g1", "regret"] == pytest.approx(0.20)
    assert per_group.loc["g2", "regret"] == pytest.approx(0.0)


def test_both_aggregations_differ_when_weights_differ(frame):
    choices = pd.Series({"g1": "b", "g2": "a"})
    agg = aggregate_regret(regret(frame, choices, perimeter=decidable_perimeter(frame)))
    # g1 regret 0.20 (weight 100), g2 regret 0.40 (weight 10)
    assert agg["equal_weighted"] == pytest.approx(0.30)
    assert agg["volume_weighted"] == pytest.approx((100 * 0.20 + 10 * 0.40) / 110)
    # Reporting only the equal-weighted column would hide that the cheap group
    # is where the policy is worst. That asymmetry is the whole point.
    assert agg["volume_weighted"] < agg["equal_weighted"]


def test_unobserved_choice_is_excluded_not_scored(frame):
    choices = pd.Series({"g1": "zz", "g2": "a"})
    per_group = regret(frame, choices, perimeter=decidable_perimeter(frame))
    assert not per_group.loc["g1", "observed"]
    agg = aggregate_regret(per_group)
    assert agg["n_groups"] == 1
    assert agg["coverage"] == pytest.approx(0.5)


def test_skill_is_the_share_of_regret_removed():
    assert skill(0.06, 0.12) == pytest.approx(0.5)
    assert skill(0.12, 0.12) == pytest.approx(0.0)
    assert skill(0.24, 0.12) == pytest.approx(-1.0)
    assert np.isnan(skill(0.1, 0.0))


def test_compare_ranks_policies_and_computes_skill(frame):
    perfect = posterior_oracle(frame)["oracle_candidate"]
    bad = pd.Series({"g1": "b", "g2": "a"})
    table = compare(frame, {"perfect": perfect, "bad": bad}, reference="bad")
    assert table.index[0] == "perfect"
    assert table.loc["perfect", "skill_equal_weighted"] == pytest.approx(1.0)


def test_duplicate_rows_are_rejected():
    df = pd.DataFrame({"group": ["g", "g"], "candidate": ["a", "a"], "utility": [0.1, 0.2]})
    with pytest.raises(ValueError, match="duplicate"):
        DecisionFrame(df)


def test_weight_varying_within_a_group_is_rejected():
    # The natural mistake: putting the volume routed to each candidate rather than
    # the exposure of the group. Taking one candidate's weight would silently give
    # a wrong volume-weighted regret, so the frame refuses to guess.
    df = pd.DataFrame(
        {
            "group": ["g", "g"],
            "candidate": ["a", "b"],
            "utility": [0.1, 0.2],
            "volume": [100, 900],
        }
    )
    with pytest.raises(ValueError, match="weight varies"):
        DecisionFrame(df, weight_col="volume")


def test_nan_utility_is_rejected():
    df = pd.DataFrame({"group": ["g", "g"], "candidate": ["a", "b"], "utility": [0.1, np.nan]})
    with pytest.raises(ValueError, match="NaN"):
        DecisionFrame(df)


# --- splits: these are property tests, and they are the ones that matter ---


@pytest.fixture
def times():
    return pd.Series(pd.date_range("2026-01-01", periods=100, freq="15min"))


def test_chronological_split_never_leaks(times):
    assert_no_overlap(times, chronological(times))


def test_reversed_split_never_leaks(times):
    assert_no_overlap(times, reversed_split(times))


def test_every_rolling_fold_never_leaks(times):
    folds = list(rolling_origin(times, n_folds=4))
    assert len(folds) == 4
    for split in folds:
        assert_no_overlap(times, split)


def test_rolling_origin_training_window_expands(times):
    sizes = [len(s.train) for s in rolling_origin(times, n_folds=4)]
    assert sizes == sorted(sizes)
    assert sizes[0] < sizes[-1]


def test_a_shuffled_split_is_caught(times):
    rng = np.random.default_rng(0)
    idx = rng.permutation(len(times))
    bad = chronological(times)
    bad = type(bad)("shuffled", idx[:70], idx[70:])
    with pytest.raises(AssertionError):
        assert_no_overlap(times, bad)
