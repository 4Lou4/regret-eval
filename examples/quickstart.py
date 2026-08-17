"""Runnable example: score the three reference policies on synthetic data.

Every number this prints comes from the seeded generator below — there is no real
data anywhere in this repository. The table in the README is the literal output of
this script, so anyone can reproduce it:

    python examples/quickstart.py

What the generator encodes on purpose
------------------------------------
Exposure is wildly uneven: in each decision group one candidate carries almost all
the traffic and the others are barely exercised. That is the situation this library
exists for, and it is what separates the two baselines:

* ``persistence`` looks at the trailing 24 hours only. On a candidate seen five
  times, that measurement is almost noise, so persistence regularly crowns a lucky
  one.
* ``shrinkage`` pulls each candidate's mean toward the group's pooled mean in
  proportion to how little it was observed, so a lucky five-call candidate cannot
  overtake a solid four-thousand-call one.

Thin candidates also go silent some periods. Two consequences show up in the table:
groups left with a single exercised candidate fall outside the decidable perimeter,
and a policy that picks a candidate with no traffic in the evaluation window has no
observable outcome — hence ``coverage`` below 1.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from regret_eval import DecisionFrame, compare, persistence, random_choice, shrinkage

N_GROUPS = 600
N_DAYS = 12
START = pd.Timestamp("2026-01-01")


def synthetic_log(seed: int = 7) -> pd.DataFrame:
    """One row per (day, group, candidate) that was exercised that day.

    Only ``rng.random()`` is used, and every other quantity is derived from it. That
    is deliberate: it is the one draw whose stream numpy guarantees across versions,
    so the figures quoted in the README stay identical on any numpy — which is what
    "reproducible" has to mean for a number printed in a README.
    """
    rng = np.random.default_rng(seed)
    rows = []
    for g in range(N_GROUPS):
        n_candidates = 2 + int(rng.random() * 3)
        # Latent quality of each candidate, stable over the window.
        quality = 0.15 + rng.random(n_candidates) * 0.40
        # One candidate takes the traffic, the rest are thinly exercised. Group sizes
        # themselves span two orders of magnitude, which is what makes the two
        # aggregations disagree — real traffic is that skewed.
        heavy = int(rng.random() * n_candidates)
        calls = np.full(n_candidates, 5)
        calls[heavy] = int(10 ** (2.0 + rng.random() * 2.3))
        for day in range(N_DAYS):
            for c in range(n_candidates):
                if c != heavy and rng.random() < 0.25:
                    continue  # no traffic on that candidate that day
                n = int(calls[c])
                # n Bernoulli draws, i.e. a binomial, written the stream-stable way.
                observed = float((rng.random(n) < quality[c]).mean())
                rows.append((START + pd.Timedelta(days=day), f"g{g:04d}", f"c{c}", observed, n))
    return pd.DataFrame(rows, columns=["ts", "group", "candidate", "utility", "calls"])


def main() -> None:
    log = synthetic_log()

    # Train on every day but the last, and evaluate on the last one. The split is
    # strictly temporal: no policy ever sees the day it is judged on.
    last_day = log["ts"].max()
    history = log[log["ts"] < last_day]
    evaluation = log[log["ts"] == last_day].copy()

    # The weight is the exposure of the *group*, so it must be identical for every
    # candidate of that group — DecisionFrame rejects the frame otherwise.
    evaluation["volume"] = evaluation.groupby("group")["calls"].transform("sum")
    frame = DecisionFrame(evaluation, weight_col="volume")

    policies = {
        "shrinkage": shrinkage(history, exposure_col="calls"),
        "persistence": persistence(history, window=pd.Timedelta(days=1)),
        "random": random_choice(evaluation, seed=0),
    }
    table = compare(frame, policies, reference="persistence")

    perimeter_share = len(frame.n_candidates()[frame.n_candidates() >= 2]) / N_GROUPS
    print(f"groups: {N_GROUPS} · decidable perimeter: {perimeter_share:.1%}\n")
    print(table.round(3).to_string())


if __name__ == "__main__":
    main()
