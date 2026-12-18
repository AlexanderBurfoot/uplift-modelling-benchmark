"""The committed Qini curves agree with the committed per-split results.

The curves refit the first split, so they must pass through that split's
incremental count at the targeting depth, and every curve must end where
contacting everyone ends. A curve file left over from an older run fails.
"""

import pandas as pd
import pytest

from scripts.run_hillstrom import (
    CURVE_SEED,
    CURVE_STEPS,
    RESULTS,
    TARGET_FRACTION,
    UNRANKED,
)

DATASETS = ["hillstrom", "criteo"]


def committed(dataset: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    curves = pd.read_csv(RESULTS / f"{dataset}_qini_curve.csv")
    results = pd.read_csv(RESULTS / f"{dataset}_results.csv")
    return curves, results[results["seed"] == CURVE_SEED].set_index("learner")


@pytest.mark.parametrize("dataset", DATASETS)
def test_curves_cover_every_ranked_learner_on_the_full_grid(dataset):
    curves, split = committed(dataset)
    assert set(curves["learner"]) == set(split.index) - {UNRANKED}
    assert (curves["seed"] == CURVE_SEED).all()
    assert (curves.groupby("learner").size() == CURVE_STEPS + 1).all()


@pytest.mark.parametrize("dataset", DATASETS)
def test_curves_pass_through_the_split_results_at_the_targeting_depth(dataset):
    curves, split = committed(dataset)
    at_target = curves[curves["depth"] == TARGET_FRACTION].set_index("learner")
    expected = split.loc[at_target.index, "incremental_at_depth"]
    pd.testing.assert_series_equal(
        at_target["incremental"], expected, check_names=False, rtol=1e-12
    )


@pytest.mark.parametrize("dataset", DATASETS)
def test_every_curve_ends_where_contacting_everyone_does(dataset):
    curves, split = committed(dataset)
    endpoints = list(curves[curves["depth"] == 1.0]["incremental"])
    everyone = split.loc[UNRANKED, "incremental_at_depth"]
    assert endpoints == pytest.approx([everyone] * len(endpoints))
