"""Tests for the power analysis in scripts/run_power.py.

The summary turns per-seed Qini areas into a required sample size, so the
arithmetic is checked on frames small enough to work out by hand, and the
committed results are checked against the main synthetic run they overlap.
"""

import numpy as np
import pandas as pd
import pytest

from scripts.run_power import (
    LEFT_OUT,
    POWER_SCENARIOS,
    REQUIRED_RATIO,
    RESULTS,
    held_out_size,
    per_thousand,
    required_size,
    summarise_power,
)
from scripts.run_synthetic import ORACLE, TRAIN_FRACTION
from uplift.dgp import generate
from uplift.learners import ControlResponseModel

# A population of 20,000 is scored on 6,000 test customers, so an area of
# 30 is 5 per 1,000. Per seed, x-learner minus s-learner is 30, 60 and 90
# raw: 5, 10 and 15 per 1,000, so mean 10 and standard deviation 5.
POPULATION = 20_000
HELD_OUT = 6_000
QINI_BY_SEED = {
    "response": [6.0, 12.0, 18.0],
    ControlResponseModel.name: [0.0, 0.0, 0.0],
    "s-learner": [60.0, 60.0, 60.0],
    "t-learner": [60.0, 60.0, 60.0],
    "x-learner": [90.0, 120.0, 150.0],
    ORACLE: [300.0, 300.0, 300.0],
}
EXPECTED_MEAN = 10.0
EXPECTED_SPREAD = 5.0
LEARNER_PAIRS = 6
RANKINGS = 5


@pytest.fixture
def summary():
    rows = [
        {
            "n": POPULATION,
            "scenario": "baseline",
            "seed": seed,
            "learner": learner,
            "qini_auc": value,
        }
        for learner, values in QINI_BY_SEED.items()
        for seed, value in enumerate(values)
    ]
    return summarise_power(pd.DataFrame(rows))


def gap_row(summary, gap):
    return summary.loc[("baseline", gap, POPULATION)]


@pytest.mark.parametrize("n", [1_001, 5_000, 20_000, 33_333])
def test_held_out_size_matches_the_split_evaluate_makes(n):
    frame = generate(n=n, seed=0)
    train = frame.sample(frac=TRAIN_FRACTION, random_state=0)
    assert held_out_size(n) == len(frame) - len(train)


def test_areas_are_given_per_thousand_test_customers():
    assert held_out_size(POPULATION) == HELD_OUT
    assert per_thousand(pd.Series([30.0]), POPULATION).item() == pytest.approx(5.0)


def test_a_gap_is_measured_against_its_per_experiment_spread(summary):
    row = gap_row(summary, "x-learner minus s-learner")
    assert row["mean_difference"] == pytest.approx(EXPECTED_MEAN)
    assert row["sd_per_experiment"] == pytest.approx(EXPECTED_SPREAD)
    assert row["effect_to_noise"] == pytest.approx(2.0)
    assert not row["detectable"]


def test_the_required_size_scales_with_the_square_of_the_shortfall(summary):
    row = gap_row(summary, "x-learner minus s-learner")
    expected = POPULATION * (REQUIRED_RATIO / 2.0) ** 2
    assert row["required_n"] == pytest.approx(expected)


def test_required_ratio_is_80_percent_power_at_5_percent_two_sided():
    assert REQUIRED_RATIO == pytest.approx(1.95996 + 0.84162, abs=1e-4)


def test_a_gap_already_at_the_required_ratio_needs_the_size_it_has():
    assert required_size(POPULATION, REQUIRED_RATIO) == pytest.approx(POPULATION)
    assert required_size(POPULATION, REQUIRED_RATIO / 2) == pytest.approx(4 * POPULATION)
    assert required_size(POPULATION, 0.0) == np.inf


def test_a_gap_with_no_spread_is_detectable_and_a_null_one_is_not(summary):
    oracle = gap_row(summary, f"{ORACLE} minus random")
    assert oracle["detectable"]
    assert oracle["required_n"] == 0.0
    tie = gap_row(summary, "t-learner minus s-learner")
    assert np.isnan(tie["effect_to_noise"])
    assert not tie["detectable"]


def test_every_ranking_and_learner_pair_is_measured_but_not_the_diagnostic(summary):
    gaps = summary.index.get_level_values("gap")
    assert len(gaps) == RANKINGS + LEARNER_PAIRS
    assert f"{ORACLE} minus random" in gaps
    assert not any(ControlResponseModel.name in gap for gap in gaps)


def test_committed_rows_at_20000_reproduce_the_main_synthetic_run():
    """The same seeds and code at the same size must give the same numbers,
    or one of the two result files was produced differently."""
    power = pd.read_csv(RESULTS / "power_results.csv")
    synthetic = pd.read_csv(RESULTS / "synthetic_results.csv")
    keys = ["scenario", "seed", "learner"]
    overlap = power[power["n"] == POPULATION].drop(columns="n").sort_values(keys)
    studied = synthetic["scenario"].isin(POWER_SCENARIOS) & ~synthetic["learner"].isin(
        LEFT_OUT
    )
    expected = synthetic[studied].sort_values(keys)
    pd.testing.assert_frame_equal(
        overlap.reset_index(drop=True), expected[overlap.columns].reset_index(drop=True)
    )
