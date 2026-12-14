"""Tests for the Hillstrom subsampling in scripts/run_hillstrom_power.py."""

import pandas as pd
import pytest

from scripts import run_hillstrom, run_synthetic
from scripts.run_hillstrom_power import NOT_INDEPENDENT, subsample, summarise
from scripts.run_power import RESULTS

FULL = 1_000
SMALL = 300


@pytest.fixture
def frame():
    return pd.DataFrame({"x": range(FULL), "treatment": [0, 1] * (FULL // 2)})


def test_a_subsample_draws_distinct_customers(frame):
    drawn = subsample(frame, SMALL, seed=4)
    assert len(drawn) == SMALL
    assert drawn.index.is_unique


def test_the_full_size_is_the_frame_itself_so_it_matches_the_main_run(frame):
    assert subsample(frame, FULL, seed=4) is frame


def test_both_datasets_split_alike_so_areas_are_scaled_by_the_same_test_size():
    assert run_hillstrom.TRAIN_FRACTION == run_synthetic.TRAIN_FRACTION


def per_seed_rows() -> pd.DataFrame:
    rows = [
        {"n": FULL, "seed": seed, "learner": learner, "qini_auc": area + seed}
        for seed in range(3)
        for learner, area in [("response", 1.0), ("s-learner", 4.0), ("t-learner", 6.0)]
    ]
    return pd.DataFrame(rows)


def test_the_summary_reports_no_statistic_that_assumes_independent_draws():
    summary = summarise(per_seed_rows())
    assert not set(NOT_INDEPENDENT) & set(summary.columns)
    assert summary.index.names == ["gap", "n"]


def test_real_data_has_no_oracle_gap():
    gaps = summarise(per_seed_rows()).index.get_level_values("gap")
    assert not any(run_synthetic.ORACLE in gap for gap in gaps)
    assert "t-learner minus s-learner" in gaps


def test_committed_rows_at_full_size_reproduce_the_main_hillstrom_run():
    power = pd.read_csv(RESULTS / "hillstrom_power_results.csv")
    main = pd.read_csv(RESULTS / "hillstrom_results.csv")
    full = power[power["n"] == power["n"].max()].drop(columns="n")
    pd.testing.assert_frame_equal(
        full.reset_index(drop=True), main[full.columns].reset_index(drop=True)
    )
