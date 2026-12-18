"""Tests for the summaries and outputs of the Hillstrom script.

The summaries are what the README quotes, so they are checked on a small
frame where the right answer can be worked out by hand.
"""

import math

import pandas as pd
import pytest

from scripts.run_hillstrom import (
    CURVE_DEPTHS,
    EVERYONE,
    TARGET_FRACTION,
    UNRANKED,
    ate_summary,
    average_effect,
    evaluate,
    leak_difference,
    paired_differences,
    qini_curves,
    summarise,
    write_outputs,
)
from uplift.dgp import DGPConfig, feature_columns, generate
from uplift.learners import ControlResponseModel
from uplift.registry import DIAGNOSTICS, LEARNERS

# Response minus its control-only version is 2, 6 and 4: mean 4, SD 2.
CONTROL_ONLY = ControlResponseModel.name
QINI_BY_SPLIT = {
    "response": [10.0, 20.0, 30.0],
    CONTROL_ONLY: [8.0, 14.0, 26.0],
    "s-learner": [50.0, 40.0, 60.0],
    "x-learner": [52.0, 39.0, 65.0],
    UNRANKED: [math.nan, math.nan, math.nan],
}
UNRANKED_VISITS = [100.0, 110.0, 120.0]
SMALL_EXPERIMENT_SIZE = 2_000


@pytest.fixture
def results():
    rows = []
    for learner, values in QINI_BY_SPLIT.items():
        unranked = learner == UNRANKED
        for seed, value in enumerate(values):
            visits = UNRANKED_VISITS[seed] if unranked else value * 2
            rows.append(
                {
                    "seed": seed,
                    "learner": learner,
                    "depth": EVERYONE if unranked else TARGET_FRACTION,
                    "qini_auc": value,
                    "incremental_at_depth": visits,
                    "profit_at_depth": visits * 3,
                }
            )
    return pd.DataFrame(rows)


@pytest.fixture
def two_arm_frame():
    return pd.DataFrame(
        {
            "treatment": [1, 1, 1, 1, 0, 0, 0, 0],
            "outcome": [1, 1, 1, 0, 1, 0, 0, 0],
        }
    )


def test_summary_reports_range_mean_and_spread_across_splits(results):
    response = summarise(results).loc["response"]
    assert response["qini_auc_min"] == pytest.approx(10.0)
    assert response["qini_auc_max"] == pytest.approx(30.0)
    assert response["qini_auc_mean"] == pytest.approx(20.0)
    assert response["qini_auc_std"] == pytest.approx(10.0)
    assert response["splits"] == 3


def test_summary_carries_the_depth_each_strategy_targets(results):
    summary = summarise(results)
    assert summary.loc["s-learner", "depth"] == TARGET_FRACTION
    assert summary.loc[UNRANKED, "depth"] == EVERYONE


def test_unranked_qini_stays_undefined_in_the_summary(results):
    unranked = summarise(results).loc[UNRANKED]
    for stat in ["min", "max", "mean", "std"]:
        assert math.isnan(unranked[f"qini_auc_{stat}"])


def test_unranked_visits_and_profit_are_still_summarised(results):
    unranked = summarise(results).loc[UNRANKED]
    assert unranked["incremental_at_depth_min"] == pytest.approx(100.0)
    assert unranked["incremental_at_depth_max"] == pytest.approx(120.0)
    assert unranked["profit_at_depth_mean"] == pytest.approx(330.0)


def test_differences_are_taken_within_each_split(results):
    differences = paired_differences(results)
    row = differences.loc["x-learner minus s-learner"]
    assert row["mean_difference"] == pytest.approx(2.0)
    assert row["splits_ahead"] == 2
    assert row["splits"] == 3


def test_a_consistent_gap_shows_as_ahead_on_every_split(results):
    row = paired_differences(results).loc["s-learner minus response"]
    assert row["splits_ahead"] == row["splits"]


def test_the_unranked_row_is_not_compared_as_a_learner(results):
    comparisons = paired_differences(results).index
    assert not any(UNRANKED in comparison for comparison in comparisons)


def test_the_control_only_diagnostic_is_not_compared_as_a_learner(results):
    comparisons = paired_differences(results).index
    assert not any(CONTROL_ONLY in comparison for comparison in comparisons)


def test_leak_is_response_minus_control_only_split_by_split(results):
    leak = leak_difference(results)
    assert list(leak.index) == [f"response minus {CONTROL_ONLY}"]
    row = leak.iloc[0]
    assert row["mean_difference"] == pytest.approx(4.0)
    assert row["sd_difference"] == pytest.approx(2.0)
    assert row["splits_ahead"] == row["splits"] == 3


def test_the_control_only_diagnostic_is_summarised_like_a_learner(results):
    control_only = summarise(results).loc[CONTROL_ONLY]
    assert control_only["depth"] == TARGET_FRACTION
    assert control_only["qini_auc_mean"] == pytest.approx(16.0)


def test_average_effect_is_the_difference_in_outcome_rates(two_arm_frame):
    effect, half_width = average_effect(two_arm_frame)
    assert effect == pytest.approx(0.5)
    assert half_width > 0


def test_ate_summary_is_one_row_matching_the_average_effect(two_arm_frame):
    ate = ate_summary(two_arm_frame)
    effect, half_width = average_effect(two_arm_frame)
    assert len(ate) == 1
    assert ate.loc[0, "effect"] == pytest.approx(effect)
    assert ate.loc[0, "ci95_half_width"] == pytest.approx(half_width)
    assert ate.loc[0, "customers"] == len(two_arm_frame)
    assert ate.loc[0, "treated_share"] == pytest.approx(0.5)


@pytest.fixture(scope="module")
def small_experiment():
    frame = generate(DGPConfig(n=SMALL_EXPERIMENT_SIZE, seed=0))
    return frame[["treatment", "outcome", *feature_columns(frame)]]


def test_every_learner_gets_a_real_qini_and_only_the_unranked_row_is_nan(
    small_experiment,
):
    frame = small_experiment
    rows = pd.DataFrame(evaluate(frame, feature_columns(frame), seed=0))

    learners = rows[rows["learner"] != UNRANKED]
    assert set(learners["learner"]) == set(LEARNERS) | set(DIAGNOSTICS)
    assert learners["qini_auc"].notna().all()
    assert (learners["depth"] == TARGET_FRACTION).all()

    unranked = rows[rows["learner"] == UNRANKED].iloc[0]
    assert math.isnan(unranked["qini_auc"])
    assert unranked["depth"] == EVERYONE


def test_qini_curves_pass_through_each_learners_incremental_count(small_experiment):
    """The curve refits evaluate's split, so it agrees with evaluate's rows."""
    frame = small_experiment
    columns = feature_columns(frame)
    rows = pd.DataFrame(evaluate(frame, columns, seed=0)).set_index("learner")
    curves = qini_curves(frame, columns, seed=0)

    assert set(curves["learner"]) == set(LEARNERS) | set(DIAGNOSTICS)
    for learner, curve in curves.groupby("learner"):
        assert list(curve["depth"]) == list(CURVE_DEPTHS)
        assert curve["incremental"].iloc[0] == 0.0
        at_target = curve[curve["depth"] == TARGET_FRACTION]["incremental"]
        assert at_target.item() == rows.loc[learner, "incremental_at_depth"]


def test_outputs_round_trip_through_csv(results, two_arm_frame, tmp_path):
    curves = pd.DataFrame(
        {"seed": 0, "learner": "s-learner", "depth": CURVE_DEPTHS, "incremental": 1.0}
    )
    write_outputs(results, curves, ate_summary(two_arm_frame), tmp_path)

    stored_curves = pd.read_csv(tmp_path / "hillstrom_qini_curve.csv")
    pd.testing.assert_frame_equal(stored_curves, curves, check_dtype=False)

    per_split = pd.read_csv(tmp_path / "hillstrom_results.csv")
    assert per_split[per_split["learner"] == UNRANKED]["qini_auc"].isna().all()

    stability = pd.read_csv(tmp_path / "hillstrom_stability.csv", index_col="learner")
    pd.testing.assert_frame_equal(stability, summarise(results), check_dtype=False)

    ate = pd.read_csv(tmp_path / "hillstrom_ate.csv")
    assert ate.loc[0, "effect"] == pytest.approx(0.5)
