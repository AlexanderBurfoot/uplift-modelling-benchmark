"""Tests for the paired comparisons in the synthetic script.

The comparisons carry the README's claims about which learner leads, so
they are checked on a small frame where the answer can be worked out by
hand.
"""

import pandas as pd
import pytest

from scripts.run_synthetic import ORACLE, leak_comparisons, paired_comparisons
from uplift.learners import ControlResponseModel

# Per seed, x-learner minus s-learner is 2, -1 and 5: mean 2, standard
# deviation 3. With 2 degrees of freedom the 97.5% t quantile is 4.3027, so
# the 95% half-width is 4.3027 * 3 / sqrt(3).
#
# Response minus its control-only version is 1, 0 and 2: mean 1, standard
# deviation 1, ahead on two seeds (a tie is not ahead).
CONTROL_ONLY = ControlResponseModel.name
QINI_BY_SEED = {
    "response": [1.0, 2.0, 3.0],
    CONTROL_ONLY: [0.0, 2.0, 1.0],
    "s-learner": [10.0, 12.0, 8.0],
    "t-learner": [9.0, 11.0, 7.0],
    "x-learner": [12.0, 11.0, 13.0],
    ORACLE: [20.0, 20.0, 20.0],
}
T_QUANTILE = 4.3027
EXPECTED_HALF_WIDTH = T_QUANTILE * 3 / 3**0.5
EXPECTED_LEAK_HALF_WIDTH = T_QUANTILE * 1 / 3**0.5


@pytest.fixture
def results():
    rows = [
        {
            "scenario": scenario,
            "seed": seed,
            "learner": learner,
            "qini_auc": value + shift,
        }
        for scenario, shift in [("baseline", 0.0), ("small_effect", 100.0)]
        for learner, values in QINI_BY_SEED.items()
        for seed, value in enumerate(values)
    ]
    return pd.DataFrame(rows)


def test_difference_is_taken_within_each_seed(results):
    row = paired_comparisons(results).loc[("baseline", "x-learner minus s-learner")]
    assert row["mean_difference"] == pytest.approx(2.0)
    assert row["seeds_ahead"] == 2
    assert row["seeds"] == 3


def test_interval_is_a_t_interval_on_the_paired_differences(results):
    row = paired_comparisons(results).loc[("baseline", "x-learner minus s-learner")]
    assert row["ci95_half_width"] == pytest.approx(EXPECTED_HALF_WIDTH, rel=1e-4)


def test_a_constant_gap_has_no_width_and_trails_on_every_seed(results):
    row = paired_comparisons(results).loc[("baseline", "t-learner minus s-learner")]
    assert row["mean_difference"] == pytest.approx(-1.0)
    assert row["ci95_half_width"] == pytest.approx(0.0)
    assert row["seeds_ahead"] == 0


def test_scenarios_are_compared_separately(results):
    comparisons = paired_comparisons(results)
    assert set(comparisons.index.get_level_values("scenario")) == {
        "baseline",
        "small_effect",
    }
    assert len(comparisons) == 2 * 6


def test_the_oracle_is_not_compared_as_a_learner(results):
    comparisons = paired_comparisons(results).index.get_level_values("comparison")
    assert not any(ORACLE in comparison for comparison in comparisons)


def test_the_control_only_diagnostic_is_not_compared_as_a_learner(results):
    comparisons = paired_comparisons(results).index.get_level_values("comparison")
    assert not any(CONTROL_ONLY in comparison for comparison in comparisons)


def test_leak_is_response_minus_control_only_once_per_scenario(results):
    leak = leak_comparisons(results)
    assert list(leak.index) == [
        ("baseline", f"response minus {CONTROL_ONLY}"),
        ("small_effect", f"response minus {CONTROL_ONLY}"),
    ]
    row = leak.loc[("baseline", f"response minus {CONTROL_ONLY}")]
    assert row["mean_difference"] == pytest.approx(1.0)
    assert row["ci95_half_width"] == pytest.approx(EXPECTED_LEAK_HALF_WIDTH, rel=1e-4)
    assert row["seeds_ahead"] == 2
    assert row["seeds"] == 3
