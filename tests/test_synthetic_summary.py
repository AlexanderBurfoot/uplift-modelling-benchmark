"""Tests for the paired comparisons in the synthetic script.

The comparisons carry the README's claims about which learner leads, so
they are checked on a small frame where the answer can be worked out by
hand.
"""

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from scripts.run_synthetic import (
    ORACLE,
    SCENARIOS,
    evaluate,
    holm,
    leak_comparisons,
    paired_comparisons,
    paired_p_value,
    summarise,
)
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


def test_p_value_is_a_paired_t_test_on_the_per_seed_differences(results):
    row = paired_comparisons(results).loc[("baseline", "x-learner minus s-learner")]
    expected = stats.ttest_1samp([2.0, -1.0, 5.0], 0.0).pvalue
    assert row["p_value"] == pytest.approx(expected)


def test_a_constant_nonzero_gap_is_certain_and_a_zero_one_is_not():
    assert paired_p_value(pd.Series([-1.0, -1.0, -1.0])) == 0.0
    assert paired_p_value(pd.Series([0.0, 0.0, 0.0])) == 1.0


def test_holm_scales_by_tests_remaining_and_never_reverses_the_order():
    # Sorted: 0.01 * 3 = 0.03, then 0.03 * 2 = 0.06, then 0.04 * 1 = 0.04,
    # which is raised to 0.06 so a larger raw p is never adjusted below a
    # smaller one.
    raw = pd.Series({"a": 0.01, "b": 0.04, "c": 0.03})
    assert holm(raw).to_dict() == pytest.approx({"a": 0.03, "b": 0.06, "c": 0.06})


def test_holm_caps_adjusted_values_at_one():
    assert holm(pd.Series({"a": 0.5, "b": 0.6})).max() == 1.0


def test_holm_covers_every_scenario_as_one_family(results):
    comparisons = paired_comparisons(results)
    assert comparisons["p_holm"].equals(holm(comparisons["p_value"]))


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


SMALL_POPULATION = 1_000


def test_a_constant_effect_gives_no_correlation_for_anyone_including_the_oracle():
    """With one effect for everyone there is no order to recover, so a
    correlation score, the oracle's included, would be reporting noise."""
    rows = pd.DataFrame(
        evaluate("constant_effect", SCENARIOS["constant_effect"], SMALL_POPULATION, 0)
    )
    assert rows["spearman"].isna().all()
    assert rows.set_index("learner").loc[ORACLE, "pehe"] == 0.0


def summary_rows(scenario: str, oracle_spearman: float) -> list[dict]:
    """Two seeds of one scenario: x-learner areas 2 and 4, oracle areas 1 and 7."""
    rows = []
    for seed, (learner_area, oracle_area) in enumerate([(2.0, 1.0), (4.0, 7.0)]):
        common = {"scenario": scenario, "seed": seed, "pehe": 0.0}
        rows.append(
            {**common, "learner": "x-learner", "spearman": 0.5, "qini_auc": learner_area}
        )
        rows.append(
            {
                **common,
                "learner": ORACLE,
                "spearman": oracle_spearman,
                "qini_auc": oracle_area,
            }
        )
    return rows


def test_the_ratio_pools_areas_before_dividing():
    # Pooled: mean 3 over mean 4. Averaging per-seed ratios would give 1.29.
    summary = summarise(pd.DataFrame(summary_rows("baseline", 1.0)))
    assert summary.loc[("baseline", "x-learner"), "qini_vs_oracle"] == 0.75


def test_the_ratio_is_undefined_only_where_the_oracle_has_no_ordering():
    rows = summary_rows("baseline", 1.0) + summary_rows("constant_effect", np.nan)
    ratio = summarise(pd.DataFrame(rows))["qini_vs_oracle"]
    assert ratio.loc["constant_effect"].isna().all()
    assert ratio.loc["baseline"].notna().all()
