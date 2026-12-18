"""Tests for the README checker.

A checker that passes everything is worse than none, so each kind of drift
it claims to catch is introduced on purpose and must be reported.
"""

import shutil

import pandas as pd
import pytest

from scripts import readme_hillstrom, readme_power, readme_synthetic
from scripts.readme_base_models import check_base_models
from scripts.readme_common import RESULTS, RESULTS_DOC, within_tolerance
from scripts.readme_hillstrom import check_hillstrom
from scripts.readme_power import check_cell, check_power, detectable_from
from scripts.readme_synthetic import check_synthetic


def copy_results(names: list[str], destination):
    for name in names:
        shutil.copy(RESULTS / name, destination / name)


@pytest.fixture
def readme():
    return RESULTS_DOC.read_text()


@pytest.mark.parametrize(
    "token, actual, accepted",
    [
        ("0.0452", 0.04523, True),
        ("0.0452", 0.0458, False),
        ("49.3", 49.33, True),
        ("49.3", 49.4, False),
        ("−52.6", -52.58, True),
        ("50.1%", 50.09, True),
        ("20", 19, False),
    ],
)
def test_tolerance_is_half_a_unit_of_the_last_quoted_digit(token, actual, accepted):
    assert within_tolerance(token, actual) is accepted


def test_the_committed_readme_matches_the_committed_results(readme):
    assert check_synthetic(readme)[0] == []
    assert check_hillstrom(readme)[0] == []
    assert check_power(readme)[0] == []
    assert check_base_models(readme)[0] == []


def test_a_changed_prose_number_is_caught(readme):
    altered = readme.replace("**0.0452 (95% CI", "**0.0462 (95% CI")
    assert altered != readme
    failures, _ = check_hillstrom(altered)
    assert any("0.0462" in failure for failure in failures)


def test_a_changed_table_number_is_caught(readme):
    altered = readme.replace("| 35.4 to 60.3 |", "| 35.4 to 66.3 |")
    assert altered != readme
    assert check_hillstrom(altered)[0]


def test_a_number_no_check_covers_is_caught(readme):
    altered = readme.replace("**What this cannot show.**", "It took 7 weeks. **What")
    failures, _ = check_hillstrom(altered)
    assert any("no check covers" in failure for failure in failures)


def test_a_dash_where_a_number_is_due_is_caught(readme):
    altered = readme.replace("| Top 30% | 35.4 to 60.3 |", "| Top 30% | — |")
    assert altered != readme
    assert check_hillstrom(altered)[0]


def test_a_stale_stability_file_is_caught(readme, tmp_path):
    copy_results(readme_hillstrom.FILES, tmp_path)
    stability = pd.read_csv(tmp_path / "hillstrom_stability.csv")
    stability.loc[0, "qini_auc_max"] += 1
    stability.to_csv(tmp_path / "hillstrom_stability.csv", index=False)

    failures, _ = check_hillstrom(readme, tmp_path)
    assert any("stale" in failure for failure in failures)


def test_a_changed_synthetic_prose_number_is_caught(readme):
    altered = readme.replace("averages 8.5 incremental", "averages 4.7 incremental")
    assert altered != readme
    failures, _ = check_synthetic(altered)
    assert any("4.7" in failure for failure in failures)


CONSTANT_ROW = "| Constant effect for everyone | — | — | — | — |"


def test_a_number_where_the_synthetic_ratio_is_undefined_is_caught(readme):
    altered = readme.replace(
        CONSTANT_ROW, "| Constant effect for everyone | 0.52 | — | — | — |"
    )
    assert altered != readme
    failures, _ = check_synthetic(altered)
    assert any("constant_effect/response" in failure for failure in failures)


def test_a_dash_where_a_synthetic_ratio_exists_is_caught(readme):
    altered = readme.replace(
        "| 0.26 | 0.66 | 0.56 | 0.69 |", "| — | 0.66 | 0.56 | 0.69 |"
    )
    assert altered != readme
    failures, _ = check_synthetic(altered)
    assert any("baseline/response" in failure for failure in failures)


def test_an_unearned_bold_is_caught(readme):
    altered = readme.replace(
        "| 0.26 | 0.66 | 0.56 | 0.69 |", "| 0.26 | 0.66 | 0.56 | **0.69** |"
    )
    assert altered != readme
    failures, _ = check_synthetic(altered)
    assert any("bold" in failure for failure in failures)


def test_bold_lost_to_the_holm_correction_is_caught(readme):
    """Unbalanced arms: the S-learner's intervals against T and X exclude
    zero, but neither gap survives the correction, so it may not be bold."""
    altered = readme.replace("| 0.02 | 0.60 |", "| 0.02 | **0.60** |")
    assert altered != readme
    failures, _ = check_synthetic(altered)
    assert any("unbalanced_arms/s-learner" in failure for failure in failures)


def comparison_rows(p_holm_against_t: float) -> pd.DataFrame:
    """X-learner ahead of S at a corrected 0.01, and of T at the given value."""
    index = pd.MultiIndex.from_tuples(
        [
            ("baseline", "x-learner minus s-learner"),
            ("baseline", "x-learner minus t-learner"),
        ],
        names=["scenario", "comparison"],
    )
    return pd.DataFrame(
        {"mean_difference": [2.0, 1.0], "p_holm": [0.01, p_holm_against_t]}, index=index
    )


def test_a_learner_leads_only_if_every_corrected_comparison_favours_it():
    assert readme_synthetic.leads_every_comparison(
        comparison_rows(0.01), "baseline", "x-learner"
    )
    assert not readme_synthetic.leads_every_comparison(
        comparison_rows(0.06), "baseline", "x-learner"
    )
    assert not readme_synthetic.leads_every_comparison(
        comparison_rows(0.01), "baseline", "s-learner"
    )


def test_a_changed_holm_p_cell_is_caught(readme):
    altered = readme.replace("| 14 of 20 | 0.089 |", "| 14 of 20 | 0.30 |")
    assert altered != readme
    failures, _ = check_synthetic(altered)
    assert any("x-learner minus t-learner" in failure for failure in failures)


def test_a_changed_comparison_cell_is_caught(readme):
    altered = readme.replace(
        "| X − S | −2.2 | ±1.6 | 5 of 20 |", "| X − S | −2.2 | ±1.6 | 9 of 20 |"
    )
    assert altered != readme
    assert check_synthetic(altered)[0]


def test_a_wrong_count_of_uplift_forest_gaps_surviving_is_caught(readme):
    altered = readme.replace("3 of its 12 gaps", "4 of its 12 gaps")
    assert altered != readme
    failures, _ = check_synthetic(altered)
    assert any("gaps to a meta-learner" in failure for failure in failures)


def test_a_changed_uplift_forest_split_count_on_hillstrom_is_caught(readme):
    altered = readme.replace(
        "S-learner on only 12 of the splits", "S-learner on only 14 of the splits"
    )
    assert altered != readme
    failures, _ = check_hillstrom(altered)
    assert any("the text says 14, results give 12" in failure for failure in failures)


def test_a_stale_comparisons_file_is_caught(readme, tmp_path):
    copy_results(readme_synthetic.FILES, tmp_path)
    comparisons = pd.read_csv(tmp_path / "synthetic_comparisons.csv")
    comparisons.loc[0, "mean_difference"] += 1
    comparisons.to_csv(tmp_path / "synthetic_comparisons.csv", index=False)

    failures, _ = check_synthetic(readme, tmp_path)
    assert any("stale" in failure for failure in failures)


def test_a_changed_leak_table_cell_is_caught(readme):
    altered = readme.replace(
        "| Baseline | −0.03 | 12.2 | ±2.0 |", "| Baseline | −0.03 | 14.2 | ±2.0 |"
    )
    assert altered != readme
    failures, _ = check_synthetic(altered)
    assert any("leak baseline" in failure for failure in failures)


def test_a_stale_leak_file_is_caught(readme, tmp_path):
    copy_results(readme_synthetic.FILES, tmp_path)
    leak = pd.read_csv(tmp_path / "synthetic_leak.csv")
    leak.loc[0, "ci95_half_width"] += 1
    leak.to_csv(tmp_path / "synthetic_leak.csv", index=False)

    failures, _ = check_synthetic(readme, tmp_path)
    assert any("synthetic_leak.csv is stale" in failure for failure in failures)


def test_a_changed_control_only_prose_number_is_caught(readme):
    altered = readme.replace(
        "above zero on only 8 of the 20", "above zero on only 3 of the 20"
    )
    assert altered != readme
    failures, _ = check_hillstrom(altered)
    assert any("only 3 of the 20" in failure for failure in failures)


def gap_by_size(detectable: list[bool], means: list[float]) -> pd.DataFrame:
    sizes = [5_000, 20_000, 80_000]
    return pd.DataFrame(
        {"detectable": detectable, "mean_difference": means},
        index=pd.Index(sizes, name="n"),
    )


def test_detection_counts_only_from_where_it_holds_at_every_larger_size():
    # Detectable at 5,000 by chance, lost at 20,000, back at 80,000.
    gap = gap_by_size([True, False, True], [1.0, 1.0, 1.0])
    assert detectable_from(gap) == 80_000
    assert detectable_from(gap_by_size([False, False, False], [0.0] * 3)) is None


def test_a_beats_row_with_a_negative_gap_is_caught():
    gap = gap_by_size([False, True, True], [-1.0, -1.0, -1.0])
    failures = check_cell("here", "20,000", gap, beats=True)
    assert any("not positive" in failure for failure in failures)
    assert check_cell("here", "20,000", gap, beats=False) == []


def test_a_changed_sample_size_cell_is_caught(readme):
    altered = readme.replace(
        "| S-learner beats random | 20,000 | 1,280,000 |",
        "| S-learner beats random | 20,000 | 320,000 |",
    )
    assert altered != readme
    failures, _ = check_power(altered)
    assert any("s-learner minus random/small_effect" in failure for failure in failures)


def test_a_size_where_the_gap_is_never_detected_is_caught(readme):
    altered = readme.replace(
        "| X-learner against DR-learner | not by 1,280,000 |",
        "| X-learner against DR-learner | 1,280,000 |",
    )
    assert altered != readme
    failures, _ = check_power(altered)
    assert any("never reach" in failure for failure in failures)


def test_a_changed_sample_size_prose_number_is_caught(readme):
    altered = readme.replace("by 1.2 per 1,000", "by 2.2 per 1,000")
    assert altered != readme
    failures, _ = check_power(altered)
    assert any("2.2" in failure for failure in failures)


def test_a_stale_power_summary_is_caught(readme, tmp_path):
    summaries = [summary for summary, _, _ in readme_power.FILES.values()]
    power_files = [*readme_power.FILES, *summaries]
    copy_results([*power_files, "hillstrom_ate.csv", "criteo_ate.csv"], tmp_path)
    summary = pd.read_csv(tmp_path / "power_summary.csv")
    summary.loc[0, "mean_difference"] += 1
    summary.to_csv(tmp_path / "power_summary.csv", index=False)

    failures, _ = check_power(readme, tmp_path)
    assert any("power_summary.csv is stale" in failure for failure in failures)
