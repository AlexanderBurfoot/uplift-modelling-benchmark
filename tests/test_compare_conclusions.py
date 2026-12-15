"""Tests for scripts/compare_conclusions.py, the regeneration job's pass/fail check."""

import shutil

import pandas as pd
import pytest

from scripts.compare_conclusions import (
    COMPARISON_KEYS,
    POWER_KEYS,
    check_directories,
    main,
)
from scripts.readme_common import RESULTS
from scripts.run_synthetic import SIGNIFICANCE

CONCLUSION_FILES = [*COMPARISON_KEYS, *POWER_KEYS]
COMPARISONS = "synthetic_comparisons.csv"
POWER = "power_summary.csv"
# Clearly above the significance level. SIGNIFICANCE itself is stored as
# 0.050000000000000044, and a CSV round trip can land it just below.
NOT_SIGNIFICANT = 2 * SIGNIFICANCE


@pytest.fixture
def regenerated(tmp_path):
    """A copy of the committed conclusion files, for a test to change."""
    for name in CONCLUSION_FILES:
        shutil.copy(RESULTS / name, tmp_path / name)
    return tmp_path


def rewrite(directory, name, change) -> None:
    path = directory / name
    frame = pd.read_csv(path)
    frame = change(frame)
    frame.to_csv(path, index=False)


def changes_in(regenerated, name) -> list[str]:
    checks = check_directories(RESULTS, regenerated)
    return next(check for check in checks if check["file"] == name)["changes"]


def committed_row(significant: bool) -> int:
    """The first committed comparison that is, or is not, significant."""
    frame = pd.read_csv(RESULTS / COMPARISONS)
    return int(frame.index[(frame["p_holm"] < SIGNIFICANCE) == significant][0])


def set_cell(row: int, column: str, value):
    def change(frame):
        frame.loc[row, column] = value
        return frame

    return change


def test_the_committed_results_keep_their_conclusions_and_exit_zero(
    tmp_path, monkeypatch
):
    summary = tmp_path / "summary.md"
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary))
    assert main([str(RESULTS), str(RESULTS)]) == 0
    written = summary.read_text()
    assert all(name in written for name in CONCLUSION_FILES)
    assert "Changed:" not in written


def test_every_row_of_every_conclusions_file_is_checked():
    checks = check_directories(RESULTS, RESULTS)
    assert [check["file"] for check in checks] == CONCLUSION_FILES
    for check in checks:
        assert check["rows"] == len(pd.read_csv(RESULTS / check["file"]))


def test_a_p_value_that_stays_on_its_side_changes_nothing(regenerated):
    row = committed_row(significant=True)
    p_holm = pd.read_csv(RESULTS / COMPARISONS).at[row, "p_holm"]
    rewrite(regenerated, COMPARISONS, set_cell(row, "p_holm", p_holm / 2))
    assert changes_in(regenerated, COMPARISONS) == []


def test_crossing_the_significance_level_is_a_change(regenerated):
    row = committed_row(significant=True)
    rewrite(regenerated, COMPARISONS, set_cell(row, "p_holm", NOT_SIGNIFICANT))
    [change] = changes_in(regenerated, COMPARISONS)
    assert "significant True became False" in change


def test_a_significant_difference_that_turns_round_is_a_change(regenerated):
    row = committed_row(significant=True)
    difference = pd.read_csv(RESULTS / COMPARISONS).at[row, "mean_difference"]
    rewrite(regenerated, COMPARISONS, set_cell(row, "mean_difference", -difference))
    [change] = changes_in(regenerated, COMPARISONS)
    assert "significant either way" in change


def test_a_difference_that_is_not_significant_may_turn_round(regenerated):
    row = committed_row(significant=False)
    difference = pd.read_csv(RESULTS / COMPARISONS).at[row, "mean_difference"]
    rewrite(regenerated, COMPARISONS, set_cell(row, "mean_difference", -difference))
    assert changes_in(regenerated, COMPARISONS) == []


def test_a_gap_that_stops_being_detectable_is_a_change(regenerated):
    frame = pd.read_csv(RESULTS / POWER)
    row = int(frame.index[frame["detectable"]][0])
    rewrite(regenerated, POWER, set_cell(row, "detectable", False))
    [change] = changes_in(regenerated, POWER)
    assert "detectable True became False" in change


def test_a_lost_row_is_a_change(regenerated):
    rewrite(regenerated, COMPARISONS, lambda frame: frame.drop(index=0))
    [change] = changes_in(regenerated, COMPARISONS)
    assert change.endswith("not regenerated")


def test_a_missing_file_is_a_change(regenerated):
    (regenerated / POWER).unlink()
    assert changes_in(regenerated, POWER) == ["not regenerated"]


def test_a_changed_conclusion_makes_it_exit_one(regenerated, monkeypatch):
    monkeypatch.delenv("GITHUB_STEP_SUMMARY", raising=False)
    row = committed_row(significant=True)
    rewrite(regenerated, COMPARISONS, set_cell(row, "p_holm", NOT_SIGNIFICANT))
    assert main([str(RESULTS), str(regenerated)]) == 1


def test_the_wrong_number_of_arguments_is_refused():
    assert main([str(RESULTS)]) == 2
