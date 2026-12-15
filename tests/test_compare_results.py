"""Tests for scripts/compare_results.py, the regeneration job's comparison."""

import math
import shutil

import pandas as pd
import pytest

from scripts.compare_results import (
    DIFFERS,
    MISSING,
    REPRODUCES,
    UNEXPECTED,
    compare_directories,
    compare_frames,
    main,
    result_files,
)
from scripts.readme_common import RESULTS

# Well inside the 1e-12 relative tolerance, and well outside it.
NOISE = 1e-15
CHANGE = 1e-6


def table() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "learner": ["s-learner", "t-learner", "x-learner"],
            "qini_auc": [41.5, 38.25, math.nan],
            "detectable": [True, False, True],
        }
    )


def test_an_identical_table_reproduces():
    assert compare_frames(table(), table())["verdict"] == REPRODUCES


def test_a_difference_inside_the_tolerance_reproduces():
    regenerated = table()
    regenerated.loc[0, "qini_auc"] *= 1 + NOISE
    assert compare_frames(table(), regenerated)["verdict"] == REPRODUCES


def test_a_changed_number_is_reported_with_its_size_and_column():
    regenerated = table()
    regenerated.loc[1, "qini_auc"] += CHANGE
    found = compare_frames(table(), regenerated)
    assert found["verdict"] == DIFFERS
    assert found["rows"] == "1 of 3"
    assert found["column"] == "qini_auc"
    assert float(found["largest"]) == pytest.approx(CHANGE)


def test_a_number_where_nan_was_committed_differs():
    regenerated = table()
    regenerated.loc[2, "qini_auc"] = 0.0
    found = compare_frames(table(), regenerated)
    assert found["verdict"] == DIFFERS
    assert found["largest"] == "text differs"


@pytest.mark.parametrize(
    ("column", "value"), [("learner", "dr-learner"), ("detectable", False)]
)
def test_changed_text_or_a_flipped_flag_differs(column, value):
    regenerated = table()
    regenerated.loc[0, column] = value
    found = compare_frames(table(), regenerated)
    assert found["verdict"] == DIFFERS
    assert found["column"] == column


def test_a_lost_row_or_column_differs():
    assert compare_frames(table(), table().iloc[:2])["verdict"] == DIFFERS
    assert (
        compare_frames(table(), table().drop(columns="detectable"))["verdict"] == DIFFERS
    )


def write(directory, name: str, frame: pd.DataFrame) -> None:
    directory.mkdir(exist_ok=True)
    frame.to_csv(directory / name, index=False)


def test_a_file_missing_from_either_side_differs(tmp_path):
    committed, regenerated = tmp_path / "committed", tmp_path / "regenerated"
    write(committed, "only_committed.csv", table())
    write(regenerated, "only_regenerated.csv", table())
    verdicts = {
        found["file"]: found["verdict"]
        for found in compare_directories(committed, regenerated)
    }
    assert verdicts == {"only_committed.csv": MISSING, "only_regenerated.csv": UNEXPECTED}


def test_environment_records_are_left_out(tmp_path):
    committed, regenerated = tmp_path / "committed", tmp_path / "regenerated"
    write(committed, "run_environment.csv", pd.DataFrame({"platform": ["macOS"]}))
    write(regenerated, "run_environment.csv", pd.DataFrame({"platform": ["Linux"]}))
    assert compare_directories(committed, regenerated) == []


def test_the_committed_results_reproduce_themselves_and_exit_zero(tmp_path, monkeypatch):
    summary = tmp_path / "summary.md"
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary))
    assert main([str(RESULTS), str(RESULTS)]) == 0
    assert summary.read_text().count(REPRODUCES) == len(result_files(RESULTS))


def test_one_changed_committed_number_makes_it_exit_one(tmp_path, monkeypatch):
    monkeypatch.delenv("GITHUB_STEP_SUMMARY", raising=False)
    regenerated = tmp_path / "regenerated"
    shutil.copytree(RESULTS, regenerated)
    results = pd.read_csv(regenerated / "synthetic_results.csv")
    results.loc[0, "qini_auc"] += CHANGE
    results.to_csv(regenerated / "synthetic_results.csv", index=False)
    assert main([str(RESULTS), str(regenerated)]) == 1


def test_the_wrong_number_of_arguments_is_refused():
    assert main([str(RESULTS)]) == 2
