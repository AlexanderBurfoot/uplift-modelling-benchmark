"""Tests for the README checker.

A checker that passes everything is worse than none, so each kind of drift
it claims to catch is introduced on purpose and must be reported.
"""

import shutil

import pandas as pd
import pytest

from scripts.check_readme_claims import (
    README,
    RESULTS,
    check_hillstrom,
    check_synthetic,
    within_tolerance,
)

HILLSTROM_FILES = [
    "hillstrom_results.csv",
    "hillstrom_stability.csv",
    "hillstrom_ate.csv",
]


@pytest.fixture
def readme():
    return README.read_text()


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
    for name in HILLSTROM_FILES:
        shutil.copy(RESULTS / name, tmp_path / name)
    stability = pd.read_csv(tmp_path / "hillstrom_stability.csv")
    stability.loc[0, "qini_auc_max"] += 1
    stability.to_csv(tmp_path / "hillstrom_stability.csv", index=False)

    failures, _ = check_hillstrom(readme, tmp_path)
    assert any("stale" in failure for failure in failures)
