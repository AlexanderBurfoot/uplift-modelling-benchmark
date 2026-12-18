"""Tests for the check on the Criteo section of docs/RESULTS.md.

As for the other sections, each kind of drift the check claims to catch is
introduced on purpose and must be reported.
"""

import pandas as pd
import pytest

from scripts import readme_criteo
from scripts.readme_common import README, RESULTS_DOC
from scripts.readme_criteo import HEADING, check_criteo, response_standing
from scripts.readme_marketing import check_marketing


@pytest.fixture(scope="module")
def readme():
    return RESULTS_DOC.read_text()


def failures_after(readme: str, old: str, new: str) -> list[str]:
    altered = readme.replace(old, new)
    assert altered != readme, f"'{old}' is not in RESULTS.md"
    return check_criteo(altered)[0]


def test_the_committed_section_matches_the_committed_results(readme):
    failures, checked = check_criteo(readme)
    assert failures == []
    assert checked > 0


@pytest.mark.parametrize(
    "old, new",
    [
        ("85.0% of them", "84.0% of them"),
        ("by 2.2 on average", "by 3.2 on average"),
        ("AUC of 0.510", "AUC of 0.500"),
        ("on 13, but", "on 14, but"),
        ("on 17 of the 20 splits", "on 16 of the 20 splits"),
        ("top 30%, 2786.2 on average", "top 30%, 2796.2 on average"),
        ("| Top 30% | 652.9 to 1097.7 |", "| Top 30% | 652.9 to 1107.7 |"),
        ("| 654.6 to 1138.2 | 18 of 20 |", "| 654.6 to 1138.2 | 17 of 20 |"),
    ],
)
def test_a_changed_number_is_caught(readme, old, new):
    assert failures_after(readme, old, new)


def test_a_number_no_check_covers_is_caught(readme):
    failures = failures_after(
        readme, "Without costs that says nothing", "Without 2 costs that says nothing"
    )
    assert any("no check covers" in failure for failure in failures)


def test_a_missing_table_row_is_caught(readme):
    row = "| Uplift forest | Top 30% | 703.8 to 1153.7 | 13 of 20 | 2246.3 |\n"
    failures = failures_after(readme, row, "")
    assert any("missing rows" in failure for failure in failures)


def test_a_response_model_outside_the_uplift_range_fails_the_claim():
    by_split = pd.DataFrame(
        {
            "response": [10.0],
            "s-learner": [20.0],
            "t-learner": [30.0],
            "x-learner": [25.0],
            "dr-learner": [22.0],
            "uplift-forest": [21.0],
        }
    )
    first, low, high = response_standing(by_split)
    assert pd.isna(first)
    assert (low, high) == (20.0, 30.0)


def test_a_stale_stability_file_is_caught(readme, tmp_path):
    for name in readme_criteo.FILES:
        stored = readme_criteo.RESULTS / name
        tmp_path.joinpath(name).write_text(stored.read_text())
    stability = pd.read_csv(tmp_path / "criteo_stability.csv")
    stability.loc[0, "qini_auc_mean"] += 1
    stability.to_csv(tmp_path / "criteo_stability.csv", index=False)
    failures, _ = check_criteo(readme, tmp_path)
    assert failures == ["criteo_stability.csv is stale; rerun scripts/run_criteo.py"]


def test_the_marketing_summary_checks_the_criteo_claim():
    readme = README.read_text()
    altered = readme.replace("Qini area of 928.8\n", "Qini area of 938.8\n")
    assert altered != readme
    assert check_marketing(altered)[0]


def test_a_missing_section_is_reported(readme):
    failures, _ = check_criteo(readme.replace(HEADING, "## Something else"))
    assert failures == [f"RESULTS.md has no '{HEADING}' section"]
