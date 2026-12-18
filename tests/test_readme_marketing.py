"""Tests for the check on the README's marketing summary.

As in test_readme_claims.py, each kind of drift the check claims to catch
is introduced on purpose and must be reported.
"""

import pytest

from scripts.readme_common import README, RESULTS_DOC
from scripts.readme_marketing import HEADING, check_marketing
from scripts.readme_power import check_power


@pytest.fixture(scope="module")
def readme():
    return README.read_text()


def failures_after(readme: str, old: str, new: str) -> list[str]:
    altered = readme.replace(old, new)
    assert altered != readme, f"'{old}' is not in the README"
    return check_marketing(altered)[0]


def test_the_committed_summary_matches_the_committed_results(readme):
    failures, checked = check_marketing(readme)
    assert failures == []
    assert checked > 0


@pytest.mark.parametrize(
    "old, new",
    [
        ("brought 113.0 incremental", "brought 123.0 incremental"),
        ("against 142.8 to 148.4", "against 142.8 to 150.4"),
        ("targeting on only 8 of", "targeting on only 9 of"),
        ("a test of 20,000 customers", "a test of 5,000 customers"),
        ("and\n80,000 for all four", "and\n20,000 for all four"),
        ("visits by 4.5 points", "visits by 5.5 points"),
        ("none of the 18", "none of the 17"),
    ],
)
def test_a_changed_summary_number_is_caught(readme, old, new):
    assert failures_after(readme, old, new)


def test_naming_the_t_learner_among_the_early_learners_is_caught(readme):
    failures = failures_after(
        readme, "for the S-, X- and DR-learners", "for the S-, T- and DR-learners"
    )
    assert any("no longer matches" in failure for failure in failures)


def test_a_number_no_check_covers_is_caught(readme):
    failures = failures_after(
        readme, "how many to contact.", "how many to contact. Most need 3 tests."
    )
    assert any("no check covers" in failure for failure in failures)


def test_a_missing_summary_is_reported(readme):
    failures, _ = check_marketing(readme.replace(HEADING, "## Something else"))
    assert failures == [f"README has no '{HEADING}' section"]


@pytest.mark.parametrize(
    "old, new",
    [
        ("test of 20,000 customers answers", "test of 5,000 customers answers"),
        ("the second needs 80,000", "the second needs 20,000"),
        ("third needs 320,000 for", "third needs 80,000 for"),
        ("unresolved at 1,280,000", "unresolved at 320,000"),
    ],
)
def test_a_changed_campaign_size_in_the_sample_size_section_is_caught(old, new):
    results = RESULTS_DOC.read_text()
    altered = results.replace(old, new)
    assert altered != results, f"'{old}' is not in RESULTS.md"
    assert check_power(altered)[0]
