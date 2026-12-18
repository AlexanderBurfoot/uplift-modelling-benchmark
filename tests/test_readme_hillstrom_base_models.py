"""Tests for the processor allowance on the README's Hillstrom forest means.

The allowance exists because forest means move by up to 0.086 on x86
(docs/DECISIONS.md, 2026-12-15). It must widen only those means, only by
the amount the README states, and never the counts of splits won.
"""

import pytest

from scripts.readme_base_models import check_base_models
from scripts.readme_common import RESULTS_DOC, within_tolerance
from scripts.readme_hillstrom_base_models import PLATFORM_TOLERANCE

# The committed DR-learner means are 45.9123 (boosting), 52.3634 (linear)
# and 29.8036 (forest). Each replacement below is chosen against those.
DR_ROW = "| DR-learner | 45.9 (20 of 20) | 52.4 (20 of 20) | 29.8 (16 of 20) |"
STATED = "each mean differs by up to 0.1 from these"


def check_with(old: str, new: str) -> list[str]:
    readme = RESULTS_DOC.read_text()
    assert old in readme
    return check_base_models(readme.replace(old, new))[0]


def dr_row(boosting: str = "45.9", linear: str = "52.4", forest: str = "29.8") -> str:
    return (
        f"| DR-learner | {boosting} (20 of 20) | {linear} (20 of 20) "
        f"| {forest} (16 of 20) |"
    )


def test_the_allowance_widens_rounding_and_never_narrows_it():
    assert within_tolerance("29.8", 29.72, PLATFORM_TOLERANCE)
    assert not within_tolerance("29.8", 29.69, PLATFORM_TOLERANCE)
    assert within_tolerance("30", 29.6, PLATFORM_TOLERANCE)


def test_a_forest_mean_inside_the_allowance_passes():
    # 0.096 from the result: outside rounding, inside the allowance.
    assert check_with(DR_ROW, dr_row(forest="29.9")) == []


def test_a_forest_mean_outside_the_allowance_is_caught():
    failures = check_with(DR_ROW, dr_row(forest="30.0"))
    assert any("forest/dr-learner" in failure for failure in failures)


@pytest.mark.parametrize(
    "base, row",
    [("boosting", dr_row(boosting="46.0")), ("linear", dr_row(linear="52.3"))],
)
def test_other_base_models_get_no_allowance(base, row):
    # 0.088 and 0.063 from their results: inside 0.1, outside rounding.
    failures = check_with(DR_ROW, row)
    assert any(f"{base}/dr-learner" in failure for failure in failures)


def test_a_forest_count_of_splits_won_is_still_exact():
    failures = check_with("29.8 (16 of 20)", "29.8 (17 of 20)")
    assert any("forest/dr-learner" in failure for failure in failures)


def test_the_readme_must_state_the_allowance_the_check_uses():
    failures = check_with(STATED, STATED.replace("0.1", "0.2"))
    assert any("0.2" in failure for failure in failures)
