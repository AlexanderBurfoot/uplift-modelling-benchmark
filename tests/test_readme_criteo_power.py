"""Tests for the checks on the Criteo sample sizes in RESULTS.md and the README.

As for the other sections, each kind of drift the checks claim to catch is
introduced on purpose and must be reported.
"""

import math

import pytest

from scripts import readme_power
from scripts.readme_common import README, RESULTS, RESULTS_DOC
from scripts.readme_marketing import check_marketing
from scripts.readme_power import CRITEO, check_power, criteo_verdicts

DR_ROW = "| DR-learner beats random | 20,000 | 320,000 | 42,693 | 320,000 |"


def power_failures(old: str, new: str) -> list[str]:
    text = RESULTS_DOC.read_text()
    assert old in text, f"'{old}' is not in RESULTS.md"
    return check_power(text.replace(old, new))[0]


def marketing_failures(old: str, new: str) -> list[str]:
    text = README.read_text()
    assert old in text, f"'{old}' is not in the README"
    return check_marketing(text.replace(old, new))[0]


def test_a_changed_criteo_cell_is_caught():
    changed = DR_ROW[: -len("320,000 |")] + "80,000 |"
    failures = power_failures(DR_ROW, changed)
    assert any(CRITEO in failure for failure in failures)


@pytest.mark.parametrize(
    "old, new",
    [
        ("lifted visits by 1.0 point", "lifted visits by 2.0 point"),
        ("its\n14 million users", "its\n24 million users"),
        ("beats random from 320,000 users", "beats random from 80,000 users"),
        ("rests on 10 tests", "rests on 20 tests"),
        ("20 at each but 10 at", "20 at each but 15 at"),
    ],
)
def test_a_changed_criteo_prose_number_is_caught(old, new):
    assert power_failures(old, new)


@pytest.mark.parametrize(
    "old, new",
    [
        ("a real lift\nof about 1 point", "a real lift\nof about 3 point"),
        ("reliably below 320,000", "reliably below 80,000"),
        ("model at any size up to 1,280,000", "model at any size up to 320,000"),
    ],
)
def test_a_changed_criteo_number_in_the_summary_is_caught(old, new):
    assert marketing_failures(old, new)


@pytest.fixture
def summaries():
    loaded = readme_power.load(RESULTS)
    assert not isinstance(loaded, str), loaded
    return {name: frame.copy() for name, frame in loaded.summaries.items()}


def test_the_committed_verdicts_are_the_ones_quoted(summaries):
    verdicts = criteo_verdicts(summaries)
    assert verdicts.beats_random == 320_000
    assert verdicts.nothing_further == max(readme_power.SIZES)


def test_an_early_detection_against_random_voids_the_starting_size(summaries):
    summaries[CRITEO].loc[("response minus random", 80_000), "detectable"] = True
    assert math.isnan(criteo_verdicts(summaries).beats_random)


def test_a_learner_beating_the_response_model_voids_the_never(summaries):
    largest = max(readme_power.SIZES)
    summaries[CRITEO].loc[("x-learner minus response", largest), "detectable"] = True
    assert math.isnan(criteo_verdicts(summaries).nothing_further)
