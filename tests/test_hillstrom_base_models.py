"""Tests for the Hillstrom base-model rerun and its README checks."""

import pandas as pd
import pytest

from scripts.pinned_environment import reproduction_blockers
from scripts.readme_base_models import check_base_models
from scripts.readme_common import RESULTS_DOC
from scripts.run_base_models import BASE_MODEL, BASE_MODELS, builder
from scripts.run_hillstrom import RESULTS, SPLIT_SEEDS, evaluate
from uplift.data import feature_columns, load_hillstrom
from uplift.learners import _default_classifier, _default_regressor
from uplift.registry import BASE_MODEL_FITTED, BASE_MODEL_LEARNERS, LEARNERS

COMMITTED = RESULTS / "hillstrom_base_model_results.csv"
SPLIT = SPLIT_SEEDS[2]
# Learners in the main run that have no base models to rebuild on.
NOT_REBUILT = set(LEARNERS) - set(BASE_MODEL_LEARNERS)
OFF_THE_LOCK = reproduction_blockers()
# A forest run reproduces only on the platform that produced it as well.
BLOCKERS = {
    "linear": OFF_THE_LOCK,
    "forest": reproduction_blockers(RESULTS / "hillstrom_base_model_environment.csv"),
}


@pytest.fixture(scope="module")
def frame():
    return load_hillstrom()


def committed_split(path, seed: int) -> pd.DataFrame:
    """The committed rows of one split, for the learners a base model rebuilds."""
    committed = pd.read_csv(path).query("seed == @seed and learner not in @NOT_REBUILT")
    return committed.reset_index(drop=True)


def skip_if(blockers: list[str]) -> pytest.MarkDecorator:
    return pytest.mark.skipif(bool(blockers), reason="; ".join(blockers))


@skip_if(OFF_THE_LOCK)
def test_building_from_the_default_base_models_reproduces_the_main_run(frame):
    build = builder(lambda: (_default_classifier(), _default_regressor()))
    rows = pd.DataFrame(
        evaluate(frame, feature_columns(frame), SPLIT, build, BASE_MODEL_FITTED)
    )
    expected = committed_split(RESULTS / "hillstrom_results.csv", SPLIT)
    pd.testing.assert_frame_equal(rows, expected, rtol=1e-12)


@pytest.mark.parametrize(
    "name",
    [pytest.param(name, marks=skip_if(BLOCKERS[name])) for name in BASE_MODELS],
)
def test_a_committed_split_reproduces(frame, name):
    build = builder(BASE_MODELS[name])
    rows = pd.DataFrame(
        evaluate(frame, feature_columns(frame), SPLIT, build, BASE_MODEL_FITTED)
    )
    committed = pd.read_csv(COMMITTED).query(f"{BASE_MODEL} == @name and seed == @SPLIT")
    expected = committed.drop(columns=BASE_MODEL).reset_index(drop=True)
    pd.testing.assert_frame_equal(rows, expected, rtol=1e-12)


def test_committed_results_cover_every_base_model_split_and_learner():
    results = pd.read_csv(COMMITTED)
    counts = results.groupby([BASE_MODEL, "seed"]).size()
    assert set(results[BASE_MODEL]) == set(BASE_MODELS)
    assert set(results["seed"]) == set(SPLIT_SEEDS)
    assert (counts == counts.iloc[0]).all()
    assert set(BASE_MODEL_LEARNERS) <= set(results["learner"])


@pytest.fixture
def readme():
    return RESULTS_DOC.read_text()


def failures_after(readme: str, old: str, new: str) -> list[str]:
    altered = readme.replace(old, new)
    assert altered != readme, f"RESULTS.md no longer contains {old!r}"
    return check_base_models(altered)[0]


def test_a_changed_mean_is_caught(readme):
    failures = failures_after(readme, "| 29.8 (16 of 20) |", "| 39.8 (16 of 20) |")
    assert any("Hillstrom forest/dr-learner" in failure for failure in failures)


def test_a_changed_split_count_is_caught(readme):
    failures = failures_after(readme, "| 15.1 (6 of 20) |", "| 15.1 (16 of 20) |")
    assert any("Hillstrom linear/s-learner" in failure for failure in failures)


def test_a_missing_row_is_caught(readme):
    row = "| DR-learner | 45.9 (20 of 20) | 52.4 (20 of 20) | 29.8 (16 of 20) |\n"
    failures = failures_after(readme, row, "")
    assert any("no row 'DR-learner'" in failure for failure in failures)


def test_a_changed_prose_count_is_caught(readme):
    failures = failures_after(readme, "the T-learner on 19.", "the T-learner on 18.")
    assert any("18" in failure for failure in failures)
