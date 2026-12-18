"""Tests for the base-model rerun in scripts/run_base_models.py."""

import shutil

import numpy as np
import pandas as pd
import pytest

from scripts.pinned_environment import reproduction_blockers
from scripts.readme_base_models import FILES, check_base_models
from scripts.readme_common import RESULTS_DOC
from scripts.readme_synthetic import FILES as SYNTHETIC_FILES
from scripts.run_base_models import (
    BASE_MODEL,
    BASE_MODELS,
    builder,
    compare_within,
    forest_models,
)
from scripts.run_synthetic import POPULATION, RESULTS, SCENARIOS, SEEDS, evaluate
from uplift.learners import (
    XLearner,
    _default_classifier,
    _default_regressor,
)
from uplift.registry import BASE_MODEL_FITTED, BASE_MODEL_LEARNERS, LEARNERS

COMMITTED = RESULTS / "base_model_results.csv"
OFF_THE_LOCK = reproduction_blockers()
# A forest run reproduces only on the platform that produced it as well.
BLOCKERS = {
    "linear": OFF_THE_LOCK,
    "forest": reproduction_blockers(RESULTS / "base_model_environment.csv"),
}
PREDICTION_REPEATS = 20
# Learners in the main run that have no base models to rebuild on.
NOT_REBUILT = set(LEARNERS) - set(BASE_MODEL_LEARNERS)
COMPARISONS_PER_FAMILY = (
    len(SCENARIOS) * len(BASE_MODEL_LEARNERS) * (len(BASE_MODEL_LEARNERS) - 1) // 2
)


def default_models():
    return _default_classifier(), _default_regressor()


def skip_if(blockers: list[str]) -> pytest.MarkDecorator:
    return pytest.mark.skipif(bool(blockers), reason="; ".join(blockers))


@skip_if(OFF_THE_LOCK)
def test_building_from_the_default_base_models_reproduces_the_main_run():
    # Shows the rerun differs from the main benchmark only in the base model.
    scenario, seed = "unbalanced_arms", SEEDS[0]
    build = builder(default_models)
    rows = evaluate(
        scenario, SCENARIOS[scenario], POPULATION, seed, build, BASE_MODEL_FITTED
    )
    committed = pd.read_csv(RESULTS / "synthetic_results.csv").query(
        "scenario == @scenario and seed == @seed and learner not in @NOT_REBUILT"
    )
    pd.testing.assert_frame_equal(
        pd.DataFrame(rows), committed.reset_index(drop=True), rtol=1e-12
    )


def test_every_build_gets_its_own_base_models():
    build = builder(BASE_MODELS["linear"])
    first, second = build(XLearner), build(XLearner)
    assert first.outcome_model is not second.outcome_model


def fake_results() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    rows = [
        {
            BASE_MODEL: base,
            "scenario": scenario,
            "seed": seed,
            "learner": learner,
            "qini_auc": rng.normal(),
        }
        for base in BASE_MODELS
        for scenario in SCENARIOS
        for seed in range(5)
        for learner in BASE_MODEL_LEARNERS
    ]
    return pd.DataFrame(rows)


def test_each_base_model_is_its_own_holm_family():
    compared = compare_within(fake_results())
    for base in BASE_MODELS:
        family = compared.xs(base, level=BASE_MODEL)
        assert len(family) == COMPARISONS_PER_FAMILY
        smallest = family["p_value"].idxmin()
        expected = min(1.0, COMPARISONS_PER_FAMILY * family.loc[smallest, "p_value"])
        assert family.loc[smallest, "p_holm"] == pytest.approx(expected)


def test_committed_results_cover_every_base_model_scenario_seed_and_learner():
    results = pd.read_csv(COMMITTED)
    counts = results.groupby([BASE_MODEL, "scenario", "seed"]).size()
    assert set(results[BASE_MODEL]) == set(BASE_MODELS)
    assert set(results["scenario"]) == set(SCENARIOS)
    assert set(results["seed"]) == set(SEEDS)
    assert (counts == counts.iloc[0]).all()
    assert set(BASE_MODEL_LEARNERS) <= set(results["learner"])


FOREST_UNBALANCED = "| Unbalanced arms | Forest | 0.06 | 0.43 | 0.47 | **0.70** | 0.47 |"


@pytest.fixture
def readme():
    return RESULTS_DOC.read_text()


def failures_after(readme: str, old: str, new: str, results_dir=RESULTS) -> list[str]:
    altered = readme.replace(old, new)
    assert altered != readme, f"RESULTS.md no longer contains {old!r}"
    return check_base_models(altered, results_dir)[0]


def test_a_changed_ratio_cell_is_caught(readme):
    altered_row = FOREST_UNBALANCED.replace("| 0.43 |", "| 0.53 |")
    failures = failures_after(readme, FOREST_UNBALANCED, altered_row)
    assert any("forest/unbalanced_arms/s-learner" in failure for failure in failures)


def test_a_lost_bold_is_caught(readme):
    failures = failures_after(readme, "**0.70**", "0.70")
    assert any("bold disagrees" in failure for failure in failures)


def test_a_missing_row_is_caught(readme):
    failures = failures_after(readme, FOREST_UNBALANCED + "\n", "")
    assert any("missing rows" in failure for failure in failures)


def test_a_changed_survival_count_is_caught(readme):
    failures = failures_after(readme, "| 9 of 12 | 12 of 12 |", "| 9 of 12 | 11 of 12 |")
    assert any("survival" in failure and "forest" in failure for failure in failures)


def test_a_changed_prose_number_is_caught(readme):
    failures = failures_after(readme, "at most 0.03 in any", "at most 0.13 in any")
    assert any("0.13" in failure for failure in failures)


def test_stale_comparisons_are_caught(readme, tmp_path):
    for name in [*FILES, *SYNTHETIC_FILES]:
        shutil.copy(RESULTS / name, tmp_path / name)
    stored = pd.read_csv(tmp_path / FILES[1])
    stored.loc[0, "mean_difference"] += 1
    stored.to_csv(tmp_path / FILES[1], index=False)
    failures, _ = check_base_models(readme, tmp_path)
    assert any("is stale" in failure for failure in failures)


@pytest.mark.parametrize(
    "name",
    [pytest.param(name, marks=skip_if(BLOCKERS[name])) for name in BASE_MODELS],
)
def test_a_committed_seed_reproduces(name):
    # The forests fit on every core, so this also checks that parallel
    # fitting leaves the numbers unchanged.
    scenario, seed = "baseline", SEEDS[1]
    build = builder(BASE_MODELS[name])
    rows = pd.DataFrame(
        evaluate(
            scenario, SCENARIOS[scenario], POPULATION, seed, build, BASE_MODEL_FITTED
        )
    )
    committed = pd.read_csv(COMMITTED).query(
        f"{BASE_MODEL} == @name and scenario == @scenario and seed == @seed"
    )
    pd.testing.assert_frame_equal(
        rows, committed.drop(columns=BASE_MODEL).reset_index(drop=True), rtol=1e-12
    )


def test_forest_predictions_repeat_exactly_and_fitting_stays_parallel():
    # Few distinct rows, so many customers tie, as on Hillstrom: there the
    # order in which parallel trees were summed used to move the Qini area.
    rng = np.random.default_rng(0)
    X = rng.integers(0, 2, size=(4_000, 6)).astype(float)
    y = (rng.random(4_000) < 0.2 + 0.3 * X[:, 0]).astype(int)
    classifier, regressor = forest_models()
    classifier.fit(X, y)
    regressor.fit(X, y.astype(float))
    for predict in (classifier.predict_proba, regressor.predict):
        first = predict(X)
        assert all(np.array_equal(first, predict(X)) for _ in range(PREDICTION_REPEATS))
    assert classifier.n_jobs == regressor.n_jobs == -1
