"""Rerun the synthetic benchmark on other base models.

Every learner in the main benchmark is built on the same gradient-boosted
trees with untuned settings, so an ordering found there could belong to that
model rather than to the learners. This reruns the same scenarios and seeds
with two other base models and keeps everything else fixed:

- linear: logistic regression for outcomes, ridge regression for effects,
  each after standardising the features so the penalty treats every
  feature alike whatever its units. It cannot represent the interaction in
  the true effect, and it is the model on which the S-learner is expected
  to fail: treatment shifts everyone's logit by the same amount, which
  ranks customers by their baseline conversion, as a response model does.
- forest: random forests, a different flexible model family. Leaves hold at
  least FOREST_MIN_LEAF customers so the predicted probabilities are
  averages rather than the 0s and 1s of single customers.

    python scripts/run_base_models.py

The boosted-tree results are not rerun: they are synthetic_results.csv.
Stops unless the installed libraries match requirements-results.txt.
Writes three files to results/:

    base_model_results.csv      one row per base model, scenario, seed and learner
    base_model_comparisons.csv  paired Qini differences, Holm-corrected per base model
    base_model_environment.csv  library versions, Python and platform used
"""

from __future__ import annotations

import sys
from collections.abc import Callable
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.pinned_environment import (  # noqa: E402
    EnvironmentMismatch,
    environment_record,
    require_pinned_environment,
)
from scripts.run_synthetic import (  # noqa: E402
    POPULATION,
    RESULTS,
    SCENARIOS,
    SEEDS,
    evaluate,
    paired_comparisons,
    summarise,
)
from uplift.learners import BaseLearner  # noqa: E402
from uplift.registry import BASE_MODEL_FITTED  # noqa: E402

BASE_MODEL = "base_model"
LINEAR_MAX_ITER = 1_000
FOREST_TREES = 200
FOREST_MIN_LEAF = 50
FOREST_SEED = 0


def linear_models() -> tuple[Pipeline, Pipeline]:
    return (
        make_pipeline(StandardScaler(), LogisticRegression(max_iter=LINEAR_MAX_ITER)),
        make_pipeline(StandardScaler(), Ridge()),
    )


class SerialPredictionForestClassifier(RandomForestClassifier):
    """A random forest that fits its trees in parallel but predicts serially.

    In parallel, the trees' predictions are summed in whatever order the
    threads finish, so the last bits of each prediction vary from run to
    run. On data with many identical customers, such as Hillstrom's flags,
    those bits decide how tied scores are ordered and so move the Qini
    area. Fitting stays parallel: each tree is seeded, so its order does
    not matter.
    """

    def predict_proba(self, X):
        with _serial(self):
            return super().predict_proba(X)


class SerialPredictionForestRegressor(RandomForestRegressor):
    """The regressor counterpart of SerialPredictionForestClassifier."""

    def predict(self, X):
        with _serial(self):
            return super().predict(X)


@contextmanager
def _serial(forest):
    """Run the body with the forest's parallelism switched off."""
    workers, forest.n_jobs = forest.n_jobs, None
    try:
        yield
    finally:
        forest.n_jobs = workers


def forest_models() -> tuple[RandomForestClassifier, RandomForestRegressor]:
    settings = dict(
        n_estimators=FOREST_TREES,
        min_samples_leaf=FOREST_MIN_LEAF,
        n_jobs=-1,
        random_state=FOREST_SEED,
    )
    return (
        SerialPredictionForestClassifier(**settings),
        SerialPredictionForestRegressor(**settings),
    )


BASE_MODELS: dict[str, Callable[[], tuple]] = {
    "linear": linear_models,
    "forest": forest_models,
}


def builder(models: Callable[[], tuple]) -> Callable[[type[BaseLearner]], BaseLearner]:
    """Turns a learner class into a learner on fresh copies of these base models."""

    def build(cls: type[BaseLearner]) -> BaseLearner:
        return cls.from_base_models(*models())

    return build


def run_base_model(
    name: str, n: int = POPULATION, seeds: tuple[int, ...] = SEEDS
) -> pd.DataFrame:
    """Every scenario and seed of the main benchmark, on one base model."""
    build = builder(BASE_MODELS[name])
    rows: list[dict] = []
    for scenario, params in SCENARIOS.items():
        for seed in seeds:
            rows.extend(evaluate(scenario, params, n, seed, build, BASE_MODEL_FITTED))
            print(f"  {name} {scenario} seed={seed} done", flush=True)
    return pd.DataFrame(rows).assign(**{BASE_MODEL: name})


def compare_within(results: pd.DataFrame) -> pd.DataFrame:
    """Paired comparisons with a separate Holm family for each base model.

    Each base model repeats the main benchmark's family of comparisons, so
    each is corrected the same way and its adjusted p-values read like the
    main table's.
    """
    families = {
        name: paired_comparisons(frame.drop(columns=BASE_MODEL))
        for name, frame in results.groupby(BASE_MODEL, sort=False)
    }
    return pd.concat(families, names=[BASE_MODEL])


def main(n: int = POPULATION, seeds: tuple[int, ...] = SEEDS) -> pd.DataFrame:
    require_pinned_environment()
    results = pd.concat([run_base_model(name, n, seeds) for name in BASE_MODELS])
    comparisons = compare_within(results)

    RESULTS.mkdir(exist_ok=True)
    results.to_csv(RESULTS / "base_model_results.csv", index=False)
    comparisons.to_csv(RESULTS / "base_model_comparisons.csv")
    environment_record().to_csv(RESULTS / "base_model_environment.csv", index=False)

    for name, frame in results.groupby(BASE_MODEL, sort=False):
        print(f"\n{name}, averaged over {len(seeds)} seeds:\n")
        print(summarise(frame.drop(columns=BASE_MODEL)).to_string())
    print("\nPaired differences in Qini area:\n")
    print(comparisons.round(2).to_string())
    return results


if __name__ == "__main__":
    np.seterr(all="ignore")
    try:
        main()
    except EnvironmentMismatch as mismatch:
        raise SystemExit(str(mismatch)) from None
