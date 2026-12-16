"""Benchmark the learners against known individual treatment effects.

This is the experiment the repo exists for. Because the true effect is known
per person, each learner can be scored on estimation error (PEHE) as well as
on ranking quality (Qini), and the scenarios are chosen to put each learner
in the regime where it is expected to struggle.

    python scripts/run_synthetic.py

Each seed draws a fresh population as well as a fresh split, so the seeds
are independent repetitions of the experiment. Stops unless the installed
libraries match requirements-results.txt. Writes four files to results/:

    synthetic_results.csv      one row per scenario, seed and learner
    synthetic_comparisons.csv  paired Qini differences between learners
    synthetic_leak.csv         response model minus its control-only version
    synthetic_environment.csv  library versions, Python and platform used
"""

from __future__ import annotations

import sys
from collections.abc import Callable, Mapping
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.pinned_environment import (  # noqa: E402
    EnvironmentMismatch,
    environment_record,
    require_pinned_environment,
)
from uplift import metrics  # noqa: E402
from uplift.dgp import DGPConfig, feature_columns, generate  # noqa: E402
from uplift.learners import (  # noqa: E402
    BaseLearner,
    ControlResponseModel,
    ResponseModel,
)
from uplift.registry import FITTED, LEARNERS  # noqa: E402

RESULTS = Path(__file__).resolve().parent.parent / "results"

POPULATION = 20_000
SEEDS = tuple(range(20))
TRAIN_FRACTION = 0.7
CONFIDENCE = 0.95
SIGNIFICANCE = 1 - CONFIDENCE
ORACLE = "oracle"
# (earlier, later): the comparison reads "later minus earlier".
LEAK = (ControlResponseModel.name, ResponseModel.name)

SCENARIOS = {
    "baseline": dict(effect_size=0.05, heterogeneity=1.0, treatment_share=0.5),
    "small_effect": dict(effect_size=0.01, heterogeneity=1.0, treatment_share=0.5),
    "constant_effect": dict(effect_size=0.05, heterogeneity=0.0, treatment_share=0.5),
    "unbalanced_arms": dict(effect_size=0.05, heterogeneity=1.0, treatment_share=0.15),
    "sleeping_dogs": dict(
        effect_size=0.05, heterogeneity=1.0, treatment_share=0.5, sleeping_dog_share=0.25
    ),
}


def with_default_models(cls: type[BaseLearner]) -> BaseLearner:
    """A learner on its default base models, as the main benchmark uses."""
    return cls()


def evaluate(
    scenario: str,
    params: dict,
    n: int,
    seed: int,
    build: Callable[[type[BaseLearner]], BaseLearner] = with_default_models,
    learners: Mapping[str, type[BaseLearner]] = FITTED,
) -> list[dict]:
    """Fit each of ``learners`` on one draw and score it against the true effects.

    ``build`` turns a learner class into an unfitted learner, which is how
    other base models are swapped in without a second copy of this loop.
    """
    frame = generate(DGPConfig(n=n, seed=seed, **params))
    columns = feature_columns(frame)

    train = frame.sample(frac=TRAIN_FRACTION, random_state=seed)
    test = frame.drop(train.index)
    X_train, X_test = train[columns].values, test[columns].values

    rows = []
    for name, cls in learners.items():
        model = build(cls).fit(X_train, train["treatment"], train["outcome"])
        predicted = model.predict_uplift(X_test)
        rows.append(
            {
                "scenario": scenario,
                "seed": seed,
                "learner": name,
                "spearman": metrics.effect_correlation(test["tau"], predicted),
                "pehe": metrics.pehe(test["tau"], predicted),
                "qini_auc": metrics.qini_auc(
                    test["outcome"], test["treatment"], predicted
                ),
                "qini_vs_oracle": metrics.qini_coefficient(
                    test["outcome"], test["treatment"], predicted, test["tau"]
                ),
            }
        )

    rows.append(oracle_row(scenario, seed, test))
    return rows


def oracle_row(scenario: str, seed: int, test: pd.DataFrame) -> dict:
    """The score of ranking on the true effect, the ceiling for every learner."""
    return {
        "scenario": scenario,
        "seed": seed,
        "learner": ORACLE,
        # 1.0, except NaN when the effect is constant and there is no order.
        "spearman": metrics.effect_correlation(test["tau"], test["tau"]),
        "pehe": 0.0,
        "qini_auc": metrics.qini_auc(test["outcome"], test["treatment"], test["tau"]),
        "qini_vs_oracle": 1.0,
    }


def main(n: int = POPULATION, seeds: tuple[int, ...] = SEEDS) -> pd.DataFrame:
    require_pinned_environment()
    rows: list[dict] = []
    for scenario, params in SCENARIOS.items():
        for seed in seeds:
            rows.extend(evaluate(scenario, params, n, seed))
            print(f"  {scenario} seed={seed} done", flush=True)

    results = pd.DataFrame(rows)
    RESULTS.mkdir(exist_ok=True)
    results.to_csv(RESULTS / "synthetic_results.csv", index=False)
    comparisons = paired_comparisons(results)
    comparisons.to_csv(RESULTS / "synthetic_comparisons.csv")
    leak = leak_comparisons(results)
    leak.to_csv(RESULTS / "synthetic_leak.csv")
    environment_record().to_csv(RESULTS / "synthetic_environment.csv", index=False)

    print(f"\nAveraged over {len(seeds)} seeds:\n")
    print(summarise(results).to_string())
    print("\nPaired differences in Qini area:\n")
    print(comparisons.round(2).to_string())
    print("\nResponse model minus its control-only version:\n")
    print(leak.round(2).to_string())
    return results


def summarise(results: pd.DataFrame) -> pd.DataFrame:
    """Average the raw metrics, then form the oracle ratio from the averages.

    Averaging per-seed ratios instead would be wrong. In the low-signal
    scenarios the oracle's own Qini area is close to zero, so individual
    ratios are divisions by noise and their mean is dominated by whichever
    seed happened to have the smallest denominator. Pooling first keeps the
    denominator stable.

    The ratio is NaN where the oracle has no ordering on any seed, which is
    when everyone's effect is the same. Its area is then zero by construction
    and only noise is observed, so the ratio would measure that noise. A
    scenario that is merely noisy keeps its ratio: the oracle there has a
    real, if imprecisely measured, gain to compare against.
    """
    averaged = results.groupby(["scenario", "learner"])[
        ["spearman", "pehe", "qini_auc"]
    ].mean()
    oracle = averaged.xs(ORACLE, level="learner")
    # The mean skips NaN, so it is NaN only if every seed's correlation was.
    has_ordering = oracle["spearman"].notna()
    denominator = oracle["qini_auc"].where(has_ordering)
    scenario_index = averaged.index.get_level_values("scenario")
    averaged["qini_vs_oracle"] = (
        averaged["qini_auc"].values / denominator.reindex(scenario_index).values
    )
    return averaged.round(3)


def paired_p_value(difference: pd.Series) -> float:
    """Two-sided paired t-test of a zero mean difference across seeds.

    A difference identical on every seed has no spread to test against: it
    is certainly non-zero if it is not zero, and certainly zero if it is.
    """
    spread = difference.std()
    if spread == 0:
        return 0.0 if difference.mean() != 0 else 1.0
    t_statistic = difference.mean() / (spread / len(difference) ** 0.5)
    return float(2 * stats.t.sf(abs(t_statistic), len(difference) - 1))


def paired_interval(difference: pd.Series) -> dict:
    """Mean of per-seed differences, its t-interval, p-value and the seeds ahead."""
    seeds = len(difference)
    critical = stats.t.ppf((1 + CONFIDENCE) / 2, seeds - 1)
    return {
        "mean_difference": difference.mean(),
        "ci95_half_width": critical * difference.std() / seeds**0.5,
        "p_value": paired_p_value(difference),
        "seeds_ahead": int((difference > 0).sum()),
        "seeds": seeds,
    }


def holm(p_values: pd.Series) -> pd.Series:
    """Holm-adjusted p-values: family-wise error held at the level they are read at.

    The smallest p-value is multiplied by the number of tests, the next by
    one fewer, and so on, each kept at least as large as the one before it
    so the adjustment never reverses the order. An adjusted value below
    SIGNIFICANCE means the whole family has at most that chance of holding
    any false finding.
    """
    order = p_values.sort_values().index
    tests = len(p_values)
    scaled = [min(1.0, (tests - rank) * p_values[key]) for rank, key in enumerate(order)]
    adjusted = pd.Series(scaled, index=order).cummax()
    return adjusted.reindex(p_values.index)


def compare_pairs(results: pd.DataFrame, pairs: list[tuple[str, str]]) -> pd.DataFrame:
    """Paired Qini differences for each (earlier, later) pair, scenario by scenario.

    Both models in a pair are scored on the same population and test set, so
    the difference removes the variation between draws. Each seed draws a
    fresh population, so the seeds are independent and a t-interval on the
    mean difference is a genuine confidence interval.
    """
    by_seed = results[results["learner"] != ORACLE].pivot(
        index=["scenario", "seed"], columns="learner", values="qini_auc"
    )
    rows = []
    for scenario, frame in by_seed.groupby(level="scenario", sort=False):
        for earlier, later in pairs:
            rows.append(
                {
                    "scenario": scenario,
                    "comparison": f"{later} minus {earlier}",
                    **paired_interval(frame[later] - frame[earlier]),
                }
            )
    compared = pd.DataFrame(rows).set_index(["scenario", "comparison"])
    # Every scenario's pairs form one family: findings are picked from all
    # of them at once, so the correction has to cover all of them.
    compared.insert(3, "p_holm", holm(compared["p_value"]))
    return compared


def paired_comparisons(results: pd.DataFrame) -> pd.DataFrame:
    """Qini area of each learner against each other, seed by seed.

    Compared on raw Qini area rather than the oracle ratio, so nothing is
    divided by a denominator that can sit near zero. Diagnostics are left
    out: they are not targeting candidates. The Holm correction runs over
    every pair in every scenario together.
    """
    present = set(results["learner"])
    learners = [name for name in LEARNERS if name in present]
    return compare_pairs(results, list(combinations(learners, 2)))


def leak_comparisons(results: pd.DataFrame) -> pd.DataFrame:
    """How much Qini area the response model gains from seeing treated outcomes.

    A separate question from the learner comparisons, so its scenarios form
    their own Holm family.
    """
    return compare_pairs(results, [LEAK])


if __name__ == "__main__":
    np.seterr(all="ignore")
    try:
        main()
    except EnvironmentMismatch as mismatch:
        raise SystemExit(str(mismatch)) from None
