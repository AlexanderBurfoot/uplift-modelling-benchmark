"""Benchmark the learners against known individual treatment effects.

This is the experiment the repo exists for. Because the true effect is known
per person, each learner can be scored on estimation error (PEHE) as well as
on ranking quality (Qini), and the scenarios are chosen to put each learner
in the regime where it is expected to struggle.

    python scripts/run_synthetic.py

Each seed draws a fresh population as well as a fresh split, so the seeds
are independent repetitions of the experiment. Writes three files to
results/:

    synthetic_results.csv      one row per scenario, seed and learner
    synthetic_comparisons.csv  paired Qini differences between learners
    synthetic_leak.csv         response model minus its control-only version
"""

from __future__ import annotations

import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from uplift import metrics  # noqa: E402
from uplift.dgp import DGPConfig, feature_columns, generate  # noqa: E402
from uplift.learners import (  # noqa: E402
    DIAGNOSTICS,
    LEARNERS,
    ControlResponseModel,
    ResponseModel,
)

RESULTS = Path(__file__).resolve().parent.parent / "results"

POPULATION = 20_000
SEEDS = tuple(range(20))
TRAIN_FRACTION = 0.7
TARGET_FRACTION = 0.3
CONFIDENCE = 0.95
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


def evaluate(scenario: str, params: dict, n: int, seed: int) -> list[dict]:
    frame = generate(DGPConfig(n=n, seed=seed, **params))
    columns = feature_columns(frame)

    train = frame.sample(frac=TRAIN_FRACTION, random_state=seed)
    test = frame.drop(train.index)
    X_train, X_test = train[columns].values, test[columns].values

    rows = []
    for name, cls in {**LEARNERS, **DIAGNOSTICS}.items():
        model = cls().fit(X_train, train["treatment"], train["outcome"])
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
                "incremental_top_30pct": metrics.incremental_at_k(
                    test["outcome"], test["treatment"], predicted, TARGET_FRACTION
                ),
            }
        )

    rows.append(
        {
            "scenario": scenario,
            "seed": seed,
            "learner": ORACLE,
            "spearman": 1.0,
            "pehe": 0.0,
            "qini_auc": metrics.qini_auc(test["outcome"], test["treatment"], test["tau"]),
            "qini_vs_oracle": 1.0,
            "incremental_top_30pct": metrics.incremental_at_k(
                test["outcome"], test["treatment"], test["tau"], TARGET_FRACTION
            ),
        }
    )
    return rows


def main(n: int = POPULATION, seeds: tuple[int, ...] = SEEDS) -> pd.DataFrame:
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
    """
    averaged = results.groupby(["scenario", "learner"])[
        ["spearman", "pehe", "qini_auc"]
    ].mean()
    oracle = averaged.xs(ORACLE, level="learner")["qini_auc"]
    scenario_index = averaged.index.get_level_values("scenario")
    averaged["qini_vs_oracle"] = (
        averaged["qini_auc"].values / oracle.reindex(scenario_index).values
    )
    return averaged.round(3)


def paired_interval(difference: pd.Series) -> dict:
    """Mean of per-seed differences, its t-interval half-width and the seeds ahead."""
    seeds = len(difference)
    critical = stats.t.ppf((1 + CONFIDENCE) / 2, seeds - 1)
    return {
        "mean_difference": difference.mean(),
        "ci95_half_width": critical * difference.std() / seeds**0.5,
        "seeds_ahead": int((difference > 0).sum()),
        "seeds": seeds,
    }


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
    return pd.DataFrame(rows).set_index(["scenario", "comparison"])


def paired_comparisons(results: pd.DataFrame) -> pd.DataFrame:
    """Qini area of each learner against each other, seed by seed.

    Compared on raw Qini area rather than the oracle ratio, so nothing is
    divided by a denominator that can sit near zero. Diagnostics are left
    out: they are not targeting candidates.
    """
    present = set(results["learner"])
    learners = [name for name in LEARNERS if name in present]
    return compare_pairs(results, list(combinations(learners, 2)))


def leak_comparisons(results: pd.DataFrame) -> pd.DataFrame:
    """How much Qini area the response model gains from seeing treated outcomes."""
    return compare_pairs(results, [LEAK])


if __name__ == "__main__":
    np.seterr(all="ignore")
    main()
