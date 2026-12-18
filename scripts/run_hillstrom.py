"""Run the learners on the Hillstrom email experiment.

Real randomised data, so the oracle metrics are unavailable and only the
ranking metrics apply. Downloads the dataset to data/raw on first run.

    python scripts/run_hillstrom.py

Repeats the train-test split over several seeds, because on one split the
ordering of the uplift learners is decided by noise. Stops unless the
installed libraries match requirements-results.txt. Writes five files to
results/:

    hillstrom_results.csv      one row per split and learner
    hillstrom_stability.csv    range, mean and spread per learner across splits
    hillstrom_qini_curve.csv   each learner's Qini curve on the first split
    hillstrom_ate.csv          the plain A/B result on the full sample
    hillstrom_environment.csv  library versions, Python and platform used
"""

from __future__ import annotations

import math
import sys
from collections.abc import Callable, Iterator, Mapping
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.pinned_environment import (  # noqa: E402
    EnvironmentMismatch,
    environment_record,
    require_pinned_environment,
)
from scripts.run_synthetic import with_default_models  # noqa: E402
from uplift import metrics  # noqa: E402
from uplift.data import feature_columns, load_hillstrom  # noqa: E402
from uplift.learners import (  # noqa: E402
    BaseLearner,
    ControlResponseModel,
    ResponseModel,
)
from uplift.registry import FITTED, LEARNERS  # noqa: E402

RESULTS = Path(__file__).resolve().parent.parent / "results"

# Cost per email and value per visit, used to turn a ranking into a
# decision. Both are invented: Hillstrom publishes neither, and the point
# is the shape of the decision rule, not these particular numbers.
COST_PER_CONTACT = 0.10
VALUE_PER_VISIT = 2.00

TRAIN_FRACTION = 0.7
TARGET_FRACTION = 0.3
EVERYONE = 1.0
SPLIT_SEEDS = tuple(range(20))
Z_95 = 1.96

# The README draws the Qini curve of one split, read at every percentage
# point of the test set contacted.
CURVE_SEED = SPLIT_SEEDS[0]
CURVE_STEPS = 100
CURVE_DEPTHS = np.arange(CURVE_STEPS + 1) / CURVE_STEPS

UNRANKED = "target everyone"
SUMMARY_METRICS = ["qini_auc", "incremental_at_depth", "profit_at_depth"]
SUMMARY_STATS = ["min", "max", "mean", "std"]
# (earlier, later): the comparison reads "later minus earlier".
LEAK = (ControlResponseModel.name, ResponseModel.name)


def average_effect(frame: pd.DataFrame) -> tuple[float, float]:
    """Difference in outcome rate between the arms and its 95% half-width.

    Uses every customer. No model is involved, so holding part of the
    sample out would only widen the interval.
    """
    treated = frame[frame["treatment"] == 1]["outcome"]
    control = frame[frame["treatment"] == 0]["outcome"]
    effect = treated.mean() - control.mean()
    standard_error = (treated.var() / len(treated) + control.var() / len(control)) ** 0.5
    return effect, Z_95 * standard_error


def ate_summary(frame: pd.DataFrame) -> pd.DataFrame:
    """The plain A/B result as a one-row table, for the results file."""
    effect, half_width = average_effect(frame)
    return pd.DataFrame(
        [
            {
                "effect": effect,
                "ci95_half_width": half_width,
                "customers": len(frame),
                "treated_share": frame["treatment"].mean(),
                "outcome_rate": frame["outcome"].mean(),
            }
        ]
    )


def targeting_row(
    name: str, seed: int, test: pd.DataFrame, score, depth: float, qini_auc: float
) -> dict:
    """Incremental visits and illustrative profit from targeting to ``depth``.

    Incremental visits are counted over the treated customers within the
    targeted group, so the contact cost is charged for those customers only.
    """
    incremental = metrics.incremental_at_k(
        test["outcome"], test["treatment"], score, depth
    )
    contacts = metrics.treated_at_k(test["treatment"], score, depth)
    return {
        "seed": seed,
        "learner": name,
        "depth": depth,
        "qini_auc": qini_auc,
        "incremental_at_depth": incremental,
        "profit_at_depth": incremental * VALUE_PER_VISIT - contacts * COST_PER_CONTACT,
    }


Builder = Callable[[type[BaseLearner]], BaseLearner]


def split(frame: pd.DataFrame, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The training and test customers of one split."""
    train = frame.sample(frac=TRAIN_FRACTION, random_state=seed)
    return train, frame.drop(train.index)


def predicted_uplifts(
    train: pd.DataFrame,
    test: pd.DataFrame,
    columns: list[str],
    build: Builder,
    learners: Mapping[str, type[BaseLearner]],
) -> Iterator[tuple[str, np.ndarray]]:
    """Each learner's name and its predicted uplift for the test customers."""
    X_train, X_test = train[columns].values, test[columns].values
    for name, cls in learners.items():
        model = build(cls).fit(X_train, train["treatment"], train["outcome"])
        yield name, model.predict_uplift(X_test)


def evaluate(
    frame: pd.DataFrame,
    columns: list[str],
    seed: int,
    build: Builder = with_default_models,
    learners: Mapping[str, type[BaseLearner]] = FITTED,
) -> list[dict]:
    """Fit each of ``learners`` on one split and score it on the test.

    ``build`` turns a learner class into an unfitted learner, as in the
    synthetic benchmark, so other base models can be swapped in.
    """
    train, test = split(frame, seed)
    rows = []
    for name, predicted in predicted_uplifts(train, test, columns, build, learners):
        qini_auc = metrics.qini_auc(test["outcome"], test["treatment"], predicted)
        rows.append(targeting_row(name, seed, test, predicted, TARGET_FRACTION, qini_auc))

    # Targeting everyone ranks nobody, so it has no Qini area: the quantity
    # measures a ranking and there is none to measure. Zero would claim a
    # ranking no better than random. The constant score only selects the
    # whole test set, where the endpoint does not depend on order.
    unranked = test["outcome"] * 0 + 1
    rows.append(targeting_row(UNRANKED, seed, test, unranked, EVERYONE, math.nan))
    return rows


def qini_curves(
    frame: pd.DataFrame,
    columns: list[str],
    seed: int = CURVE_SEED,
    learners: Mapping[str, type[BaseLearner]] = FITTED,
) -> pd.DataFrame:
    """Each learner's incremental outcomes against the share contacted, on one split.

    Refits the split ``evaluate`` fits for the same seed, so the models and
    their rankings are the same ones: the curve at the targeting depth
    equals that split's incremental count in the per-split results.
    """
    train, test = split(frame, seed)
    rows = []
    for name, predicted in predicted_uplifts(
        train, test, columns, with_default_models, learners
    ):
        incremental = metrics.incremental_at_depths(
            test["outcome"], test["treatment"], predicted, CURVE_DEPTHS
        )
        rows.extend(
            {"seed": seed, "learner": name, "depth": depth, "incremental": gain}
            for depth, gain in zip(CURVE_DEPTHS, incremental, strict=True)
        )
    return pd.DataFrame(rows)


def summarise(
    results: pd.DataFrame, metric_names: list[str] = SUMMARY_METRICS
) -> pd.DataFrame:
    """Range, mean and standard deviation of each metric across splits.

    The spread describes how far one split can sit from another. It is not a
    standard error: the splits reuse the same customers, so they are not
    independent draws. A metric that is undefined for a row (Qini for the
    unranked strategy) stays undefined in its summary.
    """
    groups = results.groupby(["learner", "depth"], sort=False)
    summary = groups[metric_names].agg(SUMMARY_STATS)
    summary.columns = [f"{metric}_{stat}" for metric, stat in summary.columns]
    summary.insert(0, "splits", groups.size())
    return summary.reset_index("depth")


def compare_pairs(results: pd.DataFrame, pairs: list[tuple[str, str]]) -> pd.DataFrame:
    """Qini area of each (earlier, later) pair, split by split.

    Both models in a pair are scored on the same test customers, so the
    difference removes the variation that comes from which customers landed
    in the test set and leaves the part that separates the models.
    """
    ranked = results[results["learner"] != UNRANKED]
    by_split = ranked.pivot(index="seed", columns="learner", values="qini_auc")
    rows = []
    for earlier, later in pairs:
        difference = by_split[later] - by_split[earlier]
        rows.append(
            {
                "comparison": f"{later} minus {earlier}",
                "mean_difference": difference.mean(),
                "sd_difference": difference.std(),
                "splits_ahead": int((difference > 0).sum()),
                "splits": len(difference),
            }
        )
    return pd.DataFrame(rows).set_index("comparison")


def paired_differences(results: pd.DataFrame) -> pd.DataFrame:
    """Qini area of each learner against each other; diagnostics are left out."""
    present = set(results["learner"])
    learners = [name for name in LEARNERS if name in present]
    return compare_pairs(results, list(combinations(learners, 2)))


def leak_difference(results: pd.DataFrame) -> pd.DataFrame:
    """How much Qini area the response model gains from seeing treated outcomes."""
    return compare_pairs(results, [LEAK])


def write_outputs(
    results: pd.DataFrame, curves: pd.DataFrame, ate: pd.DataFrame, directory: Path
) -> None:
    """Write the per-split results, the summaries and the environment record."""
    directory.mkdir(exist_ok=True)
    results.to_csv(directory / "hillstrom_results.csv", index=False)
    summarise(results).to_csv(directory / "hillstrom_stability.csv")
    curves.to_csv(directory / "hillstrom_qini_curve.csv", index=False)
    ate.to_csv(directory / "hillstrom_ate.csv", index=False)
    environment_record().to_csv(directory / "hillstrom_environment.csv", index=False)


def main(
    outcome: str = "visit",
    segment: str = "Womens E-Mail",
    seeds: tuple[int, ...] = SPLIT_SEEDS,
) -> pd.DataFrame:
    require_pinned_environment()
    frame = load_hillstrom(treatment_segment=segment, outcome=outcome)
    columns = feature_columns(frame)
    print(f"{len(frame):,} customers, {frame['treatment'].mean():.1%} treated")
    print(f"outcome rate: {frame['outcome'].mean():.3%}")

    # The plain A/B result first. Every heterogeneity claim below has to be
    # read against this, and if the average effect is indistinguishable from
    # zero then ranking by predicted effect is ranking noise.
    ate = ate_summary(frame)
    effect, half_width = ate.loc[0, ["effect", "ci95_half_width"]]
    print(f"\naverage treatment effect: {effect:+.4f} (95% CI +/- {half_width:.4f})\n")

    rows: list[dict] = []
    for seed in seeds:
        rows.extend(evaluate(frame, columns, seed))
        print(f"  split seed={seed} done", flush=True)

    results = pd.DataFrame(rows)
    write_outputs(results, qini_curves(frame, columns), ate, RESULTS)

    print(f"\nAcross {len(seeds)} splits:\n")
    print(summarise(results).round(2).to_string())
    print("\nPaired differences in Qini area:\n")
    print(paired_differences(results).round(2).to_string())
    print("\nResponse model minus its control-only version:\n")
    print(leak_difference(results).round(2).to_string())
    return results


if __name__ == "__main__":
    try:
        main()
    except EnvironmentMismatch as mismatch:
        raise SystemExit(str(mismatch)) from None
