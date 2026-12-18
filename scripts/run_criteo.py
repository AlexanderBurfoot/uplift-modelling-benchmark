"""Run the learners on Criteo's uplift dataset, an advertising experiment.

Real randomised data, so as on Hillstrom only the ranking metrics apply.
Downloads the dataset (311 MB) to data/raw on first run.

    python scripts/run_criteo.py

The learners are fitted on a fixed random draw of CRITEO_ROWS users, not
all 14 million: twenty splits of every learner at full size would take
many hours, and the draw is large enough to measure the average effect
many times over. The plain A/B result uses every user. Stops unless the
installed libraries match requirements-results.txt. Writes six files to
results/:

    criteo_results.csv      one row per split and learner
    criteo_stability.csv    range, mean and spread per learner across splits
    criteo_qini_curve.csv   each learner's Qini curve on the first split
    criteo_ate.csv          the plain A/B result on every user
    criteo_balance.csv      how well the features predict who was treated
    criteo_environment.csv  library versions, Python and platform used
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.pinned_environment import (  # noqa: E402
    EnvironmentMismatch,
    environment_record,
    require_pinned_environment,
)
from scripts.run_hillstrom import (  # noqa: E402
    SPLIT_SEEDS,
    TRAIN_FRACTION,
    ate_summary,
    evaluate,
    leak_difference,
    paired_differences,
    qini_curves,
    summarise,
)
from uplift.criteo import FEATURES, load_criteo, subsample  # noqa: E402

RESULTS = Path(__file__).resolve().parent.parent / "results"

CRITEO_ROWS = 1_000_000
SAMPLE_SEED = 0
BALANCE_SEED = 0
# Profit is left out: Hillstrom's invented email cost and visit value
# would mean nothing for display advertising, and Criteo publishes neither.
METRICS = ["qini_auc", "incremental_at_depth"]


def treatment_balance(frame: pd.DataFrame, seed: int = BALANCE_SEED) -> pd.DataFrame:
    """How well the features predict treatment, against shuffled labels.

    Under one randomisation at a fixed share, no model can predict who was
    treated, and the held-out AUC sits at 0.5 give or take noise. The same
    classifier fitted to shuffled treatment labels measures that noise.
    Criteo pooled several advertisers' tests, so a dependence here means
    the treated share varies with the features.
    """
    rng = np.random.default_rng(seed)
    train = rng.random(len(frame)) < TRAIN_FRACTION
    X = frame[list(FEATURES)].to_numpy()
    observed = frame["treatment"].to_numpy()
    shuffled = rng.permutation(observed)

    def held_out_auc(labels: np.ndarray) -> float:
        model = HistGradientBoostingClassifier(random_state=seed)
        model.fit(X[train], labels[train])
        return roc_auc_score(labels[~train], model.predict_proba(X[~train])[:, 1])

    return pd.DataFrame(
        [
            {
                "auc": held_out_auc(observed),
                "auc_shuffled": held_out_auc(shuffled),
                "users": len(frame),
            }
        ]
    )


def write_outputs(
    results: pd.DataFrame,
    curves: pd.DataFrame,
    ate: pd.DataFrame,
    balance: pd.DataFrame,
    directory: Path,
) -> None:
    """Write the per-split results, the summaries and the environment record."""
    directory.mkdir(exist_ok=True)
    results.to_csv(directory / "criteo_results.csv", index=False)
    summarise(results, METRICS).to_csv(directory / "criteo_stability.csv")
    curves.to_csv(directory / "criteo_qini_curve.csv", index=False)
    ate.to_csv(directory / "criteo_ate.csv", index=False)
    balance.to_csv(directory / "criteo_balance.csv", index=False)
    environment_record().to_csv(directory / "criteo_environment.csv", index=False)


def main(seeds: tuple[int, ...] = SPLIT_SEEDS) -> pd.DataFrame:
    require_pinned_environment()
    everyone = load_criteo()
    ate = ate_summary(everyone)
    effect, half_width = ate.loc[0, ["effect", "ci95_half_width"]]
    print(f"{len(everyone):,} users, {everyone['treatment'].mean():.1%} treated")
    print(f"average effect on visits: {effect:+.4f} (95% CI +/- {half_width:.4f})")

    frame = subsample(everyone, CRITEO_ROWS, SAMPLE_SEED)
    del everyone
    balance = treatment_balance(frame)
    print(f"treatment predicted from features: AUC {balance.loc[0, 'auc']:.3f}, ", end="")
    print(f"{balance.loc[0, 'auc_shuffled']:.3f} on shuffled labels\n")

    rows: list[dict] = []
    for seed in seeds:
        rows.extend(evaluate(frame, list(FEATURES), seed))
        print(f"  split seed={seed} done", flush=True)
    results = pd.DataFrame(rows).drop(columns="profit_at_depth")
    curves = qini_curves(frame, list(FEATURES))
    write_outputs(results, curves, ate, balance, RESULTS)

    print(f"\nAcross {len(seeds)} splits:\n")
    print(summarise(results, METRICS).round(2).to_string())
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
