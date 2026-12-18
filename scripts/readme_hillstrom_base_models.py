"""The Hillstrom half of the base-model section in docs/RESULTS.md.

The boosted-tree rows come from the main Hillstrom run, the linear and
forest rows from results/hillstrom_base_model_results.csv. Hillstrom has no
oracle and its splits share customers, so the table holds mean Qini areas
and counts of splits won, and the prose counts splits rather than testing.
readme_base_models.py runs these checks as part of its section.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from scripts.readme_common import Claim, compare_cell, unless
from scripts.run_base_models import BASE_MODEL
from scripts.run_hillstrom import UNRANKED
from uplift.trees import UpliftForest

TABLE = "Mean Qini, boosting"
BOOSTING = "boosting"
BASES = [BOOSTING, "linear", "forest"]
RESPONSE = "response"
CONTROL_ONLY = "control-only response"
# RESULTS.md row label -> learner name, in the table's order.
ROWS = {
    "Response model": RESPONSE,
    "S-learner": "s-learner",
    "T-learner": "t-learner",
    "X-learner": "x-learner",
    "DR-learner": "dr-learner",
}
UPLIFT = [name for name in ROWS.values() if name != RESPONSE]
FILES = ["hillstrom_results.csv", "hillstrom_base_model_results.csv"]
# Forest means depend on the processor: on GitHub's x86 runners the five in
# the table moved by up to 0.086 from the Apple silicon values committed
# (docs/DECISIONS.md, 2026-12-15). RESULTS.md states this allowance, and
# the counts of splits won beside each mean are still held exactly.
PLATFORM_TOLERANCE = 0.1
VARIES_WITH_PROCESSOR = {"forest"}


def load(results_dir: Path) -> dict[str, pd.DataFrame] | str:
    """Qini area by split and learner for each base model, boosting included."""
    missing = [name for name in FILES if not (results_dir / name).exists()]
    if missing:
        return f"{missing} missing; run scripts/run_hillstrom_base_models.py"
    main = pd.read_csv(results_dir / FILES[0]).assign(**{BASE_MODEL: BOOSTING})
    added = pd.read_csv(results_dir / FILES[1])
    results = pd.concat([main, added])
    results = results[results["learner"] != UNRANKED]
    return {
        base: frame.pivot(
            index="seed", columns="learner", values=["qini_auc", "profit_at_depth"]
        )
        for base, frame in results.groupby(BASE_MODEL, sort=False)
    }


def ahead(by_split: pd.DataFrame, leader: str, follower: str) -> int:
    """Splits on which ``leader``'s Qini area exceeds ``follower``'s."""
    qini = by_split["qini_auc"]
    return int((qini[leader] > qini[follower]).sum())


def check_table(
    rows: list[list[str]], splits: dict[str, pd.DataFrame]
) -> tuple[list[str], int]:
    """Each cell: the mean Qini area and, for uplift learners, splits won of all."""
    failures, checked = [], 0
    for label, learner in ROWS.items():
        row = next((cells for cells in rows if cells[0] == label), None)
        if row is None or len(row) != len(BASES) + 1:
            failures.append(f"RESULTS.md Hillstrom base-model table has no row '{label}'")
            continue
        for base, cell in zip(BASES, row[1:], strict=True):
            by_split = splits[base]
            expected = [by_split["qini_auc"][learner].mean()]
            if learner != RESPONSE:
                expected += [ahead(by_split, learner, RESPONSE), len(by_split)]
            varies = PLATFORM_TOLERANCE if base in VARIES_WITH_PROCESSOR else 0.0
            allowances = [varies] + [0.0] * (len(expected) - 1)
            failures += compare_cell(
                f"Hillstrom {base}/{learner}", cell, expected, allowances
            )
            checked += len(expected)
    return failures, checked


def best_by(by_split: pd.DataFrame, metric: str) -> str:
    """The uplift learner with the highest mean of ``metric``."""
    return by_split[metric][UPLIFT].mean().idxmax()


def claims(splits: dict[str, pd.DataFrame]) -> list[Claim]:
    """Each Hillstrom prose claim in the base-model section."""
    count = len(splits[BOOSTING])
    linear, forest = splits["linear"], splits["forest"]
    dr_trails = [count - ahead(forest, "dr-learner", other) for other in UPLIFT[:3]]
    leak_everywhere = all(
        ahead(s, RESPONSE, CONTROL_ONLY) == count for s in splits.values()
    )
    profit_differs = all(
        best_by(s, "qini_auc") != best_by(s, "profit_at_depth") for s in splits.values()
    )
    means = {base: s["qini_auc"][UPLIFT].mean() for base, s in splits.items()}
    linear_top = means["linear"][["t-learner", "x-learner", "dr-learner"]]
    others = pd.concat([means[BOOSTING], means["forest"], means["linear"][["s-learner"]]])
    uplift_forest = splits[BOOSTING]["qini_auc"][UpliftForest.name].mean()
    return [
        (r"run on the (\d+) Hillstrom splits", [count]),
        (r"each mean differs by up to (0\.\d) from these", [PLATFORM_TOLERANCE]),
        (
            r"ahead of the response model on only (\d+) of the (\d+) splits",
            [ahead(linear, "s-learner", RESPONSE), count],
        ),
        (
            r"on forests the DR-learner is ahead on (\d+), and it trails the S- and "
            r"X-learners on all (\d+) splits and the T-learner on (\d+)",
            [
                ahead(forest, "dr-learner", RESPONSE),
                unless(dr_trails[0] == dr_trails[2] == count, count),
                dr_trails[1],
            ],
        ),
        (
            r"ahead of its control-only version on all (\d+) splits",
            [unless(leak_everywhere, count)],
        ),
        (r"on none of the (\d+) base models", [unless(profit_differs, len(splits))]),
        (
            r"mean Qini areas of (\d+\.\d) to (\d+\.\d), against at most (\d+\.\d) "
            r"for any other learner in this table, and (\d+\.\d) for the uplift forest",
            [
                unless(
                    linear_top.min() > max(others.max(), uplift_forest),
                    linear_top.min(),
                ),
                linear_top.max(),
                others.max(),
                uplift_forest,
            ],
        ),
    ]
