"""Check docs/RESULTS.md's Hillstrom section against the Hillstrom results.

Compares the table with results/hillstrom_stability.csv and every prose
number with the three Hillstrom results files.
"""

from __future__ import annotations

import math
from pathlib import Path

import pandas as pd

from scripts.readme_common import (
    PERCENT,
    RESULTS,
    Claim,
    check_prose,
    compare_cell,
    frames_match,
    prose_of,
    section,
    tables,
    unless,
)
from scripts.run_hillstrom import (
    COST_PER_CONTACT,
    TARGET_FRACTION,
    TRAIN_FRACTION,
    UNRANKED,
    VALUE_PER_VISIT,
    leak_difference,
    summarise,
)
from uplift.learners import ControlResponseModel
from uplift.registry import DIAGNOSTICS
from uplift.trees import UpliftForest

HEADING = "## Results on Hillstrom"
TABLE = "Targets"
ROWS = {
    "Response model": "response",
    "S-learner": "s-learner",
    "T-learner": "t-learner",
    "X-learner": "x-learner",
    "DR-learner": "dr-learner",
    "Uplift forest": UpliftForest.name,
    "Target everyone": UNRANKED,
}
UPLIFT_LEARNERS = ("s-learner", "t-learner", "x-learner", "dr-learner", UpliftForest.name)
CONTROL_ONLY = ControlResponseModel.name
FILES = ["hillstrom_results.csv", "hillstrom_stability.csv", "hillstrom_ate.csv"]


def splits_ahead(by_split: pd.DataFrame, leader: str, follower: str) -> int:
    """Splits on which ``leader`` has the larger Qini area than ``follower``."""
    return int((by_split[leader] > by_split[follower]).sum())


def expected_row(
    learner: str, stability: pd.DataFrame, by_split: pd.DataFrame
) -> list[list[float]]:
    """What each cell of a Hillstrom table row should say, column by column."""
    row = stability.loc[learner]
    if learner in UPLIFT_LEARNERS:
        beats = [splits_ahead(by_split, learner, "response"), row["splits"]]
    else:
        beats = [math.nan, math.nan]
    return [
        [row["depth"] * PERCENT],
        [row["qini_auc_min"], row["qini_auc_max"]],
        beats,
        [row["incremental_at_depth_mean"]],
        [row["profit_at_depth_mean"]],
        [row["profit_at_depth_min"], row["profit_at_depth_max"]],
    ]


def check_table(
    rows: list[list[str]], stability: pd.DataFrame, by_split: pd.DataFrame
) -> tuple[list[str], int]:
    """Compare every cell of the Hillstrom table with the stability summary."""
    failures, checked, seen = [], 0, set()
    for cells in rows:
        learner = ROWS.get(cells[0])
        if learner is None:
            failures.append(f"Hillstrom table row not recognised: {cells[0]}")
            continue
        seen.add(learner)
        # "Everyone" is a depth of 100%, written as a word.
        cells = [cells[1].replace("Everyone", "100%"), *cells[2:]]
        expected = expected_row(learner, stability, by_split)
        for column, (cell, values) in enumerate(zip(cells, expected, strict=True)):
            where = f"Hillstrom {learner}/column {column + 2}"
            failures += compare_cell(where, cell, values)
            checked += len(values)
    missing = set(ROWS.values()) - seen
    if missing:
        failures.append(f"RESULTS.md Hillstrom table is missing rows: {sorted(missing)}")
    return failures, checked


def diagnostic_claims(
    results: pd.DataFrame, stability: pd.DataFrame, by_split: pd.DataFrame
) -> list[Claim]:
    """The prose numbers drawn from the control-only diagnostic."""
    control = stability.loc[CONTROL_ONLY]
    leak = leak_difference(results).iloc[0]
    return [
        (
            r"Qini area runs from (−?\d+\.\d) to (−?\d+\.\d) across splits",
            [control["qini_auc_min"], control["qini_auc_max"]],
        ),
        (
            r"above zero on only (\d+) of the (\d+)",
            [int((by_split[CONTROL_ONLY] > 0).sum()), control["splits"]],
        ),
        (
            r"ahead of it on all (\d+), by (\d+\.\d) on average",
            [splits_ahead(by_split, "response", CONTROL_ONLY), leak["mean_difference"]],
        ),
    ]


def ordering_claims(by_split: pd.DataFrame, splits: int) -> list[Claim]:
    """How often each uplift learner is ahead of another, as the prose counts it."""
    return [
        (
            r"X-learner is ahead of the S-learner on (\d+) of the (\d+)",
            [splits_ahead(by_split, "x-learner", "s-learner"), splits],
        ),
        (
            r"ahead of the T-learner on (\d+), and",
            [splits_ahead(by_split, "x-learner", "t-learner")],
        ),
        (
            r"S-learner is ahead of the T-learner on (\d+)",
            [splits_ahead(by_split, "s-learner", "t-learner")],
        ),
        (
            r"DR-learner is ahead of the S-learner on only (\d+) and of the "
            r"X-learner on only (\d+)",
            [
                splits_ahead(by_split, "dr-learner", "s-learner"),
                splits_ahead(by_split, "dr-learner", "x-learner"),
            ],
        ),
    ]


def forest_claims(by_split: pd.DataFrame, profit: pd.DataFrame) -> list[Claim]:
    """The uplift forest's lead on means, against how often it leads a split."""
    forest = UpliftForest.name
    uplift = list(UPLIFT_LEARNERS)
    leads_means = (
        by_split[uplift].mean().idxmax() == forest
        and profit[uplift].mean().idxmax() == forest
    )
    best_profit = int((profit[uplift].idxmax(axis=1) == forest).sum())
    return [
        (
            r"highest mean Qini area, (\d+\.\d), but is ahead of the S-learner on "
            r"only (\d+) of the splits and of the X-learner on (\d+)",
            [
                by_split[forest].mean(),
                splits_ahead(by_split, forest, "s-learner"),
                splits_ahead(by_split, forest, "x-learner"),
            ],
        ),
        (
            r"highest mean of both, but the highest profit of the five on only "
            r"(\d+) of the (\d+) splits",
            [unless(leads_means, best_profit), len(profit)],
        ),
    ]


def prose_claims(
    results: pd.DataFrame, stability: pd.DataFrame, ate: pd.Series, by_split: pd.DataFrame
) -> list[Claim]:
    """Each Hillstrom prose claim and the values its groups must hold.

    The targeting claims compare strategies, so diagnostics are left out.
    """
    strategies = results[~results["learner"].isin(DIAGNOSTICS)]
    visits = strategies.pivot(
        index="seed", columns="learner", values="incremental_at_depth"
    )
    profit = strategies.pivot(index="seed", columns="learner", values="profit_at_depth")
    everyone_extreme = int(
        ((visits.idxmax(axis=1) == UNRANKED) & (profit.idxmin(axis=1) == UNRANKED)).sum()
    )
    response_positive = int((by_split["response"] > 0).sum())
    splits = stability.loc["response", "splits"]
    effect = ate["effect"]
    return [
        (r"minimises profit, and it does so on all (\d+) splits", [everyone_extreme]),
        (r"(\d[\d,]*) customers", [ate["customers"]]),
        (r"(\d+\.\d)% treated", [ate["treated_share"] * PERCENT]),
        (r"overall visit rate of (\d+\.\d)%", [ate["outcome_rate"] * PERCENT]),
        (r"by \*\*(\d\.\d+) \(95% CI ±(\d\.\d+)\)\*\*", [effect, ate["ci95_half_width"]]),
        (
            r"fitted on (\d+)% of customers and scored on the held-out (\d+)%",
            [TRAIN_FRACTION * PERCENT, (1 - TRAIN_FRACTION) * PERCENT],
        ),
        (r"repeated over (\d+) train/test splits", [splits]),
        (r"top (\d+)%", [TARGET_FRACTION * PERCENT]),
        *ordering_claims(by_split, splits),
        *forest_claims(by_split, profit),
        (r"above zero on all (\d+) splits", [response_positive]),
        *diagnostic_claims(results, stability, by_split),
        (r"\$(\d\.\d\d) per email", [COST_PER_CONTACT]),
        (
            r"\$(\d\.\d\d) per visit, break-even is (\d\.\d+) incremental visits",
            [VALUE_PER_VISIT, COST_PER_CONTACT / VALUE_PER_VISIT],
        ),
        (r"the average effect is (\d\.\d+)", [effect]),
        (r"value per visit of about \$(\d\.\d\d)", [COST_PER_CONTACT / effect]),
    ]


def load(results_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series] | str:
    """The three Hillstrom results files, or a failure message if one is missing."""
    missing = [name for name in FILES if not (results_dir / name).exists()]
    if missing:
        return f"{missing} missing; run scripts/run_hillstrom.py"
    results = pd.read_csv(results_dir / FILES[0])
    stability = pd.read_csv(results_dir / FILES[1], index_col="learner")
    ate = pd.read_csv(results_dir / FILES[2]).iloc[0]
    return results, stability, ate


def check_hillstrom(readme: str, results_dir: Path = RESULTS) -> tuple[list[str], int]:
    """Compare every number in RESULTS.md's Hillstrom section with the results."""
    text = section(readme, HEADING)
    if not text:
        return [f"RESULTS.md has no '{HEADING}' section"], 0
    loaded = load(results_dir)
    if isinstance(loaded, str):
        return [loaded], 0
    results, stability, ate = loaded
    if not frames_match(summarise(results), stability):
        return ["hillstrom_stability.csv is stale; rerun scripts/run_hillstrom.py"], 0

    by_split = results.pivot(index="seed", columns="learner", values="qini_auc")
    table_failures, table_checked = check_table(
        tables(text).get(TABLE, []), stability, by_split
    )
    claims = prose_claims(results, stability, ate, by_split)
    prose_failures, prose_checked = check_prose("Hillstrom", prose_of(text), claims)
    return table_failures + prose_failures, table_checked + prose_checked
