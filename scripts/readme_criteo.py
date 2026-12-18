"""Check docs/RESULTS.md's Criteo section against the Criteo results.

Compares the table with results/criteo_stability.csv and every prose
number with the Criteo results files, as the Hillstrom check does. One
claim reaches back to the synthetic results: that the T-learner also had
the lowest ratio of the uplift learners with unbalanced arms.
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
from scripts.readme_hillstrom import CONTROL_ONLY, ROWS, UPLIFT_LEARNERS, splits_ahead
from scripts.readme_synthetic import load as load_synthetic
from scripts.run_criteo import CRITEO_ROWS, METRICS
from scripts.run_hillstrom import TARGET_FRACTION, TRAIN_FRACTION, UNRANKED, summarise
from scripts.run_synthetic import SCENARIOS
from scripts.run_synthetic import summarise as summarise_synthetic
from uplift.criteo import VERSION

HEADING = "## Results on Criteo"
TABLE = "Targets"
FILES = [
    "criteo_results.csv",
    "criteo_stability.csv",
    "criteo_ate.csv",
    "criteo_balance.csv",
]
UNBALANCED = "unbalanced_arms"


def expected_row(learner: str, stability: pd.DataFrame, by_split: pd.DataFrame):
    """What each cell of a Criteo table row should say, column by column."""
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
    ]


def check_table(
    rows: list[list[str]], stability: pd.DataFrame, by_split: pd.DataFrame
) -> tuple[list[str], int]:
    """Compare every cell of the Criteo table with the stability summary."""
    failures, checked, seen = [], 0, set()
    for cells in rows:
        learner = ROWS.get(cells[0])
        if learner is None:
            failures.append(f"Criteo table row not recognised: {cells[0]}")
            continue
        seen.add(learner)
        cells = [cells[1].replace("Everyone", "100%"), *cells[2:]]
        expected = expected_row(learner, stability, by_split)
        if len(cells) != len(expected):
            failures.append(f"Criteo table row {cells[0]} has {len(cells)} cells")
            continue
        for column, (cell, values) in enumerate(zip(cells, expected, strict=True)):
            failures += compare_cell(
                f"Criteo {learner}/column {column + 2}", cell, values
            )
            checked += len(values)
    missing = set(ROWS.values()) - seen
    if missing:
        failures.append(f"RESULTS.md Criteo table is missing rows: {sorted(missing)}")
    return failures, checked


def response_standing(by_split: pd.DataFrame) -> list[float]:
    """The response model's mean Qini area and the range of the uplift learners'.

    The prose says it sits inside that range, so its value is NaN otherwise.
    """
    means = by_split.mean()
    uplift = means[list(UPLIFT_LEARNERS)]
    response = means["response"]
    inside = uplift.min() <= response <= uplift.max()
    return [unless(inside, response), uplift.min(), uplift.max()]


def data_claims(ate: pd.Series, balance: pd.Series, splits: int) -> list[Claim]:
    """The paragraphs describing the data, the A/B result and the design."""
    return [
        (r"version (\d\.\d)", [float(VERSION)]),
        (
            r"(\d[\d,]*) users, (\d+\.\d)% of them eligible",
            [ate["customers"], ate["treated_share"] * PERCENT],
        ),
        (r"overall visit rate of (\d+\.\d)%", [ate["outcome_rate"] * PERCENT]),
        (
            r"by \*\*(\d\.\d+) \(95% CI ±(\d\.\d+)\)\*\*",
            [ate["effect"], ate["ci95_half_width"]],
        ),
        (
            r"random draw of (\d[\d,]*) users",
            [unless(balance["users"] == CRITEO_ROWS, CRITEO_ROWS)],
        ),
        (
            r"on (\d+)% of them and scored on the held-out (\d+)%",
            [TRAIN_FRACTION * PERCENT, (1 - TRAIN_FRACTION) * PERCENT],
        ),
        (r"repeated over (\d+) splits", [splits]),
        (r"fitting every learner (\d+) times", [splits]),
        (
            r"held-out AUC of (\d\.\d+), against (\d\.\d+) when",
            [balance["auc"], balance["auc_shuffled"]],
        ),
    ]


def ranking_claims(
    by_split: pd.DataFrame, stability: pd.DataFrame, splits: int
) -> list[Claim]:
    """The paragraphs on the response model and the leak."""
    visits = stability["incremental_at_depth_mean"]
    best_uplift_visits = visits[list(UPLIFT_LEARNERS)].max()
    leak = by_split["response"] - by_split[CONTROL_ONLY]
    return [
        (
            r"Its mean Qini area, (\d+\.\d), sits inside the range of the five uplift "
            r"learners' means, (\d+\.\d) to (\d+\.\d)",
            response_standing(by_split),
        ),
        (
            r"S-learner is ahead of it on (\d+) of the (\d+) splits and the uplift "
            r"forest on (\d+), but the X- and DR-learners on only (\d+) and (\d+), and "
            r"the T-learner on (\d+)",
            [
                splits_ahead(by_split, "s-learner", "response"),
                splits,
                splits_ahead(by_split, "uplift-forest", "response"),
                splits_ahead(by_split, "x-learner", "response"),
                splits_ahead(by_split, "dr-learner", "response"),
                splits_ahead(by_split, "t-learner", "response"),
            ],
        ),
        (
            r"than any uplift learner, (\d+\.\d) against at most (\d+\.\d)",
            [
                unless(visits["response"] > best_uplift_visits, visits["response"]),
                best_uplift_visits,
            ],
        ),
        (
            r"averages (\d+\.\d), and the ordinary model is ahead of it on only (\d+) "
            r"of the (\d+) splits, by (\d+\.\d) on average",
            [by_split[CONTROL_ONLY].mean(), int((leak > 0).sum()), splits, leak.mean()],
        ),
    ]


def t_learner_claims(by_split: pd.DataFrame, ate: pd.Series, splits: int) -> list[Claim]:
    """The paragraph on the T-learner trailing with a small held-back arm."""
    means = by_split.mean()
    t_lowest = means[list(UPLIFT_LEARNERS)].idxmin() == "t-learner"
    return [
        (r"With only (\d+)% of users held back", [(1 - ate["treated_share"]) * PERCENT]),
        (
            r"lowest mean Qini area, (\d+\.\d), and the S-learner is ahead of it on "
            r"(\d+) of the (\d+) splits",
            [
                unless(t_lowest, means["t-learner"]),
                splits_ahead(by_split, "s-learner", "t-learner"),
                splits,
            ],
        ),
    ]


def synthetic_t_learner_claim(results_dir: Path) -> list[Claim]:
    """The T-learner's ratio was also the lowest with 15% treated on synthetic data."""
    synthetic = load_synthetic(results_dir)
    lowest = False
    if not isinstance(synthetic, str):
        ratios = summarise_synthetic(synthetic[0])["qini_vs_oracle"].xs(
            UNBALANCED, level=0
        )
        lowest = ratios[list(UPLIFT_LEARNERS)].idxmin() == "t-learner"
    share = SCENARIOS[UNBALANCED]["treatment_share"] * PERCENT
    return [(r"With (\d+)% treated, the synthetic scenario", [unless(lowest, share)])]


def everyone_claims(results: pd.DataFrame, stability: pd.DataFrame) -> list[Claim]:
    """Targeting everyone against every model's top of the list."""
    visits = results.pivot(index="seed", columns="learner", values="incremental_at_depth")
    models = visits.drop(columns=UNRANKED)
    always_most = int((visits[UNRANKED] > models.max(axis=1)).sum())
    return [
        (
            r"most visits, on all (\d+) splits",
            [unless(always_most == len(visits), always_most)],
        ),
        (
            r"(\d+\.\d) on average\. Without costs",
            [stability.loc[UNRANKED, "incremental_at_depth_mean"]],
        ),
        (r"top (\d+)%", [TARGET_FRACTION * PERCENT]),
    ]


def load(results_dir: Path):
    """The Criteo results files, or a failure message if one is missing or stale."""
    missing = [name for name in FILES if not (results_dir / name).exists()]
    if missing:
        return f"{missing} missing; run scripts/run_criteo.py"
    results = pd.read_csv(results_dir / FILES[0])
    stability = pd.read_csv(results_dir / FILES[1], index_col="learner")
    if not frames_match(summarise(results, METRICS), stability):
        return "criteo_stability.csv is stale; rerun scripts/run_criteo.py"
    ate = pd.read_csv(results_dir / FILES[2]).iloc[0]
    balance = pd.read_csv(results_dir / FILES[3]).iloc[0]
    return results, stability, ate, balance


def check_criteo(readme: str, results_dir: Path = RESULTS) -> tuple[list[str], int]:
    """Compare every number in RESULTS.md's Criteo section with the results."""
    text = section(readme, HEADING)
    if not text:
        return [f"RESULTS.md has no '{HEADING}' section"], 0
    loaded = load(results_dir)
    if isinstance(loaded, str):
        return [loaded], 0
    results, stability, ate, balance = loaded
    ranked = results[results["learner"] != UNRANKED]
    by_split = ranked.pivot(index="seed", columns="learner", values="qini_auc")
    splits = len(by_split)
    claims = [
        *data_claims(ate, balance, splits),
        *ranking_claims(by_split, stability, splits),
        *t_learner_claims(by_split, ate, splits),
        *synthetic_t_learner_claim(results_dir),
        *everyone_claims(results, stability),
    ]
    checks = [
        check_table(tables(text).get(TABLE, []), stability, by_split),
        check_prose("Criteo", prose_of(text), claims),
    ]
    return [f for failures, _ in checks for f in failures], sum(n for _, n in checks)
