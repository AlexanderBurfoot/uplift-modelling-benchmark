"""Verify the numbers in the README against the committed results.

The most common way a portfolio repo embarrasses its author is a README
quoting numbers from a run that no longer matches the code. This compares
every number the README reports with the results files:

    synthetic table     results/synthetic_results.csv, summarised afresh
    Hillstrom section   results/hillstrom_{results,stability,ate}.csv

In the Hillstrom section every number must be accounted for: a number that
no check covers is itself a failure, so new prose cannot slip past.

Exits non-zero on any mismatch, so it can gate a push.

    python scripts/check_readme_claims.py
"""

from __future__ import annotations

import math
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts.run_hillstrom import (  # noqa: E402
    COST_PER_CONTACT,
    TARGET_FRACTION,
    TRAIN_FRACTION,
    UNRANKED,
    VALUE_PER_VISIT,
)
from scripts.run_hillstrom import summarise as summarise_hillstrom  # noqa: E402
from scripts.run_synthetic import summarise as summarise_synthetic  # noqa: E402

README = ROOT / "README.md"
RESULTS = ROOT / "results"

# The README rounds, so a true value can legitimately sit half a unit of the
# last quoted digit away. Slightly over half absorbs that plus float
# representation slack, while still catching any real drift between the
# prose and the committed results. At two decimals this is 0.0055.
HALF_UNIT_WITH_SLACK = 0.55

PERCENT = 100
NOT_APPLICABLE = "—"
NUMBER = re.compile(r"[−-]?\$?\d[\d,]*(?:\.\d+)?%?")

# README row label -> scenario key in the synthetic results file.
ROW_TO_SCENARIO = {
    "Baseline": "baseline",
    "Constant effect": "constant_effect",
    "Unbalanced arms": "unbalanced_arms",
    "sleeping dogs": "sleeping_dogs",
    "Small effect": "small_effect",
}
SYNTHETIC_COLUMNS = ["response", "s-learner", "t-learner", "x-learner"]

HILLSTROM_HEADING = "## Results on Hillstrom"
HILLSTROM_ROWS = {
    "Response model": "response",
    "S-learner": "s-learner",
    "T-learner": "t-learner",
    "X-learner": "x-learner",
    "Target everyone": UNRANKED,
}
UPLIFT_LEARNERS = ("s-learner", "t-learner", "x-learner")


def parse_number(token: str) -> float:
    """Read a README number: typographic minus, bold, $, % and commas allowed."""
    cleaned = token.strip("*").replace("−", "-").replace("$", "").replace(",", "")
    return float(cleaned.rstrip("%"))


def within_tolerance(token: str, actual: float) -> bool:
    """Whether ``token`` is ``actual`` rounded to the decimals it is quoted at."""
    fraction = token.strip("*").rstrip("%").partition(".")[2]
    allowed = HALF_UNIT_WITH_SLACK * 10.0 ** -len(fraction)
    return abs(parse_number(token) - actual) <= allowed


def table_rows(text: str) -> list[list[str]]:
    """Cells of every markdown table row in ``text``, header separators skipped."""
    return [
        [cell.strip() for cell in line.strip().strip("|").split("|")]
        for line in text.splitlines()
        if line.startswith("|") and "---" not in line
    ]


def compare_cell(where: str, cell: str, expected: list[float]) -> list[str]:
    """Failures from comparing one README cell with its expected values.

    A dash claims the value does not exist, so it must face NaN, and a
    number must never face NaN.
    """
    if cell == NOT_APPLICABLE:
        if all(math.isnan(value) for value in expected):
            return []
        return [f"{where}: README says {NOT_APPLICABLE}, results give {expected}"]
    tokens = NUMBER.findall(cell)
    if len(tokens) != len(expected):
        return [f"{where}: README has {len(tokens)} numbers, expected {len(expected)}"]
    return [
        f"{where}: README says {token}, results give {value:.4g}"
        for token, value in zip(tokens, expected, strict=True)
        if math.isnan(value) or not within_tolerance(token, value)
    ]


def section(text: str, heading: str) -> str:
    """The README text from ``heading`` up to the next second-level heading."""
    start = text.find(heading)
    if start == -1:
        return ""
    end = text.find("\n## ", start + len(heading))
    return text[start : end if end != -1 else len(text)]


def check_synthetic(readme: str, results_dir: Path = RESULTS) -> tuple[list[str], int]:
    """Compare every cell of the synthetic table with the recomputed summary."""
    path = results_dir / "synthetic_results.csv"
    if not path.exists():
        return [f"{path.name} missing; run scripts/run_synthetic.py"], 0
    computed = summarise_synthetic(pd.read_csv(path))["qini_vs_oracle"]

    claimed = {}
    for cells in table_rows(readme):
        scenario = next(
            (key for phrase, key in ROW_TO_SCENARIO.items() if phrase in cells[0]), None
        )
        if scenario is not None and len(cells) == len(SYNTHETIC_COLUMNS) + 1:
            claimed[scenario] = cells[1:]

    missing = set(ROW_TO_SCENARIO.values()) - set(claimed)
    if missing:
        return [f"README synthetic table is missing rows: {sorted(missing)}"], 0

    failures = []
    for scenario, cells in sorted(claimed.items()):
        for learner, cell in zip(SYNTHETIC_COLUMNS, cells, strict=True):
            actual = computed.loc[(scenario, learner)]
            failures += compare_cell(f"synthetic {scenario}/{learner}", cell, [actual])
    return failures, len(claimed) * len(SYNTHETIC_COLUMNS)


def splits_ahead(by_split: pd.DataFrame, leader: str, follower: str) -> int:
    """Splits on which ``leader`` has the larger Qini area than ``follower``."""
    return int((by_split[leader] > by_split[follower]).sum())


def expected_hillstrom_row(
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


def check_hillstrom_table(
    text: str, stability: pd.DataFrame, by_split: pd.DataFrame
) -> tuple[list[str], int]:
    """Compare every cell of the Hillstrom table with the stability summary."""
    failures, checked, seen = [], 0, set()
    for cells in table_rows(text):
        learner = HILLSTROM_ROWS.get(cells[0])
        if learner is None:
            continue
        seen.add(learner)
        # "Everyone" is a depth of 100%, written as a word.
        cells = [cells[1].replace("Everyone", "100%"), *cells[2:]]
        expected = expected_hillstrom_row(learner, stability, by_split)
        for column, (cell, values) in enumerate(zip(cells, expected, strict=True)):
            where = f"Hillstrom {learner}/column {column + 2}"
            failures += compare_cell(where, cell, values)
            checked += len(values)
    missing = set(HILLSTROM_ROWS.values()) - seen
    if missing:
        failures.append(f"README Hillstrom table is missing rows: {sorted(missing)}")
    return failures, checked


def hillstrom_prose_claims(
    results: pd.DataFrame, stability: pd.DataFrame, ate: pd.Series, by_split: pd.DataFrame
) -> list[tuple[str, list[float]]]:
    """Each Hillstrom prose claim as a pattern and the values its groups must hold.

    Patterns are matched against the prose with line breaks collapsed, in
    order, and each match is removed before the next pattern runs.
    """
    visits = results.pivot(index="seed", columns="learner", values="incremental_at_depth")
    profit = results.pivot(index="seed", columns="learner", values="profit_at_depth")
    everyone_extreme = int(
        ((visits.idxmax(axis=1) == UNRANKED) & (profit.idxmin(axis=1) == UNRANKED)).sum()
    )
    x_over_s = splits_ahead(by_split, "x-learner", "s-learner")
    x_over_t = splits_ahead(by_split, "x-learner", "t-learner")
    s_over_t = splits_ahead(by_split, "s-learner", "t-learner")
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
        (
            r"X-learner is ahead of the S-learner on (\d+) of the (\d+)",
            [x_over_s, splits],
        ),
        (r"ahead of the T-learner on (\d+), and", [x_over_t]),
        (r"S-learner is ahead of the T-learner on (\d+)", [s_over_t]),
        (r"above zero on all (\d+) splits", [response_positive]),
        (r"\$(\d\.\d\d) per email", [COST_PER_CONTACT]),
        (
            r"\$(\d\.\d\d) per visit, break-even is (\d\.\d+) incremental visits",
            [VALUE_PER_VISIT, COST_PER_CONTACT / VALUE_PER_VISIT],
        ),
        (r"the average effect is (\d\.\d+)", [effect]),
        (r"value per visit of about \$(\d\.\d\d)", [COST_PER_CONTACT / effect]),
    ]


def check_hillstrom_prose(
    prose: str, claims: list[tuple[str, list[float]]]
) -> tuple[list[str], int]:
    """Check every prose claim, then fail on any number no claim accounted for."""
    failures, checked = [], 0
    for pattern, expected in claims:
        matches = list(re.finditer(pattern, prose))
        if not matches:
            failures.append(f"Hillstrom prose no longer matches: {pattern}")
            continue
        for match in matches:
            for token, value in zip(match.groups(), expected, strict=True):
                if not within_tolerance(token, value):
                    failures.append(
                        f"Hillstrom '{match.group(0)}': README says {token}, "
                        f"results give {value:.4g}"
                    )
            checked += len(expected)
        prose = re.sub(pattern, " ", prose)

    unchecked = re.findall(r"\S*\d\S*", prose)
    if unchecked:
        failures.append(f"Hillstrom numbers no check covers: {unchecked}")
    return failures, checked


def load_hillstrom_results(
    results_dir: Path,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series] | str:
    """The three Hillstrom results files, or a failure message if one is missing."""
    names = ["hillstrom_results.csv", "hillstrom_stability.csv", "hillstrom_ate.csv"]
    missing = [name for name in names if not (results_dir / name).exists()]
    if missing:
        return f"{missing} missing; run scripts/run_hillstrom.py"
    results = pd.read_csv(results_dir / names[0])
    stability = pd.read_csv(results_dir / names[1], index_col="learner")
    ate = pd.read_csv(results_dir / names[2]).iloc[0]
    return results, stability, ate


def stability_is_current(results: pd.DataFrame, stability: pd.DataFrame) -> bool:
    """Whether the stability file is still the summary of the per-split file."""
    recomputed = summarise_hillstrom(results)
    return recomputed.index.equals(stability.index) and np.allclose(
        recomputed.to_numpy(dtype=float), stability.to_numpy(dtype=float), equal_nan=True
    )


def check_hillstrom(readme: str, results_dir: Path = RESULTS) -> tuple[list[str], int]:
    """Compare every number in the README's Hillstrom section with the results."""
    text = section(readme, HILLSTROM_HEADING)
    if not text:
        return [f"README has no '{HILLSTROM_HEADING}' section"], 0
    loaded = load_hillstrom_results(results_dir)
    if isinstance(loaded, str):
        return [loaded], 0
    results, stability, ate = loaded
    if not stability_is_current(results, stability):
        return ["hillstrom_stability.csv is stale; rerun scripts/run_hillstrom.py"], 0

    by_split = results.pivot(index="seed", columns="learner", values="qini_auc")
    table_failures, table_checked = check_hillstrom_table(text, stability, by_split)

    prose_lines = [line for line in text.splitlines()[1:] if not line.startswith("|")]
    prose = " ".join(" ".join(prose_lines).split())
    claims = hillstrom_prose_claims(results, stability, ate, by_split)
    prose_failures, prose_checked = check_hillstrom_prose(prose, claims)
    return table_failures + prose_failures, table_checked + prose_checked


def main() -> int:
    readme = README.read_text()
    failures = []
    checks = [("synthetic table", check_synthetic), ("Hillstrom", check_hillstrom)]
    for name, check in checks:
        found, checked = check(readme)
        failures += found
        if not found:
            print(f"  README {name} matches results ({checked} numbers checked)")

    for failure in failures:
        print(f"FAIL  {failure}")
    if failures:
        print(f"\n{len(failures)} mismatch(es) between README and results.")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
