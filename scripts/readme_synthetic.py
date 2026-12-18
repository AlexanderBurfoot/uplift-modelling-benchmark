"""Check docs/RESULTS.md's synthetic section against the synthetic results.

The ratio table is compared with the summary recomputed from
results/synthetic_results.csv, including which cells are bold: a learner is
bold when it beats every other learner in its scenario after the Holm
correction, which runs over all scenarios' comparisons together. The
comparison table, the leak table and every prose number are compared with
results/synthetic_comparisons.csv, results/synthetic_leak.csv and the
per-seed results.
"""

from __future__ import annotations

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
from scripts.run_synthetic import (
    CONFIDENCE,
    ORACLE,
    POPULATION,
    SCENARIOS,
    SIGNIFICANCE,
    TRAIN_FRACTION,
    leak_comparisons,
    paired_comparisons,
    summarise,
)
from uplift.learners import ControlResponseModel
from uplift.trees import UpliftForest

HEADING = "## Results on synthetic data"
RATIO_TABLE = "Response"
COMPARISON_TABLE = "Comparison"
LEAK_TABLE = "Control-only ratio"
CONTROL_ONLY = ControlResponseModel.name

# RESULTS.md row label phrase -> scenario key in the results file.
RATIO_ROWS = {
    "Baseline": "baseline",
    "Constant effect": "constant_effect",
    "Unbalanced arms": "unbalanced_arms",
    "sleeping dogs": "sleeping_dogs",
    "Small effect": "small_effect",
}
# The learners built on a base model; the uplift forest grows its own trees.
META_LEARNERS = ["s-learner", "t-learner", "x-learner", "dr-learner"]
FOREST = UpliftForest.name
RATIO_COLUMNS = ["response", *META_LEARNERS, FOREST]

# The scenarios where anything is measurable, as the comparison table names them.
COMPARISON_SCENARIOS = {
    "Baseline": "baseline",
    "Unbalanced arms": "unbalanced_arms",
    "Sleeping dogs": "sleeping_dogs",
}
COMPARISON_LABELS = {
    "T − S": "t-learner minus s-learner",
    "X − S": "x-learner minus s-learner",
    "X − T": "x-learner minus t-learner",
    "DR − S": "dr-learner minus s-learner",
    "DR − T": "dr-learner minus t-learner",
    "DR − X": "dr-learner minus x-learner",
    "Uplift forest − S": "uplift-forest minus s-learner",
    "Uplift forest − T": "uplift-forest minus t-learner",
    "Uplift forest − X": "uplift-forest minus x-learner",
    "Uplift forest − DR": "uplift-forest minus dr-learner",
}
FILES = ["synthetic_results.csv", "synthetic_comparisons.csv", "synthetic_leak.csv"]


def interval_sign(row: pd.Series) -> int:
    """+1 if the interval lies above zero, -1 if below, 0 if it spans zero."""
    lower = row["mean_difference"] - row["ci95_half_width"]
    upper = row["mean_difference"] + row["ci95_half_width"]
    return 1 if lower > 0 else -1 if upper < 0 else 0


def holm_sign(row: pd.Series) -> int:
    """+1 or -1 by direction if the difference survives the Holm correction, else 0."""
    if row["p_holm"] >= SIGNIFICANCE:
        return 0
    return 1 if row["mean_difference"] > 0 else -1


def leads_every_comparison(
    comparisons: pd.DataFrame, scenario: str, learner: str
) -> bool:
    """Whether ``learner`` wins every comparison it is in, after the Holm correction."""
    for comparison, row in comparisons.loc[scenario].iterrows():
        later, _, earlier = comparison.partition(" minus ")
        if learner == later and holm_sign(row) != 1:
            return False
        if learner == earlier and holm_sign(row) != -1:
            return False
    return True


def check_ratio_table(
    rows: list[list[str]], computed: pd.Series, comparisons: pd.DataFrame
) -> tuple[list[str], int]:
    """Compare every ratio cell with the summary, and every bold with the intervals."""
    claimed = {}
    for cells in rows:
        scenario = next(
            (key for phrase, key in RATIO_ROWS.items() if phrase in cells[0]), None
        )
        if scenario is not None and len(cells) == len(RATIO_COLUMNS) + 1:
            claimed[scenario] = cells[1:]
    missing = set(RATIO_ROWS.values()) - set(claimed)
    if missing:
        return [f"RESULTS.md synthetic table is missing rows: {sorted(missing)}"], 0

    failures = []
    for scenario, cells in sorted(claimed.items()):
        for learner, cell in zip(RATIO_COLUMNS, cells, strict=True):
            where = f"synthetic {scenario}/{learner}"
            failures += compare_cell(where, cell, [computed.loc[(scenario, learner)]])
            bold = cell.startswith("**")
            if bold != leads_every_comparison(comparisons, scenario, learner):
                state = "bold" if bold else "not bold"
                failures.append(f"{where}: RESULTS.md has it {state}, Holm disagrees")
    return failures, len(claimed) * len(RATIO_COLUMNS)


def interval_cells(row: pd.Series) -> list[list[float]]:
    """Expected values of the mean, interval and seeds-ahead cells of a paired row."""
    return [
        [row["mean_difference"]],
        [row["ci95_half_width"]],
        [row["seeds_ahead"], row["seeds"]],
    ]


def compare_cells(
    where: str, cells: list[str], expected: list[list[float]], first_column: int
) -> tuple[list[str], int]:
    """Compare a run of table cells with their expected values, column by column."""
    failures, checked = [], 0
    for offset, (cell, values) in enumerate(zip(cells, expected, strict=True)):
        failures += compare_cell(f"{where}/column {first_column + offset}", cell, values)
        checked += len(values)
    return failures, checked


def check_comparison_table(
    rows: list[list[str]], comparisons: pd.DataFrame
) -> tuple[list[str], int]:
    """Compare every cell of the paired-comparison table with the comparisons file."""
    failures, checked, seen = [], 0, set()
    for cells in rows:
        key = (COMPARISON_SCENARIOS.get(cells[0]), COMPARISON_LABELS.get(cells[1]))
        if None in key or len(cells) != 6:
            failures.append(f"synthetic comparison row not recognised: {cells[:2]}")
            continue
        seen.add(key)
        row = comparisons.loc[key]
        expected = [*interval_cells(row), [row["p_holm"]]]
        found, count = compare_cells(f"synthetic {key}", cells[2:], expected, 3)
        failures, checked = failures + found, checked + count
    wanted = {
        (s, c) for s in COMPARISON_SCENARIOS.values() for c in COMPARISON_LABELS.values()
    }
    if wanted - seen:
        failures.append(
            f"RESULTS.md comparison table is missing rows: {sorted(wanted - seen)}"
        )
    return failures, checked


def check_leak_table(
    rows: list[list[str]], computed: pd.Series, leak: pd.DataFrame
) -> tuple[list[str], int]:
    """Compare every cell of the control-only table with the summary and leak file."""
    failures, checked, seen = [], 0, set()
    for cells in rows:
        scenario = COMPARISON_SCENARIOS.get(cells[0])
        if scenario is None or len(cells) != 5:
            failures.append(f"synthetic leak row not recognised: {cells[:1]}")
            continue
        seen.add(scenario)
        expected = [
            [computed.loc[(scenario, CONTROL_ONLY)]],
            *interval_cells(leak.loc[scenario].iloc[0]),
        ]
        found, count = compare_cells(f"synthetic leak {scenario}", cells[1:], expected, 2)
        failures, checked = failures + found, checked + count
    missing = set(COMPARISON_SCENARIOS.values()) - seen
    if missing:
        failures.append(f"RESULTS.md leak table is missing rows: {sorted(missing)}")
    return failures, checked


def scenario_percent(scenario: str, setting: str) -> float:
    """A scenario setting as RESULTS.md quotes it, in percent or points."""
    return SCENARIOS[scenario][setting] * PERCENT


def label_claims() -> list[Claim]:
    """The numbers in the ratio table's row labels, against the scenario settings."""
    return [
        (r"Baseline \((\d+)pp effect", [scenario_percent("baseline", "effect_size")]),
        (
            r"Unbalanced arms \((\d+)% treated\)",
            [scenario_percent("unbalanced_arms", "treatment_share")],
        ),
        (
            r"(\d+)% sleeping dogs",
            [scenario_percent("sleeping_dogs", "sleeping_dog_share")],
        ),
        (r"Small effect \((\d+)pp\)", [scenario_percent("small_effect", "effect_size")]),
    ]


def design_claims(seeds: int, comparisons: pd.DataFrame) -> list[Claim]:
    """Prose numbers fixed by how the experiment is set up, not by its results."""
    percent_treated = scenario_percent("unbalanced_arms", "treatment_share")
    return [
        (
            r"(\d[\d,]*) individuals, (\d+)/(\d+) train-test split, "
            r"averaged over (\d+) seeds",
            [POPULATION, TRAIN_FRACTION * PERCENT, (1 - TRAIN_FRACTION) * PERCENT, seeds],
        ),
        (r"so (\d\.\d) is perfect ranking and (\d) is no better than random", [1.0, 0.0]),
        (
            r"averages it over the (\d+) seeds, and gives a (\d+)% interval",
            [seeds, CONFIDENCE * PERCENT],
        ),
        (r"only (\d+)% are treated", [percent_treated]),
        (
            r"over a (\d+)-percentage-point effect",
            [scenario_percent("baseline", "effect_size")],
        ),
        (r"amount to (\d[\d,]*) individuals", [POPULATION * seeds]),
        (r"(\d[\d,]*)-person experiment", [POPULATION]),
        (
            r"Holm-corrected across all (\d+) learner-against-learner comparisons "
            r"in the (\d+) scenarios",
            [len(comparisons), comparisons.index.get_level_values("scenario").nunique()],
        ),
        (
            r"on average (\d\.\d+) of the (\d+) would fall below (\d+)% by chance",
            [len(comparisons) * SIGNIFICANCE, len(comparisons), SIGNIFICANCE * PERCENT],
        ),
        (r"claimed only where it is below (0\.\d+)", [SIGNIFICANCE]),
    ]


def leak_claims(computed: pd.Series, leak: pd.DataFrame) -> list[Claim]:
    """The counts the prose draws from the control-only diagnostic."""
    measurable = list(COMPARISON_SCENARIOS.values())
    below_zero = sum(computed.loc[(s, CONTROL_ONLY)] < 0 for s in measurable)
    gaps_above_zero = sum(holm_sign(leak.loc[s].iloc[0]) == 1 for s in measurable)
    return [
        (r"falls slightly below zero in all (\d+) scenarios", [below_zero]),
        (
            r"all (\d+) gaps to the ordinary response model stay above zero "
            r"after a Holm correction",
            [gaps_above_zero],
        ),
    ]


def ipw_weight(treatment_share: float) -> float:
    """The DR-learner's weight on an outcome residual, 1/(e(1-e))."""
    return 1 / (treatment_share * (1 - treatment_share))


def dr_claims(results: pd.DataFrame, comparisons: pd.DataFrame) -> list[Claim]:
    """The DR-learner paragraph's numbers, and the X-learner's baseline lead."""
    ratio = summarise(results)["qini_vs_oracle"]
    x_over_t = comparisons.loc[("baseline", "x-learner minus t-learner")]
    unbalanced = SCENARIOS["unbalanced_arms"]["treatment_share"]
    return [
        (
            r"leads the T-learner on (\d+) of (\d+) seeds",
            [x_over_t["seeds_ahead"], x_over_t["seeds"]],
        ),
        (
            r"weighted by 1/\(e\(1−e\)\), which is (\d) on balanced arms but about "
            r"(\d\.\d) at (\d+)% treated",
            [
                ipw_weight(SCENARIOS["baseline"]["treatment_share"]),
                ipw_weight(unbalanced),
                unbalanced * PERCENT,
            ],
        ),
        (
            r"Its ratio there is (\d\.\d\d) against the S-learner's (\d\.\d\d)",
            [
                ratio[("unbalanced_arms", "dr-learner")],
                ratio[("unbalanced_arms", "s-learner")],
            ],
        ),
    ]


def between(
    comparisons: pd.DataFrame, first: list[str], second: list[str]
) -> pd.DataFrame:
    """Comparisons in the measurable scenarios between ``first`` and ``second``."""
    rows = []
    for (scenario, comparison), row in comparisons.iterrows():
        later, _, earlier = comparison.partition(" minus ")
        one_way = later in first and earlier in second
        other_way = later in second and earlier in first
        if scenario in COMPARISON_SCENARIOS.values() and (one_way or other_way):
            rows.append(row)
    return pd.DataFrame(rows)


def forest_claims(results: pd.DataFrame, comparisons: pd.DataFrame) -> list[Claim]:
    """The uplift forest paragraph, and the gaps between the meta-learners."""
    ratio = summarise(results)["qini_vs_oracle"].unstack()[RATIO_COLUMNS].dropna()
    pehe = summarise(results)["pehe"].unstack()[[*META_LEARNERS, FOREST]]
    meta = between(comparisons, META_LEARNERS, META_LEARNERS)
    forest = between(comparisons, [FOREST], META_LEARNERS)
    forest_survived = forest[forest["p_holm"] < SIGNIFICANCE]
    meta_survived = (meta["p_holm"] < SIGNIFICANCE).sum()
    return [
        (
            r"highest ratio in (\d) of the (\d) rows that have one",
            [int((ratio.idxmax(axis=1) == FOREST).sum()), len(ratio)],
        ),
        (
            r"lowest PEHE of the five uplift learners in (\d) of the (\d) scenarios",
            [int((pehe.idxmin(axis=1) == FOREST).sum()), len(pehe)],
        ),
        (
            r"(\d) of its (\d+) gaps to a meta-learner survive the correction, all "
            r"in its favour",
            [
                unless(
                    (forest_survived["mean_difference"] > 0).all(), len(forest_survived)
                ),
                len(forest),
            ],
        ),
        (
            r"none of the (\d+) gaps between two of the four meta-learners survives",
            [unless(meta_survived == 0, len(meta))],
        ),
    ]


def small_effect_claims(comparisons: pd.DataFrame) -> list[Claim]:
    """The small-effect row's intervals that exclude zero, and that none survives."""
    small = comparisons.loc["small_effect"]
    excluding = sum(interval_sign(row) != 0 for _, row in small.iterrows())
    survived = sum(holm_sign(row) != 0 for _, row in small.iterrows())
    return [
        (
            r"(\d+) of its (\d+) paired intervals between learners exclude zero",
            [unless(survived == 0, excluding), len(small)],
        ),
    ]


def prose_claims(
    results: pd.DataFrame, comparisons: pd.DataFrame, leak: pd.DataFrame
) -> list[Claim]:
    """Each synthetic prose claim and the values its groups must hold.

    The general "N seeds" pattern comes last, so it only sees the mentions
    of the seed count that no specific claim has already consumed.
    """
    seeds = results["seed"].nunique()
    oracle = results[results["learner"] == ORACLE].groupby("scenario")["qini_auc"]
    oracle_mean, oracle_sd = oracle.mean(), oracle.std()
    against_response = [
        row
        for (scenario, comparison), row in comparisons.iterrows()
        if scenario in COMPARISON_SCENARIOS.values() and comparison.endswith("response")
    ]
    beats_response = sum(holm_sign(row) == 1 for row in against_response)
    small_effect = scenario_percent("small_effect", "effect_size")
    constant = comparisons.loc["constant_effect"]
    constant_spanning = sum(interval_sign(row) == 0 for _, row in constant.iterrows())
    return [
        *label_claims(),
        *design_claims(seeds, comparisons),
        *leak_claims(summarise(results)["qini_vs_oracle"], leak),
        (
            r"(\d+) of those (\d+) differences survive the Holm correction",
            [beats_response, len(against_response)],
        ),
        (
            r"With a (\d+)-percentage-point effect the oracle's own Qini area averages "
            r"(\d+\.\d) incremental conversions per experiment, with a standard "
            r"deviation of (\d+\.\d)",
            [small_effect, oracle_mean["small_effect"], oracle_sd["small_effect"]],
        ),
        (
            r"averages (\d+\.\d) with a standard deviation of (\d+\.\d)",
            [oracle_mean["constant_effect"], oracle_sd["constant_effect"]],
        ),
        (
            r"all (\d+) of this scenario's paired intervals between learners span zero",
            [constant_spanning],
        ),
        *dr_claims(results, comparisons),
        *forest_claims(results, comparisons),
        *small_effect_claims(comparisons),
        (r"(\d+) seeds", [seeds]),
    ]


def load(results_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame] | str:
    """The synthetic results, comparisons and leak, or why they cannot be loaded."""
    missing = [name for name in FILES if not (results_dir / name).exists()]
    if missing:
        return f"{missing} missing; run scripts/run_synthetic.py"
    results = pd.read_csv(results_dir / FILES[0])
    paired = [
        pd.read_csv(results_dir / name, index_col=["scenario", "comparison"])
        for name in FILES[1:]
    ]
    for name, stored, recompute in zip(
        FILES[1:], paired, [paired_comparisons, leak_comparisons], strict=True
    ):
        if not frames_match(recompute(results), stored):
            return f"{name} is stale; rerun scripts/run_synthetic.py"
    return results, *paired


def check_synthetic(readme: str, results_dir: Path = RESULTS) -> tuple[list[str], int]:
    """Compare every number in RESULTS.md's synthetic section with the results."""
    text = section(readme, HEADING)
    if not text:
        return [f"RESULTS.md has no '{HEADING}' section"], 0
    loaded = load(results_dir)
    if isinstance(loaded, str):
        return [loaded], 0
    results, comparisons, leak = loaded

    found = tables(text)
    computed = summarise(results)["qini_vs_oracle"]
    checks = [
        check_ratio_table(found.get(RATIO_TABLE, []), computed, comparisons),
        check_comparison_table(found.get(COMPARISON_TABLE, []), comparisons),
        check_leak_table(found.get(LEAK_TABLE, []), computed, leak),
        check_prose(
            "synthetic", prose_of(text), prose_claims(results, comparisons, leak)
        ),
    ]
    return [f for failures, _ in checks for f in failures], sum(n for _, n in checks)
