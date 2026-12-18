"""Check docs/RESULTS.md's base-model section against the base-model results.

The synthetic half is checked here and the Hillstrom half in
readme_hillstrom_base_models.py. On synthetic data the boosted-tree rows
come from the main synthetic results, the linear and forest rows from
results/base_model_results.csv, and each base model's
comparisons form their own Holm family. The ratio table is compared cell
by cell, bold included, the survival table against counts of corrected
p-values below SIGNIFICANCE, and every prose number against a claim.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from scripts import readme_hillstrom_base_models as hillstrom
from scripts.readme_common import (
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
from scripts.readme_synthetic import (
    COMPARISON_SCENARIOS,
    leads_every_comparison,
)
from scripts.readme_synthetic import RATIO_COLUMNS as SYNTHETIC_COLUMNS
from scripts.readme_synthetic import load as load_synthetic
from scripts.run_base_models import (
    BASE_MODEL,
    FOREST_MIN_LEAF,
    FOREST_TREES,
    compare_within,
)
from scripts.run_synthetic import SCENARIOS, SEEDS, SIGNIFICANCE, summarise
from uplift.learners import ControlResponseModel, ResponseModel
from uplift.registry import BASE_MODEL_LEARNERS, LEARNERS

HEADING = "## Does the base model matter?"
RATIO_TABLE = "Base model"
SURVIVAL_TABLE = "Boosting"
# The uplift forest has no base model to swap, so this section compares
# only the learners every base model runs (docs/DECISIONS.md, 2026-12-16).
NOT_REBUILT = set(LEARNERS) - set(BASE_MODEL_LEARNERS)
RATIO_COLUMNS = [name for name in SYNTHETIC_COLUMNS if name not in NOT_REBUILT]
BOOSTING = "boosting"
# RESULTS.md label -> base model key, in the survival table's column order.
BASE_LABELS = {"Boosting": BOOSTING, "Linear": "linear", "Forest": "forest"}
RESPONSE = ResponseModel.name
CONTROL_ONLY = ControlResponseModel.name
UPLIFT = [name for name in RATIO_COLUMNS if name != RESPONSE]
MEASURABLE = list(COMPARISON_SCENARIOS.values())
NULLS = [name for name in SCENARIOS if name not in MEASURABLE]
OVER_RESPONSE = "over the response model"
BETWEEN = "Between two uplift learners"
FILES = ["base_model_results.csv", "base_model_comparisons.csv"]


def load(results_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame] | str:
    """Results and comparisons for every base model, boosting included.

    Both carry a base-model column or index level. Fails if either base
    model file is missing or the stored comparisons no longer follow from
    the stored results.
    """
    synthetic = load_synthetic(results_dir)
    if isinstance(synthetic, str):
        return synthetic
    missing = [name for name in FILES if not (results_dir / name).exists()]
    if missing:
        return f"{missing} missing; run scripts/run_base_models.py"
    added = pd.read_csv(results_dir / FILES[0])
    stored = pd.read_csv(
        results_dir / FILES[1], index_col=[BASE_MODEL, "scenario", "comparison"]
    )
    if not frames_match(compare_within(added), stored):
        return f"{FILES[1]} is stale; rerun scripts/run_base_models.py"

    # Boosting is held to the same family as the other base models: the
    # learners they all run, corrected together, without the uplift forest.
    main_results, _, _ = synthetic
    boosting = main_results[~main_results["learner"].isin(NOT_REBUILT)]
    boosting = boosting.assign(**{BASE_MODEL: BOOSTING})
    results = pd.concat([boosting, added])
    comparisons = pd.concat([compare_within(boosting), stored])
    return results, comparisons


def summaries(results: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """The pooled summary of each base model, as the synthetic section forms it."""
    return {
        base: summarise(frame.drop(columns=BASE_MODEL))
        for base, frame in results.groupby(BASE_MODEL, sort=False)
    }


def check_ratio_table(
    rows: list[list[str]], ratios: dict[str, pd.Series], comparisons: pd.DataFrame
) -> tuple[list[str], int]:
    """Every ratio cell against the summaries, and every bold against Holm."""
    claimed = {}
    for cells in rows:
        scenario = COMPARISON_SCENARIOS.get(cells[0])
        base = BASE_LABELS.get(cells[1]) if len(cells) > 1 else None
        if scenario and base and len(cells) == len(RATIO_COLUMNS) + 2:
            claimed[(scenario, base)] = cells[2:]
    expected = {
        (scenario, base) for scenario in MEASURABLE for base in BASE_LABELS.values()
    }
    missing = expected - set(claimed)
    if missing:
        return [f"RESULTS.md base-model table is missing rows: {sorted(missing)}"], 0

    failures = []
    for (scenario, base), cells in sorted(claimed.items()):
        for learner, cell in zip(RATIO_COLUMNS, cells, strict=True):
            where = f"base-model {base}/{scenario}/{learner}"
            failures += compare_cell(where, cell, [ratios[base].loc[(scenario, learner)]])
            leads = leads_every_comparison(comparisons.loc[base], scenario, learner)
            if cell.startswith("**") != leads:
                failures.append(f"{where}: RESULTS.md bold disagrees with Holm")
    return failures, len(claimed) * len(RATIO_COLUMNS)


def kinds(comparisons: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """Masks for comparisons against the response model and between uplift learners."""
    against = comparisons.index.get_level_values("comparison").str.endswith(
        f"minus {RESPONSE}"
    )
    return pd.Series(against, index=comparisons.index), pd.Series(
        ~against, index=comparisons.index
    )


def survivors(comparisons: pd.DataFrame) -> dict[str, dict[str, list[float]]]:
    """[surviving, total] per base model, in the measurable scenarios."""
    counts: dict[str, dict[str, list[float]]] = {}
    for base, family in comparisons.groupby(level=BASE_MODEL, sort=False):
        measurable = family.xs(base, level=BASE_MODEL).loc[MEASURABLE]
        against, between = kinds(measurable)
        survives = measurable["p_holm"] < SIGNIFICANCE
        counts[base] = {
            OVER_RESPONSE: [survives[against].sum(), against.sum()],
            BETWEEN: [survives[between].sum(), between.sum()],
        }
    return counts


def check_survival_table(
    rows: list[list[str]], counts: dict[str, dict[str, list[float]]]
) -> tuple[list[str], int]:
    """Each 'N of M' cell against the counts, in the Boosting, Linear, Forest order."""
    failures, checked = [], 0
    for label in (OVER_RESPONSE, BETWEEN):
        row = next((cells for cells in rows if label in cells[0]), None)
        if row is None or len(row) != len(BASE_LABELS) + 1:
            failures.append(f"RESULTS.md survival table has no row for '{label}'")
            continue
        for base, cell in zip(BASE_LABELS.values(), row[1:], strict=True):
            failures += compare_cell(
                f"survival {label}/{base}", cell, counts[base][label]
            )
            checked += 2
    return failures, checked


def design_claims(comparisons: pd.DataFrame) -> list[Claim]:
    """The opening paragraph: what was rerun, and how it was corrected."""
    sizes = comparisons.groupby(level=BASE_MODEL).size()
    return [
        (r"the same (\d+) scenarios and (\d+) seeds", [len(SCENARIOS), len(SEEDS)]),
        (
            r"random forests of (\d+) trees with at least (\d+) customers",
            [FOREST_TREES, FOREST_MIN_LEAF],
        ),
        (
            r"Each base model's (\d+) comparisons",
            [unless(sizes.nunique() == 1, sizes.iloc[0])],
        ),
    ]


def robust_claims(ratios: dict[str, pd.Series], comparisons: pd.DataFrame) -> list[Claim]:
    """The paragraph on what holds on every base model."""
    scenarios = comparisons.index.get_level_values("scenario")
    measurable = comparisons[scenarios.isin(MEASURABLE)]
    against, _ = kinds(measurable)
    linear_s = (measurable.index.get_level_values(BASE_MODEL) == "linear") & (
        measurable.index.get_level_values("comparison").str.startswith("s-learner")
    )
    gaps = measurable[against & ~linear_s]
    control_only = [
        ratios[base].loc[(s, CONTROL_ONLY)] for base in ratios for s in MEASURABLE
    ]
    nulls = comparisons[scenarios.isin(NULLS)]
    return [
        (
            r"all (\d+) gaps between an uplift learner and the response model in "
            r"these scenarios are positive, and (\d+) of them survive",
            [
                unless((gaps["mean_difference"] > 0).all(), len(gaps)),
                (gaps["p_holm"] < SIGNIFICANCE).sum(),
            ],
        ),
        (
            r"below zero in all (\d+) combinations",
            [unless(max(control_only) < 0, len(control_only))],
        ),
        (
            r"none of the (\d+) comparisons in them survives",
            [unless((nulls["p_holm"] >= SIGNIFICANCE).all(), len(nulls))],
        ),
    ]


def s_learner_claims(
    results: pd.DataFrame, ratios: dict[str, pd.Series], pehe: dict[str, pd.DataFrame]
) -> list[Claim]:
    """The S-learner and X-learner points under 'What belongs to boosting'."""
    by_seed = results[results[BASE_MODEL] == "linear"].pivot(
        index=["scenario", "seed"], columns="learner", values="qini_auc"
    )
    gap = (by_seed["s-learner"] - by_seed[RESPONSE]).groupby(level="scenario").mean()
    lowest = {
        base: int((frame[UPLIFT].idxmin(axis=1) == "s-learner").sum())
        for base, frame in pehe.items()
    }
    forest = ratios["forest"].xs("unbalanced_arms", level="scenario")
    others = forest[[name for name in RATIO_COLUMNS if name != "x-learner"]]
    return [
        (r"a paired gap to it of at most (\d\.\d+) in any scenario", [gap.abs().max()]),
        (
            r"lowest of the four meta-learners in (\d+) of the (\d+) scenarios on "
            r"boosting, (\d+) on linear models and (\d+) on forests",
            [lowest[BOOSTING], len(SCENARIOS), lowest["linear"], lowest["forest"]],
        ),
        (
            r"with a ratio of (\d\.\d+) against at most (\d\.\d+) for any other learner",
            [forest["x-learner"], others.max()],
        ),
    ]


def between_claims(comparisons: pd.DataFrame) -> list[Claim]:
    """The point on gaps between two uplift learners, base model by base model."""
    counts = survivors(comparisons)
    measurable = comparisons[
        comparisons.index.get_level_values("scenario").isin(MEASURABLE)
    ]
    _, between = kinds(measurable)
    survived = measurable[between & (measurable["p_holm"] < SIGNIFICANCE)]
    by_base = survived.index.get_level_values(BASE_MODEL)
    forest = survived[by_base == "forest"].index.get_level_values("comparison")
    linear = survived[by_base == "linear"]
    s_losing = linear[
        linear.index.get_level_values("comparison").str.endswith("minus s-learner")
    ]
    boosting_survived, boosting_total = counts[BOOSTING][BETWEEN]
    return [
        (
            r"On boosting none of the (\d+) survives",
            [unless(boosting_survived == 0, boosting_total)],
        ),
        (
            r"On forests (\d+) do, every one of them involving the X-learner",
            [unless(forest.str.contains("x-learner").all(), len(forest))],
        ),
        (
            r"On linear models (\d+) do, (\d+) of them the collapsed S-learner losing",
            [len(linear), unless((s_losing["mean_difference"] > 0).all(), len(s_losing))],
        ),
    ]


def linear_claims(ratios: dict[str, pd.Series]) -> list[Claim]:
    """The caveat that linear X- and DR-learners top the table, scenario by scenario."""
    table = pd.concat(
        {base: ratio.unstack()[RATIO_COLUMNS] for base, ratio in ratios.items()}
    )
    best_in_table = table.max(axis=1).groupby(level=1).max()
    linear_best = table.loc["linear"][["x-learner", "dr-learner"]].max(axis=1)
    holds = all(
        linear_best[scenario] >= best_in_table[scenario] for scenario in MEASURABLE
    )
    return [
        (
            r"highest ratios in the table, (\d\.\d+) on the baseline and "
            r"(\d\.\d+) on unbalanced arms",
            [unless(holds, linear_best["baseline"]), linear_best["unbalanced_arms"]],
        ),
    ]


def check_base_models(readme: str, results_dir: Path = RESULTS) -> tuple[list[str], int]:
    """Compare every number in RESULTS.md's base-model section with the results."""
    text = section(readme, HEADING)
    if not text:
        return [f"RESULTS.md has no '{HEADING}' section"], 0
    loaded = load(results_dir)
    splits = hillstrom.load(results_dir)
    for failed in (loaded, splits):
        if isinstance(failed, str):
            return [failed], 0
    results, comparisons = loaded

    pooled = summaries(results)
    ratios = {base: frame["qini_vs_oracle"] for base, frame in pooled.items()}
    pehe = {base: frame["pehe"].unstack() for base, frame in pooled.items()}
    claims = [
        *design_claims(comparisons),
        *robust_claims(ratios, comparisons),
        *s_learner_claims(results, ratios, pehe),
        *between_claims(comparisons),
        *linear_claims(ratios),
        *hillstrom.claims(splits),
    ]
    found = tables(text)
    checks = [
        check_ratio_table(found.get(RATIO_TABLE, []), ratios, comparisons),
        check_survival_table(found.get(SURVIVAL_TABLE, []), survivors(comparisons)),
        hillstrom.check_table(found.get(hillstrom.TABLE, []), splits),
        check_prose("base-model", prose_of(text), claims),
    ]
    return [f for failures, _ in checks for f in failures], sum(n for _, n in checks)
