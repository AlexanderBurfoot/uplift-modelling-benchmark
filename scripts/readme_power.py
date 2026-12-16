"""Check the README's sample-size section against the power summaries.

Each table cell is the smallest size from which a gap is detectable at
every larger size run, recomputed from results/power_summary.csv and
results/hillstrom_power_summary.csv. Both summaries must still match the
per-seed files they were built from, and every prose number is matched by
a claim, as in the other sections.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import NamedTuple

import numpy as np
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
from scripts.run_hillstrom_power import SUBSAMPLE_SIZES
from scripts.run_hillstrom_power import summarise as summarise_hillstrom
from scripts.run_power import (
    PER_CUSTOMERS,
    POWER,
    REQUIRED_RATIO,
    SIZES,
    summarise_power,
)
from scripts.run_synthetic import POPULATION, SCENARIOS, SIGNIFICANCE
from uplift.trees import UpliftForest

HEADING = "## How large an experiment needs to be"
TABLE = "Baseline (5pp)"
NEVER = "not by"
HILLSTROM = "hillstrom"
COLUMNS = ["baseline", "small_effect", HILLSTROM]
FOREST = UpliftForest.name
LEARNER_NAMES = {
    "S-learner": "s-learner",
    "T-learner": "t-learner",
    "X-learner": "x-learner",
    "DR-learner": "dr-learner",
    "Uplift forest": FOREST,
}
# Pairs of meta-learners, run on both datasets. The uplift forest is left
# out of the synthetic power run (docs/DECISIONS.md, 2026-12-16), so its
# pairs are rows with a Hillstrom size only.
PAIRS = [
    ("S-learner", "T-learner", "t-learner minus s-learner"),
    ("S-learner", "X-learner", "x-learner minus s-learner"),
    ("T-learner", "X-learner", "x-learner minus t-learner"),
    ("S-learner", "DR-learner", "dr-learner minus s-learner"),
    ("T-learner", "DR-learner", "dr-learner minus t-learner"),
    ("X-learner", "DR-learner", "dr-learner minus x-learner"),
]
FOREST_PAIRS = [
    (label, "the uplift forest", f"{FOREST} minus {name}")
    for label, name in LEARNER_NAMES.items()
    if name != FOREST
]
FILES = {
    "power_results.csv": "power_summary.csv",
    "hillstrom_power_results.csv": "hillstrom_power_summary.csv",
}


def table_rows() -> dict[str, tuple[str, bool]]:
    """README row label -> (gap in the summaries, whether the row says "beats")."""
    rows = {
        "Ranking on the true effect beats random": ("oracle minus random", True),
        "Response model beats random": ("response minus random", True),
    }
    for label, name in LEARNER_NAMES.items():
        rows[f"{label} beats random"] = (f"{name} minus random", True)
    for label, name in LEARNER_NAMES.items():
        rows[f"{label} beats the response model"] = (f"{name} minus response", True)
    for first, second, gap in [*PAIRS, *FOREST_PAIRS]:
        rows[f"{first} against {second}"] = (gap, False)
    return rows


def detectable_from(gap: pd.DataFrame) -> float | None:
    """Smallest size from which the gap is detectable at every larger size run.

    None when it is not detectable at the largest size. The grid is noisy,
    so a size that passes but is followed by one that fails does not count.
    """
    found = None
    for n, detectable in gap["detectable"].sort_index(ascending=False).items():
        if not detectable:
            break
        found = n
    return found


def gap_frame(summaries: dict[str, pd.DataFrame], column: str, gap: str):
    """One gap's rows for one table column, or None where it does not exist."""
    summary = summaries[column]
    if gap not in summary.index.get_level_values("gap"):
        return None
    return summary.xs(gap, level="gap")


def check_cell(where: str, cell: str, gap: pd.DataFrame | None, beats: bool) -> list[str]:
    """One table cell against the gap it names."""
    if gap is None:
        return compare_cell(where, cell, [math.nan])
    first = detectable_from(gap)
    if first is None:
        if not cell.startswith(NEVER):
            return [f"{where}: README gives a size, results never reach one"]
        return compare_cell(where, cell, [gap.index.max()])
    if cell.startswith(NEVER):
        return [f"{where}: README says {cell}, results detect it from {first:,.0f}"]
    failures = compare_cell(where, cell, [first])
    if beats and (gap.loc[gap.index >= first, "mean_difference"] <= 0).any():
        failures.append(f"{where}: README says 'beats', but the gap is not positive")
    return failures


def check_table(
    rows: list[list[str]], summaries: dict[str, pd.DataFrame]
) -> tuple[list[str], int]:
    """Every cell of the sample-size table against the summaries."""
    expected = table_rows()
    failures, checked, seen = [], 0, set()
    for cells in rows:
        if cells[0] not in expected or len(cells) != len(COLUMNS) + 1:
            failures.append(f"sample-size row not recognised: {cells[0]}")
            continue
        seen.add(cells[0])
        gap, beats = expected[cells[0]]
        for column, cell in zip(COLUMNS, cells[1:], strict=True):
            where = f"sample size {gap}/{column}"
            failures += check_cell(where, cell, gap_frame(summaries, column, gap), beats)
            checked += 1
    missing = set(expected) - seen
    if missing:
        failures.append(f"README sample-size table is missing rows: {sorted(missing)}")
    return failures, checked


def first_size(summaries: dict[str, pd.DataFrame], column: str, gap: str) -> float:
    """Where a gap becomes detectable, NaN if never, so a claim on it fails."""
    found = detectable_from(gap_frame(summaries, column, gap))
    return math.nan if found is None else found


def design_claims(seeds: int, full_sample: int) -> list[Claim]:
    """Prose numbers fixed by how the power runs are set up."""
    return [
        (r"small-effect row above is a null at (\d[\d,]*) people", [POPULATION]),
        (
            r"at (\d[\d,]*), (\d[\d,]*), (\d[\d,]*), (\d[\d,]*) and (\d[\d,]*) "
            r"people, (\d+) seeds each",
            [*SIZES, seeds],
        ),
        (
            r"subsamples of (\d[\d,]*), (\d[\d,]*) and (\d[\d,]*) customers beside "
            r"the full (\d[\d,]*)",
            [*SUBSAMPLE_SIZES, full_sample],
        ),
        (
            r"with (\d+)% power in a two-sided (\d+)% test",
            [POWER * PERCENT, SIGNIFICANCE * PERCENT],
        ),
        (r"at least (\d\.\d) of its per-experiment", [REQUIRED_RATIO]),
        (r"per (\d[\d,]*) test customers so that sizes compare", [PER_CUSTOMERS]),
    ]


def scaling_claims(summaries: dict[str, pd.DataFrame]) -> list[Claim]:
    """The paragraph on how the needed size grows as the effect shrinks."""
    large = SCENARIOS["baseline"]["effect_size"]
    small = SCENARIOS["small_effect"]["effect_size"]
    theory = (large / small) ** 2

    def growth(gap: str) -> float:
        return first_size(summaries, "small_effect", gap) / first_size(
            summaries, "baseline", gap
        )

    return [
        (
            r"A (\d)pp effect needs roughly (\d+) times the sample of a (\d)pp one",
            [small * PERCENT, theory, large * PERCENT],
        ),
        (r"a fifth of the effect needs (\d+) times the people", [theory]),
        (
            r"bracket that: (\d+) times for ranking on the true effect, (\d+) times "
            r"for the X-learner",
            [growth("oracle minus random"), growth("x-learner minus random")],
        ),
    ]


META_LEARNERS = [name for name in LEARNER_NAMES.values() if name != FOREST]
# The meta-learners the campaign paragraphs name as beating random from the
# smallest size; the T-learner, left out, must need more.
EARLY_AGAINST_RANDOM = ["s-learner", "x-learner", "dr-learner"]


class CampaignSizes(NamedTuple):
    """Baseline sizes quoted where the README restates the table for a campaign.

    Each is NaN where the wording around it stops holding, so its claim fails.
    """

    early: float  # the S-, X- and DR-learners beat random, the T-learner later
    over_response: float  # every meta-learner beats the response model
    first_pair: float  # the first pair of meta-learners told apart
    unresolved: float  # the largest size run, while a pair stays unresolved


def campaign_sizes(summaries: dict[str, pd.DataFrame]) -> CampaignSizes:
    """The baseline sizes behind each campaign question, as the prose words them."""

    def first(gap: str) -> float:
        return first_size(summaries, "baseline", gap)

    early = float(
        np.max([first(f"{name} minus random") for name in EARLY_AGAINST_RANDOM])
    )
    t_later = not first("t-learner minus random") <= early
    pairs = [first(gap) for _, _, gap in PAIRS]
    separated = [size for size in pairs if not math.isnan(size)]
    return CampaignSizes(
        early=unless(t_later, early),
        over_response=float(
            np.max([first(f"{name} minus response") for name in META_LEARNERS])
        ),
        first_pair=min(separated, default=math.nan),
        unresolved=unless(len(separated) < len(pairs), max(SIZES)),
    )


def campaign_claims(summaries: dict[str, pd.DataFrame]) -> list[Claim]:
    """The paragraph that reads the table as questions a test campaign answers."""
    sizes = campaign_sizes(summaries)
    large = SCENARIOS["baseline"]["effect_size"]
    small = SCENARIOS["small_effect"]["effect_size"]
    return [
        (
            r"lifting conversion by about (\d) points, a test of (\d[\d,]*) "
            r"customers answers the first",
            [large * PERCENT, sizes.early],
        ),
        (r"the second needs (\d[\d,]*) for every meta-learner", [sizes.over_response]),
        (r"the third needs (\d[\d,]*) for the first pair", [sizes.first_pair]),
        (r"others stay unresolved at (\d[\d,]*)", [sizes.unresolved]),
        (
            r"lifting conversion by (\d) point needs roughly (\d+) times",
            [small * PERCENT, (large / small) ** 2],
        ),
    ]


# The size at which the prose quotes the X-learner's lead over the T-learner
# before it shrinks; the largest size run is the other end.
GAP_QUOTED_AT = 80_000
# The rankings the prose names as the first to beat random on Hillstrom.
FIRST_TO_BEAT_RANDOM = {"s-learner minus random", f"{FOREST} minus random"}


def learner_gap_claims(summaries: dict[str, pd.DataFrame], seeds: int) -> list[Claim]:
    """The paragraph on telling learners apart, on the synthetic baseline."""
    baseline = summaries["baseline"]
    largest = max(SIZES)
    firsts = [first_size(summaries, "baseline", gap) for _, _, gap in PAIRS]
    separated = [first for first in firsts if not math.isnan(first)]
    s_and_t_never = math.isnan(first_size(summaries, "baseline", PAIRS[0][2]))
    x_over_t = baseline.xs("x-learner minus t-learner", level="gap")["mean_difference"]
    return [
        (
            r"At (\d)pp the first pair of uplift learners to separate does so at "
            r"(\d[\d,]*)",
            [SCENARIOS["baseline"]["effect_size"] * PERCENT, min(separated)],
        ),
        (r"never told apart up to (\d[\d,]*)", [unless(s_and_t_never, largest)]),
        (
            r"ahead of the T-learner by (\d\.\d) per (\d[\d,]*) test customers at "
            r"(\d[\d,]*) and by (\d\.\d) at (\d[\d,]*)",
            [
                x_over_t[GAP_QUOTED_AT],
                PER_CUSTOMERS,
                GAP_QUOTED_AT,
                x_over_t[largest],
                largest,
            ],
        ),
        (r"including the (\d+)-seed interval", [seeds]),
    ]


def detected_against_random(summary: pd.DataFrame, n: int) -> set[str]:
    """The rankings that beat random detectably at size ``n``."""
    at_n = summary.xs(n, level="n")
    against_random = at_n[at_n.index.str.endswith("minus random")]
    return set(against_random.index[against_random["detectable"]])


def detected_by_size(summary: pd.DataFrame) -> dict[int, set[str]]:
    """The rankings that beat random detectably, at each size run."""
    sizes = sorted(summary.index.get_level_values("n").unique())
    return {n: detected_against_random(summary, n) for n in sizes}


def largest_size_beating_nothing(summary: pd.DataFrame) -> int:
    """The largest size at which no ranking beats random detectably."""
    detected = detected_by_size(summary)
    return max(n for n, found in detected.items() if not found)


def hillstrom_claims(summaries: dict[str, pd.DataFrame], effect: float) -> list[Claim]:
    """The Hillstrom paragraph: where detection starts and why it is optimistic."""
    hillstrom = summaries[HILLSTROM]
    detected = detected_by_size(hillstrom)
    sizes = sorted(detected)
    none_yet = largest_size_beating_nothing(hillstrom)
    first = min(n for n in sizes if detected[n])
    full = max(sizes)
    uplift = {f"{name} minus random" for name in LEARNER_NAMES.values()}
    return [
        (r"no learner beats random at (\d[\d,]*) customers", [none_yet]),
        (
            r"At (\d[\d,]*) only the S-learner and the uplift forest do",
            [unless(detected[first] == FIRST_TO_BEAT_RANDOM, first)],
        ),
        (
            r"at the full (\d[\d,]*) every uplift",
            [unless(uplift <= detected[full], full)],
        ),
        (r"about half of them at (\d[\d,]*)", [max(SUBSAMPLE_SIZES)]),
        (r"At (\d[\d,]*) the overlap is about an eighth", [min(SUBSAMPLE_SIZES)]),
        (
            r"average effect of (\d\.\d) points, close to the (\d)pp baseline",
            [effect * PERCENT, SCENARIOS["baseline"]["effect_size"] * PERCENT],
        ),
    ]


def same_start_failures(summaries: dict[str, pd.DataFrame]) -> list[str]:
    """The prose says the S-learner beats random from the same size on both."""
    gap = "s-learner minus random"
    synthetic = first_size(summaries, "baseline", gap)
    real = first_size(summaries, HILLSTROM, gap)
    if synthetic == real:
        return []
    return [f"sample size: S-learner starts at {synthetic:,.0f} and {real:,.0f}"]


def load(results_dir: Path) -> tuple[dict[str, pd.DataFrame], pd.DataFrame] | str:
    """Summaries keyed by table column, and the synthetic per-seed results."""
    needed = [name for pair in FILES.items() for name in pair]
    missing = [name for name in needed if not (results_dir / name).exists()]
    if missing:
        return f"{missing} missing; run scripts/run_power.py and run_hillstrom_power.py"
    synthetic = pd.read_csv(results_dir / "power_results.csv")
    stored = pd.read_csv(results_dir / FILES["power_results.csv"], index_col=[0, 1, 2])
    real = pd.read_csv(results_dir / "hillstrom_power_results.csv")
    stored_real = pd.read_csv(
        results_dir / FILES["hillstrom_power_results.csv"], index_col=[0, 1]
    )
    for name, recomputed, kept in [
        ("power_summary.csv", summarise_power(synthetic), stored),
        ("hillstrom_power_summary.csv", summarise_hillstrom(real), stored_real),
    ]:
        if not frames_match(recomputed, kept):
            return f"{name} is stale; rerun the script that writes it"
    summaries = {column: stored.xs(column, level="scenario") for column in COLUMNS[:2]}
    summaries[HILLSTROM] = stored_real
    return summaries, synthetic


def check_power(readme: str, results_dir: Path = RESULTS) -> tuple[list[str], int]:
    """Compare every number in the README's sample-size section with the results."""
    text = section(readme, HEADING)
    if not text:
        return [f"README has no '{HEADING}' section"], 0
    loaded = load(results_dir)
    if isinstance(loaded, str):
        return [loaded], 0
    summaries, synthetic = loaded
    seeds = synthetic["seed"].nunique()
    full_sample = summaries[HILLSTROM].index.get_level_values("n").max()
    effect = pd.read_csv(results_dir / "hillstrom_ate.csv")["effect"].iloc[0]
    claims = [
        *design_claims(seeds, full_sample),
        *campaign_claims(summaries),
        *scaling_claims(summaries),
        *learner_gap_claims(summaries, seeds),
        *hillstrom_claims(summaries, effect),
    ]
    checks = [
        check_table(tables(text).get(TABLE, []), summaries),
        check_prose("sample-size", prose_of(text), claims),
        (same_start_failures(summaries), 0),
    ]
    return [f for failures, _ in checks for f in failures], sum(n for _, n in checks)
