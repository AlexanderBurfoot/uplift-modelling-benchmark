"""Check docs/RESULTS.md's sample-size section against the power summaries.

Each table cell is the smallest size from which a gap is detectable at
every larger size run, recomputed from results/power_summary.csv,
results/hillstrom_power_summary.csv and results/criteo_power_summary.csv.
Each summary must still match the per-seed file it was built from, and
every prose number is matched by a claim, as in the other sections.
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
from scripts.run_criteo_power import summarise as summarise_criteo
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
CRITEO = "criteo"
COLUMNS = ["baseline", "small_effect", HILLSTROM, CRITEO]
MILLION = 1_000_000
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
# Per-seed results -> (the summary built from them, how it is built, how many
# index columns it has: the synthetic one is also indexed by scenario).
FILES = {
    "power_results.csv": ("power_summary.csv", summarise_power, 3),
    "hillstrom_power_results.csv": (
        "hillstrom_power_summary.csv",
        summarise_hillstrom,
        2,
    ),
    "criteo_power_results.csv": ("criteo_power_summary.csv", summarise_criteo, 2),
}


def table_rows() -> dict[str, tuple[str, bool]]:
    """RESULTS.md row label -> (gap in the summaries, whether the row says "beats")."""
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
            return [f"{where}: RESULTS.md gives a size, results never reach one"]
        return compare_cell(where, cell, [gap.index.max()])
    if cell.startswith(NEVER):
        return [f"{where}: RESULTS.md says {cell}, results detect it from {first:,.0f}"]
    failures = compare_cell(where, cell, [first])
    if beats and (gap.loc[gap.index >= first, "mean_difference"] <= 0).any():
        failures.append(f"{where}: RESULTS.md says 'beats', but the gap is not positive")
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
        failures.append(
            f"RESULTS.md sample-size table is missing rows: {sorted(missing)}"
        )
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
    """Baseline sizes quoted where RESULTS.md restates the table for a campaign.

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


class CriteoVerdicts(NamedTuple):
    """What separate Criteo tests detect, as the prose words it.

    Each is NaN where the wording stops holding, so its claim fails.
    """

    beats_random: float  # the one size from which every ranking beats random
    nothing_further: float  # the largest size, while no other gap is detected


def criteo_verdicts(summaries: dict[str, pd.DataFrame]) -> CriteoVerdicts:
    rankings = ["response", *LEARNER_NAMES.values()]
    against_random = [f"{name} minus random" for name in rankings]
    firsts = {first_size(summaries, CRITEO, gap) for gap in against_random}
    first = firsts.pop() if len(firsts) == 1 else math.nan
    summary = summaries[CRITEO]
    gaps = summary.index.get_level_values("gap")
    sizes = summary.index.get_level_values("n")
    # "No model beat random below" it: nothing detected at a smaller size.
    earlier = summary.loc[gaps.isin(against_random) & (sizes < first), "detectable"]
    beyond_random = ~gaps.str.endswith(" minus random")
    return CriteoVerdicts(
        beats_random=unless(not earlier.any(), first),
        nothing_further=unless(
            not summary.loc[beyond_random, "detectable"].any(), max(SIZES)
        ),
    )


def criteo_claims(
    summaries: dict[str, pd.DataFrame], draws: pd.Series, ate: pd.Series
) -> list[Claim]:
    """The Criteo sentence in the design paragraph, and the Criteo paragraph."""
    largest = max(SIZES)
    small = SCENARIOS["small_effect"]["effect_size"]
    usual = set(draws.drop(largest))
    verdicts = criteo_verdicts(summaries)
    like_synthetic = {
        first_size(summaries, "small_effect", f"{name} minus random")
        for name in ("x-learner", "dr-learner")
    } == {verdicts.beats_random}
    return [
        (
            r"draws separate Criteo tests at the five synthetic sizes, (\d+) at "
            r"each but (\d+) at (\d[\d,]*)",
            [unless(len(usual) == 1, max(usual)), draws[largest], largest],
        ),
        (r"match the (\d)pp column", [small * PERCENT]),
        (r"lifted visits by (\d\.\d) point", [ate["effect"] * PERCENT]),
        (r"its (\d+) million users", [ate["customers"] / MILLION]),
        (
            r"beats random from (\d[\d,]*) users, the response model included, the "
            r"size at which the synthetic X- and DR-learners do",
            [unless(like_synthetic, verdicts.beats_random)],
        ),
        (r"at any size up to (\d[\d,]*)\.", [verdicts.nothing_further]),
        (r"rests on (\d+) tests rather than (\d+)", [draws[largest], max(usual)]),
    ]


def same_start_failures(summaries: dict[str, pd.DataFrame]) -> list[str]:
    """The prose says the S-learner beats random from the same size on both."""
    gap = "s-learner minus random"
    synthetic = first_size(summaries, "baseline", gap)
    real = first_size(summaries, HILLSTROM, gap)
    if synthetic == real:
        return []
    return [f"sample size: S-learner starts at {synthetic:,.0f} and {real:,.0f}"]


class PowerRuns(NamedTuple):
    summaries: dict[str, pd.DataFrame]  # keyed by table column
    synthetic: pd.DataFrame  # the synthetic per-seed results
    criteo_draws: pd.Series  # separate Criteo draws at each size


def load(results_dir: Path) -> PowerRuns | str:
    """Every power summary, checked against the per-seed file it came from."""
    needed = [*FILES, *(summary for summary, _, _ in FILES.values())]
    missing = [name for name in needed if not (results_dir / name).exists()]
    if missing:
        return f"{missing} missing; run the scripts/run_*power.py that write them"
    per_seed, stored = {}, {}
    for results, (summary, summarise, levels) in FILES.items():
        per_seed[results] = pd.read_csv(results_dir / results)
        index = list(range(levels))
        stored[summary] = pd.read_csv(results_dir / summary, index_col=index)
        if not frames_match(summarise(per_seed[results]), stored[summary]):
            return f"{summary} is stale; rerun the script that writes it"
    synthetic = stored["power_summary.csv"]
    summaries = {column: synthetic.xs(column, level="scenario") for column in COLUMNS[:2]}
    summaries[HILLSTROM] = stored["hillstrom_power_summary.csv"]
    summaries[CRITEO] = stored["criteo_power_summary.csv"]
    criteo = per_seed["criteo_power_results.csv"]
    draws = criteo.groupby("n")["seed"].nunique()
    return PowerRuns(summaries, per_seed["power_results.csv"], draws)


def check_power(readme: str, results_dir: Path = RESULTS) -> tuple[list[str], int]:
    """Compare every number in RESULTS.md's sample-size section with the results."""
    text = section(readme, HEADING)
    if not text:
        return [f"RESULTS.md has no '{HEADING}' section"], 0
    loaded = load(results_dir)
    if isinstance(loaded, str):
        return [loaded], 0
    summaries, synthetic, draws = loaded
    seeds = synthetic["seed"].nunique()
    full_sample = summaries[HILLSTROM].index.get_level_values("n").max()
    effect = pd.read_csv(results_dir / "hillstrom_ate.csv")["effect"].iloc[0]
    criteo_ate = pd.read_csv(results_dir / "criteo_ate.csv").iloc[0]
    claims = [
        *design_claims(seeds, full_sample),
        *criteo_claims(summaries, draws, criteo_ate),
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
