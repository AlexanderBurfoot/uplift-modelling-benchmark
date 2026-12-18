"""Measure what Criteo experiments of each size can detect, from separate users.

The synthetic sample-size run draws fresh populations, so its experiments
are independent but not real. The Hillstrom one is real but cannot be
independent: 42,693 customers only stretch to overlapping draws. Criteo's
14 million users are enough for both. At each size the users are shuffled
once and cut into blocks, so no user appears in two draws of one size, and
each draw is a separate test campaign of that size. Each is split and
scored exactly as scripts/run_criteo.py scores its draw.

    python scripts/run_criteo_power.py

The sizes are the synthetic ones, so the two compare directly; Criteo's
average effect on visits, about 1 point, matches the small-effect
scenario. Twenty draws of 1,280,000 would need more users than Criteo has,
so that size has as many as fit, ten. Because the draws are independent,
the 95% interval and p-value are kept, unlike on Hillstrom.

Gaps, units and the 80% power criterion are as in scripts/run_power.py.
Stops unless the installed libraries match requirements-results.txt.
Writes three files to results/:

    criteo_power_results.csv      one row per size, draw and learner
    criteo_power_summary.csv      per size and gap: mean, spread, verdict
    criteo_power_environment.csv  library versions, Python and platform
"""

from __future__ import annotations

import sys
import time
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.pinned_environment import (  # noqa: E402
    EnvironmentMismatch,
    environment_record,
    require_pinned_environment,
)
from scripts.run_hillstrom import RESULTS, SPLIT_SEEDS, evaluate  # noqa: E402
from scripts.run_power import PER_CUSTOMERS, SIZES, summarise_power  # noqa: E402
from uplift.criteo import FEATURES, load_criteo  # noqa: E402

DATASET = "criteo"
# Seeds the shuffle at each size; combined with the size, so the draws at
# one size are unrelated to those at another.
DRAW_SEED = 0


def draw_count(population: int, n: int, wanted: int) -> int:
    """How many separate draws of ``n`` fit in ``population``, up to ``wanted``."""
    return min(wanted, population // n)


def separate_draws(frame: pd.DataFrame, n: int, wanted: int) -> Iterator[pd.DataFrame]:
    """Draws of ``n`` users, no user in more than one, as many as fit up to ``wanted``.

    Yielded one at a time so only one draw is held beside the full frame.
    """
    order = np.random.default_rng([DRAW_SEED, n]).permutation(len(frame))
    for draw in range(draw_count(len(frame), n, wanted)):
        yield frame.iloc[order[draw * n : (draw + 1) * n]]


def run_size(frame: pd.DataFrame, n: int, seeds: tuple[int, ...]) -> pd.DataFrame:
    """Every learner on each separate draw of ``n`` users.

    The draw's position doubles as its split seed, as on Hillstrom.
    """
    started = time.perf_counter()
    rows: list[dict] = []
    for seed, draw in zip(seeds, separate_draws(frame, n, len(seeds)), strict=False):
        rows.extend(evaluate(draw, list(FEATURES), seed))
    elapsed = time.perf_counter() - started
    print(f"  n={n:,} done in {elapsed:.0f}s", flush=True)
    return pd.DataFrame(rows).drop(columns="profit_at_depth").assign(n=n)


def summarise(results: pd.DataFrame) -> pd.DataFrame:
    """Per size and gap, with the interval kept: the draws are independent."""
    summary = summarise_power(results.assign(scenario=DATASET))
    return summary.droplevel("scenario")


def main(sizes: tuple[int, ...] = SIZES, seeds: tuple[int, ...] = SPLIT_SEEDS):
    require_pinned_environment()
    frame = load_criteo()
    results = pd.concat([run_size(frame, n, seeds) for n in sizes], ignore_index=True)
    RESULTS.mkdir(exist_ok=True)
    results.to_csv(RESULTS / "criteo_power_results.csv", index=False)
    summary = summarise(results)
    summary.to_csv(RESULTS / "criteo_power_summary.csv")
    environment_record().to_csv(RESULTS / "criteo_power_environment.csv", index=False)

    shown = ["mean_difference", "sd_per_experiment", "effect_to_noise", "p_value"]
    print(f"\nQini area per {PER_CUSTOMERS:,} test users:\n")
    print(summary[shown].round(3).to_string())
    return summary


if __name__ == "__main__":
    np.seterr(all="ignore")
    try:
        main()
    except EnvironmentMismatch as mismatch:
        raise SystemExit(str(mismatch)) from None
