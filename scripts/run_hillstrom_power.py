"""Measure what Hillstrom experiments smaller than the real one could detect.

The synthetic power analysis can draw any population size. Hillstrom has
42,693 customers in the two arms used, so this can only go down: each seed
draws a subsample without replacement, then splits and scores it exactly as
scripts/run_hillstrom.py does. At the full size there is nothing to draw,
so those rows reproduce that script's rows exactly.

    python scripts/run_hillstrom_power.py

The subsamples share customers: two draws of 20,000 overlap by about half,
and at the full size only the split differs. So their spread understates
how much two genuinely separate experiments of that size would differ, and
increasingly so as the size nears the full sample. Every detectability
judgement here is therefore optimistic, and no interval or p-value is
reported, as with the Hillstrom splits. At 5,000 the overlap is about an
eighth and the draws are close to independent.

Gaps, units and the 80% power criterion are as in scripts/run_power.py.
Stops unless the installed libraries match requirements-results.txt.
Writes three files to results/:

    hillstrom_power_results.csv      one row per size, seed and learner
    hillstrom_power_summary.csv      per size and gap: mean, spread, verdict
    hillstrom_power_environment.csv  library versions, Python and platform
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.pinned_environment import (  # noqa: E402
    EnvironmentMismatch,
    environment_record,
    require_pinned_environment,
)
from scripts.run_hillstrom import RESULTS, SPLIT_SEEDS, evaluate  # noqa: E402
from scripts.run_power import PER_CUSTOMERS, summarise_power  # noqa: E402
from uplift.data import feature_columns, load_hillstrom  # noqa: E402

SUBSAMPLE_SIZES = (5_000, 10_000, 20_000)
DATASET = "hillstrom"
# The subsamples overlap, so these would present dependent draws as
# independent ones. Dropped, as the main Hillstrom script reports none.
NOT_INDEPENDENT = ["ci95_half_width", "p_value"]


def subsample(frame: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    """``n`` customers drawn without replacement, or the frame itself at full size."""
    if n >= len(frame):
        return frame
    return frame.sample(n=n, random_state=seed)


def run_size(
    frame: pd.DataFrame, columns: list[str], n: int, seeds: tuple[int, ...]
) -> pd.DataFrame:
    """Every learner on a subsample of ``n`` customers, once per seed."""
    started = time.perf_counter()
    rows: list[dict] = []
    for seed in seeds:
        rows.extend(evaluate(subsample(frame, n, seed), columns, seed))
    print(f"  n={n:,} done in {time.perf_counter() - started:.0f}s", flush=True)
    return pd.DataFrame(rows).assign(n=n)


def summarise(results: pd.DataFrame) -> pd.DataFrame:
    """Per size and gap, without the statistics that assume independent draws."""
    summary = summarise_power(results.assign(scenario=DATASET))
    return summary.drop(columns=NOT_INDEPENDENT).droplevel("scenario")


def main(seeds: tuple[int, ...] = SPLIT_SEEDS) -> pd.DataFrame:
    require_pinned_environment()
    frame = load_hillstrom()
    columns = feature_columns(frame)
    sizes = (*SUBSAMPLE_SIZES, len(frame))
    results = pd.concat(
        [run_size(frame, columns, n, seeds) for n in sizes], ignore_index=True
    )
    RESULTS.mkdir(exist_ok=True)
    results.to_csv(RESULTS / "hillstrom_power_results.csv", index=False)
    summary = summarise(results)
    summary.to_csv(RESULTS / "hillstrom_power_summary.csv")
    environment_record().to_csv(
        RESULTS / "hillstrom_power_environment.csv", index=False
    )

    shown = ["mean_difference", "sd_per_experiment", "effect_to_noise", "required_n"]
    print(f"\nQini area per {PER_CUSTOMERS:,} test customers, {len(seeds)} draws:\n")
    print(summary[shown].round(2).to_string())
    return summary


if __name__ == "__main__":
    try:
        main()
    except EnvironmentMismatch as mismatch:
        raise SystemExit(str(mismatch)) from None
