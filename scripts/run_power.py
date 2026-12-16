"""Measure how many customers one experiment needs to tell rankings apart.

The synthetic benchmark runs at one population size, where the small-effect
scenario is a null. This reruns the baseline and small-effect scenarios at
several sizes, so "a null at 20,000" becomes "detectable from about N".

    python scripts/run_power.py

The question is what one experiment of a given size can detect, not what
20 pooled experiments can. So the headline uses the spread of a gap across
seeds, each seed being one independent experiment, rather than the 20-seed
interval, which shrinks with the number of seeds as well as with size. A gap
counts as detectable at a size when a two-sided 5% test in one experiment
would find it with 80% probability: its mean must sit at least 2.8
per-experiment standard deviations from zero. The 20-seed interval is kept
alongside for comparison with results/synthetic_comparisons.csv.

Qini area counts incremental conversions on the test set, so it grows with
size. Every area here is divided by the number of test customers and given
per 1,000 of them, which makes sizes comparable and makes the spread shrink
as one over the square root of size.

The seeds and code match scripts/run_synthetic.py, so the rows at 20,000
reproduce that script's rows for these two scenarios exactly. Stops unless
the installed libraries match requirements-results.txt. Writes three files
to results/:

    power_results.csv       one row per size, scenario, seed and learner
    power_summary.csv       per size, scenario and gap: its mean, spread,
                            whether it is detectable and the size it needs
    power_environment.csv   library versions, Python and platform used
"""

from __future__ import annotations

import sys
import time
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.pinned_environment import (  # noqa: E402
    EnvironmentMismatch,
    environment_record,
    require_pinned_environment,
)
from scripts.run_synthetic import (  # noqa: E402
    ORACLE,
    RESULTS,
    SCENARIOS,
    SEEDS,
    SIGNIFICANCE,
    TRAIN_FRACTION,
    evaluate,
    paired_interval,
)
from uplift.registry import FITTED, LEARNERS  # noqa: E402
from uplift.trees import UpliftForest  # noqa: E402

SIZES = (5_000, 20_000, 80_000, 320_000, 1_280_000)
POWER_SCENARIOS = ("baseline", "small_effect")
PER_CUSTOMERS = 1_000
POWER = 0.80
# A two-sided test at SIGNIFICANCE finds a gap with probability POWER when
# the gap is this many standard deviations from zero: 1.96 + 0.84.
REQUIRED_RATIO = stats.norm.ppf(1 - SIGNIFICANCE / 2) + stats.norm.ppf(POWER)
RANDOM = "random"
# The uplift forest is left out: 100 fits at each size, up to 1.28 million,
# would add about 93 minutes on the machine that produced the results and
# hours on CI runners (docs/DECISIONS.md, 2026-12-16).
LEFT_OUT = {UpliftForest.name}
STUDIED = {name: cls for name, cls in FITTED.items() if name not in LEFT_OUT}


def held_out_size(n: int) -> int:
    """Size of the test set ``evaluate`` scores on, for a population of ``n``."""
    return n - round(TRAIN_FRACTION * n)


def per_thousand(area: pd.Series, n: int) -> pd.Series:
    """Qini area per 1,000 test customers, so sizes can be compared."""
    return area * PER_CUSTOMERS / held_out_size(n)


def run_size(n: int, seeds: tuple[int, ...]) -> pd.DataFrame:
    """Every learner on every power scenario and seed at one population size."""
    rows: list[dict] = []
    for scenario in POWER_SCENARIOS:
        started = time.perf_counter()
        for seed in seeds:
            rows.extend(
                evaluate(scenario, SCENARIOS[scenario], n, seed, learners=STUDIED)
            )
        elapsed = time.perf_counter() - started
        print(f"  n={n:,} {scenario} done in {elapsed:.0f}s", flush=True)
    return pd.DataFrame(rows).assign(n=n)


def gaps(by_seed: pd.DataFrame) -> dict[str, pd.Series]:
    """Per-seed gaps to measure: each ranking against random, then each pair.

    A ranking's Qini area is already its gain over random targeting. Pairs
    read "later minus earlier", as in the synthetic comparisons. The
    control-only diagnostic is left out, as it is there. The oracle is
    included where there is one, which real data never has.
    """
    learners = [name for name in LEARNERS if name in by_seed.columns]
    rankings = [*learners, ORACLE] if ORACLE in by_seed.columns else learners
    found = {f"{name} minus {RANDOM}": by_seed[name] for name in rankings}
    for earlier, later in combinations(learners, 2):
        found[f"{later} minus {earlier}"] = by_seed[later] - by_seed[earlier]
    return found


def effect_to_noise(mean: float, spread: float) -> float:
    """How many per-experiment standard deviations the mean gap is from zero."""
    if spread == 0:
        return np.inf if mean != 0 else np.nan
    return abs(mean) / spread


def required_size(n: int, ratio: float) -> float:
    """Population at which the gap would reach REQUIRED_RATIO.

    Assumes the spread per customer shrinks as one over the square root of
    size and the mean gap per customer stays where it was at ``n``. The
    second is only approximate, since every learner improves with more
    training data, so this is a projection and is labelled as one.
    """
    if ratio == 0:
        return np.inf
    return n * (REQUIRED_RATIO / ratio) ** 2


def power_row(gap: pd.Series, n: int) -> dict:
    """What one experiment of size ``n`` can say about one gap."""
    interval = paired_interval(gap)
    spread = gap.std()
    ratio = effect_to_noise(interval["mean_difference"], spread)
    return {
        **interval,
        "sd_per_experiment": spread,
        "effect_to_noise": ratio,
        "detectable": bool(ratio >= REQUIRED_RATIO),
        "required_n": required_size(n, ratio),
    }


def summarise_power(results: pd.DataFrame) -> pd.DataFrame:
    """One row per size, scenario and gap, in Qini area per 1,000 test customers."""
    rows = []
    for (n, scenario), frame in results.groupby(["n", "scenario"], sort=False):
        areas = per_thousand(frame["qini_auc"], n)
        by_seed = frame.assign(qini_auc=areas).pivot(
            index="seed", columns="learner", values="qini_auc"
        )
        for label, gap in gaps(by_seed).items():
            rows.append({"n": n, "scenario": scenario, "gap": label, **power_row(gap, n)})
    return pd.DataFrame(rows).set_index(["scenario", "gap", "n"]).sort_index()


def main(sizes: tuple[int, ...] = SIZES, seeds: tuple[int, ...] = SEEDS) -> pd.DataFrame:
    require_pinned_environment()
    results = pd.concat([run_size(n, seeds) for n in sizes], ignore_index=True)
    RESULTS.mkdir(exist_ok=True)
    results.to_csv(RESULTS / "power_results.csv", index=False)
    summary = summarise_power(results)
    summary.to_csv(RESULTS / "power_summary.csv")
    environment_record().to_csv(RESULTS / "power_environment.csv", index=False)

    shown = ["mean_difference", "sd_per_experiment", "effect_to_noise", "required_n"]
    print(f"\nQini area per {PER_CUSTOMERS:,} test customers, {len(seeds)} seeds:\n")
    print(summary[shown].round(2).to_string())
    return summary


if __name__ == "__main__":
    np.seterr(all="ignore")
    try:
        main()
    except EnvironmentMismatch as mismatch:
        raise SystemExit(str(mismatch)) from None
