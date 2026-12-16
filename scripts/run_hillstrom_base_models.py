"""Rerun the Hillstrom splits on the other base models.

The companion of run_base_models.py on real data: the same linear and
forest base models, the same 20 train-test splits as run_hillstrom.py, and
everything else unchanged. The boosted-tree results are not rerun: they are
hillstrom_results.csv.

    python scripts/run_hillstrom_base_models.py

As in the main Hillstrom run, the splits reuse the same customers, so the
comparison is how many splits one learner is ahead on, not an interval or a
p-value. Stops unless the installed libraries match requirements-results.txt.
Writes two files to results/:

    hillstrom_base_model_results.csv      one row per base model, split and learner
    hillstrom_base_model_environment.csv  library versions, Python and platform used
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.pinned_environment import (  # noqa: E402
    EnvironmentMismatch,
    environment_record,
    require_pinned_environment,
)
from scripts.run_base_models import BASE_MODEL, BASE_MODELS, builder  # noqa: E402
from scripts.run_hillstrom import (  # noqa: E402
    RESULTS,
    SPLIT_SEEDS,
    evaluate,
    paired_differences,
    summarise,
)
from uplift.data import feature_columns, load_hillstrom  # noqa: E402
from uplift.registry import BASE_MODEL_FITTED  # noqa: E402


def run_base_model(
    name: str, frame: pd.DataFrame, seeds: tuple[int, ...] = SPLIT_SEEDS
) -> pd.DataFrame:
    """Every split of the main Hillstrom run, on one base model."""
    build = builder(BASE_MODELS[name])
    columns = feature_columns(frame)
    rows: list[dict] = []
    for seed in seeds:
        rows.extend(evaluate(frame, columns, seed, build, BASE_MODEL_FITTED))
        print(f"  {name} split seed={seed} done", flush=True)
    return pd.DataFrame(rows).assign(**{BASE_MODEL: name})


def main(seeds: tuple[int, ...] = SPLIT_SEEDS) -> pd.DataFrame:
    require_pinned_environment()
    frame = load_hillstrom()
    results = pd.concat([run_base_model(name, frame, seeds) for name in BASE_MODELS])

    RESULTS.mkdir(exist_ok=True)
    results.to_csv(RESULTS / "hillstrom_base_model_results.csv", index=False)
    environment_record().to_csv(
        RESULTS / "hillstrom_base_model_environment.csv", index=False
    )

    for name, split_rows in results.groupby(BASE_MODEL, sort=False):
        split_rows = split_rows.drop(columns=BASE_MODEL)
        print(f"\n{name}, across {len(seeds)} splits:\n")
        print(summarise(split_rows).round(2).to_string())
        print("\nPaired differences in Qini area:\n")
        print(paired_differences(split_rows).round(2).to_string())
    return results


if __name__ == "__main__":
    try:
        main()
    except EnvironmentMismatch as mismatch:
        raise SystemExit(str(mismatch)) from None
