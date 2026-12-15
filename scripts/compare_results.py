"""Compare regenerated results with the committed ones, file by file.

Used by .github/workflows/regenerate.yml, which reruns every results
script under requirements-results.txt on Linux, macOS and Windows. A file
reproduces when it has the same columns and rows as the committed one and
every number agrees to a relative 1e-12, the standard the reproduction
tests use. Anything else is a difference, including a file missing from
either side, and the script then exits 1.

Environment records are left out: they hold Python and the platform,
which differ by design, and the README check already holds their
library versions to the lock.

    python scripts/compare_results.py COMMITTED_DIR REGENERATED_DIR

Prints a Markdown table, and appends it to the GitHub Actions job summary
when run there.
"""

from __future__ import annotations

import math
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from pandas.api.types import is_bool_dtype, is_numeric_dtype

RELATIVE_TOLERANCE = 1e-12
ENVIRONMENT_SUFFIX = "_environment.csv"
SUMMARY_VARIABLE = "GITHUB_STEP_SUMMARY"
REPRODUCES = "reproduces"
DIFFERS = "differs"
MISSING = "not regenerated"
UNEXPECTED = "not committed"
USAGE = "usage: compare_results.py COMMITTED_DIR REGENERATED_DIR"


def result_files(directory: Path) -> set[str]:
    """The results tables in a directory, environment records left out."""
    return {
        path.name
        for path in directory.glob("*.csv")
        if not path.name.endswith(ENVIRONMENT_SUFFIX)
    }


def is_number(column: pd.Series) -> bool:
    return is_numeric_dtype(column) and not is_bool_dtype(column)


def column_gaps(committed: pd.Series, regenerated: pd.Series) -> tuple[pd.Series, float]:
    """Which rows of one column differ, and the largest absolute difference.

    NaN matches NaN. Text and true/false columns must match exactly, and a
    mismatch there, like NaN against a number, counts as infinitely large.
    """
    if not (is_number(committed) and is_number(regenerated)):
        differs = committed.astype(str) != regenerated.astype(str)
        return differs, math.inf if differs.any() else 0.0
    old = committed.to_numpy(dtype=float)
    new = regenerated.to_numpy(dtype=float)
    close = np.isclose(old, new, rtol=RELATIVE_TOLERANCE, atol=0.0, equal_nan=True)
    gaps = np.where(np.isnan(old) & np.isnan(new), 0.0, np.abs(old - new))
    largest = float(np.nan_to_num(gaps, nan=math.inf).max(initial=0.0))
    return pd.Series(~close, index=committed.index), largest


def same_shape(committed: pd.DataFrame, regenerated: pd.DataFrame) -> bool:
    """Same columns in the same order and the same number of rows."""
    same_columns = list(committed.columns) == list(regenerated.columns)
    return same_columns and len(committed) == len(regenerated)


def compare_frames(committed: pd.DataFrame, regenerated: pd.DataFrame) -> dict:
    """How a regenerated table differs from the committed one, if it does."""
    if not same_shape(committed, regenerated):
        return {
            "verdict": DIFFERS,
            "rows": "",
            "largest": f"shape {committed.shape} became {regenerated.shape}",
            "column": "",
        }
    differing = pd.Series(False, index=committed.index)
    worst_column, worst = "", 0.0
    for column in committed.columns:
        differs, largest = column_gaps(committed[column], regenerated[column])
        differing |= differs
        if differs.any() and largest >= worst:
            worst_column, worst = column, largest
    if not differing.any():
        return {"verdict": REPRODUCES, "rows": 0, "largest": "", "column": ""}
    largest = "text differs" if math.isinf(worst) else f"{worst:.3g}"
    return {
        "verdict": DIFFERS,
        "rows": f"{int(differing.sum())} of {len(committed)}",
        "largest": largest,
        "column": worst_column,
    }


def compare_directories(committed_dir: Path, regenerated_dir: Path) -> list[dict]:
    """One comparison per results file found on either side."""
    committed, regenerated = result_files(committed_dir), result_files(regenerated_dir)
    comparisons = []
    for name in sorted(committed | regenerated):
        if name not in regenerated:
            found = {"verdict": MISSING, "rows": "", "largest": "", "column": ""}
        elif name not in committed:
            found = {"verdict": UNEXPECTED, "rows": "", "largest": "", "column": ""}
        else:
            found = compare_frames(
                pd.read_csv(committed_dir / name), pd.read_csv(regenerated_dir / name)
            )
        comparisons.append({"file": name, **found})
    return comparisons


def markdown_table(comparisons: list[dict]) -> str:
    lines = [
        "| File | Verdict | Rows differing | Largest difference | In column |",
        "|---|---|---|---|---|",
    ]
    for found in comparisons:
        cells = [found[key] for key in ("file", "verdict", "rows", "largest", "column")]
        lines.append("| " + " | ".join(str(cell) for cell in cells) + " |")
    return "\n".join(lines) + "\n"


def report(text: str) -> None:
    """Print, and append to the GitHub Actions job summary when run there."""
    print(text)
    summary = os.environ.get(SUMMARY_VARIABLE)
    if summary:
        with open(summary, "a", encoding="utf-8") as handle:
            handle.write(text)


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print(USAGE, file=sys.stderr)
        return 2
    comparisons = compare_directories(Path(argv[0]), Path(argv[1]))
    report(markdown_table(comparisons))
    reproduced = all(found["verdict"] == REPRODUCES for found in comparisons)
    return 0 if reproduced else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
