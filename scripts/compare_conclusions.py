"""Check that regenerated results reach the same conclusions as the committed ones.

compare_results.py asks whether every number reproduces. Across processors
it cannot: random forests on x86 give different single runs from Apple
silicon (docs/DECISIONS.md, 2026-12-15). This asks the question the
project's findings rest on instead, file by file:

    synthetic_comparisons.csv, synthetic_leak.csv, base_model_comparisons.csv
        whether each comparison is significant after Holm (p_holm below
        SIGNIFICANCE) and, where it is on both sides, which way it points.
        The sign of a difference that is not significant is not a finding;
        on x86 one such difference changes sign.
    power_summary.csv, hillstrom_power_summary.csv, criteo_power_summary.csv
        whether each gap is detectable.

Rows are matched on their identifying columns, and a file or row missing
from either side counts as a changed conclusion. The numbers the README
and docs/RESULTS.md quote are held to their quoted precision by
check_readme_claims.py, which the regenerate workflow runs alongside this.

    python scripts/compare_conclusions.py COMMITTED_DIR REGENERATED_DIR

Exits 1 if any conclusion changed.
"""

from __future__ import annotations

import sys
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.compare_results import report  # noqa: E402
from scripts.run_synthetic import SIGNIFICANCE  # noqa: E402

COMPARISON_KEYS = {
    "synthetic_comparisons.csv": ["scenario", "comparison"],
    "synthetic_leak.csv": ["scenario", "comparison"],
    "base_model_comparisons.csv": ["base_model", "scenario", "comparison"],
}
POWER_KEYS = {
    "power_summary.csv": ["scenario", "gap", "n"],
    "hillstrom_power_summary.csv": ["gap", "n"],
    "criteo_power_summary.csv": ["gap", "n"],
}
KEY_SEPARATOR = " / "
USAGE = "usage: compare_conclusions.py COMMITTED_DIR REGENERATED_DIR"

Finder = Callable[[pd.DataFrame, pd.DataFrame], list[str]]


def row_label(key) -> str:
    parts = key if isinstance(key, tuple) else (key,)
    return KEY_SEPARATOR.join(str(part) for part in parts)


def aligned(
    committed: pd.DataFrame, regenerated: pd.DataFrame, keys: list[str]
) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    """Both tables indexed by their keys and cut to the rows they share.

    Also returns a problem for every row found on one side only.
    """
    old, new = committed.set_index(keys), regenerated.set_index(keys)
    problems = [
        f"{row_label(key)}: not regenerated" for key in old.index.difference(new.index)
    ]
    problems += [
        f"{row_label(key)}: not committed" for key in new.index.difference(old.index)
    ]
    shared = old.index.intersection(new.index)
    return old.loc[shared], new.loc[shared], problems


def comparison_changes(old: pd.DataFrame, new: pd.DataFrame) -> list[str]:
    """Comparisons whose significance, or significant direction, changed."""
    was, now = old["p_holm"] < SIGNIFICANCE, new["p_holm"] < SIGNIFICANCE
    changes = [
        f"{row_label(key)}: significant {was[key]} became {now[key]} "
        f"(p_holm {old.at[key, 'p_holm']:.3g} became {new.at[key, 'p_holm']:.3g})"
        for key in old.index[was != now]
    ]
    before, after = old["mean_difference"], new["mean_difference"]
    turned = was & now & (np.sign(before) != np.sign(after))
    changes += [
        f"{row_label(key)}: significant either way, but the mean difference "
        f"{before[key]:.3g} became {after[key]:.3g}"
        for key in old.index[turned]
    ]
    return changes


def power_changes(old: pd.DataFrame, new: pd.DataFrame) -> list[str]:
    """Gaps that became detectable, or stopped being."""
    flipped = old["detectable"] != new["detectable"]
    return [
        f"{row_label(key)}: detectable {old.at[key, 'detectable']} "
        f"became {new.at[key, 'detectable']}"
        for key in old.index[flipped]
    ]


def check_file(
    name: str, committed_dir: Path, regenerated_dir: Path, keys: list[str], find: Finder
) -> dict:
    """The changed conclusions in one file, and how many rows were checked."""
    paths = committed_dir / name, regenerated_dir / name
    absent = [
        side
        for side, path in zip(("committed", "regenerated"), paths, strict=True)
        if not path.exists()
    ]
    if absent:
        return {"file": name, "rows": 0, "changes": [f"not {side}" for side in absent]}
    old, new, problems = aligned(pd.read_csv(paths[0]), pd.read_csv(paths[1]), keys)
    return {"file": name, "rows": len(old), "changes": problems + find(old, new)}


def check_directories(committed_dir: Path, regenerated_dir: Path) -> list[dict]:
    """One check per conclusions file, comparisons first."""
    plan = [(name, keys, comparison_changes) for name, keys in COMPARISON_KEYS.items()]
    plan += [(name, keys, power_changes) for name, keys in POWER_KEYS.items()]
    return [
        check_file(name, committed_dir, regenerated_dir, keys, find)
        for name, keys, find in plan
    ]


def markdown_report(checks: list[dict]) -> str:
    lines = ["| File | Rows checked | Conclusions changed |", "|---|---|---|"]
    lines += [f"| {c['file']} | {c['rows']} | {len(c['changes'])} |" for c in checks]
    details = [f"- {c['file']}: {change}" for c in checks for change in c["changes"]]
    if details:
        lines += ["", "Changed:", *details]
    return "\n".join(lines) + "\n"


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print(USAGE, file=sys.stderr)
        return 2
    checks = check_directories(Path(argv[0]), Path(argv[1]))
    report(markdown_report(checks))
    return 1 if any(check["changes"] for check in checks) else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
