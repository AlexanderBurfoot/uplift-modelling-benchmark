"""Verify the numbers in the README against the committed results.

The most common way a portfolio repo embarrasses its author is a README
quoting numbers from a run that no longer matches the code. This compares
every number the README reports with the results files:

    marketing summary    the Hillstrom, sample-size and base-model files below
    synthetic section    results/synthetic_{results,comparisons,leak}.csv
    Hillstrom section    results/hillstrom_{results,stability,ate}.csv
    Criteo section       results/criteo_{results,stability,ate,balance}.csv
    sample-size section  results/{power,hillstrom_power}_{results,summary}.csv
    base-model section   results/base_model_{results,comparisons}.csv

In every section every number must be accounted for: a number that no check
covers is itself a failure, so new prose cannot slip past. The checks live
in readme_marketing.py, readme_synthetic.py, readme_hillstrom.py,
readme_criteo.py, readme_power.py and readme_base_models.py.

It also requires each results environment record to match
requirements-results.txt, so a lock changed without regenerating the
results fails here.

Exits non-zero on any mismatch, so it can gate a push.

    python scripts/check_readme_claims.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.pinned_environment import LOCK, RECORDS, check_records  # noqa: E402
from scripts.readme_base_models import check_base_models  # noqa: E402
from scripts.readme_common import README, RESULTS  # noqa: E402
from scripts.readme_criteo import check_criteo  # noqa: E402
from scripts.readme_hillstrom import check_hillstrom  # noqa: E402
from scripts.readme_marketing import check_marketing  # noqa: E402
from scripts.readme_power import check_power  # noqa: E402
from scripts.readme_synthetic import check_synthetic  # noqa: E402

CHECKS = [
    ("marketing", check_marketing),
    ("synthetic", check_synthetic),
    ("Hillstrom", check_hillstrom),
    ("Criteo", check_criteo),
    ("sample-size", check_power),
    ("base-model", check_base_models),
]


def main() -> int:
    readme = README.read_text()
    failures = []
    for name, check in CHECKS:
        found, checked = check(readme)
        failures += found
        if not found:
            print(f"  README {name} section matches results ({checked} numbers checked)")

    found = check_records(RESULTS)
    failures += found
    if not found:
        print(f"  results produced under {LOCK.name} ({len(RECORDS)} records checked)")

    for failure in failures:
        print(f"FAIL  {failure}")
    if failures:
        print(f"\n{len(failures)} mismatch(es) between README and results.")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
