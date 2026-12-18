"""Hold result runs to the library versions in requirements-results.txt.

The run scripts call ``require_pinned_environment`` before fitting
anything, so a run under the wrong versions stops instead of silently
producing different numbers. Each run then writes an environment record
next to its results, and ``check_records`` confirms those records still
match the lock, so the README check can tell when the lock changed and
the results did not.

Python and the operating system are recorded but never enforced, so
results can be regenerated on Windows, macOS and Linux alike. They do not
all reproduce across platforms, though: the random forests give different
numbers on Linux on x86 than on macOS on Apple silicon, with identical
libraries. ``reproduction_blockers`` says when a committed run cannot be
expected to reproduce on this machine, so the tests that refit one skip
rather than fail there.
"""

from __future__ import annotations

import platform
from importlib import metadata
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
LOCK = ROOT / "requirements-results.txt"
PIN = "=="
COMMENT = "#"
PYTHON = "python"
PLATFORM = "platform"
RECORDED_ONLY = (PYTHON, PLATFORM)
PLATFORM_SEPARATOR = "-"
RECORDS = [
    "synthetic_environment.csv",
    "hillstrom_environment.csv",
    "power_environment.csv",
    "hillstrom_power_environment.csv",
    "base_model_environment.csv",
    "hillstrom_base_model_environment.csv",
    "criteo_environment.csv",
    "criteo_power_environment.csv",
]


class EnvironmentMismatch(RuntimeError):
    """The installed libraries differ from the lock file."""


def read_lock(lock: Path = LOCK) -> dict[str, str]:
    """Package name to exact version, refusing any line that is not an exact pin."""
    pins = {}
    for line in lock.read_text().splitlines():
        requirement = line.partition(COMMENT)[0].strip()
        if not requirement:
            continue
        name, separator, version = requirement.partition(PIN)
        if not separator or not version.strip():
            raise ValueError(f"{lock.name}: '{requirement}' is not pinned with {PIN}")
        pins[name.strip()] = version.strip()
    return pins


def installed_versions(names) -> dict[str, str | None]:
    """The installed version of each package, or None where it is missing."""
    versions = {}
    for name in names:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def mismatches(pins: dict[str, str], found: dict[str, str | None]) -> list[str]:
    """One line per package whose found version differs from its pin."""
    return [
        f"{name}: lock pins {pinned}, found {found.get(name) or 'nothing'}"
        for name, pinned in pins.items()
        if found.get(name) != pinned
    ]


def lock_mismatches(lock: Path = LOCK) -> list[str]:
    """How the installed packages differ from the lock; empty when they match."""
    pins = read_lock(lock)
    return mismatches(pins, installed_versions(pins))


def require_pinned_environment(lock: Path = LOCK) -> None:
    """Stop unless every package in the lock is installed at exactly its pin."""
    problems = lock_mismatches(lock)
    if problems:
        raise EnvironmentMismatch(
            "Installed libraries do not match "
            f"{lock.name}, so results would not be comparable:\n  "
            + "\n  ".join(problems)
            + f"\nFix it before running: pip install -r {lock.name}"
            "\nTo upgrade on purpose, edit the lock first, then rerun every script."
        )


def environment_record(lock: Path = LOCK) -> pd.DataFrame:
    """What a run used: each locked package's version, then Python and platform."""
    rows = [
        {"component": name, "version": version}
        for name, version in installed_versions(read_lock(lock)).items()
    ]
    rows.append({"component": PYTHON, "version": platform.python_version()})
    rows.append({"component": PLATFORM, "version": platform.platform()})
    return pd.DataFrame(rows)


def record_mismatches(record: pd.DataFrame, lock: Path = LOCK) -> list[str]:
    """How a stored environment record differs from the lock.

    Python and platform rows are recorded only, so they never count.
    """
    recorded = {
        component: version
        for component, version in zip(record["component"], record["version"], strict=True)
        if component not in RECORDED_ONLY
    }
    pins = read_lock(lock)
    unlocked = [
        f"{name}: recorded but not in the lock" for name in recorded if name not in pins
    ]
    return mismatches(pins, recorded) + unlocked


def check_records(results_dir: Path, lock: Path = LOCK) -> list[str]:
    """Failures for any results environment record that is missing or off the lock."""
    failures = []
    for name in RECORDS:
        path = results_dir / name
        if not path.exists():
            failures.append(f"{name} missing; regenerate results under {lock.name}")
            continue
        record = pd.read_csv(path, dtype=str)
        failures += [f"{name}: {problem}" for problem in record_mismatches(record, lock)]
    return failures


def recorded_platform(record: Path) -> str:
    """The platform an environment record says its run was produced on."""
    frame = pd.read_csv(record, dtype=str)
    return frame.loc[frame["component"] == PLATFORM, "version"].item()


def platform_matches(
    recorded: str, current: str | None = None, machine: str | None = None
) -> bool:
    """Whether this machine has the operating system and processor recorded.

    Compares the system name that leads ``platform.platform()`` and the
    processor named in it, not the system's version. False whenever the
    record does not name this processor, so it errs towards skipping.
    """
    current = current or platform.platform()
    machine = machine or platform.machine()
    fields = recorded.split(PLATFORM_SEPARATOR)
    return fields[0] == current.split(PLATFORM_SEPARATOR)[0] and machine in fields


def reproduction_blockers(record: Path | None = None, lock: Path = LOCK) -> list[str]:
    """Why a committed run cannot be expected to reproduce here; empty if it can.

    Every run needs the lock. Pass a record for a run that also needs the
    platform it was produced on, as the random forests do.
    """
    blockers = lock_mismatches(lock)
    if record is not None:
        recorded = recorded_platform(record)
        if not platform_matches(recorded):
            blockers.append(
                f"{record.name} was produced on {recorded}, not {platform.platform()}"
            )
    return blockers
