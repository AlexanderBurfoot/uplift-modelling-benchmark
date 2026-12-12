"""Tests for the guard that holds result runs to requirements-results.txt.

None of these depend on which versions happen to be installed: CI installs
whatever pyproject allows, not the lock, and must still pass.
"""

from importlib import metadata

import pandas as pd
import pytest

from scripts.pinned_environment import (
    LOCK,
    PLATFORM,
    PYTHON,
    RECORDS,
    EnvironmentMismatch,
    check_records,
    environment_record,
    read_lock,
    record_mismatches,
    require_pinned_environment,
)
from scripts.readme_common import RESULTS

RESULT_LIBRARIES = {"numpy", "pandas", "scikit-learn", "scipy"}
NO_SUCH_VERSION = "0.0.0"


def write_lock(directory, lines: list[str]):
    lock = directory / "requirements-results.txt"
    lock.write_text("\n".join(lines) + "\n")
    return lock


def test_the_lock_pins_every_library_the_results_depend_on():
    assert RESULT_LIBRARIES <= set(read_lock())


def test_a_lock_line_that_is_not_an_exact_pin_is_refused(tmp_path):
    lock = write_lock(tmp_path, ["# comment", "numpy>=2.0"])
    with pytest.raises(ValueError, match="not pinned"):
        read_lock(lock)


def test_the_guard_stops_on_a_wrong_version(tmp_path):
    lock = write_lock(tmp_path, [f"numpy=={NO_SUCH_VERSION}"])
    with pytest.raises(EnvironmentMismatch, match="numpy: lock pins 0.0.0"):
        require_pinned_environment(lock)


def test_the_guard_stops_on_a_missing_package(tmp_path):
    lock = write_lock(tmp_path, ["no-such-package-anywhere==1.0"])
    with pytest.raises(EnvironmentMismatch, match="found nothing"):
        require_pinned_environment(lock)


def test_the_guard_passes_when_versions_match(tmp_path):
    lock = write_lock(tmp_path, [f"numpy=={metadata.version('numpy')}"])
    require_pinned_environment(lock)


def test_the_record_holds_each_package_then_python_and_platform(tmp_path):
    lock = write_lock(tmp_path, [f"numpy=={metadata.version('numpy')}"])
    record = environment_record(lock)
    assert list(record["component"]) == ["numpy", PYTHON, PLATFORM]


def test_a_different_platform_or_python_is_recorded_not_enforced(tmp_path):
    lock = write_lock(tmp_path, ["numpy==2.5.3"])
    record = pd.DataFrame(
        {
            "component": ["numpy", PYTHON, PLATFORM],
            "version": ["2.5.3", "3.10.0", "Windows-11"],
        }
    )
    assert record_mismatches(record, lock) == []


def test_a_record_off_the_lock_is_caught(tmp_path):
    lock = write_lock(tmp_path, ["numpy==2.5.3"])
    record = pd.DataFrame({"component": ["numpy", "extra"], "version": ["2.4.0", "1.0"]})
    problems = record_mismatches(record, lock)
    assert "numpy: lock pins 2.5.3, found 2.4.0" in problems
    assert "extra: recorded but not in the lock" in problems


def test_a_missing_record_is_caught(tmp_path):
    failures = check_records(tmp_path)
    assert len(failures) == len(RECORDS)
    assert all("missing" in failure for failure in failures)


def test_the_committed_results_were_produced_under_the_lock():
    assert check_records(RESULTS, LOCK) == []
