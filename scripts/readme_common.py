"""Shared parsing for the README checks: numbers, tolerances, tables, prose.

The checks read the README's marketing summary and every section of
docs/RESULTS.md; "the text" below means whichever of the two is checked.

Used by every readme_*.py check. The rule they all apply is
that every number in a checked section is accounted for: a table cell is
compared with the results, a number in prose must be matched by a claim,
and a number neither covers is itself a failure.
"""

from __future__ import annotations

import math
import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
README = ROOT / "README.md"
# The full results, moved out of the README to keep it short.
RESULTS_DOC = ROOT / "docs" / "RESULTS.md"
RESULTS = ROOT / "results"

# The text rounds, so a true value can legitimately sit half a unit of the
# last quoted digit away. Slightly over half absorbs that plus float
# representation slack, while still catching any real drift between the
# prose and the committed results. At two decimals this is 0.0055.
HALF_UNIT_WITH_SLACK = 0.55

PERCENT = 100
NOT_APPLICABLE = "—"
NUMBER = re.compile(r"[−-]?\$?\d[\d,]*(?:\.\d+)?%?")

# A prose claim: a regular expression whose groups capture quoted numbers,
# and the values those groups must hold, in order.
Claim = tuple[str, list[float]]


def unless(holds: bool, value: float) -> float:
    """``value`` if a sentence's wording holds, else NaN, so its claim fails."""
    return value if holds else math.nan


def parse_number(token: str) -> float:
    """Read a quoted number: typographic minus, bold, $, % and commas allowed."""
    cleaned = token.strip("*").replace("−", "-").replace("$", "").replace(",", "")
    return float(cleaned.rstrip("%"))


def within_tolerance(token: str, actual: float, allowance: float = 0.0) -> bool:
    """Whether ``token`` is ``actual`` rounded to the decimals it is quoted at.

    ``allowance`` widens that for a value the text says varies by more
    than its rounding, such as a forest mean that depends on the processor.
    """
    fraction = token.strip("*").rstrip("%").partition(".")[2]
    allowed = max(HALF_UNIT_WITH_SLACK * 10.0 ** -len(fraction), allowance)
    return abs(parse_number(token) - actual) <= allowed


def _cells(line: str) -> list[str]:
    return [cell.strip() for cell in line.strip().strip("|").split("|")]


def tables(text: str) -> dict[str, list[list[str]]]:
    """Body rows of each markdown table in ``text``, keyed by its second header cell.

    The second header cell names what a table holds ("Response",
    "Comparison", "Targets") where the first is usually just "Scenario".
    """
    found: dict[str, list[list[str]]] = {}
    current = None
    for line in text.splitlines():
        if not line.startswith("|"):
            current = None
        elif "---" in line:
            continue
        elif current is None:
            header = _cells(line)
            current = header[1] if len(header) > 1 else header[0]
            found[current] = []
        else:
            found[current].append(_cells(line))
    return found


def prose_of(text: str) -> str:
    """Section text after its heading, line breaks collapsed.

    Each table row is reduced to its label, so numbers in labels ("15%
    treated") still have to be covered by a claim while the cells, which
    are checked against the results directly, drop out.
    """
    parts = []
    for line in text.splitlines()[1:]:
        if not line.startswith("|"):
            parts.append(line)
        elif "---" not in line:
            parts.append(_cells(line)[0])
    return " ".join(" ".join(parts).split())


def section(text: str, heading: str) -> str:
    """The text from ``heading`` up to the next second-level heading."""
    start = text.find(heading)
    if start == -1:
        return ""
    end = text.find("\n## ", start + len(heading))
    return text[start : end if end != -1 else len(text)]


def compare_cell(
    where: str, cell: str, expected: list[float], allowances: list[float] | None = None
) -> list[str]:
    """Failures from comparing one table cell with its expected values.

    A dash claims the value does not exist, so it must face NaN, and a
    number must never face NaN. ``allowances``, one per expected value,
    widen the rounding tolerance where the text says a value varies.
    """
    if cell == NOT_APPLICABLE:
        if all(math.isnan(value) for value in expected):
            return []
        return [f"{where}: the text says {NOT_APPLICABLE}, results give {expected}"]
    tokens = NUMBER.findall(cell)
    if len(tokens) != len(expected):
        return [f"{where}: the text has {len(tokens)} numbers, expected {len(expected)}"]
    allowances = allowances or [0.0] * len(expected)
    return [
        f"{where}: the text says {token}, results give {value:.4g}"
        for token, value, allowance in zip(tokens, expected, allowances, strict=True)
        if math.isnan(value) or not within_tolerance(token, value, allowance)
    ]


def check_prose(name: str, prose: str, claims: list[Claim]) -> tuple[list[str], int]:
    """Check every claim in ``prose``, then fail on any number none accounted for.

    Claims run in order and each match is removed before the next runs, so
    a general pattern placed last only sees what the specific ones left.
    """
    failures, checked = [], 0
    for pattern, expected in claims:
        matches = list(re.finditer(pattern, prose))
        if not matches:
            failures.append(f"{name} prose no longer matches: {pattern}")
            continue
        for match in matches:
            for token, value in zip(match.groups(), expected, strict=True):
                if not within_tolerance(token, value):
                    failures.append(
                        f"{name} '{match.group(0)}': the text says {token}, "
                        f"results give {value:.4g}"
                    )
            checked += len(expected)
        prose = re.sub(pattern, " ", prose)

    unchecked = re.findall(r"\S*\d\S*", prose)
    if unchecked:
        failures.append(f"{name} numbers no check covers: {unchecked}")
    return failures, checked


def frames_match(recomputed: pd.DataFrame, stored: pd.DataFrame) -> bool:
    """Whether a stored summary still equals the one recomputed from raw results."""
    return recomputed.index.equals(stored.index) and np.allclose(
        recomputed.to_numpy(dtype=float), stored.to_numpy(dtype=float), equal_nan=True
    )
