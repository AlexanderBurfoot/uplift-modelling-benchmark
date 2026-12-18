"""Tests for the README's charts: drawn from the results, current, and shown.

Drawing needs matplotlib (the charts extra); the README checks do not.
"""

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
CHARTS = ROOT / "docs" / "charts"
README = ROOT / "README.md"
CHART_LINK = re.compile(r"docs/charts/[\w-]+\.svg")


def test_every_chart_the_readme_shows_exists():
    linked = set(CHART_LINK.findall(README.read_text(encoding="utf-8")))
    assert linked
    missing = [link for link in linked if not (ROOT / link).exists()]
    assert not missing


def test_every_committed_chart_is_shown_in_the_readme():
    linked = set(CHART_LINK.findall(README.read_text(encoding="utf-8")))
    committed = {f"docs/charts/{path.name}" for path in CHARTS.glob("*.svg")}
    assert committed == linked


def test_each_chart_is_shown_in_both_themes():
    linked = CHART_LINK.findall(README.read_text(encoding="utf-8"))
    names = {Path(link).stem.rpartition("-")[0] for link in linked}
    for name in names:
        assert f"docs/charts/{name}-light.svg" in linked
        assert f"docs/charts/{name}-dark.svg" in linked


@pytest.fixture(scope="module")
def make_charts():
    pytest.importorskip("matplotlib")
    from scripts import make_charts

    return make_charts


@pytest.mark.parametrize(
    ("gap", "family"),
    [
        ("s-learner minus random", "AGAINST_RANDOM"),
        ("uplift-forest minus random", "AGAINST_RANDOM"),
        ("dr-learner minus response", "AGAINST_RESPONSE"),
        ("x-learner minus t-learner", "BETWEEN_LEARNERS"),
        ("oracle minus random", None),
        ("response minus random", None),
    ],
)
def test_each_gap_is_drawn_under_the_question_it_answers(make_charts, gap, family):
    expected = getattr(make_charts, family) if family else None
    assert make_charts.gap_family(gap) == expected


def test_hashed_ids_are_numbered_in_order_of_appearance(make_charts):
    svg = (
        '<clipPath id="pfbd2ebd3ca"/><clipPath id="p7b6c875224"/>'
        '<g clip-path="url(#p7b6c875224)"/><g clip-path="url(#pfbd2ebd3ca)"/>'
    )
    assert make_charts.stable_ids(svg) == (
        '<clipPath id="p1"/><clipPath id="p2"/>'
        '<g clip-path="url(#p2)"/><g clip-path="url(#p1)"/>'
    )


def test_drawing_twice_gives_the_same_bytes(make_charts, tmp_path):
    first = make_charts.make_charts(charts=tmp_path / "first")
    second = make_charts.make_charts(charts=tmp_path / "second")
    assert [path.name for path in first] == [path.name for path in second]
    for one, other in zip(first, second, strict=True):
        assert one.read_bytes() == other.read_bytes(), one.name


def test_committed_charts_match_the_committed_results(make_charts, tmp_path):
    """Charts redrawn from results/ equal the ones the README shows.

    Another matplotlib version may lay text out differently, so this only
    runs under the version the charts were drawn with.
    """
    import matplotlib

    if matplotlib.__version__ != make_charts.CHARTS_MATPLOTLIB:
        pytest.skip(f"charts were drawn with matplotlib {make_charts.CHARTS_MATPLOTLIB}")
    stale = [
        path.name
        for path in make_charts.make_charts(charts=tmp_path)
        if path.read_bytes() != (CHARTS / path.name).read_bytes()
    ]
    assert not stale, f"rerun scripts/make_charts.py: {stale}"
