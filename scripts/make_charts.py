"""Draw the charts in the README and docs/RESULTS.md from the results.

    pip install -e ".[charts]"
    python scripts/make_charts.py

Reads results/ only and fits nothing. Writes a light and a dark SVG of each
chart to docs/charts/; the documents show them through <picture>, so
each reader gets the one matching their GitHub theme:

    qini-curves   incremental visits against the share contacted, one split
    qini-areas    Qini area on every split, Hillstrom and Criteo
    sample-size   how clearly one test shows each gap, against its size

Rerun after regenerating results. Under one matplotlib version
(CHARTS_MATPLOTLIB) the output is the same byte for byte, and
tests/test_charts.py checks the committed charts are current under it.
"""

from __future__ import annotations

import io
import re
import sys
from pathlib import Path
from typing import NamedTuple

import matplotlib

matplotlib.use("svg")

import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.axes import Axes  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import FixedLocator, PercentFormatter  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.run_hillstrom import CURVE_SEED, TARGET_FRACTION  # noqa: E402
from scripts.run_power import POWER, POWER_SCENARIOS, REQUIRED_RATIO  # noqa: E402
from uplift.learners import ControlResponseModel, ResponseModel  # noqa: E402
from uplift.registry import LEARNERS  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
CHARTS = ROOT / "docs" / "charts"

# The version the committed charts were drawn with. Another version may
# lay text out differently, so the staleness test runs under this one only.
CHARTS_MATPLOTLIB = "3.11.2"
# A fixed salt makes the ids inside each SVG the same from run to run.
HASH_SALT = "uplift-modelling-benchmark"
# matplotlib's hashed ids: a letter for the kind of element, ten hex digits.
HASHED_ID = re.compile(r'id="([a-z][0-9a-f]{10})"')

RESPONSE = ResponseModel.name
CONTROL_ONLY = ControlResponseModel.name
UPLIFT_LEARNERS = [name for name in LEARNERS if name != RESPONSE]
LABELS = {
    "s-learner": "S-learner",
    "t-learner": "T-learner",
    "x-learner": "X-learner",
    "dr-learner": "DR-learner",
    "uplift-forest": "Uplift forest",
    RESPONSE: "Response model",
    CONTROL_ONLY: "Control-only response",
}
# Top to bottom in the Qini area chart: the uplift learners, then the two
# "likely to buy" models.
AREA_ROWS = [*UPLIFT_LEARNERS, RESPONSE, CONTROL_ONLY]
DATASETS = {"hillstrom": "Hillstrom email", "criteo": "Criteo advertising"}
# Its lines stay low at the small sizes, leaving room to name the threshold.
SMALL_EFFECT = "small_effect"
SCENARIO_TITLES = {
    "baseline": "Synthetic, 5-point lift",
    "small_effect": "Synthetic, 1-point lift",
}
CRITEO_POWER_TITLE = "Criteo ads, separate tests"
SIZE_TICKS = {
    5_000: "5K",
    20_000: "20K",
    80_000: "80K",
    320_000: "320K",
    1_280_000: "1.28M",
}
# The three questions of the README's sample-size section, by gap.
AGAINST_RANDOM = "Uplift learner against random"
AGAINST_RESPONSE = "Uplift learner against the response model"
BETWEEN_LEARNERS = "One uplift learner against another"

FIGURE_WIDTH = 9.0
PANEL_HEIGHT = 3.4
AREA_PANEL_HEIGHT = 3.0
LEGEND_HEIGHT = 0.45
FONT_SIZE = 9
SMALL_FONT = 8
LINE_WIDTH = 1.5
THIN_LINE = 1.0
DASH = (0, (6, 4))
UPLIFT_ALPHA = 0.75
DOT_SIZE = 14
DOT_ALPHA = 0.55
# Each row's dots sit at a few heights so splits with equal areas stay visible.
DOT_LEVELS = 5
DOT_SPREAD = 0.06
MEAN_MARK_SIZE = 14
MARKER_SIZE = 3.5


class Theme(NamedTuple):
    """Colours for one GitHub theme; the three hues validated against its page."""

    surface: str
    ink: str
    secondary: str
    grid: str
    first: str
    second: str
    third: str
    diagnostic: str


THEMES = {
    "light": Theme(
        "#ffffff", "#191919", "#666666", "#e7e7e7",
        "#257de0", "#f47230", "#00b894", "#9a9a9a",
    ),
    "dark": Theme(
        "#0d1117", "#e6edf3", "#9198a1", "#262c36",
        "#338ced", "#e76624", "#00a888", "#6e7681",
    ),
}  # fmt: skip


def style(theme: Theme) -> dict:
    """matplotlib settings for one theme: quiet axes, no frame, fixed ids."""
    return {
        "font.family": "DejaVu Sans",
        "font.size": FONT_SIZE,
        "svg.hashsalt": HASH_SALT,
        "figure.facecolor": theme.surface,
        "axes.facecolor": theme.surface,
        "axes.edgecolor": theme.grid,
        "axes.labelcolor": theme.secondary,
        "axes.titlecolor": theme.ink,
        "axes.titlesize": FONT_SIZE + 1,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": theme.grid,
        "grid.linewidth": 0.6,
        "xtick.color": theme.secondary,
        "ytick.color": theme.secondary,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "legend.frameon": False,
        "legend.labelcolor": theme.ink,
    }


def legend_above(figure: Figure, handles: list[Line2D]) -> None:
    """One legend across the top of the figure, for every panel."""
    figure.legend(
        handles=handles,
        loc="upper left",
        ncols=len(handles),
        bbox_to_anchor=(0.0, 1.0),
        handlelength=2.4,
    )


def key(color: str, label: str, **line) -> Line2D:
    return Line2D([], [], color=color, label=label, linewidth=LINE_WIDTH, **line)


def draw_qini_curves(ax: Axes, curves: pd.DataFrame, theme: Theme) -> None:
    """Each uplift learner and the response model against random targeting."""
    for name in UPLIFT_LEARNERS:
        curve = curves[curves["learner"] == name]
        ax.plot(
            curve["depth"], curve["incremental"], color=theme.first,
            linewidth=LINE_WIDTH, alpha=UPLIFT_ALPHA, zorder=2,
        )  # fmt: skip
    response = curves[curves["learner"] == RESPONSE]
    ax.plot(
        response["depth"], response["incremental"], color=theme.second,
        linewidth=LINE_WIDTH, zorder=3,
    )  # fmt: skip
    # Every ranking ends at the same point: contacting everyone.
    everyone = response["incremental"].iloc[-1]
    ax.plot([0, 1], [0, everyone], color=theme.secondary, linewidth=THIN_LINE,
            linestyle=DASH, zorder=1)  # fmt: skip
    ax.axvline(TARGET_FRACTION, color=theme.secondary, linewidth=0.6, zorder=0)
    ax.annotate(
        f"Top {TARGET_FRACTION:.0%}", (TARGET_FRACTION, 0), xytext=(4, 4),
        textcoords="offset points", color=theme.secondary, fontsize=SMALL_FONT,
    )  # fmt: skip
    ax.set_xlim(0, 1)
    ax.set_ylim(bottom=0)
    ax.xaxis.set_major_formatter(PercentFormatter(xmax=1))
    ax.set_xlabel("Customers contacted, highest ranked first")


def qini_curves_figure(results: Path, theme: Theme) -> Figure:
    figure, axes = plt.subplots(1, len(DATASETS), figsize=(FIGURE_WIDTH, PANEL_HEIGHT))
    for ax, (dataset, title) in zip(axes, DATASETS.items(), strict=True):
        curves = pd.read_csv(results / f"{dataset}_qini_curve.csv")
        draw_qini_curves(ax, curves[curves["seed"] == CURVE_SEED], theme)
        ax.set_title(title)
    axes[0].set_ylabel("Incremental visits")
    legend_above(
        figure,
        [
            key(theme.first, "Uplift learners"),
            key(theme.second, 'Response model ("likely to buy")'),
            key(theme.secondary, "Random targeting", linestyle=DASH),
        ],
    )
    return figure


def row_color(name: str, theme: Theme) -> str:
    if name == RESPONSE:
        return theme.second
    return theme.diagnostic if name == CONTROL_ONLY else theme.first


def draw_qini_areas(ax: Axes, results: pd.DataFrame, theme: Theme) -> None:
    """One row per strategy: a dot for each split and a bar at the mean."""
    for row, name in enumerate(AREA_ROWS):
        areas = results[results["learner"] == name].sort_values("seed")
        if areas.empty:
            continue
        levels = (areas["seed"] % DOT_LEVELS - DOT_LEVELS // 2) * DOT_SPREAD
        ax.scatter(
            areas["qini_auc"], row + levels, s=DOT_SIZE, color=row_color(name, theme),
            alpha=DOT_ALPHA, linewidths=0, zorder=2,
        )  # fmt: skip
        ax.scatter(
            areas["qini_auc"].mean(), row, marker="|", s=MEAN_MARK_SIZE**2,
            color=theme.ink, linewidths=LINE_WIDTH, zorder=3,
        )  # fmt: skip
    ax.set_yticks(range(len(AREA_ROWS)), [LABELS[name] for name in AREA_ROWS])
    ax.set_ylim(len(AREA_ROWS) - 0.5, -0.5)
    ax.grid(axis="y", visible=False)
    low, _ = ax.get_xlim()
    if low < 0:
        ax.axvline(0, color=theme.secondary, linewidth=THIN_LINE, linestyle=DASH)
        ax.annotate(
            "Random", (0, -0.5), xytext=(4, -2), textcoords="offset points",
            va="top", color=theme.secondary, fontsize=SMALL_FONT,
        )  # fmt: skip
    ax.set_xlabel("Qini area, higher is better")


def qini_areas_figure(results: Path, theme: Theme) -> Figure:
    figure, axes = plt.subplots(
        1, len(DATASETS), figsize=(FIGURE_WIDTH, AREA_PANEL_HEIGHT), sharey=True
    )
    for ax, (dataset, title) in zip(axes, DATASETS.items(), strict=True):
        draw_qini_areas(ax, pd.read_csv(results / f"{dataset}_results.csv"), theme)
        ax.set_title(title)
    legend_above(
        figure,
        [
            Line2D([], [], color=theme.first, marker="o", linestyle="",
                   alpha=DOT_ALPHA, label="One train-test split"),
            Line2D([], [], color=theme.ink, marker="|", linestyle="",
                   markersize=MEAN_MARK_SIZE, label="Mean of the splits"),
        ],
    )  # fmt: skip
    return figure


def gap_family(gap: str) -> str | None:
    """Which of the sample-size questions a gap answers, if one of them."""
    later, _, earlier = gap.partition(" minus ")
    if later not in UPLIFT_LEARNERS:
        return None
    if earlier == "random":
        return AGAINST_RANDOM
    if earlier == RESPONSE:
        return AGAINST_RESPONSE
    return BETWEEN_LEARNERS if earlier in UPLIFT_LEARNERS else None


def family_colors(theme: Theme) -> dict[str, str]:
    return {
        AGAINST_RANDOM: theme.first,
        AGAINST_RESPONSE: theme.second,
        BETWEEN_LEARNERS: theme.third,
    }


def draw_sample_size(
    ax: Axes, summary: pd.DataFrame, theme: Theme, label_threshold: bool
) -> None:
    """Each gap's mean over its spread in one test, against the test's size.

    The threshold is named in one panel only, where no line crosses its label.
    """
    colors = family_colors(theme)
    for gap, rows in summary.groupby("gap", sort=True):
        family = gap_family(gap)
        if family is None:
            continue
        rows = rows.sort_values("n")
        ax.plot(
            rows["n"], rows["effect_to_noise"], color=colors[family],
            linewidth=THIN_LINE, marker="o", markersize=MARKER_SIZE, zorder=2,
        )  # fmt: skip
    ax.axhline(REQUIRED_RATIO, color=theme.secondary, linewidth=THIN_LINE,
               linestyle=DASH, zorder=1)  # fmt: skip
    if label_threshold:
        ax.annotate(
            f"One test finds it\n{POWER:.0%} of the time",
            (min(SIZE_TICKS), REQUIRED_RATIO), xytext=(0, 4),
            textcoords="offset points", color=theme.secondary, fontsize=SMALL_FONT,
        )  # fmt: skip
    ax.set_xscale("log")
    ax.xaxis.set_major_locator(FixedLocator(list(SIZE_TICKS)))
    ax.set_xticks(list(SIZE_TICKS), list(SIZE_TICKS.values()))
    ax.xaxis.set_minor_locator(FixedLocator([]))


def sample_size_panels(results: Path) -> list[tuple[str, pd.DataFrame]]:
    """Each panel's title and gaps: the two synthetic lifts, then Criteo."""
    synthetic = pd.read_csv(results / "power_summary.csv")
    panels = [
        (SCENARIO_TITLES[scenario], synthetic[synthetic["scenario"] == scenario])
        for scenario in POWER_SCENARIOS
    ]
    return [
        *panels,
        (CRITEO_POWER_TITLE, pd.read_csv(results / "criteo_power_summary.csv")),
    ]


def sample_size_figure(results: Path, theme: Theme) -> Figure:
    panels = sample_size_panels(results)
    figure, axes = plt.subplots(
        1, len(panels), figsize=(FIGURE_WIDTH, PANEL_HEIGHT), sharey=True
    )
    for ax, (title, rows) in zip(axes, panels, strict=True):
        is_small = title == SCENARIO_TITLES[SMALL_EFFECT]
        draw_sample_size(ax, rows, theme, label_threshold=is_small)
        ax.set_title(title)
    figure.supxlabel(
        "Customers in the test, contacted and held back",
        color=theme.secondary,
        fontsize=FONT_SIZE,
    )
    axes[0].set_ylabel("Gap over its spread in one test")
    colors = family_colors(theme)
    legend_above(figure, [key(color, label) for label, color in colors.items()])
    return figure


FIGURES = {
    "qini-curves": qini_curves_figure,
    "qini-areas": qini_areas_figure,
    "sample-size": sample_size_figure,
}


def stable_ids(svg: str) -> str:
    """Number matplotlib's hashed ids in the order they appear.

    matplotlib names a clip region by hashing its corners at full float
    precision, so a difference far below the six decimals the file prints,
    as between numpy versions, changes the ids and nothing drawn.
    """
    for number, hashed in enumerate(dict.fromkeys(HASHED_ID.findall(svg)), start=1):
        svg = svg.replace(hashed, f"{hashed[0]}{number}")
    return svg


def save(figure: Figure, path: Path) -> None:
    """Leave room for the legend, then write without a timestamp.

    Written as bytes so the line endings are the same on every platform.
    """
    figure.tight_layout(rect=(0, 0, 1, 1 - LEGEND_HEIGHT / figure.get_figheight()))
    buffer = io.StringIO()
    figure.savefig(buffer, format="svg", metadata={"Date": None})
    plt.close(figure)
    path.write_bytes(stable_ids(buffer.getvalue()).encode("utf-8"))


def make_charts(results: Path = RESULTS, charts: Path = CHARTS) -> list[Path]:
    """Draw every chart in both themes and return the files written."""
    charts.mkdir(parents=True, exist_ok=True)
    written = []
    for name, draw in FIGURES.items():
        for theme_name, theme in THEMES.items():
            with plt.rc_context(style(theme)):
                path = charts / f"{name}-{theme_name}.svg"
                save(draw(results, theme), path)
            written.append(path)
    return written


if __name__ == "__main__":
    for path in make_charts():
        print(path.relative_to(ROOT))
