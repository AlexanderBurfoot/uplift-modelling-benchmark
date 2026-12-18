"""Check the README's marketing summary against the results it summarises.

The summary restates findings from four later sections: the response
model on Hillstrom and on Criteo, the sample sizes, and the base-model
check.
Each number is recomputed from the same results files those sections are
checked against, so the summary cannot drift from them.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from scripts import readme_base_models, readme_criteo, readme_hillstrom, readme_power
from scripts.readme_common import (
    PERCENT,
    RESULTS,
    Claim,
    check_prose,
    prose_of,
    section,
    unless,
)
from scripts.run_hillstrom import TARGET_FRACTION, UNRANKED
from scripts.run_synthetic import SCENARIOS

HEADING = "## What this tells a marketing team"


def leak_claims(results: pd.DataFrame, stability: pd.DataFrame) -> list[Claim]:
    """The paragraph on the "likely to buy" model, from the Hillstrom results."""
    by_split = results.pivot(index="seed", columns="learner", values="qini_auc")
    visits = stability["incremental_at_depth_mean"]
    uplift = visits[list(readme_hillstrom.UPLIFT_LEARNERS)]
    response = visits["response"]
    control = by_split[readme_hillstrom.CONTROL_ONLY]
    return [
        (r"contacting the top (\d+)% by likelihood", [TARGET_FRACTION * PERCENT]),
        (
            r"brought (\d+\.\d) incremental visits on average, against (\d+\.\d) "
            r"to (\d+\.\d) for the five uplift learners",
            [unless(response < uplift.min(), response), uplift.min(), uplift.max()],
        ),
        (
            r"beats random targeting on only (\d+) of the (\d+) splits",
            [int((control > 0).sum()), len(control)],
        ),
    ]


def criteo_claims(results: pd.DataFrame) -> list[Claim]:
    """The same model on Criteo, ranking within the uplift learners' range."""
    ranked = results[results["learner"] != UNRANKED]
    by_split = ranked.pivot(index="seed", columns="learner", values="qini_auc")
    return [
        (
            r"mean Qini area of (\d+\.\d) against their (\d+\.\d) to (\d+\.\d)",
            readme_criteo.response_standing(by_split),
        ),
    ]


def sizing_claims(
    summaries: dict[str, pd.DataFrame], effect: float, criteo_effect: float
) -> list[Claim]:
    """The paragraph on how large a test campaign must be.

    ``effect`` is Hillstrom's average effect on visits, ``criteo_effect``
    Criteo's.
    """
    sizes = readme_power.campaign_sizes(summaries)
    criteo = readme_power.criteo_verdicts(summaries)
    large = SCENARIOS["baseline"]["effect_size"]
    small = SCENARIOS["small_effect"]["effect_size"]
    nothing_beats_random = readme_power.largest_size_beating_nothing(
        summaries[readme_power.HILLSTROM]
    )
    return [
        (
            r"lifts conversion by (\d) points on average, a test of (\d[\d,]*) "
            r"customers is enough for the S-, X- and DR-learners",
            [large * PERCENT, sizes.early],
        ),
        (
            r"and (\d[\d,]*) for all four meta-learners to beat the response model",
            [sizes.over_response],
        ),
        (
            r"A (\d)-point lift needs roughly (\d+) times as many",
            [small * PERCENT, (large / small) ** 2],
        ),
        (
            r"lifted visits by (\d\.\d) points, and with (\d[\d,]*) customers no learner",
            [effect * PERCENT, nothing_beats_random],
        ),
        (r"a real lift of about (\d) point", [criteo_effect * PERCENT]),
        (r"no model beat random reliably below (\d[\d,]*)", [criteo.beats_random]),
        (
            r"none beat the \"likely to buy\" model at any size up to (\d[\d,]*)",
            [criteo.nothing_further],
        ),
        (r"(\d[\d,]*) customers at the earliest", [sizes.first_pair]),
        (r"never told apart up to (\d[\d,]*)", [sizes.unresolved]),
    ]


def model_claims(comparisons: pd.DataFrame) -> list[Claim]:
    """The paragraph on no method being best on every base model."""
    surviving, total = readme_base_models.survivors(comparisons)[
        readme_base_models.BOOSTING
    ][readme_base_models.BETWEEN]
    return [
        (
            r"none of the (\d+) comparisons between two meta-learners",
            [unless(surviving == 0, total)],
        ),
    ]


def load(results_dir: Path) -> tuple[list, pd.DataFrame, dict, pd.DataFrame] | str:
    """The Hillstrom, Criteo, power and base-model results the summary draws on."""
    hillstrom = readme_hillstrom.load(results_dir)
    criteo = readme_criteo.load(results_dir)
    power = readme_power.load(results_dir)
    base_models = readme_base_models.load(results_dir)
    for loaded in (hillstrom, criteo, power, base_models):
        if isinstance(loaded, str):
            return loaded
    return list(hillstrom), criteo, power.summaries, base_models[1]


def check_marketing(readme: str, results_dir: Path = RESULTS) -> tuple[list[str], int]:
    """Compare every number in the README's marketing summary with the results."""
    text = section(readme, HEADING)
    if not text:
        return [f"README has no '{HEADING}' section"], 0
    loaded = load(results_dir)
    if isinstance(loaded, str):
        return [loaded], 0
    (results, stability, ate), criteo, summaries, comparisons = loaded
    criteo_results, _, criteo_ate, _ = criteo
    claims = [
        *leak_claims(results, stability),
        *criteo_claims(criteo_results),
        *sizing_claims(summaries, ate["effect"], criteo_ate["effect"]),
        *model_claims(comparisons),
    ]
    return check_prose("marketing", prose_of(text), claims)
