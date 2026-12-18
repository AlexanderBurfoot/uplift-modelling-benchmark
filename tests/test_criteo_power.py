"""Tests for the Criteo sample-size run: separate draws and their summary.

The claim the run rests on is that no user appears in two draws of one
size, so each draw is an independent experiment. That is checked here on a
small frame; the committed run is checked against its summary.
"""

from itertools import islice

import numpy as np
import pandas as pd
import pytest

from scripts.pinned_environment import reproduction_blockers
from scripts.run_criteo_power import draw_count, separate_draws, summarise
from scripts.run_hillstrom import RESULTS, SPLIT_SEEDS, UNRANKED, evaluate
from scripts.run_power import SIZES
from uplift.criteo import CACHE, FEATURES, load_criteo
from uplift.registry import BASE_MODEL_FITTED

POPULATION = 1_000
# One committed draw to refit: small enough to be quick, not the first.
REFIT_SIZE = 20_000
REFIT_DRAW = 3
BLOCKERS = reproduction_blockers()
if not CACHE.exists():
    BLOCKERS.append(f"{CACHE} not downloaded; run scripts/run_criteo.py once")


@pytest.fixture(scope="module")
def frame():
    return pd.DataFrame({"user": np.arange(POPULATION)})


@pytest.mark.parametrize(
    ("n", "wanted", "expected"),
    [(50, 20, 20), (100, 20, 10), (300, 20, 3), (1_000, 20, 1), (1_001, 20, 0)],
)
def test_draw_count_is_as_many_as_fit_up_to_the_number_wanted(n, wanted, expected):
    assert draw_count(POPULATION, n, wanted) == expected


def test_no_user_is_in_two_draws_of_one_size(frame):
    draws = list(separate_draws(frame, 100, 20))
    assert len(draws) == 10
    users = np.concatenate([draw["user"].to_numpy() for draw in draws])
    assert len(users) == len(set(users)) == POPULATION


def test_each_draw_has_the_size_asked_for(frame):
    assert {len(draw) for draw in separate_draws(frame, 70, 20)} == {70}


def test_draws_at_different_sizes_are_shuffled_differently(frame):
    first_small = next(separate_draws(frame, 100, 1))["user"].to_numpy()
    first_large = next(separate_draws(frame, 200, 1))["user"].to_numpy()
    assert not np.array_equal(first_small, first_large[:100])


def test_the_draws_are_repeatable(frame):
    once = [draw.index.tolist() for draw in separate_draws(frame, 100, 5)]
    again = [draw.index.tolist() for draw in separate_draws(frame, 100, 5)]
    assert once == again


def committed():
    path = RESULTS / "criteo_power_results.csv"
    if not path.exists():
        pytest.skip("run scripts/run_criteo_power.py first")
    results = pd.read_csv(path)
    summary = pd.read_csv(RESULTS / "criteo_power_summary.csv", index_col=[0, 1])
    return results, summary


def test_the_committed_run_has_every_draw_that_fits():
    results, _ = committed()
    per_size = results.groupby("n")["seed"].nunique()
    # The A/B result counts every user, the population the draws come from.
    population = pd.read_csv(RESULTS / "criteo_ate.csv")["customers"].item()
    expected = {n: draw_count(population, n, len(SPLIT_SEEDS)) for n in SIZES}
    assert per_size.to_dict() == expected


def test_the_committed_summary_matches_the_committed_results():
    results, summary = committed()
    recomputed = summarise(results)
    assert recomputed.index.equals(summary.index)
    assert np.allclose(
        recomputed.to_numpy(dtype=float), summary.to_numpy(dtype=float), equal_nan=True
    )


def test_the_summary_keeps_the_interval():
    _, summary = committed()
    assert summary["ci95_half_width"].notna().all()
    assert summary["p_value"].notna().all()


@pytest.mark.skipif(bool(BLOCKERS), reason="; ".join(BLOCKERS))
def test_a_committed_draw_reproduces():
    """The boosted learners on one draw; the forest is left to the full run."""
    results, _ = committed()
    draws = separate_draws(load_criteo(), REFIT_SIZE, len(SPLIT_SEEDS))
    draw = next(islice(draws, REFIT_DRAW, None))
    seed = SPLIT_SEEDS[REFIT_DRAW]
    rows = pd.DataFrame(
        evaluate(draw, list(FEATURES), seed, learners=BASE_MODEL_FITTED)
    ).drop(columns="profit_at_depth")
    kept = {*BASE_MODEL_FITTED, UNRANKED}
    committed_rows = results[
        (results["n"] == REFIT_SIZE)
        & (results["seed"] == seed)
        & results["learner"].isin(kept)
    ].drop(columns="n")
    pd.testing.assert_frame_equal(rows, committed_rows.reset_index(drop=True), rtol=1e-12)
