"""Tests for the Criteo run: its balance check, and its committed results."""

import numpy as np
import pandas as pd
import pytest

from scripts.pinned_environment import reproduction_blockers
from scripts.run_criteo import (
    CRITEO_ROWS,
    METRICS,
    RESULTS,
    SAMPLE_SEED,
    treatment_balance,
)
from scripts.run_hillstrom import SPLIT_SEEDS, UNRANKED, evaluate, summarise
from uplift.criteo import CACHE, FEATURES, load_criteo
from uplift.registry import BASE_MODEL_FITTED, FITTED

COMMITTED = RESULTS / "criteo_results.csv"
SPLIT = SPLIT_SEEDS[2]
USERS = 20_000
# A held-out AUC this far from 0.5 is beyond the noise at USERS rows.
CLEARLY_PREDICTABLE = 0.6
NOISE = 0.03
BLOCKERS = reproduction_blockers()
if not CACHE.exists():
    BLOCKERS.append(f"{CACHE} not downloaded; run scripts/run_criteo.py once")


def features(rng: np.random.Generator) -> pd.DataFrame:
    return pd.DataFrame(rng.normal(size=(USERS, len(FEATURES))), columns=list(FEATURES))


def test_balance_sits_at_a_half_when_treatment_is_random():
    rng = np.random.default_rng(0)
    frame = features(rng).assign(treatment=rng.random(USERS) < 0.85)
    balance = treatment_balance(frame).iloc[0]
    assert abs(balance["auc"] - 0.5) < NOISE
    assert abs(balance["auc_shuffled"] - 0.5) < NOISE


def test_balance_detects_a_share_that_follows_the_features():
    rng = np.random.default_rng(0)
    frame = features(rng)
    share = np.where(frame["f0"] > 0, 0.95, 0.6)
    balance = treatment_balance(frame.assign(treatment=rng.random(USERS) < share)).iloc[0]
    assert balance["auc"] > CLEARLY_PREDICTABLE
    assert abs(balance["auc_shuffled"] - 0.5) < NOISE


def test_committed_results_cover_every_split_and_learner():
    results = pd.read_csv(COMMITTED)
    assert set(results["seed"]) == set(SPLIT_SEEDS)
    assert set(results["learner"]) == {*FITTED, UNRANKED}
    assert (results.groupby("seed").size() == len(FITTED) + 1).all()


def test_the_stability_file_follows_from_the_results():
    stored = pd.read_csv(RESULTS / "criteo_stability.csv", index_col="learner")
    recomputed = summarise(pd.read_csv(COMMITTED), METRICS)
    pd.testing.assert_frame_equal(recomputed, stored, check_dtype=False, rtol=1e-12)


@pytest.mark.skipif(bool(BLOCKERS), reason="; ".join(BLOCKERS))
def test_a_committed_split_reproduces():
    frame = load_criteo(rows=CRITEO_ROWS, seed=SAMPLE_SEED)
    rows = pd.DataFrame(
        evaluate(frame, list(FEATURES), SPLIT, learners=BASE_MODEL_FITTED)
    )
    rows = rows.drop(columns="profit_at_depth")
    committed = pd.read_csv(COMMITTED).query(
        "seed == @SPLIT and learner in @BASE_MODEL_FITTED or "
        "seed == @SPLIT and learner == @UNRANKED"
    )
    pd.testing.assert_frame_equal(rows, committed.reset_index(drop=True), rtol=1e-12)
