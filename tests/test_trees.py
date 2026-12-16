"""Tests for uplift/trees.py, the uplift tree and forest.

tests/test_reference.py holds the tree to causalml's on the same data. These
run everywhere and check the behaviour that does not need causalml to judge.
"""

import numpy as np
import pytest

from uplift.trees import (
    MAX_BINS,
    Counts,
    UpliftForest,
    UpliftTree,
    apply_bins,
    bin_edges,
    bootstrap,
    normalisation,
    split_gains,
)

POPULATION = 20_000
BASE_RATE = 0.3
STEP_EFFECT = 0.2
STEP_AT = 0.5
# Within this of the true cut and the true effect on each side of it.
CUT_ALLOWANCE = 0.02
EFFECT_ALLOWANCE = 0.03
# Leaf floors for the admissibility test, on arms this unbalanced.
UNBALANCED_SHARE = 0.1
MIN_LEAF = 100
MIN_ARM = 50


@pytest.fixture(scope="module")
def step():
    """Uplift of STEP_EFFECT above STEP_AT on the first feature, none below."""
    rng = np.random.default_rng(1)
    X = rng.uniform(size=(POPULATION, 4))
    treatment = rng.integers(0, 2, POPULATION)
    effect = np.where(X[:, 0] > STEP_AT, STEP_EFFECT, 0.0)
    y = (rng.uniform(size=POPULATION) < BASE_RATE + treatment * effect).astype(int)
    return X, treatment, y


def test_few_distinct_values_get_a_bin_each():
    column = np.array([3.0, 1.0, 2.0, 1.0, 3.0])
    binned = apply_bins(column[:, None], bin_edges(column[:, None]))
    assert binned.ravel().tolist() == [2, 0, 1, 0, 2]


def test_many_distinct_values_share_at_most_max_bins():
    column = np.random.default_rng(0).normal(size=(10 * MAX_BINS, 1))
    binned = apply_bins(column, bin_edges(column))
    assert len(np.unique(binned)) <= MAX_BINS


def test_a_tree_splits_where_the_effect_changes(step):
    X, treatment, y = step
    tree = UpliftTree(max_depth=1).fit(X, treatment, y)
    assert tree.feature_[0] == 0
    assert abs(tree.edges_[0][tree.cut_[0]] - STEP_AT) < CUT_ALLOWANCE
    below, above = tree.value_[tree.left_[0]], tree.value_[tree.right_[0]]
    assert abs(below) < EFFECT_ALLOWANCE
    assert abs(above - STEP_EFFECT) < EFFECT_ALLOWANCE


def test_every_leaf_holds_enough_customers_of_each_arm(step):
    """With a tenth treated, a leaf of MIN_LEAF customers would hold about a
    tenth of MIN_ARM treated, so the per-arm floor is what shapes the tree."""
    X, _, _ = step
    rng = np.random.default_rng(3)
    treatment = (rng.uniform(size=POPULATION) < UNBALANCED_SHARE).astype(int)
    effect = np.where(X[:, 0] > STEP_AT, STEP_EFFECT, 0.0)
    y = (rng.uniform(size=POPULATION) < BASE_RATE + treatment * effect).astype(int)
    tree = UpliftTree(
        max_depth=8, min_samples_leaf=MIN_LEAF, min_samples_treatment=MIN_ARM
    )
    leaves = tree.fit(X, treatment, y).apply(X)
    for leaf in np.unique(leaves):
        arms = treatment[leaves == leaf]
        assert len(arms) >= MIN_LEAF
        assert min(arms.sum(), len(arms) - arms.sum()) >= MIN_ARM


def test_a_tree_grows_no_deeper_than_allowed(step):
    X, treatment, y = step
    assert UpliftTree(max_depth=2).fit(X, treatment, y).depth_.max() <= 2


def test_a_tree_of_depth_zero_predicts_the_overall_uplift(step):
    X, treatment, y = step
    overall = y[treatment == 1].mean() - y[treatment == 0].mean()
    predicted = UpliftTree(max_depth=0).fit(X, treatment, y).predict_uplift(X)
    assert np.allclose(predicted, overall)


def test_constant_features_leave_a_single_leaf():
    rng = np.random.default_rng(2)
    treatment, y = rng.integers(0, 2, 1000), rng.integers(0, 2, 1000)
    tree = UpliftTree().fit(np.ones((1000, 3)), treatment, y)
    assert len(tree.value_) == 1


def test_a_split_that_separates_the_effect_gains():
    node = Counts(*(np.float64(v) for v in (1000, 400, 1000, 200)))
    separating = Counts(
        np.array([500.0]), np.array([100.0]), np.array([500.0]), np.array([100.0])
    )
    uniform = Counts(
        np.array([500.0]), np.array([200.0]), np.array([500.0]), np.array([100.0])
    )
    rates = (0.4, 0.2)
    assert split_gains(node, separating, rates, shrinkage=0, min_treatment=0)[0] > 0
    assert split_gains(node, uniform, rates, shrinkage=0, min_treatment=0)[
        0
    ] == pytest.approx(0)


def test_an_uneven_split_of_the_arms_is_penalised_more():
    node = Counts(*(np.float64(v) for v in (1000, 300, 1000, 300)))
    even = Counts(
        np.array([500.0]), np.array([150.0]), np.array([500.0]), np.array([150.0])
    )
    uneven = Counts(
        np.array([800.0]), np.array([240.0]), np.array([200.0]), np.array([60.0])
    )
    factors = normalisation(node, node - even)[0], normalisation(node, node - uneven)[0]
    assert factors[0] >= 0.5
    assert factors[1] > factors[0]


def test_the_same_seed_grows_the_same_forest_and_another_seed_does_not(step):
    X, treatment, y = step
    first = UpliftForest(n_trees=5).fit(X, treatment, y).predict_uplift(X)
    again = UpliftForest(n_trees=5).fit(X, treatment, y).predict_uplift(X)
    other = UpliftForest(n_trees=5, random_state=1).fit(X, treatment, y).predict_uplift(X)
    assert np.array_equal(first, again)
    assert not np.array_equal(first, other)


def test_a_forest_recovers_the_step(step):
    X, treatment, y = step
    predicted = UpliftForest().fit(X, treatment, y).predict_uplift(X)
    above = X[:, 0] > STEP_AT
    assert abs(predicted[~above].mean()) < EFFECT_ALLOWANCE
    assert abs(predicted[above].mean() - STEP_EFFECT) < EFFECT_ALLOWANCE


def test_a_bootstrap_always_holds_both_arms():
    treatment = np.array([1] + [0] * 9)
    rng = np.random.default_rng(0)
    for _ in range(50):
        drawn = treatment[bootstrap(rng, treatment)]
        assert 0 < drawn.sum() < len(drawn)


@pytest.mark.parametrize("learner", [UpliftTree, UpliftForest])
def test_trees_have_no_base_models_to_replace(learner):
    with pytest.raises(TypeError):
        learner.from_base_models(None, None)


@pytest.mark.parametrize("learner", [UpliftTree, UpliftForest])
def test_trees_refuse_an_outcome_that_is_not_zero_or_one(learner, step):
    X, treatment, y = step
    with pytest.raises(ValueError):
        learner().fit(X, treatment, y * 2.5)


@pytest.mark.parametrize("learner", [UpliftTree, UpliftForest])
@pytest.mark.parametrize("bad", [np.nan, np.inf])
def test_trees_refuse_missing_or_infinite_features_when_fitting(learner, bad, step):
    X, treatment, y = step
    X = X.copy()
    X[::7, 0] = bad
    with pytest.raises(ValueError, match="missing or infinite"):
        learner().fit(X, treatment, y)


@pytest.mark.parametrize("learner", [UpliftTree, UpliftForest])
def test_trees_refuse_missing_features_when_scoring(learner, step):
    X, treatment, y = step
    fitted = learner(**({"n_trees": 2} if learner is UpliftForest else {}))
    fitted.fit(X, treatment, y)
    X = X.copy()
    X[0, 0] = np.nan
    with pytest.raises(ValueError, match="missing or infinite"):
        fitted.predict_uplift(X)
