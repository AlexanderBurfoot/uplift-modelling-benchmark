"""Check the learners against causalml's implementations of the same methods.

The other learner tests only show that the code is self-consistent. These
fit causalml's learners with the same gradient-boosting base models on the
same data and require the same answer, so a misreading of a method would
have to be shared with an independent implementation to pass. The uplift
tree is held to causalml's tree on features both search at the same
thresholds, and the forest to causalml's forest on how well it ranks.

Skipped unless causalml is installed. causalml 0.18 ships wheels for
Python 3.11 and 3.12 only and does not import under scikit-learn 1.10, so
these run in a separate environment built on the result lock:

    python3.12 -m venv .venv-reference
    .venv-reference/bin/pip install -e ".[dev,reference]" -r requirements-results.txt
    .venv-reference/bin/python -m pytest tests/test_reference.py
"""

import warnings

import numpy as np
import pytest

with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    meta = pytest.importorskip("causalml.inference.meta")
    trees = pytest.importorskip("causalml.inference.tree")

from scipy.stats import pearsonr  # noqa: E402
from sklearn.model_selection import KFold  # noqa: E402

from uplift.dgp import feature_columns, generate  # noqa: E402
from uplift.learners import (  # noqa: E402
    DRLearner,
    TLearner,
    XLearner,
    _default_classifier,
    _default_regressor,
    dr_pseudo_outcome,
)
from uplift.trees import (  # noqa: E402
    FOREST_MAX_DEPTH,
    FOREST_SHRINKAGE,
    FOREST_TREES,
    MIN_SAMPLES_LEAF,
    MIN_SAMPLES_TREATMENT,
    TREE_MAX_DEPTH,
    TREE_SHRINKAGE,
    UpliftForest,
    UpliftTree,
    features_per_split,
)

POPULATION = 20_000
TRAIN_FRACTION = 0.7
SEED = 3
# causalml's DR-learner rotates three folds: one unused here (it would fit
# a propensity model, but the propensity is known), one for the outcome
# models, one for the effect model, and averages the three effect models.
CAUSALML_FOLDS = 3
# Ours ranks people at least about as well as causalml's DR-learner. Each
# fit is one draw, so a small allowance separates design from noise.
RANKING_ALLOWANCE = 0.05
# Whole-number features with this many values: fewer than our tree's bins,
# so it searches exactly the thresholds causalml's does.
DISCRETE_LEVELS = 10
DISCRETE_FEATURES = 6
CONTROL = "control"


@pytest.fixture(scope="module", params=[0.5, 0.15], ids=["balanced", "15pct_treated"])
def experiment(request):
    frame = generate(n=POPULATION, treatment_share=request.param, seed=SEED)
    columns = feature_columns(frame)
    train = frame.sample(frac=TRAIN_FRACTION, random_state=0)
    test = frame.drop(train.index)
    X = train[columns].values
    treatment, y = train["treatment"].values, train["outcome"].values
    return X, treatment, y, test[columns].values, test["tau"].values


def test_t_learner_matches_causalml_exactly(experiment):
    X, treatment, y, X_test, _ = experiment
    ours = TLearner().fit(X, treatment, y).predict_uplift(X_test)
    theirs = meta.BaseTClassifier(learner=_default_classifier())
    theirs.fit(X, treatment, y)
    np.testing.assert_allclose(ours, theirs.predict(X_test).ravel(), atol=1e-12)


def test_x_learner_matches_causalml_exactly_given_the_same_propensity(experiment):
    """causalml fits a propensity model unless given one; the known treated
    share is passed to both, so any difference is in the method itself."""
    X, treatment, y, X_test, _ = experiment
    share = treatment.mean()
    ours = XLearner().fit(X, treatment, y).predict_uplift(X_test)
    theirs = meta.BaseXClassifier(
        outcome_learner=_default_classifier(), effect_learner=_default_regressor()
    )
    theirs.fit(X, treatment, y, p=np.full(len(X), share))
    predicted = theirs.predict(X_test, p=np.full(len(X_test), share)).ravel()
    np.testing.assert_allclose(ours, predicted, atol=1e-12)


def causalml_dr(X, treatment, y, share):
    """causalml's DR-learner with regressors throughout and the known share.

    It calls predict(), not predict_proba(), on its outcome models, so they
    have to be regressors; a classifier would return class labels.
    """
    model = meta.BaseDRLearner(
        control_outcome_learner=_default_regressor(),
        treatment_outcome_learner=_default_regressor(),
        treatment_effect_learner=_default_regressor(),
    )
    model.fit(X, treatment, y, p=np.full(len(X), share), seed=0)
    return model


def dr_in_causalml_layout(X, treatment, y, share, X_test):
    """Our pseudo-outcome inside causalml's fold rotation, for a like-for-like check."""
    splitter = KFold(CAUSALML_FOLDS, shuffle=True, random_state=0)
    folds = [rows for _, rows in splitter.split(y)]
    predictions = []
    for fold in range(CAUSALML_FOLDS):
        outcome_rows = folds[(fold + 1) % CAUSALML_FOLDS]
        effect_rows = folds[(fold + 2) % CAUSALML_FOLDS]
        arms = {}
        for arm in (0, 1):
            rows = outcome_rows[treatment[outcome_rows] == arm]
            arms[arm] = _default_regressor().fit(X[rows], y[rows]).predict(X[effect_rows])
        pseudo = dr_pseudo_outcome(
            arms[0], arms[1], treatment[effect_rows], y[effect_rows], share
        )
        effect = _default_regressor().fit(X[effect_rows], pseudo)
        predictions.append(effect.predict(X_test))
    return np.mean(predictions, axis=0)


def test_dr_pseudo_outcome_matches_causalml_exactly_in_its_fold_layout(experiment):
    """Our fold design differs from causalml's, so the learners cannot be
    compared directly. Placed in causalml's layout, our pseudo-outcome has
    to reproduce its predictions exactly."""
    X, treatment, y, X_test, _ = experiment
    share = treatment.mean()
    theirs = causalml_dr(X, treatment, y, share).predict(X_test).ravel()
    ours = dr_in_causalml_layout(X, treatment, y, share, X_test)
    np.testing.assert_allclose(ours, theirs, atol=1e-12)


def test_our_dr_design_ranks_the_true_effect_as_well_as_causalmls(experiment):
    """DR predictions are noisy, so two valid fold designs disagree person by
    person. What must hold is that ours tracks the true effect at least as
    well, give or take a single draw's noise."""
    X, treatment, y, X_test, tau = experiment
    share = treatment.mean()
    ours = DRLearner().fit(X, treatment, y).predict_uplift(X_test)
    theirs = causalml_dr(X, treatment, y, share).predict(X_test).ravel()
    ours_tracks = pearsonr(ours, tau).statistic
    assert ours_tracks >= pearsonr(theirs, tau).statistic - RANKING_ALLOWANCE


@pytest.fixture(scope="module")
def discrete():
    """Effects and base rates that step with whole-number features."""
    rng = np.random.default_rng(7)
    X = rng.integers(0, DISCRETE_LEVELS, size=(POPULATION, DISCRETE_FEATURES)).astype(
        float
    )
    treatment = rng.integers(0, 2, POPULATION)
    top = DISCRETE_LEVELS - 1
    effect = 0.04 * (X[:, 0] > 4) - 0.03 * (X[:, 1] > 6) + 0.01 * X[:, 2] / top
    rate = 0.15 + 0.02 * X[:, 3] / top + treatment * effect
    y = (rng.uniform(size=POPULATION) < rate).astype(int)
    return X, treatment, y


def arm_names(treatment):
    return np.where(treatment == 1, "treatment", CONTROL)


@pytest.mark.parametrize(
    "depth, shrinkage",
    [
        (1, TREE_SHRINKAGE),
        (TREE_MAX_DEPTH, TREE_SHRINKAGE),
        (FOREST_MAX_DEPTH, FOREST_SHRINKAGE),
    ],
)
def test_uplift_tree_matches_causalml_exactly_where_both_search_the_same_cuts(
    discrete, depth, shrinkage
):
    """Same divergence, gain, shrinkage, normalisation and leaf rules: the
    same tree, leaf for leaf, at the tree's and the forest's settings."""
    X, treatment, y = discrete
    theirs = trees.UpliftTreeClassifier(
        control_name=CONTROL,
        evaluationFunction="ED",
        max_depth=depth,
        min_samples_leaf=MIN_SAMPLES_LEAF,
        min_samples_treatment=MIN_SAMPLES_TREATMENT,
        n_reg=shrinkage,
        normalization=True,
        random_state=0,
    ).fit(X, arm_names(treatment), y)
    by_arm = theirs.predict(X)
    ours = UpliftTree(max_depth=depth, shrinkage=shrinkage).fit(X, treatment, y)
    np.testing.assert_allclose(
        ours.predict_uplift(X), by_arm[:, 1] - by_arm[:, 0], atol=1e-12
    )


def test_our_uplift_forest_ranks_the_true_effect_as_well_as_causalmls(experiment):
    """On continuous features our bins search fewer cuts and the bootstrap
    draws differ, so the forests agree only roughly. Ours must track the
    true effect at least as well, give or take a single draw's noise."""
    X, treatment, y, X_test, tau = experiment
    ours = UpliftForest().fit(X, treatment, y).predict_uplift(X_test)
    theirs = trees.UpliftRandomForestClassifier(
        control_name=CONTROL,
        n_estimators=FOREST_TREES,
        evaluationFunction="ED",
        max_depth=FOREST_MAX_DEPTH,
        min_samples_leaf=MIN_SAMPLES_LEAF,
        min_samples_treatment=MIN_SAMPLES_TREATMENT,
        n_reg=FOREST_SHRINKAGE,
        max_features=features_per_split("sqrt", X.shape[1]),
        random_state=0,
    ).fit(X, arm_names(treatment), y)
    theirs_predicted = np.asarray(theirs.predict(X_test)).ravel()
    ours_tracks = pearsonr(ours, tau).statistic
    assert ours_tracks >= pearsonr(theirs_predicted, tau).statistic - RANKING_ALLOWANCE
