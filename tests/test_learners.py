"""Tests for the meta-learners.

Behavioural, not numerical: an exact uplift estimate would pin the suite to
one sklearn version, whereas recovering the ordering of a known effect is
the property that has to hold.
"""

import numpy as np
import pytest
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression, Ridge

from uplift import metrics
from uplift.dgp import DGPConfig, feature_columns, generate
from uplift.learners import (
    ControlResponseModel,
    DRLearner,
    ResponseModel,
    SLearner,
    TLearner,
    XLearner,
    dr_pseudo_outcome,
)
from uplift.registry import BASE_MODEL_LEARNERS, DIAGNOSTICS, LEARNERS

UPLIFT_LEARNERS = (SLearner, TLearner, XLearner, DRLearner)


@pytest.fixture(scope="module")
def split():
    frame = generate(DGPConfig(n=12_000, effect_size=0.06, heterogeneity=1.5, seed=30))
    columns = feature_columns(frame)
    train = frame.sample(frac=0.7, random_state=1)
    test = frame.drop(train.index)
    return train, test, columns


def _fit(cls, train, columns):
    return cls().fit(train[columns].values, train["treatment"], train["outcome"])


@pytest.mark.parametrize("cls", UPLIFT_LEARNERS)
def test_predictions_have_one_value_per_row(cls, split):
    train, test, columns = split
    predictions = _fit(cls, train, columns).predict_uplift(test[columns].values)
    assert predictions.shape == (len(test),)
    assert np.isfinite(predictions).all()


@pytest.mark.parametrize("cls", UPLIFT_LEARNERS)
def test_learners_recover_the_ordering_of_the_true_effect(cls, split):
    train, test, columns = split
    predictions = _fit(cls, train, columns).predict_uplift(test[columns].values)
    correlation = metrics.effect_correlation(test["tau"], predictions)
    assert correlation > 0.3


@pytest.mark.parametrize("cls", UPLIFT_LEARNERS)
def test_learners_beat_random_targeting(cls, split):
    train, test, columns = split
    predictions = _fit(cls, train, columns).predict_uplift(test[columns].values)
    assert metrics.qini_auc(test["outcome"], test["treatment"], predictions) > 0


@pytest.mark.parametrize("cls", UPLIFT_LEARNERS)
def test_uplift_learners_rank_effects_better_than_a_response_model(cls, split):
    """The result the project exists to demonstrate.

    A response model ranks people by how likely they are to convert, which
    conflates persuadables with people who would have converted anyway.
    """
    train, test, columns = split
    uplift = _fit(cls, train, columns).predict_uplift(test[columns].values)
    response = _fit(ResponseModel, train, columns).predict_uplift(test[columns].values)
    assert metrics.effect_correlation(test["tau"], uplift) > metrics.effect_correlation(
        test["tau"], response
    )


def test_response_model_predicts_conversion_not_uplift(split):
    """Its output should track the baseline rate, not the effect."""
    train, test, columns = split
    predictions = _fit(ResponseModel, train, columns).predict_uplift(test[columns].values)
    assert metrics.effect_correlation(test["p0"], predictions) > 0.5
    assert (predictions >= 0).all()


@pytest.mark.parametrize("cls", UPLIFT_LEARNERS)
def test_estimates_are_closer_to_the_truth_than_a_zero_effect_baseline(cls, split):
    train, test, columns = split
    predictions = _fit(cls, train, columns).predict_uplift(test[columns].values)
    assert metrics.pehe(test["tau"], predictions) < metrics.pehe(
        test["tau"], np.zeros(len(test))
    )


@pytest.mark.parametrize("cls", UPLIFT_LEARNERS)
def test_a_single_arm_is_rejected(cls, split):
    train, _, columns = split
    with pytest.raises(ValueError):
        cls().fit(train[columns].values, np.ones(len(train)), train["outcome"])


@pytest.mark.parametrize("cls", UPLIFT_LEARNERS)
def test_mismatched_lengths_are_rejected(cls, split):
    train, _, columns = split
    with pytest.raises(ValueError):
        cls().fit(train[columns].values, train["treatment"][:-5], train["outcome"])


@pytest.mark.parametrize("cls", UPLIFT_LEARNERS)
def test_non_binary_treatment_is_rejected(cls, split):
    train, _, columns = split
    treatment = train["treatment"].copy()
    treatment.iloc[:10] = 2
    with pytest.raises(ValueError):
        cls().fit(train[columns].values, treatment, train["outcome"])


@pytest.mark.parametrize("cls", UPLIFT_LEARNERS)
def test_a_continuous_outcome_is_rejected_not_truncated(cls, split):
    train, _, columns = split
    spend = train["outcome"] * 12.5
    with pytest.raises(ValueError, match="0/1"):
        cls().fit(train[columns].values, train["treatment"], spend)


def test_x_learner_uses_the_observed_propensity_when_none_is_given(split):
    train, _, columns = split
    model = _fit(XLearner, train, columns)
    assert model.propensity_ == pytest.approx(train["treatment"].mean())


def test_x_learner_accepts_a_known_propensity(split):
    train, test, columns = split
    model = XLearner(propensity=0.5).fit(
        train[columns].values, train["treatment"], train["outcome"]
    )
    assert model.propensity_ == 0.5
    assert np.isfinite(model.predict_uplift(test[columns].values)).all()


def test_pseudo_outcome_matches_the_formula_by_hand():
    # e = 0.5, so the weight is +2 for treated and -2 for control. Effect
    # estimate 0.5 - 0.2 = 0.3. Treated, Y = 1: 0.3 + 2 * (1 - 0.5) = 1.3.
    # Control, Y = 0: 0.3 - 2 * (0 - 0.2) = 0.7.
    phi = dr_pseudo_outcome(
        mu0=np.array([0.2, 0.2]),
        mu1=np.array([0.5, 0.5]),
        treatment=np.array([1, 0]),
        y=np.array([1, 0]),
        propensity=0.5,
    )
    assert phi == pytest.approx([1.3, 0.7])


@pytest.mark.parametrize("treatment_share", [0.5, 0.15])
def test_pseudo_outcome_averages_to_the_true_effect_with_wrong_outcome_models(
    treatment_share,
):
    """The doubly robust property: outcome models that predict zero for
    everyone are badly wrong, yet the correction recovers the average
    effect because the assignment probability is known."""
    frame = generate(n=200_000, treatment_share=treatment_share, seed=5)
    wrong = np.zeros(len(frame))
    phi = dr_pseudo_outcome(
        wrong, wrong, frame["treatment"], frame["outcome"], treatment_share
    )
    standard_error = phi.std() / len(phi) ** 0.5
    assert abs(phi.mean() - frame["tau"].mean()) < 4 * standard_error


def test_dr_learner_uses_the_observed_propensity_when_none_is_given(split):
    train, _, columns = split
    model = _fit(DRLearner, train, columns)
    assert model.propensity_ == pytest.approx(train["treatment"].mean())


def test_dr_learner_is_reproducible(split):
    train, test, columns = split
    first = _fit(DRLearner, train, columns).predict_uplift(test[columns].values)
    second = _fit(DRLearner, train, columns).predict_uplift(test[columns].values)
    assert np.array_equal(first, second)


def test_learner_registry_is_complete():
    assert set(LEARNERS) == {
        "response",
        "s-learner",
        "t-learner",
        "x-learner",
        "dr-learner",
        "uplift-forest",
    }


def test_only_the_forest_has_no_base_models_to_swap():
    assert set(LEARNERS) - set(BASE_MODEL_LEARNERS) == {"uplift-forest"}


def test_the_control_only_model_is_a_diagnostic_not_a_learner():
    assert set(DIAGNOSTICS) == {ControlResponseModel.name}
    assert not set(DIAGNOSTICS) & set(LEARNERS)


def _with_treated_outcomes_flipped(train):
    flipped = train["outcome"].copy()
    treated = train["treatment"] == 1
    flipped[treated] = 1 - flipped[treated]
    return flipped


def test_control_only_model_ignores_treated_outcomes(split):
    """Flipping every treated outcome must leave its predictions unchanged."""
    train, test, columns = split
    flipped = _with_treated_outcomes_flipped(train)
    original = _fit(ControlResponseModel, train, columns).predict_uplift(
        test[columns].values
    )
    after = (
        ControlResponseModel()
        .fit(train[columns].values, train["treatment"], flipped)
        .predict_uplift(test[columns].values)
    )
    np.testing.assert_array_equal(original, after)


def test_ordinary_response_model_does_use_treated_outcomes(split):
    """The contrast that makes the previous test meaningful."""
    train, test, columns = split
    flipped = _with_treated_outcomes_flipped(train)
    original = _fit(ResponseModel, train, columns).predict_uplift(test[columns].values)
    after = (
        ResponseModel()
        .fit(train[columns].values, train["treatment"], flipped)
        .predict_uplift(test[columns].values)
    )
    assert not np.allclose(original, after)


def test_control_only_model_refuses_data_without_control_customers(split):
    train, _, columns = split
    with pytest.raises(ValueError, match="control"):
        ControlResponseModel().fit(
            train[columns].values, np.ones(len(train)), train["outcome"]
        )


# The learners and diagnostic built on base models a caller can swap.
WITH_BASE_MODELS = (*BASE_MODEL_LEARNERS.values(), *DIAGNOSTICS.values())


@pytest.mark.parametrize("cls", WITH_BASE_MODELS)
def test_an_ensemble_base_model_is_accepted(cls):
    # An unfitted forest raises when asked for its truth value, so a
    # "model or default" constructor would crash on it.
    forest = RandomForestClassifier(n_estimators=5, random_state=0)
    assert cls(forest).__dict__ != {}


@pytest.mark.parametrize("cls", WITH_BASE_MODELS)
def test_base_models_reach_the_models_that_are_fitted(cls):
    classifier = LogisticRegression(C=0.5)
    regressor = Ridge(alpha=2.0)
    learner = cls.from_base_models(classifier, regressor)
    held = list(vars(learner).values())
    assert classifier in held
    two_stage = cls in (XLearner, DRLearner)
    assert (regressor in held) == two_stage


@pytest.mark.parametrize("cls", WITH_BASE_MODELS)
def test_linear_base_models_still_fit_and_predict(cls, split):
    train, test, columns = split
    learner = cls.from_base_models(LogisticRegression(max_iter=1_000), Ridge())
    learner.fit(train[columns].values, train["treatment"], train["outcome"])
    predictions = learner.predict_uplift(test[columns].values)
    assert predictions.shape == (len(test),)
    assert np.isfinite(predictions).all()
