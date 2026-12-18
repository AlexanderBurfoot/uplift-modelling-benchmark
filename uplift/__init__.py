"""Uplift modelling benchmark for marketing: learners, metrics and a synthetic oracle."""

from uplift.dgp import DGPConfig, generate
from uplift.learners import (
    ControlResponseModel,
    DRLearner,
    ResponseModel,
    SLearner,
    TLearner,
    XLearner,
)
from uplift.metrics import (
    effect_correlation,
    incremental_at_k,
    pehe,
    qini_auc,
    qini_coefficient,
    qini_curve,
)
from uplift.registry import BASE_MODEL_LEARNERS, DIAGNOSTICS, LEARNERS
from uplift.trees import UpliftForest, UpliftTree

__version__ = "1.1.0"

__all__ = [
    "DGPConfig",
    "generate",
    "LEARNERS",
    "BASE_MODEL_LEARNERS",
    "DIAGNOSTICS",
    "ResponseModel",
    "ControlResponseModel",
    "SLearner",
    "TLearner",
    "XLearner",
    "DRLearner",
    "UpliftForest",
    "UpliftTree",
    "qini_curve",
    "qini_auc",
    "qini_coefficient",
    "incremental_at_k",
    "pehe",
    "effect_correlation",
]
