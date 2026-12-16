"""Which learners the benchmarks fit, compare and report.

Kept apart from learners.py because the uplift forest is built on its
BaseLearner, so learners.py cannot import the forest back.
"""

from uplift.learners import (
    ControlResponseModel,
    DRLearner,
    ResponseModel,
    SLearner,
    TLearner,
    XLearner,
)
from uplift.trees import UpliftForest

# Learners that wrap base models a caller can swap: the base-model check
# reruns exactly these on other base models.
BASE_MODEL_LEARNERS = {
    cls.name: cls for cls in (ResponseModel, SLearner, TLearner, XLearner, DRLearner)
}

# Every learner fitted and compared with the others.
LEARNERS = {**BASE_MODEL_LEARNERS, UpliftForest.name: UpliftForest}

# Fitted and scored alongside the learners but never compared with them.
DIAGNOSTICS = {ControlResponseModel.name: ControlResponseModel}

# What a run fits: every learner and diagnostic, or only those that can be
# rebuilt on other base models.
FITTED = {**LEARNERS, **DIAGNOSTICS}
BASE_MODEL_FITTED = {**BASE_MODEL_LEARNERS, **DIAGNOSTICS}
