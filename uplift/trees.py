"""An uplift tree and an uplift random forest for 0/1 outcomes.

The tree splits where treated and control conversion differ most, measured
by Euclidean distance (Rzepakowski and Jaroszewicz 2012). The forest
averages trees grown on bootstrap samples, each split searching a random
subset of the features (Guelman, Guillén and Pérez-Marín 2015).

The split gain follows causalml's ED criterion term for term, so that
tests/test_reference.py can hold the two to the same tree:

- the divergence of a node is 2 (p_t - p_c)**2, from its treated and
  control conversion rates;
- a split's gain is w D(left) + (1 - w) D(right) - D(node), with w the
  share of the node sent left;
- the rates in the gain are shrunk towards the parent node's, with weight
  ``shrinkage`` in customers, and a group of at most
  ``min_samples_treatment`` takes the parent's rate outright;
- the gain is divided by causalml's normalisation factor, which penalises
  splits that send treated and control to the two sides unevenly;
- a leaf predicts its raw treated rate minus its raw control rate.

Unlike causalml, splits are searched over at most MAX_BINS quantile bins
per feature, as in scikit-learn's histogram gradient boosting, rather than
between every pair of distinct values. A feature with no more distinct
values than that is searched at exactly the same thresholds.

The defaults are causalml's, for UpliftTreeClassifier and
UpliftRandomForestClassifier, with two exceptions: the criterion is ED
where causalml defaults to KL, and the forest grows 100 trees.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np

from uplift.learners import BaseLearner, _as_array

MAX_BINS = 255
# Two-sample counts are smoothed by this much in the normalisation factor,
# and rates in its KL term are kept this far from 0 and 1, as in causalml.
COUNT_SMOOTHING = 0.1
KL_FLOOR = 1e-6
# A split must not lose more than rounding error, as in scikit-learn's
# tree builder, which causalml's kernel uses.
SPLIT_TOLERANCE = np.finfo(float).eps
LEAF = -1

# causalml's UpliftTreeClassifier defaults.
TREE_MAX_DEPTH = 3
TREE_SHRINKAGE = 100
# causalml's UpliftRandomForestClassifier defaults, but for the tree count.
FOREST_TREES = 100
FOREST_MAX_DEPTH = 5
FOREST_SHRINKAGE = 10
# Both.
MIN_SAMPLES_LEAF = 100
MIN_SAMPLES_TREATMENT = 10
SEED = 0


class Counts(NamedTuple):
    """Customers and conversions by arm, per node or per candidate child."""

    treated: np.ndarray
    treated_positive: np.ndarray
    control: np.ndarray
    control_positive: np.ndarray

    def __sub__(self, other: Counts) -> Counts:
        return Counts(*(mine - theirs for mine, theirs in zip(self, other, strict=True)))

    @property
    def total(self) -> np.ndarray:
        return self.treated + self.control


def require_finite(X: np.ndarray) -> None:
    """Refuse missing or infinite feature values.

    Binning has no place for them: a NaN would become a cut point of its own
    and sort into an arbitrary bin, without any error, so it is stopped here.
    """
    if not np.isfinite(X).all():
        raise ValueError(
            "X holds missing or infinite values; fill them before fitting or "
            "scoring an uplift tree or forest"
        )


def bin_edges(X: np.ndarray) -> list[np.ndarray]:
    """Per feature, the cut points between its bins.

    Midpoints between distinct values when there are at most MAX_BINS of
    them, otherwise quantiles.
    """
    require_finite(X)
    edges = []
    for column in X.T:
        distinct = np.unique(column)
        if len(distinct) <= MAX_BINS:
            edges.append((distinct[:-1] + distinct[1:]) / 2)
        else:
            quantiles = np.linspace(0, 1, MAX_BINS + 1)[1:-1]
            edges.append(np.unique(np.quantile(column, quantiles)))
    return edges


def apply_bins(X: np.ndarray, edges: list[np.ndarray]) -> np.ndarray:
    """Each value replaced by the number of its bin, 0 for the lowest."""
    require_finite(X)
    columns = [
        np.searchsorted(cuts, column, side="right")
        for column, cuts in zip(X.T, edges, strict=True)
    ]
    # At most MAX_BINS bins, so a byte holds every bin number.
    return np.column_stack(columns).astype(np.uint8)


def rates(counts: Counts) -> tuple[np.ndarray, np.ndarray]:
    """Raw treated and control conversion rates."""
    with np.errstate(divide="ignore", invalid="ignore"):
        return (
            counts.treated_positive / counts.treated,
            counts.control_positive / counts.control,
        )


def shrunk_rates(
    counts: Counts, toward: tuple[float, float], shrinkage: float, min_treatment: int
) -> tuple[np.ndarray, np.ndarray]:
    """Rates shrunk towards ``toward``; a group of at most ``min_treatment``
    takes ``toward`` outright."""
    pairs = [
        (counts.treated, counts.treated_positive, toward[0]),
        (counts.control, counts.control_positive, toward[1]),
    ]
    with np.errstate(divide="ignore", invalid="ignore"):
        return tuple(
            np.where(
                n > min_treatment,
                (positive + target * shrinkage) / (n + shrinkage),
                target,
            )
            for n, positive, target in pairs
        )


def divergence(treated_rate, control_rate):
    """Euclidean distance between two Bernoulli distributions."""
    return 2.0 * (treated_rate - control_rate) ** 2


def kl_divergence(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    """KL divergence of Bernoulli(p) from Bernoulli(q), as causalml computes it."""
    clipped = np.clip(q, KL_FLOOR, 1.0 - KL_FLOOR)
    with np.errstate(divide="ignore", invalid="ignore"):
        general = p * np.log(p / clipped) + (1 - p) * np.log((1 - p) / (1 - clipped))
    found = np.where(
        p == 0, -np.log(1 - clipped), np.where(p == 1, -np.log(clipped), general)
    )
    return np.where(q == 0, 0.0, found)


def plogp(p: np.ndarray) -> np.ndarray:
    """-p log p, taken as 0 at p = 0."""
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(p > 0, -p * np.log(p), 0.0)


def normalisation(node: Counts, right: Counts) -> np.ndarray:
    """causalml's normalisation factor for one treatment group, always >= 0.5.

    causalml builds it from the node and the child holding the higher
    values. With a single treatment group its weighted parts 1 and 2 add up
    to the unweighted term below.
    """
    customers = node.treated + node.control
    treated_share, control_share = node.treated / customers, node.control / customers
    treated_right = right.treated / (node.treated + COUNT_SMOOTHING)
    control_right = right.control / (node.control + COUNT_SMOOTHING)
    imbalance = (
        -treated_share
        * np.log(control_share)
        * kl_divergence(treated_right, control_right)
    )
    return (
        imbalance
        + treated_share * plogp(treated_right)
        + control_share * plogp(control_right)
        + 0.5
    )


def split_gains(
    node: Counts,
    left: Counts,
    node_rates: tuple[float, float],
    shrinkage: float,
    min_treatment: int,
) -> np.ndarray:
    """Normalised ED gain of each candidate split, before admissibility.

    A child group of exactly ``min_treatment`` customers is admissible but
    still takes the node's rate, as in causalml.
    """
    right = node - left
    left_rates = shrunk_rates(left, node_rates, shrinkage, min_treatment)
    right_rates = shrunk_rates(right, node_rates, shrinkage, min_treatment)
    share = left.total / node.total
    gain = (
        share * divergence(*left_rates)
        + (1 - share) * divergence(*right_rates)
        - divergence(*node_rates)
    )
    return gain / normalisation(node, right)


def cumulative_counts(codes: np.ndarray, treated: np.ndarray, y: np.ndarray) -> Counts:
    """Counts in the left child of each threshold: bins up to b go left.

    One threshold below each bin but the highest present.
    """
    size = int(codes.max()) + 1
    control = ~treated

    def running(weights: np.ndarray) -> np.ndarray:
        return np.cumsum(np.bincount(codes, weights=weights, minlength=size))[:-1]

    return Counts(
        running(treated.astype(float)),
        running(treated * y),
        running(control.astype(float)),
        running(control * y),
    )


def counts_of(treated: np.ndarray, y: np.ndarray) -> Counts:
    """Totals for one node."""
    control = ~treated
    return Counts(
        np.float64(treated.sum()),
        np.float64((treated * y).sum()),
        np.float64(control.sum()),
        np.float64((control * y).sum()),
    )


def bootstrap(rng: np.random.Generator, treatment: np.ndarray) -> np.ndarray:
    """Rows drawn with replacement, redrawn in the rare case one arm is missed."""
    while True:
        rows = rng.integers(0, len(treatment), len(treatment))
        drawn = treatment[rows].sum()
        if 0 < drawn < len(rows):
            return rows


def features_per_split(max_features, n_features: int) -> int | None:
    """How many features a split searches; None means all of them."""
    if max_features is None:
        return None
    if max_features == "sqrt":
        return max(1, int(np.sqrt(n_features)))
    return min(int(max_features), n_features)


class UpliftTree(BaseLearner):
    """One uplift tree.

    Unstable on its own, since the uplift signal is a difference between
    two noisy rates and every split rests on the first. Kept as a learner
    so that it can be reported as a diagnostic beside the forest.
    """

    name = "uplift-tree"

    def __init__(
        self,
        max_depth: int = TREE_MAX_DEPTH,
        min_samples_leaf: int = MIN_SAMPLES_LEAF,
        min_samples_treatment: int = MIN_SAMPLES_TREATMENT,
        shrinkage: float = TREE_SHRINKAGE,
        max_features=None,
        random_state: int = SEED,
    ):
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.min_samples_treatment = min_samples_treatment
        self.shrinkage = shrinkage
        self.max_features = max_features
        self.random_state = random_state

    @classmethod
    def from_base_models(cls, classifier, regressor):
        raise TypeError(f"{cls.__name__} has no base models to replace")

    def fit(self, X, treatment, y):
        X, treatment, y = self._check(X, treatment, y)
        self.edges_ = bin_edges(X)
        rng = np.random.default_rng(self.random_state)
        return self.fit_binned(apply_bins(X, self.edges_), treatment, y, rng)

    def fit_binned(self, binned, treatment, y, rng: np.random.Generator):
        """Grow on features already binned, drawing feature subsets from ``rng``."""
        self._binned, self._treated, self._y = (
            binned,
            treatment.astype(bool),
            y.astype(float),
        )
        self._rng = rng
        self._searched = features_per_split(self.max_features, binned.shape[1])
        self._nodes: list[list] = []
        self._grow(np.arange(len(y)), depth=0, parent_rates=None)
        columns = list(zip(*self._nodes, strict=True))
        self.feature_, self.cut_, self.left_, self.right_ = (
            np.array(column, dtype=np.intp) for column in columns[:4]
        )
        self.value_, self.depth_ = np.array(columns[4]), np.array(columns[5])
        del self._binned, self._treated, self._y, self._rng, self._nodes
        return self

    def _grow(self, rows: np.ndarray, depth: int, parent_rates) -> int:
        """Add the node holding ``rows`` and, unless it is a leaf, its children."""
        counts = counts_of(self._treated[rows], self._y[rows])
        raw = rates(counts)
        node_rates = raw
        if parent_rates is not None:
            node_rates = shrunk_rates(
                counts, parent_rates, self.shrinkage, self.min_samples_treatment
            )
        node = len(self._nodes)
        self._nodes.append([LEAF, 0, LEAF, LEAF, float(raw[0] - raw[1]), depth])
        split = (
            None
            if depth >= self.max_depth
            else self._best_split(rows, counts, node_rates)
        )
        if split is None:
            return node
        feature, cut = split
        goes_left = self._binned[rows, feature] <= cut
        left = self._grow(rows[goes_left], depth + 1, node_rates)
        right = self._grow(rows[~goes_left], depth + 1, node_rates)
        self._nodes[node][:4] = [feature, cut, left, right]
        return node

    def _candidates(self, n_features: int) -> np.ndarray:
        if self._searched is None:
            return np.arange(n_features)
        return self._rng.choice(n_features, size=self._searched, replace=False)

    def _best_split(self, rows, node: Counts, node_rates) -> tuple[int, int] | None:
        """The admissible split with the highest gain, if it gains at all."""
        treated, y = self._treated[rows], self._y[rows]
        best_gain, best = -np.inf, None
        for feature in self._candidates(self._binned.shape[1]):
            left = cumulative_counts(self._binned[rows, feature], treated, y)
            if len(left.treated) == 0:
                continue
            gains = split_gains(
                node, left, node_rates, self.shrinkage, self.min_samples_treatment
            )
            gains = np.where(self._admissible(node, left), gains, -np.inf)
            cut = int(np.argmax(gains))
            if gains[cut] > best_gain:
                best_gain, best = gains[cut], (int(feature), cut)
        if best is None or best_gain + SPLIT_TOLERANCE < 0:
            return None
        return best

    def _admissible(self, node: Counts, left: Counts) -> np.ndarray:
        """Splits leaving each child enough customers, and enough of each arm."""
        right = node - left
        big_enough = (left.total >= self.min_samples_leaf) & (
            right.total >= self.min_samples_leaf
        )
        smallest = np.minimum.reduce(
            [left.treated, left.control, right.treated, right.control]
        )
        return big_enough & (smallest >= self.min_samples_treatment)

    def leaves_binned(self, binned: np.ndarray) -> np.ndarray:
        """The leaf each row of already-binned features lands in."""
        node = np.zeros(len(binned), dtype=np.intp)
        for _ in range(self.max_depth):
            feature = self.feature_[node]
            internal = np.flatnonzero(feature != LEAF)
            if len(internal) == 0:
                break
            at = node[internal]
            goes_left = binned[internal, feature[internal]] <= self.cut_[at]
            node[internal] = np.where(goes_left, self.left_[at], self.right_[at])
        return node

    def apply(self, X) -> np.ndarray:
        """The leaf each row of ``X`` lands in."""
        return self.leaves_binned(apply_bins(_as_array(X), self.edges_))

    def predict_uplift(self, X) -> np.ndarray:
        return self.value_[self.apply(X)]


class UpliftForest(BaseLearner):
    """Uplift random forest: the mean of trees on bootstrap samples.

    Trees are grown one after another from seeds spawned off
    ``random_state``, so a fit does not depend on thread scheduling.
    """

    name = "uplift-forest"

    def __init__(
        self,
        n_trees: int = FOREST_TREES,
        max_depth: int = FOREST_MAX_DEPTH,
        min_samples_leaf: int = MIN_SAMPLES_LEAF,
        min_samples_treatment: int = MIN_SAMPLES_TREATMENT,
        shrinkage: float = FOREST_SHRINKAGE,
        max_features="sqrt",
        random_state: int = SEED,
    ):
        self.n_trees = n_trees
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.min_samples_treatment = min_samples_treatment
        self.shrinkage = shrinkage
        self.max_features = max_features
        self.random_state = random_state

    @classmethod
    def from_base_models(cls, classifier, regressor):
        raise TypeError(f"{cls.__name__} has no base models to replace")

    def fit(self, X, treatment, y):
        X, treatment, y = self._check(X, treatment, y)
        self.edges_ = bin_edges(X)
        binned = apply_bins(X, self.edges_)
        seeds = np.random.SeedSequence(self.random_state).spawn(self.n_trees)
        self.trees_ = [
            self._fit_tree(binned, treatment, y, np.random.default_rng(seed))
            for seed in seeds
        ]
        return self

    def _fit_tree(self, binned, treatment, y, rng: np.random.Generator) -> UpliftTree:
        rows = bootstrap(rng, treatment)
        tree = UpliftTree(
            max_depth=self.max_depth,
            min_samples_leaf=self.min_samples_leaf,
            min_samples_treatment=self.min_samples_treatment,
            shrinkage=self.shrinkage,
            max_features=self.max_features,
        )
        tree.edges_ = self.edges_
        return tree.fit_binned(binned[rows], treatment[rows], y[rows], rng)

    def predict_uplift(self, X) -> np.ndarray:
        binned = apply_bins(_as_array(X), self.edges_)
        return np.mean(
            [tree.value_[tree.leaves_binned(binned)] for tree in self.trees_], axis=0
        )
