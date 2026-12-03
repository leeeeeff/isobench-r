from __future__ import annotations

from collections.abc import Callable
from functools import lru_cache

import numpy as np
from scipy.stats import rankdata, spearmanr


def _arrays(y, score, weight=None):
    y = np.asarray(y, dtype=float)
    score = np.asarray(score, dtype=float)
    weight = np.ones_like(y) if weight is None else np.asarray(weight, dtype=float)
    mask = np.isfinite(y) & np.isfinite(score) & np.isfinite(weight) & (weight >= 0)
    return y[mask], score[mask], weight[mask]


def weighted_average_precision(y, score, weight=None) -> float:
    y, score, weight = _arrays(y, score, weight)
    positive_weight = float(np.sum(weight * (y == 1)))
    if positive_weight <= 0 or np.sum(weight * (y == 0)) <= 0:
        return float("nan")
    order = np.argsort(-score, kind="mergesort")
    y, score, weight = y[order], score[order], weight[order]
    true_positive = np.cumsum(weight * (y == 1))
    predicted_positive = np.cumsum(weight)
    # A threshold includes every observation with the same score. Computing only
    # at tie-group boundaries makes AP invariant to row order within a tie.
    boundaries = np.r_[np.flatnonzero(score[:-1] != score[1:]), len(score) - 1]
    group_positive = np.add.reduceat(weight * (y == 1), np.r_[0, boundaries[:-1] + 1])
    precision = true_positive[boundaries] / np.maximum(predicted_positive[boundaries], 1e-15)
    return float(np.sum(precision * group_positive) / positive_weight)


def weighted_auroc(y, score, weight=None) -> float:
    y, score, weight = _arrays(y, score, weight)
    positive = float(np.sum(weight * (y == 1)))
    negative = float(np.sum(weight * (y == 0)))
    if positive <= 0 or negative <= 0:
        return float("nan")
    order = np.argsort(score, kind="mergesort")
    y, score, weight = y[order], score[order], weight[order]
    concordance = 0.0
    negative_below = 0.0
    for value in np.unique(score):
        group = score == value
        pos_weight = float(np.sum(weight[group] * (y[group] == 1)))
        neg_weight = float(np.sum(weight[group] * (y[group] == 0)))
        concordance += pos_weight * negative_below + 0.5 * pos_weight * neg_weight
        negative_below += neg_weight
    return concordance / (positive * negative)


def fmax_score(y, score, weight=None) -> float:
    y, score, weight = _arrays(y, score, weight)
    if np.sum(weight * (y == 1)) <= 0:
        return float("nan")
    order = np.argsort(-score, kind="mergesort")
    y, score, weight = y[order], score[order], weight[order]
    tp = np.cumsum(weight * (y == 1))
    fp = np.cumsum(weight * (y == 0))
    fn = tp[-1] - tp
    denominator = 2 * tp + fp + fn
    f1 = np.divide(2 * tp, denominator, out=np.zeros_like(tp), where=denominator > 0)
    boundaries = np.r_[np.flatnonzero(score[:-1] != score[1:]), len(score) - 1]
    return float(np.max(f1[boundaries]))


def expected_calibration_error(y, score, weight=None, bins: int = 10) -> float:
    y, score, weight = _arrays(y, score, weight)
    if not len(y):
        return float("nan")
    score = np.clip(score, 0, 1)
    indices = np.minimum((score * bins).astype(int), bins - 1)
    total = float(np.sum(weight))
    error = 0.0
    for index in range(bins):
        mask = indices == index
        if not mask.any():
            continue
        mass = float(np.sum(weight[mask]))
        observed = float(np.average(y[mask], weights=weight[mask]))
        predicted = float(np.average(score[mask], weights=weight[mask]))
        error += mass / total * abs(observed - predicted)
    return error


def safe_spearman(x, y) -> float:
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    mask = np.isfinite(x) & np.isfinite(y)
    if mask.sum() < 3 or len(np.unique(x[mask])) < 2 or len(np.unique(y[mask])) < 2:
        return float("nan")
    return float(spearmanr(x[mask], y[mask]).statistic)


def cluster_bootstrap(
    groups,
    metric: Callable[[np.ndarray], float],
    n_bootstrap: int = 1000,
    seed: int = 1729,
) -> tuple[float, float]:
    groups = np.asarray(groups).astype(str)
    unique = np.unique(groups)
    if len(unique) < 2 or n_bootstrap <= 0:
        return float("nan"), float("nan")
    group_indices = {group: np.flatnonzero(groups == group) for group in unique}
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(n_bootstrap):
        sampled = rng.choice(unique, size=len(unique), replace=True)
        indices = np.concatenate([group_indices[group] for group in sampled])
        value = metric(indices)
        if np.isfinite(value):
            values.append(value)
    if not values:
        return float("nan"), float("nan")
    return float(np.quantile(values, 0.025)), float(np.quantile(values, 0.975))


@lru_cache(maxsize=16)
def _cluster_count_matrix(
    unique_groups: tuple[str, ...], n_bootstrap: int, seed: int
) -> np.ndarray:
    """Return deterministic multinomial cluster multiplicities shared across metrics."""
    count = len(unique_groups)
    rng = np.random.default_rng(seed)
    return rng.multinomial(
        count,
        np.full(count, 1.0 / count),
        size=n_bootstrap,
    ).astype(np.float32)


def cluster_bootstrap_average_precision(
    y,
    score,
    groups,
    weight=None,
    n_bootstrap: int = 1000,
    seed: int = 1729,
) -> tuple[float, float]:
    """Vectorized gene-cluster bootstrap for weighted average precision.

    Score ordering is computed once. Bootstrap cluster multiplicities are then
    applied as row weights, making hundreds of replicates practical for a full
    multi-term benchmark while retaining exact tie handling.
    """
    y = np.asarray(y, dtype=float)
    score = np.asarray(score, dtype=float)
    base_weight = np.ones_like(y) if weight is None else np.asarray(weight, dtype=float)
    groups = np.asarray(groups).astype(str)
    if not (len(groups) == len(y) == len(score) == len(base_weight)):
        raise ValueError("groups must have the same length as y and score")
    finite = (
        np.isfinite(y)
        & np.isfinite(score)
        & np.isfinite(base_weight)
        & (base_weight >= 0)
    )
    y, score, base_weight, groups = (
        y[finite],
        score[finite],
        base_weight[finite],
        groups[finite],
    )
    unique = tuple(np.unique(groups).tolist())
    if len(unique) < 2 or n_bootstrap <= 0:
        return float("nan"), float("nan")
    group_codes = np.searchsorted(np.asarray(unique), groups)
    counts = _cluster_count_matrix(unique, n_bootstrap, seed)

    order = np.argsort(-score, kind="mergesort")
    y = y[order]
    score = score[order]
    base_weight = base_weight[order]
    group_codes = group_codes[order]
    row_weight = counts[:, group_codes] * base_weight[None, :]
    positive_row_weight = row_weight * (y[None, :] == 1)
    negative_total = np.sum(row_weight * (y[None, :] == 0), axis=1)
    positive_total = np.sum(positive_row_weight, axis=1)

    cumulative_positive = np.cumsum(positive_row_weight, axis=1)
    cumulative_mass = np.cumsum(row_weight, axis=1)
    boundaries = np.r_[np.flatnonzero(score[:-1] != score[1:]), len(score) - 1]
    starts = np.r_[0, boundaries[:-1] + 1]
    group_positive = np.add.reduceat(positive_row_weight, starts, axis=1)
    precision = cumulative_positive[:, boundaries] / np.maximum(
        cumulative_mass[:, boundaries], 1e-15
    )
    ap = np.sum(precision * group_positive, axis=1) / np.maximum(positive_total, 1e-15)
    valid = (positive_total > 0) & (negative_total > 0) & np.isfinite(ap)
    if not valid.any():
        return float("nan"), float("nan")
    return float(np.quantile(ap[valid], 0.025)), float(np.quantile(ap[valid], 0.975))


def benjamini_hochberg(p_values) -> np.ndarray:
    p = np.asarray(p_values, dtype=float)
    q = np.full_like(p, np.nan)
    valid = np.flatnonzero(np.isfinite(p))
    if not len(valid):
        return q
    order = valid[np.argsort(p[valid])]
    ranked = p[order] * len(order) / np.arange(1, len(order) + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    q[order] = np.minimum(ranked, 1.0)
    return q


def mean_rank_stability(score_matrix: np.ndarray) -> float:
    score_matrix = np.asarray(score_matrix, dtype=float)
    if score_matrix.ndim != 2 or score_matrix.shape[1] < 2:
        return float("nan")
    correlations = []
    for left in range(score_matrix.shape[1]):
        for right in range(left + 1, score_matrix.shape[1]):
            correlations.append(
                safe_spearman(rankdata(score_matrix[:, left]), rankdata(score_matrix[:, right]))
            )
    finite = [value for value in correlations if np.isfinite(value)]
    return float(np.mean(finite)) if finite else float("nan")
