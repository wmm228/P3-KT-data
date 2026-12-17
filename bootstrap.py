"""Learner-level bootstrap. All windows of a learner receive the same weight."""

import numpy as np

METRICS = ("auc", "accuracy", "rmse", "nll")


def sufficient(y, p, groups):
    """Exact weighted metrics; K[u,v] counts positive-u / negative-v wins."""
    n = int(groups.max()) + 1
    positive, negative = y == 1, y == 0
    counts = np.bincount(groups, minlength=n).astype(float)
    pos = np.bincount(groups[positive], minlength=n).astype(float)
    neg = counts - pos
    sums = np.stack(
        [
            np.bincount(groups, weights=((p > 0.5) == y), minlength=n),
            np.bincount(groups, weights=(p - y) ** 2, minlength=n),
            np.bincount(
                groups, weights=-(y * np.log(p) + (1 - y) * np.log1p(-p)), minlength=n
            ),
        ],
        axis=1,
    )
    kernel = np.empty((n, n))
    for v in range(n):
        negative_scores = np.sort(p[negative & (groups == v)])
        lo = np.searchsorted(negative_scores, p[positive], side="left")
        hi = np.searchsorted(negative_scores, p[positive], side="right")
        kernel[:, v] = np.bincount(groups[positive], weights=(lo + hi) / 2, minlength=n)
    return counts, pos, neg, sums, kernel


def weighted(weights, sufficient_stats):
    counts, pos, neg, sums, kernel = sufficient_stats
    denominator = weights @ counts
    linear = (weights @ sums) / denominator[:, None]
    auc_denominator = (weights @ pos) * (weights @ neg)
    auc = np.divide(
        np.sum((weights @ kernel) * weights, axis=1),
        auc_denominator,
        out=np.full(len(weights), np.nan),
        where=auc_denominator > 0,
    )
    return np.c_[auc, linear[:, 0], np.sqrt(linear[:, 1]), linear[:, 2]]
