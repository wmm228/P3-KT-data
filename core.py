"""Exact P3 conditional inference, vectorized over evaluation requests."""

import numpy as np
from scipy.special import expit, logit


def ability_path(y, offset, stop):
    """Precision-two MAP for all prefixes; safeguarded Newton to convergence."""
    y = np.asarray(y)[:, :stop]
    offset = np.asarray(offset)[:, :stop]
    tri = np.arange(stop)[None, :] < np.arange(1, stop + 1)[:, None]
    total = np.cumsum(y, axis=1)
    a = np.zeros(total.shape)
    lo = np.full_like(a, -16.0)
    hi = np.full_like(a, 16.0)
    for _ in range(35):
        pp = expit(offset[:, None, :] + a[..., None])
        g = (pp * tri).sum(-1) - total + 2 * a
        if np.max(np.abs(g)) < 2e-11:
            break
        lo = np.where(g < 0, a, lo)
        hi = np.where(g >= 0, a, hi)
        h = (pp * (1 - pp) * tri).sum(-1) + 2
        new = a - g / h
        a = np.where(
            np.abs(g) < 2e-11, a, np.where((new > lo) & (new < hi), new, (lo + hi) / 2)
        )
    else:
        raise ArithmeticError("MAP did not converge")
    return np.c_[np.zeros(len(y)), a]


def predict(
    features, kappa=0.57, rho=0.8, gamma=None, history_prob=None, return_belief=False
):
    """Recompute local posteriors under the supplied observation coordinates."""
    pp = features["history_p"] if history_prob is None else history_prob
    yy = features["history_y"]
    kk = features["history_k"]
    n = features["prefix"]
    target = features["target_k"]
    base = features["base"]
    m = features["opportunity"]
    q = len(n)
    rows = np.arange(q)
    size = int(max(kk.max(), target.max())) + 1
    belief = np.full((q, size), 0.5)
    count = np.zeros((q, size), dtype=np.int16)
    for j in range(int(n.max())):
        active = (n > j) & (kk[:, j] > 0)
        rr = rows[active]
        code = kk[active, j]
        prior = 0.5 + (belief[rr, code] - 0.5) * np.where(count[rr, code] > 0, rho, 1.0)
        p = pp[active, j]
        if gamma is None:
            d = kappa * np.minimum(p, 1 - p)
            high = p + d
            low = p - d
        else:
            high = expit(logit(p) + gamma)
            low = expit(logit(p) - gamma)
        lh = np.where(yy[active, j] == 1, high, 1 - high)
        ll = np.where(yy[active, j] == 1, low, 1 - low)
        belief[rr, code] = prior * lh / (prior * lh + (1 - prior) * ll)
        count[rr, code] += 1
    r = belief[rows[:, None], target]
    prior = 0.5 + (r - 0.5) * rho**m
    if gamma is None:
        out = base + (2 * prior - 1) * kappa * np.minimum(base, 1 - base)
    else:
        out = prior * expit(logit(base) + gamma) + (1 - prior) * expit(
            logit(base) - gamma
        )
    out = np.where((target > 0) & (features["own_support"] > 0), out, base)
    if return_belief:
        return out, r
    return out


def carried_predict(f, kappa=0.57, rho=0.8):
    """Keep KC posterior at each shared snapshot change; absorb new prefix only.

    At the first eligible request all already visible answers are processed under
    that request's snapshot. Subsequent requests process only newly visible
    answers under their current snapshot, using current-coordinate ability.
    """
    out = np.empty_like(f["base"])
    size = int(max(f["history_k"].max(), f["target_k"].max())) + 1
    for owner in np.unique(f["owner"]):
        ids = np.flatnonzero(f["owner"] == owner)
        ids = ids[np.argsort(f["prefix"][ids])]
        belief = np.full(size, 0.5)
        count = np.zeros(size, dtype=int)
        seen = 0
        for q in ids:
            n = int(f["prefix"][q])
            for j in range(seen, n):
                k = int(f["history_k"][q, j])
                if k <= 0:
                    continue
                prior = 0.5 + (belief[k] - 0.5) * (rho if count[k] else 1.0)
                p = f["history_p"][q, j]
                d = kappa * min(p, 1 - p)
                y = f["history_y"][q, j]
                lh = p + d if y else 1 - p - d
                ll = p - d if y else 1 - p + d
                belief[k] = prior * lh / (prior * lh + (1 - prior) * ll)
                count[k] += 1
            seen = n
            k = f["target_k"][q]
            base = f["base"][q]
            r = 0.5 + (belief[k] - 0.5) * rho ** f["opportunity"][q]
            out[q] = np.where(
                (k > 0) & (count[k] > 0),
                base + (2 * r - 1) * kappa * np.minimum(base, 1 - base),
                base,
            )
    return out


def metrics(y, p):
    from sklearn.metrics import roc_auc_score

    y = np.asarray(y).ravel()
    p = np.asarray(p).ravel()
    p = np.clip(p, 1e-12, 1 - 1e-12)
    if not len(y):
        return None
    return {
        "auc": float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else None,
        "accuracy": float(((p > 0.5) == y).mean()),
        "rmse": float(np.sqrt(((p - y) ** 2).mean())),
        "nll": float(-(y * np.log(p) + (1 - y) * np.log1p(-p)).mean()),
    }
