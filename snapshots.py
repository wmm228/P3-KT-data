"""Compute prefix and target features at the shared state visible at issue time."""

import numpy as np
from scipy.special import expit

from core import ability_path


def offset(beta, c, k=None, item=None):
    start = 1 + c["ns"] + c["nr"]
    kc = beta[start : start + c["nk"]]
    it = beta[start + c["nk"] :]
    if k is None:
        k = c["ids"][c["ns"] :, :, 1]
        item = c["ids"][c["ns"] :, :, 2]
    return beta[0] + kc[k] + it[item]


def features(c, betas, cuts):
    q = len(c["owner"])
    d = c["d"]
    owners = c["owner"]
    n = c["prefix"]
    positions = n[:, None] + np.arange(10)
    kk = c["ids"][c["ns"] :, :, 1]
    target = kk[owners[:, None], positions]
    f = {
        "owner": owners,
        "prefix": n,
        "issue": c["issue"],
        "stage": c["stage"],
        "history_y": d["labels"][owners, :90],
        "history_k": kk[owners, :90],
        "target_k": target,
        "truth": d["labels"][owners[:, None], positions],
        "history_p": np.full((q, 90), 0.5),
        "base": np.empty((q, 10)),
        "own_support": np.array(
            [
                (kk[u, :seen, None] == tar).sum(0)
                for u, seen, tar in zip(owners, n, target)
            ]
        ),
        "opportunity": np.stack(
            [(target[:, : h + 1] == target[:, h, None]).sum(1) for h in range(10)],
            axis=1,
        ),
    }
    chosen = np.maximum(0, np.searchsorted(cuts, c["boundary"], side="right") - 1)
    for index in np.unique(chosen):
        ix = np.flatnonzero(chosen == index)
        off = offset(betas[index], c)
        for u in np.unique(owners[ix]):
            rows = ix[owners[ix] == u]
            stop = int(n[rows].max())
            a = ability_path(d["labels"][u : u + 1], off[u : u + 1], stop)[0]
            f["history_p"][rows, :stop] = expit(off[u, :stop] + a[:stop])
            f["base"][rows] = expit(off[u, positions[rows]] + a[n[rows], None])
    unseen = np.arange(90)[None, :] >= n[:, None]
    f["history_y"][unseen] = 0
    f["history_p"][unseen] = 0.5
    return f
