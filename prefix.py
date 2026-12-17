"""Synchronized prefix and cohort size experiments for Figures 3 and 6."""

import argparse
import json

import numpy as np
from scipy.special import expit

from core import ability_path, metrics, predict
from population import PopulationRasch, design, hessian, update


def forecast(data, n, model):
    count = len(data["labels"])
    off = model.offset(data["skill"][:, :n], data["item"][:, :n])
    a = ability_path(data["labels"][:, :n], off, n)
    base = expit(
        model.offset(data["skill"][:, n : n + 10], data["item"][:, n : n + 10])
        + a[:, n, None]
    )
    target = data["skill"][:, n : n + 10]
    features = {
        "history_y": data["labels"][:, :n],
        "history_k": data["skill"][:, :n],
        "history_p": expit(off + a[:, :n]),
        "prefix": np.full(count, n, dtype="int64"),
        "target_k": target,
        "base": base,
        "opportunity": np.stack(
            [(target[:, : h + 1] == target[:, h, None]).sum(1) for h in range(10)],
            axis=1,
        ),
        "own_support": (data["skill"][:, :n, None] == target[:, None, :]).sum(axis=1),
    }
    probability = predict(features)
    return probability


def run_prefix(data, rows, end):
    arrays = {k: data[k][rows] for k in ("skill", "item", "labels")}
    for key in ("skill", "item"):
        _, inverse = np.unique(arrays[key], return_inverse=True)
        arrays[key] = inverse.reshape(len(rows), 100) + 1
    y = arrays["labels"]
    users = np.broadcast_to(np.arange(len(rows))[:, None], y.shape)
    ids = np.stack([users, arrays["skill"], arrays["item"]], axis=-1)
    model = PopulationRasch(
        len(rows), int(arrays["skill"].max()) + 1, int(arrays["item"].max()) + 1
    )
    init = ids[:, :10].reshape(-1, 3)
    model.fit(init, y[:, :10].ravel())
    prec = hessian(design(init, model.sizes), model.beta, model.penalty)
    auc = []
    for n in range(10, end + 1):
        if n > 10:
            prec, model.beta, _ = update(
                prec, model.beta, design(ids[:, n - 1], model.sizes), y[:, n - 1]
            )
        p = forecast(arrays, n, model)
        auc.append(metrics(y[:, n : n + 10], p)["auc"])
    return auc


def sample_curves(data, sizes, repeats, seed, end):
    """Use nested cohorts within each draw. This protocol runs on a response clock."""
    n = len(data["labels"]) - int(data["history_size"])
    if not sizes or min(sizes) < 1 or max(sizes) > n:
        raise ValueError(f"Requested cohort size must be in [1, {n}]")
    if not 10 <= end <= 90 or repeats < 1:
        raise ValueError(
            "Use a positive repeat count and an endpoint from 10 through 90"
        )
    rng = np.random.default_rng(seed)
    draws = {str(size): [] for size in sizes}
    for _ in range(repeats):
        order = rng.permutation(n) + int(data["history_size"])
        for size in sizes:
            draws[str(size)].append(run_prefix(data, order[:size], end))
    return {"prefix": list(range(10, end + 1)), "auc_by_cohort_size": draws}


if __name__ == "__main__":
    from prepare import load

    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("panel")
    cli.add_argument("--sizes", type=int, nargs="+", default=[100])
    cli.add_argument(
        "--end",
        type=int,
        default=90,
        help="Use 10 to evaluate only the initial forecast",
    )
    cli.add_argument("--repeats", type=int, default=5)
    cli.add_argument("--seed", type=int, default=0)
    args = cli.parse_args()
    out = sample_curves(load(args.panel), args.sizes, args.repeats, args.seed, args.end)
    print(json.dumps(out, indent=2, allow_nan=False))
