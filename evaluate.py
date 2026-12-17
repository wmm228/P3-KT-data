"""Run P³-KT and the six ablations on a prepared panel. Write aggregate JSON to stdout."""

import argparse
import json

import numpy as np
from scipy.special import logit

from bootstrap import METRICS, sufficient, weighted
from core import carried_predict, metrics, predict
from population import PopulationRasch, design, hessian, update
from prepare import load, panel
from snapshots import features


def replay(c, days=1):
    """Initialize once and assimilate each new population response at most once."""
    if days < 1:
        raise ValueError("days must be positive")
    step = days * 86400
    a, ns, split = c["admission"][:, :90], c["ns"], c["split"]
    # A query exactly on a boundary uses the preceding completed interval.
    boundary = np.maximum(split, (np.ceil(c["issue"] / step) - 1) * step)
    sizes = (ns + c["nr"], c["nk"], c["ni"])
    model = PopulationRasch(*sizes)
    init = c["initial"]
    ids, y = c["ids"], c["labels"]
    model.fit(ids[init], y[init])
    mean = model.beta
    prec = hessian(design(ids[init], sizes), mean, model.penalty)
    ix = np.argwhere((a >= split) & (a < boundary.max()))
    closes = (np.floor(a[tuple(ix.T)] / step) + 1) * step
    path, times, seconds = [mean], [split], []
    for close in np.unique(closes):
        coord = ix[closes == close]
        who, pos = coord[np.lexsort((coord[:, 1], coord[:, 0], a[tuple(coord.T)]))].T
        if not (a[who, pos] < close).all() or close > boundary.max():
            raise ValueError("Response availability and update time disagree")
        x = design(ids[ns + who, pos], sizes)
        prec, mean, work = update(prec, mean, x, y[ns + who, pos])
        seconds.append(work["seconds"])
        times.append(float(close))
        path.append(mean)
    info = {
        "days": days,
        "batches": len(seconds),
        "new_responses": len(ix),
        "population_update_seconds": sum(seconds),
    }
    return dict(c, boundary=boundary), path, np.asarray(times), info


def forecasts(c, days=1):
    current, path, times, info = replay(c, days)
    f = features(current, path, times)
    g = features(current, path[:1], times[:1])
    predictions = {
        "P3-KT": predict(f),
        "without_population_update": predict(g),
        "without_local_state": f["base"],
        "without_both": g["base"],
        "without_transition": predict(f, rho=1.0),
        "logit_emission": predict(f, gamma=logit(0.785)),
        "without_reinference": carried_predict(f),
    }
    return f, predictions, info


def weights(f, draws, seed):
    if draws < 2:
        raise ValueError("Use at least two bootstrap draws")
    owners, inverse = np.unique(f["owner"], return_inverse=True)
    n = len(owners)
    rng = np.random.default_rng(seed)
    w = rng.multinomial(n, np.full(n, 1 / n), size=draws)
    return np.repeat(inverse, f["truth"].shape[1]), w


def summary(f, predictions, w, groups):
    y = f["truth"]
    result = {}
    for name, p in predictions.items():
        if not np.isfinite(p).all() or np.any((p <= 0) | (p >= 1)):
            raise ArithmeticError("Expected strictly interior predictive probabilities")
        point = metrics(y, p)
        draws = weighted(w, sufficient(y.ravel(), p.ravel(), groups))
        sd = {}
        for j, key in enumerate(METRICS):
            finite = draws[np.isfinite(draws[:, j]), j]
            sd[key] = float(finite.std(ddof=1)) if len(finite) > 1 else None
        result[name] = dict(
            estimate=point,
            bootstrap_sd=sd,
            valid_auc_draws=int(np.isfinite(draws[:, 0]).sum()),
        )
    return result


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("panel")
    cli.add_argument("--days", type=int, default=1)
    cli.add_argument("--draws", type=int, default=2000)
    cli.add_argument("--seed", type=int, default=2026120301)
    args = cli.parse_args()
    f, predictions, info = forecasts(panel(load(args.panel)), args.days)
    groups, w = weights(f, args.draws, args.seed)
    report = dict(
        windows=len(f["prefix"]),
        learners=w.shape[1],
        bootstrap_draws=args.draws,
        seed=args.seed,
        updates=info,
        models=summary(f, predictions, w, groups),
    )
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
