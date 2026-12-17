"""Horizon, local evidence, update cadence and emission comparisons."""

import argparse
import json

import numpy as np

from core import metrics, predict
from evaluate import forecasts, replay, weights
from prepare import load, panel
from snapshots import features


def gains(y, model, control):
    """Positive values favor P³-KT. All differences use original metric units."""
    m, b = metrics(y, model), metrics(y, control)
    return {
        k: None
        if v is None
        else float((v - b[k]) * (1 if k in ("auc", "accuracy") else -1))
        for k, v in m.items()
    }


def support_nll(f, predictions, groups, w):
    def loss(p):
        return -np.where(f["truth"] == 1, np.log(p), np.log1p(-p))

    support = f["own_support"]
    bins = {
        "0": support == 0,
        "1-2": (support >= 1) & (support <= 2),
        "3-5": (support >= 3) & (support <= 5),
        "6+": support >= 6,
    }
    baseline = loss(predictions["P3-KT"])
    rows = []
    for key in ("without_local_state", "without_transition"):
        diff = loss(predictions[key]) - baseline
        for name, mask in bins.items():
            if not mask.any():
                continue
            den = np.bincount(groups, mask.ravel(), minlength=w.shape[1])
            num = np.bincount(groups, (mask * diff).ravel(), minlength=w.shape[1])
            counts = w @ den
            draw = (w @ num)[counts > 0] / counts[counts > 0]
            rows.append(
                dict(
                    comparator=key,
                    prior_responses=name,
                    count=int(mask.sum()),
                    nll_reduction=float(num.sum() / den.sum()),
                    interval_95=np.quantile(draw, [0.025, 0.975]).tolist()
                    if len(draw)
                    else None,
                )
            )
    return rows


def analyze(c, draws, seed, cadence, gamma):
    f, pred, info = forecasts(c)
    groups, w = weights(f, draws, seed)
    full, frozen = pred["P3-KT"], pred["without_population_update"]
    y = f["truth"]
    result = {
        "gains_over_frozen": [
            dict(horizon=j + 1, **gains(y[:, j], full[:, j], frozen[:, j]))
            for j in range(y.shape[1])
        ],
        "local_evidence": support_nll(f, pred, groups, w),
        "gains_over_fixed_logit": gains(y, full, pred["logit_emission"]),
    }
    if gamma is not None:
        if not 0 < gamma < 10:
            raise ValueError(
                "Supply a positive, independently selected amplitude below 10"
            )
        result["validation_gamma"] = gamma
        result["gains_over_selected_logit"] = gains(y, full, predict(f, gamma=gamma))
    if cadence:
        rows = [dict(info, nll=metrics(y, full)["nll"])]
        for days in (3, 7):
            current, path, times, timing = replay(c, days)
            p = predict(features(current, path, times))
            rows.append(dict(timing, nll=metrics(y, p)["nll"]))
        result["cadence"] = rows
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("panel")
    cli.add_argument("--draws", type=int, default=2000)
    cli.add_argument("--seed", type=int, default=2026120301)
    cli.add_argument(
        "--cadence",
        action="store_true",
        help="Also replay three- and seven-day intervals",
    )
    cli.add_argument(
        "--gamma", type=float, help="Amplitude selected on separate historical data"
    )
    args = cli.parse_args()
    result = analyze(
        panel(load(args.panel)), args.draws, args.seed, args.cadence, args.gamma
    )
    print(json.dumps(result, indent=2, allow_nan=False))
