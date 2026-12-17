"""Build a study panel from an ordered response CSV. No provider files are downloaded."""

import argparse
import csv
from pathlib import Path

import numpy as np


def read_rows(path):
    fields = ("cohort", "learner", "kc", "item", "correct", "start", "end")
    people = {}
    with Path(path).open("r", newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        if not set(fields).issubset(reader.fieldnames or []):
            raise ValueError("Required CSV fields: " + ", ".join(fields))
        for number, row in enumerate(reader, 2):
            if not all((row[key] or "").strip() for key in fields):
                raise ValueError(f"Missing field on row {number}")
            group, uid, kc, item, label, start, end = (row[k].strip() for k in fields)
            if group not in ("history", "evaluation") or label not in ("0", "1"):
                raise ValueError(f"Invalid cohort or binary response on row {number}")
            start, end = float(start), float(end)
            if not np.isfinite([start, end]).all() or end < start:
                raise ValueError(f"Invalid times on row {number}")
            previous, records = people.setdefault(uid, (group, []))
            if previous != group:
                raise ValueError("Learners must belong to one cohort only")
            if len(records) < 100:
                records.append((kc, item, int(label), start, end))
    return people


def prepare(path, split):
    """Keep within-learner file order. Each historical row must precede the split."""
    if not np.isfinite(split):
        raise ValueError("A finite split time is required")
    people = read_rows(path)
    history = [rows for group, rows in people.values() if group == "history"]
    test = [rows for group, rows in people.values() if group == "evaluation"]
    if not test or any(len(rows) != 100 for rows in test):
        raise ValueError("Each evaluation learner needs 100 valid responses")
    if any(row[4] >= split for rows in history for row in rows):
        raise ValueError("History responses must end strictly before the split")
    records = history + test
    shape = (len(records), 100)
    arrays = {k: np.zeros(shape, dtype=np.int64) for k in ("skill", "item", "labels")}
    arrays.update(
        start=np.zeros(shape), end=np.zeros(shape), valid=np.zeros(shape, dtype=bool)
    )
    skills, items = {}, {}
    for u, rows in enumerate(records):
        for j, (k, item, y, start, end) in enumerate(rows):
            arrays["skill"][u, j] = skills.setdefault(k, len(skills) + 1)
            arrays["item"][u, j] = items.setdefault(item, len(items) + 1)
            arrays["labels"][u, j] = y
            arrays["start"][u, j], arrays["end"][u, j] = start, end
            arrays["valid"][u, j] = True
    return dict(arrays, split=float(split), history_size=len(history))


def panel(data):
    """Select forecast windows whose ten targets have not been answered at issue."""
    split, ns = float(data["split"]), int(data["history_size"])
    y, skill, item = (data[k] for k in ("labels", "skill", "item"))
    valid, start, end = (data[k] for k in ("valid", "start", "end"))
    if y.ndim != 2 or y.shape[1] != 100 or not 0 <= ns < len(y):
        raise ValueError("Expected history followed by complete 100-response sequences")
    if any(v.shape != y.shape for v in (valid, skill, item, start, end)):
        raise ValueError("Input arrays disagree in shape")
    if valid.dtype != np.bool_ or not valid[ns:].all() or not np.isfinite(split):
        raise ValueError("Invalid evaluation panel")
    if (
        not np.isfinite(start[valid]).all()
        or not np.isfinite(end[valid]).all()
        or (start[valid] > end[valid]).any()
    ):
        raise ValueError("Invalid response timestamps")
    if (end[:ns][valid[:ns]] >= split).any() or not np.isin(y[valid], [0, 1]).all():
        raise ValueError("Check historical cutoff and binary response labels")
    if any(
        v.dtype.kind not in "iu" or np.any(v < 0) or np.any(v[valid] == 0)
        for v in (skill, item)
    ):
        raise ValueError("Use positive integer item and KC indices")
    learner = np.broadcast_to(np.arange(len(y))[:, None], y.shape)
    ids = np.stack([learner, skill, item], axis=-1).astype(np.int64)
    admission = np.maximum.accumulate(end[ns:], axis=1)
    issue = admission[:, 10:90].T
    target = np.arange(11, 91)[:, None] + np.arange(10)
    mask = (
        (issue >= split)
        & (start[ns:, target].transpose(1, 0, 2) >= issue[..., None]).all(axis=2)
        & (end[ns:, target].transpose(1, 0, 2) > issue[..., None]).all(axis=2)
    )
    stage, owner = np.nonzero(mask)
    if not len(stage):
        raise ValueError("No complete future windows after the split")
    initial = valid.copy()
    initial[ns:] = False
    initial[ns:, :90] = admission[:, :90] < split
    if np.unique(y[initial]).size != 2:
        raise ValueError("Initialization requires both correct and incorrect responses")
    return dict(
        ns=ns,
        nr=len(y) - ns,
        nk=int(skill.max()) + 1,
        ni=int(item.max()) + 1,
        ids=ids,
        labels=y,
        initial=initial,
        d={"labels": y[ns:]},
        split=split,
        issue=issue[mask],
        stage=stage,
        owner=owner,
        prefix=stage + 11,
        admission=admission,
    )


def load(path):
    with np.load(path, allow_pickle=False) as archive:
        return dict(archive)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("csv")
    cli.add_argument("output", type=Path)
    cli.add_argument("--split", type=float, required=True, help="Unix time in seconds")
    args = cli.parse_args()
    if args.output.suffix != ".npz":
        cli.error("Use a .npz output path")
    data = prepare(args.csv, args.split)
    c = panel(data)
    with args.output.open("xb") as stream:
        np.savez_compressed(stream, **data)
    print(f"{c['nr']} evaluation learners, {len(c['owner'])} forecast windows")
