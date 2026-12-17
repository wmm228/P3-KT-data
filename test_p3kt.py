"""Run with python -m unittest -v. All inputs are generated in a temporary directory."""

import csv
import tempfile
import unittest
from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.special import expit

from analysis import analyze
from core import metrics
from evaluate import forecasts, replay, summary, weights
from population import update
from prefix import sample_curves
from prepare import panel, prepare


def make_toy(path):
    """Generate overlapping learners with repeated KCs and ten responses per day."""
    rng = np.random.default_rng(17)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["cohort", "learner", "kc", "item", "correct", "start", "end"])
        for u in range(5):
            group = "history" if u == 0 else "evaluation"
            for j in range(30 if u == 0 else 100):
                t = (j - 40 if u == 0 else j) * 8640 + u
                writer.writerow(
                    [
                        group,
                        u,
                        j % 5 if j < 95 else 8,
                        j % 12,
                        rng.integers(2),
                        t,
                        t + 1,
                    ]
                )


class TestP3KT(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "toy.csv"
            make_toy(path)
            cls.data = prepare(path, 86400)
        cls.c = panel(cls.data)
        cls.f, cls.pred, cls.info = forecasts(cls.c)

    def test_sparse_update(self):
        rng = np.random.default_rng(5)
        x = rng.normal(size=(9, 4))
        y = rng.integers(2, size=9)
        mu = rng.normal(size=4)
        p = expit(x @ mu)
        expected = np.eye(4) + x.T @ ((p * (1 - p))[:, None] * x)
        precision, new, _ = update(
            sparse.eye(4, format="csc"), mu, sparse.csr_matrix(x), y
        )
        np.testing.assert_allclose(precision.toarray(), expected)
        np.testing.assert_allclose(new, mu + np.linalg.solve(expected, x.T @ (y - p)))

    def test_no_future_answers(self):
        changed = dict(self.data, labels=self.data["labels"].copy())
        changed["labels"][1:, 41:] = 1 - changed["labels"][1:, 41:]
        f, alt, _ = forecasts(panel(changed))
        early = f["prefix"] <= 41
        self.assertTrue(np.any(f["truth"][early] != self.f["truth"][early]))
        for name in alt:
            np.testing.assert_allclose(
                alt[name][early], self.pred[name][early], atol=1e-13, rtol=0
            )

    def test_cohorts_and_clock(self):
        bad = dict(self.data, split=-40 * 8640)
        with self.assertRaises(ValueError):
            panel(bad)
        current, path, times, info = replay(self.c)
        self.assertTrue((current["boundary"] <= current["issue"]).all())
        self.assertEqual(len(path), len(times))
        self.assertEqual(info["new_responses"], 4 * 70)
        self.assertEqual(info["batches"], 7)
        self.assertEqual(len(self.pred), 7)
        self.assertEqual(self.f["truth"].shape, (4 * 80, 10))
        self.assertTrue((np.diff(times) > 0).all())

    def test_neutrality_and_initial_state(self):
        mask = self.f["own_support"] == 0
        self.assertTrue(mask.any())
        np.testing.assert_allclose(self.pred["P3-KT"][mask], self.f["base"][mask])
        first = self.f["prefix"] == 11
        for name in ["without_population_update", "without_reinference"]:
            np.testing.assert_allclose(
                self.pred[name][first], self.pred["P3-KT"][first]
            )

    def test_bootstrap(self):
        groups, w = weights(self.f, 16, 8)
        report = summary(self.f, self.pred, w, groups)
        self.assertEqual(len(report), 7)
        self.assertTrue((w.sum(axis=1) == 4).all())
        from bootstrap import sufficient, weighted

        y, p = self.f["truth"].ravel(), self.pred["P3-KT"].ravel()
        draws = weighted(w, sufficient(y, p, groups))
        idx = np.repeat(np.arange(len(y)), w[0, groups])
        np.testing.assert_allclose(draws[0], list(metrics(y[idx], p[idx]).values()))

    def test_diagnostics(self):
        out = analyze(self.c, 16, 5, True, 0.4)
        self.assertEqual(len(out["gains_over_frozen"]), 10)
        self.assertEqual([v["days"] for v in out["cadence"]], [1, 3, 7])
        curves = sample_curves(self.data, [2, 4], 1, 0, 12)
        self.assertEqual(len(curves["auc_by_cohort_size"]["4"][0]), 3)


if __name__ == "__main__":
    unittest.main()
