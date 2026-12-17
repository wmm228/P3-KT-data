"""Rasch initialization, Laplace precision and incremental BONG-LIN updates."""

from time import perf_counter

import numpy as np
from scipy import sparse
from scipy.optimize import minimize
from scipy.sparse.linalg import splu
from scipy.special import expit, logit


class PopulationRasch:
    """Intercept + student nuisance + KC + item, penalties 0/2/4/8."""

    def __init__(self, learners, skills, items):
        self.sizes = (learners, skills, items)
        self.cuts = np.cumsum((1, *self.sizes))[:-1]
        self.penalty = np.concatenate(
            ([0.0], *[np.full(n, p) for n, p in zip(self.sizes, (2.0, 4.0, 8.0))])
        )
        self.beta = np.zeros(len(self.penalty))

    def offset(self, skills, items):
        mu, _, kc, item = np.split(self.beta, self.cuts)
        return mu[0] + kc[skills] + item[items]

    def objective(self, beta, ids, labels):
        mu, student, kc, item = np.split(beta, self.cuts)
        z = mu[0] + student[ids[:, 0]] + kc[ids[:, 1]] + item[ids[:, 2]]
        residual = expit(z) - labels
        gradient = (
            np.concatenate(
                (
                    [residual.sum()],
                    *[
                        np.bincount(ids[:, j], weights=residual, minlength=n)
                        for j, n in enumerate(self.sizes)
                    ],
                )
            )
            + self.penalty * beta
        )
        return float(
            (np.logaddexp(0.0, z) - labels * z).sum()
            + 0.5 * (self.penalty * beta) @ beta
        ), gradient

    def fit(self, ids, labels):
        assert (
            ids.shape == (len(labels), 3)
            and np.isin(labels, (0, 1)).all()
            and 0 < labels.mean() < 1
        )
        initial = np.zeros_like(self.beta)
        initial[0] = logit(labels.mean())
        tick = perf_counter()
        result = minimize(
            self.objective,
            initial,
            args=(ids, labels),
            method="L-BFGS-B",
            jac=True,
            options={"maxiter": 250, "ftol": 1e-12, "gtol": 1e-7},
        )
        phases = [
            {
                "evaluations": int(result.nfev),
                "iterations": int(result.nit),
                "gradient_sup_norm": float(abs(result.jac).max()),
            }
        ]
        if not result.success or float(abs(result.jac).max()) >= 0.005:
            result = minimize(
                self.objective,
                result.x,
                args=(ids, labels),
                method="L-BFGS-B",
                jac=True,
                options={"maxiter": 1000, "ftol": 1e-15, "gtol": 1e-8, "maxls": 50},
            )
            phases.append(
                {
                    "evaluations": int(result.nfev),
                    "iterations": int(result.nit),
                    "gradient_sup_norm": float(abs(result.jac).max()),
                }
            )
        evaluations = sum(x["evaluations"] for x in phases)
        iterations = sum(x["iterations"] for x in phases)
        gradient = float(abs(result.jac).max())
        assert result.success and np.isfinite(result.x).all() and gradient < 0.005, (
            result.message,
            gradient,
        )
        self.beta = result.x.copy()
        return {
            "rows": len(labels),
            "objective_evaluations": evaluations,
            "iterations": iterations,
            "convergence_phases": phases,
            "objective_label_visits": int(evaluations * len(labels)),
            "gradient_sup_norm": gradient,
            "seconds": perf_counter() - tick,
            "parameter_bytes": self.beta.nbytes,
            "objective": float(result.fun),
        }


def design(ids, sizes):
    """Intercept and three indicator columns; all identities already supplied."""
    ids = np.asarray(ids, dtype=np.int64)
    n = len(ids)
    cuts = np.cumsum((1, *sizes))[:-1]
    columns = np.c_[
        np.zeros(n, dtype=int), 1 + ids[:, 0], cuts[1] + ids[:, 1], cuts[2] + ids[:, 2]
    ]
    return sparse.csr_matrix(
        (np.ones(4 * n), (np.repeat(np.arange(n), 4), columns.ravel())),
        shape=(n, 1 + sum(sizes)),
    )


def hessian(x, mean, penalty):
    p = expit(x @ mean)
    w = p * (1 - p)
    return (sparse.diags(penalty, format="csc") + x.T @ x.multiply(w[:, None])).tocsc()


def update(precision, mean, x, labels):
    """Exact sparse form of the dense EKF update for Bernoulli moments.

    R=diag(p(1-p)), J=R X; hence P_new=P+X' R X and
    mean_new=mean+P_new^{-1} X'(y-p). gamma=1,Q=0; one update per nonempty interval.
    """
    started = perf_counter()
    p = expit(x @ mean)
    w = p * (1 - p)
    g = np.asarray(x.T @ (labels - p)).ravel()
    updated = (precision + x.T @ x.multiply(w[:, None])).tocsc()
    updated.sum_duplicates()
    updated.sort_indices()
    factor = splu(updated)
    delta = factor.solve(g)
    result = mean + delta
    residual = float(abs(updated @ delta - g).max())
    assert residual < 1e-7 * (1 + float(abs(g).max()))
    assert np.isfinite(result).all()
    work = {
        "new_labels": len(labels),
        "likelihood_linearization_row_visits": len(labels),
        "solver_calls": 1,
        "linear_system_residual_sup_norm": residual,
        "precision_nonzeros": int(updated.nnz),
        "stored_precision_bytes": int(
            updated.data.nbytes + updated.indices.nbytes + updated.indptr.nbytes
        ),
        "factor_nonzeros": int(factor.L.nnz + factor.U.nnz),
        "seconds": perf_counter() - started,
    }
    return updated, result, work
