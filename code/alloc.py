"""Allocation strategies for the training and inference shot budgets of NQ-KRR."""
import numpy as np
import nqs
from nqs import ETA

TRAIN_METHODS = ["uniform", "landmark x3", "block-oracle", "block-2stage", "entry-oracle", "entry-2stage"]
TEST_METHODS = ["uniform", "entry-oracle", "entry-2stage"]
PILOT = 0.25


def rho_from(G, v, lay):
    w = G * v
    mW, mC = w[:lay.nW].mean(), w[lay.nW:].mean()
    return float(np.sqrt(mW / mC)) if mC > 0 else 1.0


def _pooled(c0, M0, k, extra, rng):
    c1 = rng.binomial(np.maximum(extra, 0), np.clip(k, 0, 1))
    return (c0 + c1) / (M0 + extra)


def train_estimate(method, theta, G, lay, budget, rng, W_y=None, lam=None, Cs=None, eta=ETA):
    """Return (theta_hat, shots, info) for one allocation method of the training budget.

    theta: exact measured training entries (lay order); G: exact sensitivities (oracle methods only);
    W_y = ytr, needed by the two-stage methods to refit on the pilot.
    """
    E = lay.E
    v = nqs.var_shot(theta)
    info = {}
    if method == "uniform":
        M = nqs.largest_remainder(np.full(E, budget / E), budget)
    elif method == "landmark x3":
        M = nqs.block_alloc(lay, budget, 3.0)
    elif method == "block-oracle":
        rho = rho_from(G, v, lay)
        info["rho"] = rho
        M = nqs.block_alloc(lay, budget, rho)
    elif method == "entry-oracle":
        M = nqs.neyman(G * v, budget)
    elif method in ("block-2stage", "entry-2stage"):
        M0 = max(1, int(PILOT * budget / E))
        c0 = rng.binomial(M0, np.clip(theta, 0, 1))
        th0 = c0 / M0
        W0, C0 = lay.unflatten(th0)
        G0, _, _ = nqs.sensitivities(W0, C0, Cs, W_y, lam, lay, eta)
        v0 = nqs.var_shot(th0, M0)
        rest = budget - M0 * E
        if method == "block-2stage":
            rho = rho_from(G0, v0, lay)
            info["rho"] = rho
            target = nqs.block_alloc(lay, budget, rho)
        else:
            target = nqs.neyman(G0 * v0, budget)
        extra = np.maximum(target - M0, 0).astype(float)
        if extra.sum() > 0:
            extra = nqs.largest_remainder(extra * rest / extra.sum(), rest)
        else:
            extra = np.zeros(E, dtype=np.int64)
        th = _pooled(c0, M0, theta, extra, rng)
        return th, M0 + extra, info
    else:
        raise ValueError(method)
    return nqs.sample(theta, M, rng), M, info


def test_estimate(method, Cs, alpha_hat, alpha_exact, budget_per_point, rng):
    """Estimate the m x L test cross-kernel with `budget_per_point` shots per test point."""
    m, L = Cs.shape
    if method == "uniform":
        M = np.tile(nqs.largest_remainder(np.full(L, budget_per_point / L), budget_per_point), (m, 1))
        return nqs.sample(Cs, M, rng), M
    if method == "entry-oracle":
        w = (alpha_exact[None] ** 2) * nqs.var_shot(Cs)
        M = np.vstack([nqs.neyman(w[t], budget_per_point) for t in range(m)])
        return nqs.sample(Cs, M, rng), M
    if method == "entry-2stage":
        M0 = max(1, int(PILOT * budget_per_point / L))
        c0 = rng.binomial(M0, np.clip(Cs, 0, 1))
        v0 = nqs.var_shot(c0 / M0, M0)
        w = (alpha_hat[None] ** 2) * v0
        rest = budget_per_point - M0 * L
        out = np.empty_like(Cs)
        Mt = np.empty(Cs.shape, dtype=np.int64)
        for t in range(m):
            target = nqs.neyman(w[t], budget_per_point)
            extra = np.maximum(target - M0, 0).astype(float)
            extra = nqs.largest_remainder(extra * rest / extra.sum(), rest) if extra.sum() > 0 else np.zeros(L, np.int64)
            out[t] = _pooled(c0[t], M0, Cs[t], extra, rng)
            Mt[t] = M0 + extra
        return out, Mt
    raise ValueError(method)
