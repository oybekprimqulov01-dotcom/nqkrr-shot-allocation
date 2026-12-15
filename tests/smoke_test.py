"""Fast checks (under a minute): gradient formulas against finite differences, and the exact
inference variance against Monte Carlo.   Usage: python tests/smoke_test.py"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "code"))
import nqs, data


def main():
    X, y = data.load("concrete")
    Xtr, ytr, Xte, yte = data.split(X, y, 200, 60, seed=0)
    rng = np.random.default_rng(0)
    lidx = rng.choice(len(ytr), 16, replace=False)
    W, C, Cs = nqs.kernel_blocks(Xtr, Xte, lidx, gamma=0.3)
    lay = nqs.Layout(len(ytr), lidx)
    lam = 1.0
    G, _, alpha = nqs.sensitivities(W, C, Cs, ytr, lam, lay)
    theta = lay.flatten(W, C)

    def preds(th):
        W_, C_ = lay.unflatten(th)
        a, _ = nqs.fit_alpha(W_, C_, ytr, lam, psd=False)
        return Cs @ a

    f0, h = preds(theta), 1e-6
    for e in (0, 7, lay.nW - 1, lay.nW, lay.nW + 41, lay.E - 1):
        th = theta.copy(); th[e] += h
        fd = np.mean(((preds(th) - f0) / h) ** 2)
        assert abs(fd - G[e]) <= 1e-4 * max(1.0, G[e]), (e, fd, G[e])
    # exact inference variance
    M = np.full(Cs.shape, 32)
    v = nqs.var_shot(Cs)
    pred = np.sum((alpha[None] ** 2) * v / M, 1).mean()
    F = np.array([nqs.sample(Cs, M, rng) @ alpha for _ in range(2000)])
    mc = F.var(0).mean()
    assert abs(mc / pred - 1) < 0.1, (mc, pred)
    print("smoke test passed: sensitivities match finite differences; inference variance", round(mc, 5), "vs", round(pred, 5))


if __name__ == "__main__":
    main()
