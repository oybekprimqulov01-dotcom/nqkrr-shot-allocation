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
    # version 1.1.0 code: noiseless device kernel equals the ideal kernel; second embedding gives unit-norm states
    import exp_rev
    Wd, Cd, Csd = exp_rev.provider_device(0.0, 0.0)(Xtr, Xte, lidx, 0.3)
    assert np.allclose(Cd, C) and np.allclose(Csd, Cs)
    S = exp_rev.hea_states(Xtr[:5], 0.5)
    assert np.allclose(np.linalg.norm(S, axis=1), 1.0)
    print("smoke test passed: sensitivities match finite differences; inference variance", round(mc, 5), "vs", round(pred, 5),
          "; device and second-embedding kernels consistent")


if __name__ == "__main__":
    main()
