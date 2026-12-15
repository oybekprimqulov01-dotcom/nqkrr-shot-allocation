"""Experiments for the shot-allocation study.   Usage: python exp.py <e1|e2|e3|e4|e5> [dataset ...]

E1  inference-budget allocation (training kernel from uniform shots)
E2  Monte-Carlo check of the delta-method variances (inference: exact; training: regime map over lam, M)
E3  shot-aware versus noise-free choice of the regularisation
E4  training-budget allocation (landmark Gram W versus cross-kernel C), exact inference
E5  landmarks versus shots per prediction
"""
import os, sys, time
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import nqs, alloc, data
from qkernel import iqp_states, fidelity_kernel

RES = os.path.join(HERE, "..", "results")
GAMMAS = (0.1, 0.2, 0.3, 0.5, 0.8)      # smaller bandwidths push every kernel value towards 1
LAMS = (1e-2, 1e-1, 1.0, 10.0, 100.0)
N_TRAIN, N_TEST, L0 = 400, 200, 64
M_TR, M_TE = 256, 64                     # default shots per training / inference entry
REPS = 10


# ----------------------------------------------------------------------------- helpers
def noisy_blocks(C, lidx, M, rng):
    """Shot estimate of the training block (landmark rows are the W estimate)."""
    L = len(lidx)
    Cn = rng.binomial(M, np.clip(C, 0, 1)) / M
    iu = np.triu_indices(L, 1)
    Wn = np.eye(L)
    Wn[iu] = Cn[lidx][iu]
    Wn = Wn + np.triu(Wn, 1).T
    Cn[lidx] = Wn
    return Wn, Cn


def select_hp(Xtr, ytr, lidx, m_tr=M_TR, m_te=M_TE, gammas=GAMMAS, lams=LAMS, k=3, seed=0, draws=2):
    """3-fold CV on the training split.  With m_tr / m_te set, training and validation kernel entries are
    replaced by shot estimates (uniform allocation), so that (gamma, lam) are chosen for the noise level
    that the model will meet; m_tr = m_te = None gives the usual noise-free choice."""
    best = None
    L = len(lidx)
    for g in gammas:
        S = iqp_states(Xtr, gamma=g)
        C = fidelity_kernel(S, S[lidx])
        C[lidx, np.arange(L)] = 1.0
        for lam in lams:
            err = []
            for d in range(draws if (m_tr or m_te) else 1):
                rng = np.random.default_rng([seed, d, int(g * 1000)])
                if m_tr:
                    Wn, Cn = noisy_blocks(C, lidx, m_tr, rng)
                else:
                    Wn, Cn = C[lidx], C
                for tr, va in KFold(k, shuffle=True, random_state=seed).split(Xtr):
                    a, _ = nqs.fit_alpha(Wn, Cn[tr], ytr[tr], lam)
                    Cv = C[va] if not m_te else rng.binomial(m_te, np.clip(C[va], 0, 1)) / m_te
                    err.append(np.mean((Cv @ a - ytr[va]) ** 2))
            e = float(np.mean(err))
            if best is None or e < best[2]:
                best = (g, lam, e)
    return best


def setup(ds, rep, L=L0, m_tr=M_TR, m_te=M_TE, hp=None):
    X, y = data.load(ds)
    Xtr, ytr, Xte, yte = data.split(X, y, N_TRAIN, N_TEST, seed=rep)
    lidx = np.random.default_rng(1000 + rep).choice(N_TRAIN, L, replace=False)
    g, lam, _ = hp if hp is not None else select_hp(Xtr, ytr, lidx, m_tr, m_te, seed=rep)
    W, C, Cs = nqs.kernel_blocks(Xtr, Xte, lidx, g)
    return dict(Xtr=Xtr, ytr=ytr, Xte=Xte, yte=yte, lidx=lidx, W=W, C=C, Cs=Cs,
                lay=nqs.Layout(N_TRAIN, lidx), gamma=g, lam=lam)


def gain(w):
    """Delta-method variance ratio uniform / Neyman for weights w (one budget, one block)."""
    w = np.maximum(w, 0)
    s = np.sqrt(w).sum()
    return float(len(w) * w.sum() / s ** 2) if s > 0 else 1.0


def uniform_train(s, m_tr, rng):
    lay = s["lay"]
    theta = lay.flatten(s["W"], s["C"])
    Wh, Ch = lay.unflatten(nqs.sample(theta, np.full(lay.E, m_tr), rng))
    a, _ = nqs.fit_alpha(Wh, Ch, s["ytr"], s["lam"])
    return a


# ----------------------------------------------------------------------------- E1
def e1(ds, reps=REPS, mtes=(16, 64, 256, 1024)):
    rows = []
    for rep in range(reps):
        s = setup(ds, rep)
        Cs, yte, L = s["Cs"], s["yte"], s["lay"].L
        a_hat = uniform_train(s, M_TR, np.random.default_rng([rep, 1]))
        a_ex, _ = nqs.fit_alpha(s["W"], s["C"], s["ytr"], s["lam"])
        f_ref = Cs @ a_hat                       # the trained model with exact inference
        w = (a_hat[None] ** 2) * nqs.var_shot(Cs)
        base = dict(dataset=ds, rep=rep, gamma=s["gamma"], lam=s["lam"], L=L,
                    mse_exact=float(np.mean((Cs @ a_ex - yte) ** 2)), mse_ref=float(np.mean((f_ref - yte) ** 2)),
                    alpha_l1=float(np.abs(a_hat).sum()), alpha_l2=float(np.sqrt((a_hat ** 2).sum())),
                    kmean=float(Cs.mean()), gain_pred=float(np.mean([gain(w[t]) for t in range(len(w))])))
        for mte in mtes:
            for meth in alloc.TEST_METHODS:
                rng = np.random.default_rng([rep, mte, 100 + alloc.TEST_METHODS.index(meth)])
                Csh, M = alloc.test_estimate(meth, Cs, a_hat, a_hat, mte * L, rng)
                f = Csh @ a_hat
                rows.append({**base, "mte": mte, "method": meth, "budget_per_point": int(M.sum(1).mean()),
                             "D": float(np.mean((f - f_ref) ** 2)), "mse": float(np.mean((f - yte) ** 2)),
                             "D_pred": float(np.mean(np.sum(w / M, 1)))})
        print(ds, "e1", rep, flush=True)
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- E2
def e2(ds, lams=(0.1, 1.0, 10.0), mbars=(16, 64, 256, 1024, 4096), reps=100):
    s0 = setup(ds, 0)
    rows = []
    for lam in lams:
        s = dict(s0, lam=lam)
        lay, W, C, Cs, ytr = s["lay"], s["W"], s["C"], s["Cs"], s["ytr"]
        G, _, alpha = nqs.sensitivities(W, C, Cs, ytr, lam, lay)
        f_ex = Cs @ alpha
        theta = lay.flatten(W, C)
        v = nqs.var_shot(theta)
        wte = (alpha[None] ** 2) * nqs.var_shot(Cs)
        for mb in mbars:
            rng = np.random.default_rng([int(lam * 100), mb, 3])
            M = np.full(lay.E, mb)
            F, Ft = np.empty((reps, len(f_ex))), np.empty((reps, len(f_ex)))
            for r in range(reps):
                Wh, Ch = lay.unflatten(nqs.sample(theta, M, rng))
                a, _ = nqs.fit_alpha(Wh, Ch, ytr, lam)
                F[r] = Cs @ a
                Ft[r] = nqs.sample(Cs, np.full(Cs.shape, mb), rng) @ alpha
            Cn = C[lay.rows]
            rows.append(dict(dataset=ds, lam=lam, mbar=mb, gamma=s["gamma"],
                             train_D_mc=float(np.mean((F - f_ex) ** 2)), train_var_mc=float(F.var(0).mean()),
                             train_bias2_mc=float(np.mean((F.mean(0) - f_ex) ** 2)),
                             train_D_pred=nqs.delta_variance(G, v, M),
                             test_D_mc=float(np.mean((Ft - f_ex) ** 2)),
                             test_D_pred=float(np.mean(np.sum(wte / mb, 1))),
                             noise_ridge=float((Cn * (1 - Cn)).sum(0).mean() / mb)))
        print(ds, "e2", lam, flush=True)
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- E3
def e3(ds, reps=REPS, mtes=(16, 64, 256, 1024)):
    rows = []
    for rep in range(reps):
        X, y = data.load(ds)
        Xtr, ytr, Xte, yte = data.split(X, y, N_TRAIN, N_TEST, seed=rep)
        lidx = np.random.default_rng(1000 + rep).choice(N_TRAIN, L0, replace=False)
        hp_free = select_hp(Xtr, ytr, lidx, None, None, seed=rep)
        for mte in mtes:
            hp_shot = select_hp(Xtr, ytr, lidx, M_TR, mte, seed=rep)
            for label, hp in (("noise-free", hp_free), ("shot-aware", hp_shot)):
                s = setup(ds, rep, hp=hp)
                a_hat = uniform_train(s, M_TR, np.random.default_rng([rep, 1]))
                for meth in ("uniform", "entry-2stage"):
                    rng = np.random.default_rng([rep, mte, len(meth), len(label)])
                    Csh, M = alloc.test_estimate(meth, s["Cs"], a_hat, a_hat, mte * L0, rng)
                    rows.append(dict(dataset=ds, rep=rep, mte=mte, selection=label, method=meth,
                                     gamma=hp[0], lam=hp[1], alpha_l1=float(np.abs(a_hat).sum()),
                                     mse=float(np.mean((Csh @ a_hat - s["yte"]) ** 2)),
                                     mse_exact_inference=float(np.mean((s["Cs"] @ a_hat - s["yte"]) ** 2))))
        print(ds, "e3", rep, flush=True)
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- E4
def e4(ds, reps=REPS, mbars=(4, 16, 64, 256), regime="small-ridge"):
    """regime 'small-ridge': (gamma, lam) chosen with 64-shot training kernels and exact validation kernels;
    'deployed': chosen as in E1 (256-shot training, 64-shot inference), which gives larger ridges."""
    rows = []
    for rep in range(reps):
        s = setup(ds, rep, m_tr=64, m_te=None) if regime == "small-ridge" else setup(ds, rep)
        lay, W, C, Cs, ytr, yte, lam = s["lay"], s["W"], s["C"], s["Cs"], s["ytr"], s["yte"], s["lam"]
        G, _, alpha = nqs.sensitivities(W, C, Cs, ytr, lam, lay)
        f_ex = Cs @ alpha
        theta = lay.flatten(W, C)
        v = nqs.var_shot(theta)
        wW, wC = (G * v)[:lay.nW], (G * v)[lay.nW:]
        Cn = C[lay.rows]
        base = dict(dataset=ds, rep=rep, regime=regime, gamma=s["gamma"], lam=lam, E=lay.E, nW=lay.nW, nC=lay.nC,
                    vbar_C=float((Cn * (1 - Cn)).mean()),
                    mse_exact=float(np.mean((f_ex - yte) ** 2)), rho_star=alloc.rho_from(G, v, lay),
                    gain_entry_pred=gain(G * v),
                    gain_block_pred=float(lay.E * (wW.sum() + wC.sum()) /
                                          (np.sqrt(lay.nW * wW.sum()) + np.sqrt(lay.nC * wC.sum())) ** 2),
                    share_W=float(wW.sum() / (wW.sum() + wC.sum())))
        for mb in mbars:
            B = int(mb * lay.E)
            for meth in alloc.TRAIN_METHODS:
                rng = np.random.default_rng([rep, mb, alloc.TRAIN_METHODS.index(meth), 7])
                th, M, info = alloc.train_estimate(meth, theta, G, lay, B, rng, W_y=ytr, lam=lam, Cs=Cs)
                Wh, Ch = lay.unflatten(th)
                ah, _ = nqs.fit_alpha(Wh, Ch, ytr, lam)
                f = Cs @ ah
                rows.append({**base, "mbar": mb, "method": meth, "budget": int(M.sum()), "rho": info.get("rho"),
                             "D": float(np.mean((f - f_ex) ** 2)), "mse": float(np.mean((f - yte) ** 2)),
                             "D_pred": nqs.delta_variance(G, v, M)})
        print(ds, "e4", rep, flush=True)
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- E5
def e5(ds, reps=5, Ls=(8, 16, 32, 64, 128), bpts=(2 ** 8, 2 ** 10, 2 ** 12, 2 ** 14), m_tr=64):
    rows = []
    for rep in range(reps):
        X, y = data.load(ds)
        Xtr, ytr, Xte, yte = data.split(X, y, N_TRAIN, N_TEST, seed=rep)
        for L in Ls:
            lidx = np.random.default_rng(1000 + rep).choice(N_TRAIN, L, replace=False)
            for bpt in bpts:
                mte = bpt / L
                if mte < 2:
                    continue
                hp = select_hp(Xtr, ytr, lidx, m_tr, int(round(mte)), seed=rep)
                s = setup(ds, rep, L=L, hp=hp)
                a_hat = uniform_train(s, m_tr, np.random.default_rng([rep, L, 1]))
                for meth in ("uniform", "entry-2stage"):
                    rng = np.random.default_rng([rep, L, bpt, len(meth)])
                    Csh, M = alloc.test_estimate(meth, s["Cs"], a_hat, a_hat, bpt, rng)
                    rows.append(dict(dataset=ds, rep=rep, L=L, budget_per_point=bpt, method=meth,
                                     gamma=hp[0], lam=hp[1], train_entries=s["lay"].E,
                                     mse=float(np.mean((Csh @ a_hat - yte) ** 2)),
                                     mse_exact_inference=float(np.mean((s["Cs"] @ a_hat - yte) ** 2))))
        print(ds, "e5", rep, flush=True)
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- E0
def e0(ds="airfoil", lam=1.0, etas=(1e-3, 1.0), mbars=(16, 64, 256, 1024, 4096), reps=100):
    """Conditioning study: variance of the predictions over shot draws with a small and a unit coefficient penalty."""
    s = setup(ds, 0)
    lay, W, C, Cs, ytr = s["lay"], s["W"], s["C"], s["Cs"], s["ytr"]
    theta = lay.flatten(W, C)
    rows = []
    for eta in etas:
        a0, A0 = nqs.fit_alpha(W, C, ytr, lam, eta=eta)
        ev = np.linalg.eigvalsh(A0)
        for mb in mbars:
            rng = np.random.default_rng([mb, int(eta * 1000), 5])
            F = np.empty((reps, Cs.shape[0]))
            for r in range(reps):
                Wh, Ch = lay.unflatten(nqs.sample(theta, np.full(lay.E, mb), rng))
                a, _ = nqs.fit_alpha(Wh, Ch, ytr, lam, eta=eta)
                F[r] = Cs @ a
            rows.append(dict(dataset=ds, gamma=s["gamma"], lam=lam, eta=eta, mbar=mb, cond=float(ev.max() / ev.min()),
                             var=float(F.var(0).mean()), D=float(np.mean((F - Cs @ a0) ** 2))))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    what = sys.argv[1]
    dss = sys.argv[2:] or data.DATASETS
    os.makedirs(RES, exist_ok=True)
    fn = dict(e0=e0, e1=e1, e2=e2, e3=e3, e4=e4, e5=e5, e4b=lambda ds: e4(ds, regime="deployed"))[what]
    for ds in dss:
        out = os.path.join(RES, f"{what}_{ds}.csv")
        if os.path.exists(out):
            continue
        t0 = time.time()
        fn(ds).to_csv(out, index=False)
        print(ds, what, "done in", round(time.time() - t0, 1), "s", flush=True)
