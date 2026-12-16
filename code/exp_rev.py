"""Additional experiments (second set, version 1.1.0).   Usage: python exp_rev.py <e1c|e4i|e6|e7|spread> [dataset ...]

E1c  inference control: uniform, |alpha|-only (pilot + allocation proportional to |alpha_hat|),
     Algorithm 1 (entry-2stage) and the oracle, on the E1 settings (same seeds as E1).
E4i  training allocation with inductive two-stage rules: the sensitivities are computed with the
     pilot estimates of the training cross-kernel as query rows, so no test input is used before
     the model is trained.  The transductive rules of E4 (exact test cross-kernel) are kept for reference.
E6   second embedding (layered RY + CZ ring, "hardware-efficient"), CCPP and Wine:
     inference allocation and shot-aware versus noise-free choice of the ridge.
E7   device noise on top of shot noise (IQP, CCPP and Wine): global depolarizing noise after every
     two-qubit gate of the compute-uncompute circuit and independent read-out bit flips.
"""
import os, sys
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import nqs, alloc, data, exp
from qkernel import iqp_states, fidelity_kernel, fwht, _zmat, ring_edges

RES = os.path.join(HERE, "..", "results")
N_TRAIN, N_TEST, L0, M_TR, REPS = exp.N_TRAIN, exp.N_TEST, exp.L0, exp.M_TR, exp.REPS
MTES = (16, 64, 256, 1024)


# ----------------------------------------------------------------------------- allocation helpers
def alpha_only(Cs, alpha_hat, budget_per_point, rng):
    """Same pilot, pooling and rounding as Algorithm 1, but every v_a is replaced by one constant,
    so the target is proportional to |alpha_hat| alone."""
    m, L = Cs.shape
    M0 = max(1, int(alloc.PILOT * budget_per_point / L))
    c0 = rng.binomial(M0, np.clip(Cs, 0, 1))
    w = np.broadcast_to(alpha_hat[None] ** 2, Cs.shape)
    rest = budget_per_point - M0 * L
    out, Mt = np.empty_like(Cs), np.empty(Cs.shape, dtype=np.int64)
    for t in range(m):
        target = nqs.neyman(w[t], budget_per_point)
        extra = np.maximum(target - M0, 0).astype(float)
        extra = nqs.largest_remainder(extra * rest / extra.sum(), rest) if extra.sum() > 0 else np.zeros(L, np.int64)
        out[t] = alloc._pooled(c0[t], M0, Cs[t], extra, rng)
        Mt[t] = M0 + extra
    return out, Mt


def floor_share(Cs, budget_per_point, rng):
    """Share of pilot variances that sit on the floor 1/M0 in Algorithm 1."""
    m, L = Cs.shape
    M0 = max(1, int(alloc.PILOT * budget_per_point / L))
    k0 = rng.binomial(M0, np.clip(Cs, 0, 1)) / M0
    return float(np.mean(k0 * (1 - k0) <= 1.0 / M0)), M0


# ----------------------------------------------------------------------------- E1c
def e1c(ds, reps=REPS, mtes=MTES):
    rows = []
    for rep in range(reps):
        s = exp.setup(ds, rep)
        Cs, yte, L = s["Cs"], s["yte"], s["lay"].L
        a_hat = exp.uniform_train(s, M_TR, np.random.default_rng([rep, 1]))
        f_ref = Cs @ a_hat
        for mte in mtes:
            b = mte * L
            fs, M0 = floor_share(Cs, b, np.random.default_rng([rep, mte, 99]))
            for meth in alloc.TEST_METHODS + ["alpha-only"]:
                if meth == "alpha-only":
                    rng = np.random.default_rng([rep, mte, 103])
                    Csh, M = alpha_only(Cs, a_hat, b, rng)
                else:
                    rng = np.random.default_rng([rep, mte, 100 + alloc.TEST_METHODS.index(meth)])
                    Csh, M = alloc.test_estimate(meth, Cs, a_hat, a_hat, b, rng)
                f = Csh @ a_hat
                rows.append(dict(dataset=ds, rep=rep, mte=mte, method=meth, M0=M0, floor_share=fs,
                                 D=float(np.mean((f - f_ref) ** 2)), mse=float(np.mean((f - yte) ** 2)),
                                 mse_ref=float(np.mean((f_ref - yte) ** 2))))
        print(ds, "e1c", rep, flush=True)
    return pd.DataFrame(rows)


def spread(reps=REPS):
    """Coefficient of variation of |alpha_hat| over the landmarks and of sqrt(k(1-k)) over the landmarks of
    one query (averaged over queries), on the E1 settings: why the |alpha|-only rule does as well."""
    rows = []
    for ds in data.DATASETS:
        for rep in range(reps):
            s = exp.setup(ds, rep)
            a = exp.uniform_train(s, M_TR, np.random.default_rng([rep, 1]))
            sd = np.sqrt(nqs.var_shot(s["Cs"]))
            rows.append(dict(dataset=ds, rep=rep, cv_alpha=np.std(np.abs(a)) / np.mean(np.abs(a)),
                             cv_sd=np.mean(np.std(sd, 1) / np.mean(sd, 1))))
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- E4i
def train_inductive(method, theta, lay, budget, rng, ytr, lam):
    """Two-stage training rules whose sensitivities use the pilot training cross-kernel as queries."""
    E = lay.E
    M0 = max(1, int(alloc.PILOT * budget / E))
    c0 = rng.binomial(M0, np.clip(theta, 0, 1))
    th0 = c0 / M0
    W0, C0 = lay.unflatten(th0)
    G0, _, _ = nqs.sensitivities(W0, C0, C0, ytr, lam, lay)       # queries: the n training rows
    v0 = nqs.var_shot(th0, M0)
    rest = budget - M0 * E
    if method == "block-2stage-ind":
        target = nqs.block_alloc(lay, budget, alloc.rho_from(G0, v0, lay))
    else:
        target = nqs.neyman(G0 * v0, budget)
    extra = np.maximum(target - M0, 0).astype(float)
    extra = nqs.largest_remainder(extra * rest / extra.sum(), rest) if extra.sum() > 0 else np.zeros(E, np.int64)
    return alloc._pooled(c0, M0, theta, extra, rng), M0 + extra


def e4i(ds, reps=REPS, mbars=(4, 16, 64, 256)):
    rows = []
    for regime in ("small-ridge", "deployed"):
        for rep in range(reps):
            s = exp.setup(ds, rep, m_tr=64, m_te=None) if regime == "small-ridge" else exp.setup(ds, rep)
            lay, W, C, Cs, ytr, yte, lam = s["lay"], s["W"], s["C"], s["Cs"], s["ytr"], s["yte"], s["lam"]
            G, _, alpha = nqs.sensitivities(W, C, Cs, ytr, lam, lay)
            f_ex = Cs @ alpha
            theta = lay.flatten(W, C)
            for mb in mbars:
                B = int(mb * lay.E)
                for meth in ("uniform", "entry-oracle", "entry-2stage", "block-2stage",
                             "entry-2stage-ind", "block-2stage-ind"):
                    if meth.endswith("-ind"):
                        rng = np.random.default_rng([rep, mb, 50 + len(meth), 7])
                        th, M = train_inductive(meth, theta, lay, B, rng, ytr, lam)
                    else:
                        rng = np.random.default_rng([rep, mb, alloc.TRAIN_METHODS.index(meth), 7])
                        th, M, _ = alloc.train_estimate(meth, theta, G, lay, B, rng, W_y=ytr, lam=lam, Cs=Cs)
                    Wh, Ch = lay.unflatten(th)
                    ah, _ = nqs.fit_alpha(Wh, Ch, ytr, lam)
                    f = Cs @ ah
                    rows.append(dict(dataset=ds, rep=rep, regime=regime, mbar=mb, method=meth, lam=lam,
                                     D=float(np.mean((f - f_ex) ** 2)), mse=float(np.mean((f - yte) ** 2))))
            print(ds, "e4i", regime, rep, flush=True)
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- kernel providers
def hea_states(X, gamma=1.0, layers=2):
    """|psi(x)> = prod_layers [CZ ring . RY(gamma x_k) on every qubit] |0>  (real amplitudes)."""
    X = np.atleast_2d(np.asarray(X, float))
    N, n = X.shape
    d = 2 ** n
    psi = np.zeros((N, d))
    psi[:, 0] = 1.0
    Z = _zmat(n)
    cz = np.ones(d)
    for (j, k) in ring_edges(n):
        cz *= np.where((Z[:, j] < 0) & (Z[:, k] < 0), -1.0, 1.0)
    for _ in range(layers):
        for q in range(n):
            c, s = np.cos(gamma * X[:, q] / 2), np.sin(gamma * X[:, q] / 2)
            a = psi.reshape(N, -1, 2, 2 ** q)              # axis 2 is the bit of qubit q
            a0, a1 = a[:, :, 0, :].copy(), a[:, :, 1, :].copy()
            a[:, :, 0, :] = c[:, None, None] * a0 - s[:, None, None] * a1
            a[:, :, 1, :] = s[:, None, None] * a0 + c[:, None, None] * a1
            psi = a.reshape(N, d)
        psi = psi * cz[None]
    return psi.astype(np.complex128)


def blocks_from_kernel(K_tr_l, K_te_l, lidx, diag=1.0):
    L = len(lidx)
    C = K_tr_l.copy()
    C[lidx, np.arange(L)] = diag
    W = C[lidx].copy()
    W = (W + W.T) / 2
    np.fill_diagonal(W, diag)
    C[lidx] = W
    return W, C, K_te_l


def provider_states(state_fn):
    def prov(Xtr, Xte, lidx, g):
        Str = state_fn(Xtr, gamma=g)
        Z = Str[lidx]
        Ktr = fidelity_kernel(Str, Z)
        Kte = fidelity_kernel(state_fn(Xte, gamma=g), Z) if Xte is not None else None
        return blocks_from_kernel(Ktr, Kte, lidx)
    return prov


def iqp_phase(X, gamma):
    X = np.atleast_2d(X)
    n = X.shape[1]
    Z = _zmat(n)
    ph = (gamma * X) @ Z.T
    for (j, k) in ring_edges(n):
        ph += (gamma ** 2) * np.outer(X[:, j] * X[:, k], Z[:, j] * Z[:, k])
    return ph


def device_prob(X, Zl, gamma, p2, eps):
    """Probability of reading all zeros after U(z)^dag U(x)|0> on a noisy device (IQP, 2 layers).

    Global depolarizing with survival lam = (1-p2)^G, G = number of two-qubit gates of the
    compute-uncompute circuit (two CNOTs per ZZ rotation); independent read-out flips 0<->1 with
    probability eps on every qubit:  P = lam * sum_s |phi_s|^2 (1-eps)^(q-|s|) eps^|s| + (1-lam)/2^q.
    """
    n = X.shape[1]
    d = 2 ** n
    psi = iqp_states(X, gamma=gamma)                       # (N, d)
    phz = iqp_phase(Zl, gamma)                             # (L, d)
    nbits = ((np.arange(d)[:, None] >> np.arange(n)[None]) & 1).sum(1)
    ro = (1 - eps) ** (n - nbits) * eps ** nbits           # read-out weight of each basis state
    G = 2 * 2 * len(ring_edges(n)) * 2                     # 2 CNOT per edge, 2 layers, compute + uncompute
    lam = (1 - p2) ** G
    out = np.empty((len(X), len(Zl)))
    for a in range(len(Zl)):
        e = np.exp(-1j * phz[a])[None]
        phi = fwht(fwht(psi * e) * e)                      # U(z)^dag = H D_z^* H D_z^*  (fwht is H^n)
        out[:, a] = (np.abs(phi) ** 2) @ ro
    return np.clip(lam * out + (1 - lam) / d, 0, 1), lam


def provider_device(p2, eps):
    def prov(Xtr, Xte, lidx, g):
        Zl = Xtr[lidx]
        Ktr, _ = device_prob(Xtr, Zl, g, p2, eps)
        Kte = device_prob(Xte, Zl, g, p2, eps)[0] if Xte is not None else None
        return blocks_from_kernel(Ktr, Kte, lidx)          # unmeasured diagonal kept at 1
    return prov


# ----------------------------------------------------------------------------- generic suite
def select_hp_gen(prov, Xtr, ytr, lidx, m_tr, m_te, gammas, lams=exp.LAMS, k=3, seed=0, draws=2, cache=None):
    best = None
    cache = {} if cache is None else cache          # training kernels per bandwidth, shared over calls of one split
    for g in gammas:
        if g not in cache:
            cache[g] = prov(Xtr, None, lidx, g)[1]
        C = cache[g]
        for lam in lams:
            err = []
            for dd in range(draws if (m_tr or m_te) else 1):
                rng = np.random.default_rng([seed, dd, int(g * 1000)])
                Wn, Cn = exp.noisy_blocks(C, lidx, m_tr, rng) if m_tr else (C[lidx], C)
                for tr, va in KFold(k, shuffle=True, random_state=seed).split(Xtr):
                    a, _ = nqs.fit_alpha(Wn, Cn[tr], ytr[tr], lam)
                    Cv = C[va] if not m_te else rng.binomial(m_te, np.clip(C[va], 0, 1)) / m_te
                    err.append(np.mean((Cv @ a - ytr[va]) ** 2))
            e = float(np.mean(err))
            if best is None or e < best[2]:
                best = (g, lam, e)
    return best


def suite(ds, prov, gammas, tag, reps=REPS, mtes=MTES, ideal=None):
    """Inference allocation (uniform / |alpha|-only / Algorithm 1) under the shot-aware ridge, and
    shot-aware versus noise-free ridge, for one kernel provider."""
    rows = []
    for rep in range(reps):
        X, y = data.load(ds)
        Xtr, ytr, Xte, yte = data.split(X, y, N_TRAIN, N_TEST, seed=rep)
        lidx = np.random.default_rng(1000 + rep).choice(N_TRAIN, L0, replace=False)
        lay = nqs.Layout(N_TRAIN, lidx)
        cache = {}
        hp_free = select_hp_gen(prov, Xtr, ytr, lidx, None, None, gammas, seed=rep, cache=cache)
        for mte in mtes:
            hp_shot = select_hp_gen(prov, Xtr, ytr, lidx, M_TR, mte, gammas, seed=rep, cache=cache)
            for label, hp in (("noise-free", hp_free), ("shot-aware", hp_shot)):
                g, lam = hp[0], hp[1]
                W, C, Cs = prov(Xtr, Xte, lidx, g)
                theta = lay.flatten(W, C)
                Wh, Ch = lay.unflatten(nqs.sample(theta, np.full(lay.E, M_TR), np.random.default_rng([rep, 1])))
                a_hat, _ = nqs.fit_alpha(Wh, Ch, ytr, lam)
                f_ref = Cs @ a_hat
                extra = {}
                if ideal is not None:                       # the same hyperparameters on the ideal device
                    Wi, Ci, Csi = ideal(Xtr, Xte, lidx, g)
                    ai, _ = nqs.fit_alpha(Wi, Ci, ytr, lam)
                    a_ex, _ = nqs.fit_alpha(W, C, ytr, lam)
                    extra = dict(shift=float(np.mean(Cs @ a_ex - Csi @ ai)),
                                 mse_ideal_exact=float(np.mean((Csi @ ai - yte) ** 2)),
                                 mse_device_exact=float(np.mean((Cs @ a_ex - yte) ** 2)))
                meths = ("uniform", "alpha-only", "entry-2stage") if label == "shot-aware" else ("uniform", "entry-2stage")
                for meth in meths:
                    rng = np.random.default_rng([rep, mte, len(meth), len(label)])
                    if meth == "alpha-only":
                        Csh, M = alpha_only(Cs, a_hat, mte * L0, rng)
                    else:
                        Csh, M = alloc.test_estimate(meth, Cs, a_hat, a_hat, mte * L0, rng)
                    f = Csh @ a_hat
                    rows.append(dict(dataset=ds, setting=tag, rep=rep, mte=mte, selection=label, method=meth,
                                     gamma=g, lam=lam, kmean=float(Cs.mean()), alpha_l1=float(np.abs(a_hat).sum()),
                                     D=float(np.mean((f - f_ref) ** 2)), mse=float(np.mean((f - yte) ** 2)),
                                     mse_ref=float(np.mean((f_ref - yte) ** 2)), **extra))
        print(ds, tag, rep, flush=True)
    return pd.DataFrame(rows)


HEA_GAMMAS = exp.GAMMAS                   # same grid as IQP; similar kernel ranges (mean 0.9 to 0.03)
NOISE = {"ideal": (0.0, 0.0), "depolarizing": (0.005, 0.0), "readout": (0.0, 0.02), "both": (0.005, 0.02)}


def e6(ds):
    return suite(ds, provider_states(hea_states), HEA_GAMMAS, "hea")


def e7(ds):
    ideal = provider_device(0.0, 0.0)
    out = [suite(ds, provider_device(p2, eps), exp.GAMMAS, tag, ideal=ideal) for tag, (p2, eps) in NOISE.items()]
    return pd.concat(out, ignore_index=True)


if __name__ == "__main__":
    which = sys.argv[1]
    if which == "spread":
        p = os.path.join(RES, "spread_e1.csv")
        if not os.path.exists(p):
            spread().to_csv(p, index=False)
        sys.exit()
    dss = sys.argv[2:] or (data.DATASETS if which in ("e1c", "e4i") else ["ccpp", "wine"])
    fn = {"e1c": e1c, "e4i": e4i, "e6": e6, "e7": e7}[which]
    for ds in dss:
        path = os.path.join(RES, f"{which}_{ds}.csv")
        if os.path.exists(path):
            print("skip", path)
            continue
        fn(ds).to_csv(path, index=False)
        print("wrote", path, flush=True)
