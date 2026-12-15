"""Shot allocation for Nystrom quantum kernel ridge regression (NQ-KRR).

Model.  Landmarks Z (L points drawn from the training inputs), training inputs X (n), test inputs X* (m).
    W  = k(Z, Z)   (L x L, unit diagonal; L(L-1)/2 measured entries)
    C  = k(X, Z)   (n x L; rows of landmark points coincide with rows of W, other entries measured)
    C* = k(X*, Z)  (m x L, measured at inference)
    alpha = (C^T C + lam (W + eta I))^{-1} C^T y,      f(x*) = c(x*)^T alpha.

Every measured entry is a fidelity estimated from M Bernoulli shots: khat ~ Bin(M, k)/M, var = k(1-k)/M.

Delta method.  To first order the mean (over test points) of the variance of the predictions is
    V = sum_e  G_e v_e / M_e,   v_e = k_e (1 - k_e),
with sensitivity weights G_e = mean_t (d f_t / d theta_e)^2.  `sensitivities` returns G for the three blocks.
"""
import numpy as np

ETA = 1.0   # penalty lam * (alpha^T W alpha + ETA |alpha|^2); see the conditioning study
from qkernel import iqp_states, fidelity_kernel


# ----------------------------------------------------------------------------- exact kernel blocks
def kernel_blocks(Xtr, Xte, lidx, gamma, reps=2):
    Str = iqp_states(Xtr, gamma=gamma, reps=reps)
    Ste = iqp_states(Xte, gamma=gamma, reps=reps)
    Z = Str[lidx]
    W = fidelity_kernel(Z, Z)
    np.fill_diagonal(W, 1.0)
    C = fidelity_kernel(Str, Z)
    C[lidx, np.arange(len(lidx))] = 1.0
    Cs = fidelity_kernel(Ste, Z)
    return W, C, Cs


class Layout:
    """Indexing of the measured entries.  Training entries: W upper triangle, then C rows of non-landmarks."""

    def __init__(self, n, lidx):
        self.n, self.L = n, len(lidx)
        self.lidx = np.asarray(lidx)
        self.iu = np.triu_indices(self.L, 1)
        mask = np.ones(n, bool)
        mask[self.lidx] = False
        self.rows = np.where(mask)[0]                     # non-landmark training rows
        self.nW = len(self.iu[0])
        self.nC = len(self.rows) * self.L
        self.E = self.nW + self.nC

    def flatten(self, W, C):
        return np.concatenate([W[self.iu], C[self.rows].ravel()])

    def unflatten(self, theta):
        L = self.L
        W = np.eye(L)
        W[self.iu] = theta[:self.nW]
        W = W + np.triu(W, 1).T
        C = np.empty((self.n, L))
        C[self.rows] = theta[self.nW:].reshape(len(self.rows), L)
        C[self.lidx] = W                                   # landmark rows are rows of W
        return W, C


# ----------------------------------------------------------------------------- model
def psd_project(W):
    """Nearest PSD matrix in Frobenius norm (negative eigenvalues set to zero).  A shot estimate of W is
    symmetric but can be indefinite; without the projection C^T C + lam W can become near-singular."""
    w, V = np.linalg.eigh((W + W.T) / 2)
    if w.min() >= 0:
        return W
    return (V * np.maximum(w, 0)) @ V.T

def fit_alpha(W, C, y, lam, eta=ETA, dcorr=None, psd=True):
    """Ridge coefficients.  `dcorr` (length L) is subtracted from the diagonal of C^T C: with shot
    estimates, E[Chat^T Chat] = C^T C + diag(sum_i var(Chat_ia)), so the shot noise acts as an extra
    column-wise ridge; passing its unbiased estimate removes that bias (errors-in-variables correction)."""
    L = W.shape[0]
    if psd:
        W = psd_project(W)
    A = C.T @ C + lam * (W + eta * np.eye(L))
    if dcorr is not None:
        A = A - np.diag(dcorr)
    return np.linalg.solve(A, C.T @ y), A


def shot_ridge(Chat, M, rows):
    """Unbiased estimate of sum_i Var(Chat_ia) over measured rows: khat(1-khat)/(M-1)."""
    k = Chat[rows]
    Mr = np.maximum(M, 2)
    return (k * (1 - k) / (Mr - 1)).sum(0)


def predict(Cs, alpha):
    return Cs @ alpha


def sensitivities(W, C, Cs, y, lam, lay, eta=ETA):
    """Mean-squared first-order sensitivities of the test predictions.

    Returns (G_train, G_test, alpha): G_train has one weight per training entry in `lay` order,
    G_test (m x L) one weight per test entry (alpha_a^2 / m: an entry moves only its own prediction).
    """
    alpha, A = fit_alpha(W, C, y, lam, eta)
    m = Cs.shape[0]
    U = np.linalg.solve(A, Cs.T)                # L x m
    r = y - C @ alpha                           # n
    P = C @ U                                   # n x m
    # gradient of f_t w.r.t. C_ia (as a free entry): U_at r_i - P_it alpha_a
    Su = (U ** 2).mean(1)                       # L
    Sp = (P ** 2).mean(1)                       # n
    X = P @ U.T / m                             # n x L : mean_t P_it U_at
    GC = (r[:, None] ** 2) * Su[None] - 2 * r[:, None] * alpha[None] * X + (alpha[None] ** 2) * Sp[:, None]
    # gradient w.r.t. W_ab (a<b): direct term plus the two landmark-row copies C[i_a, b], C[i_b, a]
    ia, ib = lay.iu
    la = lay.lidx
    T = (-lam * (U[ia] * alpha[ib, None] + U[ib] * alpha[ia, None])
         + (U[ib] * r[la[ia], None] - P[la[ia]] * alpha[ib, None])
         + (U[ia] * r[la[ib], None] - P[la[ib]] * alpha[ia, None]))     # nW x m
    GW = (T ** 2).mean(1)
    G_train = np.concatenate([GW, GC[lay.rows].ravel()])
    G_test = np.broadcast_to((alpha ** 2)[None] / m, Cs.shape).copy()
    return G_train, G_test, alpha


# ----------------------------------------------------------------------------- shots
def sample(k, M, rng):
    """Shot estimate of fidelities k with M shots each (arrays of the same shape)."""
    M = np.maximum(np.asarray(M, dtype=np.int64), 1)
    return rng.binomial(M, np.clip(k, 0.0, 1.0)) / M


def neyman(weights, budget, floor=1):
    """Integer shots M_e ~ sqrt(weights_e), sum close to budget, each >= floor."""
    s = np.sqrt(np.maximum(weights, 0.0))
    E = len(s)
    if s.sum() <= 0:
        return np.full(E, max(floor, budget // E), dtype=np.int64)
    free = budget - floor * E
    M = floor + free * s / s.sum()
    return largest_remainder(M, budget)


def largest_remainder(M, budget):
    base = np.floor(M).astype(np.int64)
    rem = int(budget - base.sum())
    if rem > 0:
        order = np.argsort(-(M - base))
        base[order[:rem]] += 1
    return base


def block_alloc(lay, budget, rho):
    """M_W = rho * M_C per entry, total = budget."""
    MC = budget / (lay.nW * rho + lay.nC)
    M = np.concatenate([np.full(lay.nW, rho * MC), np.full(lay.nC, MC)])
    return largest_remainder(np.maximum(M, 1.0), budget)


def var_shot(k, M=None):
    v = np.clip(k, 0, 1) * (1 - np.clip(k, 0, 1))
    if M is not None:                                  # plug-in, kept away from zero
        v = np.maximum(v, 1.0 / np.maximum(M, 1))
    return v


def delta_variance(G, v, M):
    return float(np.sum(G * v / np.maximum(M, 1)))
