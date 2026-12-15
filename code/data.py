"""Data sets, splits and preprocessing for the shot-allocation study."""
import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
import realdata

DATASETS = ["airfoil", "ccpp", "concrete", "energy", "wine", "nuclear"]
PRETTY = {"airfoil": "Airfoil", "ccpp": "CCPP", "concrete": "Concrete", "energy": "Energy",
          "wine": "Wine", "nuclear": "Nuclear"}
MAX_QUBITS = 8


def load(name):
    if name == "nuclear":
        X, y, _ = realdata.nuclear_table()
        return realdata._cap(X, y)
    return realdata.load_real(name)


def split(X, y, n_train=400, n_test=200, seed=0):
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(y))[:n_train + n_test]
    tr, te = idx[:n_train], idx[n_train:]
    sx = StandardScaler().fit(X[tr])
    Xtr, Xte = sx.transform(X[tr]), sx.transform(X[te])
    q = min(X.shape[1], MAX_QUBITS)
    if X.shape[1] > q:
        p = PCA(q, random_state=0).fit(Xtr)
        s = StandardScaler().fit(p.transform(Xtr))
        Xtr, Xte = s.transform(p.transform(Xtr)), s.transform(p.transform(Xte))
    mu, sd = y[tr].mean(), y[tr].std()
    return Xtr, (y[tr] - mu) / sd, Xte, (y[te] - mu) / sd
