"""Data-set-level statistics for all experiments (version 1.1.0).

Runs within a data set share the data pool, and the budgets of one split share the split, so the
runs are not independent.  For every comparison we therefore
  1. form the log ratio (baseline / method) of each run,
  2. average it over the ten splits of each data set (geometric mean per data set),
  3. test the six data-set means with the exact two-sided Wilcoxon signed-rank test
     (smallest attainable p with six data sets: 2/2^6 = 0.03125), Holm-adjusted over the budgets,
  4. give a 95% interval for the overall geometric mean by a two-level bootstrap
     (resample data sets, then splits within each data set; all budgets of a split stay together).
"""
import os, json
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results")
DS = ["airfoil", "ccpp", "concrete", "energy", "wine", "nuclear"]


def load(prefix, dss=DS):
    fs = [os.path.join(RES, f"{prefix}_{d}.csv") for d in dss]
    parts = [pd.read_csv(f) for f in fs if os.path.exists(f)]
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def holm(ps):
    ps = np.asarray(ps, float)
    order = np.argsort(ps)
    adj = np.empty_like(ps)
    run = 0.0
    for i, j in enumerate(order):
        run = max(run, (len(ps) - i) * ps[j])
        adj[j] = min(1.0, run)
    return adj


def compare(df, key, base, meth, val, budget_col, B=4000, seed=0):
    """df has one row per (dataset, rep, budget, method); returns one dict per budget."""
    p = df.pivot_table(index=["dataset", "rep", budget_col], columns=key, values=val).reset_index()
    p["lr"] = np.log(p[base] / p[meth])
    out = []
    rng = np.random.default_rng(seed)
    for b, d in p.groupby(budget_col):
        dsm = d.groupby("dataset").lr.mean()
        stat = wilcoxon(dsm.values, alternative="two-sided", method="exact") if (dsm != 0).all() else None
        per = {k: g.lr.values for k, g in d.groupby("dataset")}
        names = list(per)
        boots = np.empty(B)
        for i in range(B):
            pick = rng.choice(names, len(names), replace=True)
            boots[i] = np.mean([rng.choice(per[n], len(per[n]), replace=True).mean() for n in pick])
        out.append(dict(budget=int(b), gm=float(np.exp(dsm.mean())),
                        ci_lo=float(np.exp(np.quantile(boots, 0.025))), ci_hi=float(np.exp(np.quantile(boots, 0.975))),
                        ds_min=float(np.exp(dsm.min())), ds_max=float(np.exp(dsm.max())),
                        n_ds_better=int((dsm > 0).sum()), runs_better=int((d.lr > 0).sum()), runs=int(len(d)),
                        p=float(stat.pvalue) if stat is not None else float("nan")))
    adj = holm([o["p"] for o in out])
    for o, a in zip(out, adj):
        o["p_holm"] = float(a)
    return out


def main():
    S = {}
    e1 = load("e1")
    S["e1_D_2stage"] = compare(e1, "method", "uniform", "entry-2stage", "D", "mte")
    S["e1_mse_2stage"] = compare(e1, "method", "uniform", "entry-2stage", "mse", "mte")
    e1c = load("e1c")
    if len(e1c):
        S["e1c_D_alpha"] = compare(e1c, "method", "uniform", "alpha-only", "D", "mte")
        S["e1c_D_2stage_vs_alpha"] = compare(e1c, "method", "alpha-only", "entry-2stage", "D", "mte")
        S["e1c_D_2stage"] = compare(e1c, "method", "uniform", "entry-2stage", "D", "mte")
        S["e1c_floor_share"] = e1c.groupby("mte").floor_share.mean().round(3).to_dict()
        S["e1c_M0"] = e1c.groupby("mte").M0.first().to_dict()
    e3 = load("e3")
    e3["key"] = e3.selection + "_" + e3.method
    S["e3_sel"] = compare(e3, "key", "noise-free_uniform", "shot-aware_uniform", "mse", "mte")
    S["e3_comb"] = compare(e3, "key", "noise-free_uniform", "shot-aware_entry-2stage", "mse", "mte")
    q = e3.pivot_table(index="mte", columns="key", values="mse", aggfunc="mean")
    S["e3_ratio_of_means"] = {int(k): round(float(v), 3) for k, v in (q["noise-free_uniform"] / q["shot-aware_entry-2stage"]).items()}
    for prefix, regime in (("e4", "small-ridge"), ("e4b", "deployed")):
        e4 = load(prefix)
        for m in ("entry-2stage", "entry-oracle", "block-2stage", "landmark x3"):
            S[f"{prefix}_{m}"] = compare(e4, "method", "uniform", m, "D", "mbar")
    e4i = load("e4i")
    if len(e4i):
        for regime in ("small-ridge", "deployed"):
            d = e4i[e4i.regime == regime]
            for m in ("entry-2stage-ind", "block-2stage-ind", "entry-2stage", "entry-oracle"):
                S[f"e4i_{regime}_{m}"] = compare(d, "method", "uniform", m, "D", "mbar")
                S[f"e4i_{regime}_{m}_mse"] = compare(d, "method", "uniform", m, "mse", "mbar")
    for prefix in ("e6", "e7"):
        d = load(prefix, ["ccpp", "wine"])
        if not len(d):
            continue
        for tag, g in d.groupby("setting"):
            sa = g[g.selection == "shot-aware"]
            S[f"{prefix}_{tag}_D_2stage"] = compare(sa, "method", "uniform", "entry-2stage", "D", "mte")
            S[f"{prefix}_{tag}_D_alpha"] = compare(sa, "method", "uniform", "alpha-only", "D", "mte")
            g = g.copy()
            g["key"] = g.selection + "_" + g.method
            S[f"{prefix}_{tag}_sel"] = compare(g, "key", "noise-free_uniform", "shot-aware_uniform", "mse", "mte")
            S[f"{prefix}_{tag}_comb"] = compare(g, "key", "noise-free_uniform", "shot-aware_entry-2stage", "mse", "mte")
            if "shift" in g:
                u = g[(g.selection == "shot-aware") & (g.method == "uniform")]
                S[f"{prefix}_{tag}_device"] = u.groupby(["dataset", "mte"])[["shift", "mse_ideal_exact", "mse_device_exact", "mse_ref", "mse", "kmean"]].mean().round(4).reset_index().to_dict("records")
    json.dump(S, open(os.path.join(RES, "stats_rev.json"), "w"), indent=1)
    return S


if __name__ == "__main__":
    S = main()
    for k, v in S.items():
        if isinstance(v, list) and v and "gm" in v[0]:
            print(k, "; ".join(f"{o['budget']}: {o['gm']:.2f} [{o['ci_lo']:.2f},{o['ci_hi']:.2f}] ds {o['n_ds_better']}/6 p={o['p']:.3g} holm={o['p_holm']:.3g}" for o in v))
        else:
            print(k, v)
