"""Figures of the shot-allocation paper (plain matplotlib).  Usage: python make_figs.py"""
import os, glob
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results")
FIGS = os.path.join(HERE, "..", "figs")
ORDER = ["airfoil", "ccpp", "concrete", "energy", "nuclear", "wine"]
PRETTY = {"airfoil": "Airfoil", "ccpp": "CCPP", "concrete": "Concrete", "energy": "Energy",
          "nuclear": "Nuclear", "wine": "Wine"}
# Okabe-Ito colours, one per data set in every figure
COL = dict(zip(ORDER, ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#D55E00", "#56B4E9"]))
MARK = dict(zip(ORDER, ["o", "s", "^", "D", "v", "P"]))
WIDTH = 6.3   # text width of the manuscript, inches


def style():
    plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9, "legend.fontsize": 8,
                         "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False,
                         "axes.spines.right": False, "legend.frameon": False, "savefig.dpi": 400,
                         "savefig.bbox": "tight", "axes.titlelocation": "left", "pdf.fonttype": 42})


def load(prefix):
    return pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(RES, prefix + "_*.csv")))],
                     ignore_index=True)


def gmean(x):
    return float(np.exp(np.mean(np.log(x))))


def fig_inference():
    e1 = load("e1")
    fig, (a, b) = plt.subplots(1, 2, figsize=(WIDTH, 2.6), gridspec_kw=dict(width_ratios=[1.1, 1]))
    for ds in ORDER:
        d = e1[e1.dataset == ds]
        for meth, ls in (("uniform", "--"), ("entry-2stage", "-")):
            g = d[d.method == meth].groupby("mte")["D"].apply(gmean)
            a.plot(g.index, g.values, ls=ls, color=COL[ds], marker=MARK[ds], ms=3.5, lw=1.1)
    a.set_xscale("log", base=2); a.set_yscale("log")
    a.set_xticks([16, 64, 256, 1024]); a.set_xticklabels(["16", "64", "256", "1024"])
    a.set_xlabel("Shots per inference entry, $\\bar m$")
    a.set_ylabel("Shot-induced error $D$")
    a.set_title("Two-stage sampling lowers $D$ at every budget")
    h = [Line2D([], [], color="k", ls="--", lw=1.1, label="uniform"),
         Line2D([], [], color="k", ls="-", lw=1.1, label="two-stage")]
    a.legend(handles=h, loc="lower left")
    p = e1.pivot_table(index=["dataset", "rep", "mte"], columns="method", values="D").reset_index()
    p["g2"] = p["uniform"] / p["entry-2stage"]
    pred = e1.groupby(["dataset", "rep"])["gain_pred"].first().reset_index()
    rng = np.random.default_rng(0)
    for i, ds in enumerate(ORDER):
        g = p[p.dataset == ds]["g2"].values
        b.scatter(i + rng.uniform(-0.18, 0.18, len(g)), g, s=7, color=COL[ds], alpha=0.45, lw=0, marker=MARK[ds])
        b.plot([i - 0.25, i + 0.25], [np.median(g)] * 2, color="k", lw=1.6)
        pr = pred[pred.dataset == ds]["gain_pred"].mean()
        b.plot([i - 0.3, i + 0.3], [pr] * 2, color="#6B6B6B", lw=1.0, ls=":")
    b.axhline(1, color="#6B6B6B", lw=0.6)
    b.set_xticks(range(len(ORDER))); b.set_xticklabels([PRETTY[d] for d in ORDER], rotation=30, ha="right")
    b.set_ylabel("$D_{\\mathrm{uniform}}/D_{\\mathrm{two\\text{-}stage}}$")
    b.set_title("Realised gain follows the predicted $g$")
    b.legend(handles=[Line2D([], [], color="k", lw=1.6, label="median"),
                      Line2D([], [], color="#6B6B6B", lw=1.0, ls=":", label="predicted $g$")],
             loc="upper center", ncol=2)
    b.set_ylim(0.9, 2.9)
    fig.tight_layout(w_pad=2.0)
    return fig


def fig_validity():
    e2 = load("e2")
    e2["kappa"] = e2.noise_ridge / e2.lam
    e2["tr_ratio"] = e2.train_D_mc / e2.train_D_pred
    e2["te_ratio"] = e2.test_D_mc / e2.test_D_pred
    fig, (a, b) = plt.subplots(1, 2, figsize=(WIDTH, 2.6))
    for ds in ORDER:
        d = e2[e2.dataset == ds]
        a.scatter(d.kappa, d.tr_ratio, s=14, color=COL[ds], marker=MARK[ds], lw=0, label=PRETTY[ds])
        a.scatter(d.kappa, d.te_ratio, s=14, facecolors="none", edgecolors=COL[ds], marker=MARK[ds], lw=0.7)
    a.axhline(1, color="#6B6B6B", lw=0.6)
    a.axvline(0.1, color="#6B6B6B", lw=0.6, ls=":")
    a.set_xscale("log"); a.set_yscale("log")
    a.set_xlabel("Shot-induced ridge / chosen ridge, $\\kappa$")
    a.set_ylabel("Monte-Carlo $D$ / formula")
    a.set_title("Training formula holds for $\\kappa\\lesssim0.1$")
    a.text(0.02, 0.96, "filled: training formula\nopen: inference formula", transform=a.transAxes,
           va="top", fontsize=7, color="#6B6B6B")
    for lam, ls in ((0.1, ":"), (1.0, "--"), (10.0, "-")):
        d = e2[e2.lam == lam]
        r = (d.test_D_mc / d.train_D_mc).groupby(d.mbar).apply(gmean)
        b.plot(r.index, r.values, ls=ls, color="k", marker="o", ms=3, lw=1.1, label=f"$\\lambda={lam:g}$")
    b.set_xscale("log", base=2); b.set_yscale("log")
    b.set_xticks([16, 64, 256, 1024, 4096]); b.set_xticklabels(["16", "64", "256", "1k", "4k"])
    b.set_xlabel("Shots per entry (training and inference)")
    b.set_ylabel("$D_{\\mathrm{inference}}/D_{\\mathrm{training}}$")
    b.set_title("Inference noise dominates at equal shots")
    b.axhline(1, color="#6B6B6B", lw=0.6)
    b.legend(loc="lower right")
    fig.tight_layout(w_pad=2.0)
    return fig, a


def fig_selection():
    e3 = load("e3")
    q = e3.pivot_table(index=["dataset", "rep", "mte"], columns=["selection", "method"], values="mse").reset_index()
    q.columns = ["_".join(c).strip("_") for c in q.columns]
    fig, (a, b) = plt.subplots(1, 2, figsize=(WIDTH, 2.6))
    for ds in ORDER:
        d = q[q.dataset == ds]
        r1 = (d["noise-free_uniform"] / d["shot-aware_uniform"]).groupby(d.mte).apply(gmean)
        r2 = (d["noise-free_uniform"] / d["shot-aware_entry-2stage"]).groupby(d.mte).apply(gmean)
        a.plot(r2.index, r2.values, color=COL[ds], marker=MARK[ds], ms=3.5, lw=1.1, label=PRETTY[ds])
        a.plot(r1.index, r1.values, color=COL[ds], ls="--", lw=0.9)
    a.axhline(1, color="#6B6B6B", lw=0.6)
    a.set_xscale("log", base=2); a.set_xticks([16, 64, 256, 1024]); a.set_xticklabels(["16", "64", "256", "1024"])
    a.set_xlabel("Shots per inference entry, $\\bar m$")
    a.set_ylabel("Test MSE, noise-free choice\n/ shot-aware choice")
    a.set_title("Shot-aware regularisation pays at small $\\bar m$")
    hd, lb = a.get_legend_handles_labels()
    hd += [Line2D([], [], color="k", lw=1.1), Line2D([], [], color="k", ls="--", lw=0.9)]
    lb += ["two-stage inference", "uniform inference"]
    a.legend(hd, lb, loc="upper right", ncol=1, fontsize=7, handlelength=1.8)
    s = e3[(e3.method == "uniform") & (e3.mte == 64)].groupby(["dataset", "selection"])["alpha_l1"].mean().unstack()
    for i, ds in enumerate(ORDER):
        b.plot([i, i], [s.loc[ds, "shot-aware"], s.loc[ds, "noise-free"]], color="#BBBBBB", lw=1.0, zorder=1)
        b.scatter([i], [s.loc[ds, "noise-free"]], marker="o", facecolors="none", edgecolors=COL[ds], s=28, zorder=2)
        b.scatter([i], [s.loc[ds, "shot-aware"]], marker="o", color=COL[ds], s=28, zorder=2)
    b.set_xticks(range(len(ORDER))); b.set_xticklabels([PRETTY[d] for d in ORDER], rotation=30, ha="right")
    b.set_ylabel("$\\|\\hat\\alpha\\|_1$")
    b.set_ylim(0, 118)
    b.set_title("It shrinks the coefficients that set the cost")
    b.legend(handles=[Line2D([], [], marker="o", ls="", mfc="none", mec="k", label="noise-free"),
                      Line2D([], [], marker="o", ls="", color="k", label="shot-aware ($\\bar m=64$)")],
             loc="upper center", ncol=2)
    fig.tight_layout(w_pad=2.0)
    return fig


def fig_landmarks():
    e5 = load("e5")
    e5 = e5[e5.method == "entry-2stage"]
    fig, axes = plt.subplots(1, 4, figsize=(WIDTH, 2.3), sharey=True)
    budgets = sorted(e5.budget_per_point.unique())
    for ax, bpt in zip(axes, budgets):
        d = e5[e5.budget_per_point == bpt]
        for ds in ORDER:
            g = d[d.dataset == ds].groupby("L")["mse"].mean()
            best = e5[e5.dataset == ds].groupby(["budget_per_point", "L"])["mse"].mean().min()
            ax.plot(g.index, g.values / best, color=COL[ds], marker=MARK[ds], ms=3, lw=1.0, label=PRETTY[ds])
        ax.set_xscale("log", base=2)
        ax.set_xticks([8, 16, 32, 64, 128]); ax.set_xticklabels(["8", "16", "32", "64", "128"])
        ax.set_title(f"$b={bpt:,}$".replace(",", "\\,"))
        ax.set_xlabel("Landmarks $L$")
        ax.axhline(1, color="#6B6B6B", lw=0.6)
    axes[0].set_ylabel("Test MSE / best over all\n$(L,b)$ for the data set")
    axes[-1].legend(loc="upper right", fontsize=7)
    fig.tight_layout(w_pad=0.6)
    return fig


if __name__ == "__main__":
    style()
    os.makedirs(FIGS, exist_ok=True)
    for name, fn in (("fig_inference", fig_inference), ("fig_validity", lambda: fig_validity()[0]),
                     ("fig_selection", fig_selection), ("fig_landmarks", fig_landmarks)):
        f = fn()
        f.savefig(os.path.join(FIGS, name + ".png"))
        plt.close(f)
