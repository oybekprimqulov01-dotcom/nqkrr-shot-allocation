"""LaTeX tables and the summary numbers quoted in the text.  Usage: python make_tables.py"""
import os, sys, glob, json
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
RES = os.path.join(HERE, "..", "results")
TAB = os.path.join(HERE, "..", "tables")
ORDER = ["airfoil", "ccpp", "concrete", "energy", "nuclear", "wine"]
PRETTY = {"airfoil": "Airfoil", "ccpp": "CCPP", "concrete": "Concrete", "energy": "Energy",
          "nuclear": "Nuclear", "wine": "Wine"}


def load(prefix):
    fs = sorted(glob.glob(os.path.join(RES, prefix + "_*.csv")))
    return pd.concat([pd.read_csv(f) for f in fs], ignore_index=True) if fs else None


def gm(x):
    return float(np.exp(np.mean(np.log(np.asarray(x, float)))))


def f2(x):
    return f"{x:.2f}"


def f3(x):
    return f"{x:.3f}"


def pval(p):
    return "<0.001" if p < 1e-3 else f"{p:.3f}"


def tab_inference(S):
    e1 = load("e1")
    p = e1.pivot_table(index=["dataset", "rep", "mte"], columns="method", values="D").reset_index()
    p["g2"] = p["uniform"] / p["entry-2stage"]
    p["go"] = p["uniform"] / p["entry-oracle"]
    m = e1.pivot_table(index=["dataset", "rep", "mte"], columns="method", values="mse").reset_index()
    info = e1.groupby(["dataset", "rep"]).first().reset_index().groupby("dataset")
    rows = []
    for ds in ORDER:
        d, mm = p[p.dataset == ds], m[(m.dataset == ds) & (m.mte == 16)]
        rows.append(" & ".join([PRETTY[ds], f2(info.alpha_l1.mean()[ds]), f2(info.gain_pred.mean()[ds]),
                                *[f2(gm(d[d.mte == mt]["g2"])) for mt in (16, 64, 256, 1024)], f2(gm(d["go"])),
                                f3(mm["uniform"].mean()), f3(mm["entry-2stage"].mean())]) + r" \\")
    R = S["_rev"]
    def cell(key, mt):
        o = [x for x in R[key] if x["budget"] == mt][0]
        return f2(o["gm"])
    def ci(key, mt):
        o = [x for x in R[key] if x["budget"] == mt][0]
        return f"{o['ci_lo']:.2f}--{o['ci_hi']:.2f}"
    rows.append(r"\midrule")
    rows.append(" & ".join(["All, two-stage", "", "", *[cell("e1_D_2stage", mt) for mt in (16, 64, 256, 1024)], "", "", ""]) + r" \\")
    rows.append(" & ".join(["\\quad 95\\% interval", "", "", *[ci("e1_D_2stage", mt) for mt in (16, 64, 256, 1024)], "", "", ""]) + r" \\")
    rows.append(" & ".join(["All, $|\\hat\\alpha|$ only", "", "", *[cell("e1c_D_alpha", mt) for mt in (16, 64, 256, 1024)], "", "", ""]) + r" \\")
    rows.append(" & ".join(["\\quad 95\\% interval", "", "", *[ci("e1c_D_alpha", mt) for mt in (16, 64, 256, 1024)], "", "", ""]) + r" \\")
    body = "\n".join(rows)
    tex = r"""\begin{table}[t]
\centering\small\setlength{\tabcolsep}{3.5pt}
\caption{Inference allocation (E1). $\|\hat\alpha\|_1$: mean $\ell_1$ norm of the trained coefficients; $g$: delta-method gain of the optimal rule, \cref{eq:gain}; realised gain $D_{\mathrm{uniform}}/D_{\mathrm{rule}}$ at $\bar m$ shots per entry and of the oracle rule (all budgets); test MSE (standardised target) at $\bar m=16$. Per data set: geometric means over ten splits. All: geometric mean over the six data-set means, with a 95\% two-level bootstrap interval; $|\hat\alpha|$ only: the control rule with the pilot, pooling and rounding of \cref{alg:twostage} but shots in proportion to $|\hat\alpha_a|$. 64 landmarks, training kernels from 256 shots.}\label{tab:inference}
\begin{tabular}{@{}lrrrrrrrrr@{}}\toprule
& & & \multicolumn{4}{c}{two-stage gain at $\bar m$} & oracle & \multicolumn{2}{c}{MSE at $\bar m=16$}\\
\cmidrule(lr){4-7}\cmidrule(lr){9-10}
Data set & $\|\hat\alpha\|_1$ & $g$ & 16 & 64 & 256 & 1024 & gain & uniform & two-stage\\\midrule
""" + body + r"""
\bottomrule\end{tabular}
\end{table}
"""
    open(os.path.join(TAB, "tab_inference.tex"), "w").write(tex)
    S["e1_gain_2stage_range"] = [round(gm(p[p.dataset == ds]["g2"]), 2) for ds in ORDER]
    S["e1_gain_oracle_range"] = [round(gm(p[p.dataset == ds]["go"]), 2) for ds in ORDER]
    S["e1_gain_pred"] = [round(info.gain_pred.mean()[ds], 2) for ds in ORDER]
    S["e1_runs_2stage_better"] = int((p.g2 > 1).sum()); S["e1_runs"] = int(len(p))
    S["e1_wilcoxon_p"] = float(wilcoxon(np.log(p.g2)).pvalue)
    S["e1_gain_overall"] = round(gm(p.g2), 2)
    S["e1_lam_values"] = sorted(e1.lam.unique().tolist())
    mm = m[m.mte == 16]
    S["e1_mse16_rel"] = round(float((mm["uniform"] / mm["entry-2stage"]).pipe(gm)), 3)


def tab_validity(S):
    e2 = load("e2")
    e2["kappa"] = e2.noise_ridge / e2.lam
    e2["tr"] = e2.train_D_mc / e2.train_D_pred
    e2["te"] = e2.test_D_mc / e2.test_D_pred
    small = e2[e2.kappa <= 0.1]
    big = e2[e2.kappa >= 1]
    S["e2_test_ratio_range"] = [round(e2.te.min(), 3), round(e2.te.max(), 3)]
    S["e2_small_kappa_n"] = int(len(small)); S["e2_small_kappa_ratio"] = [round(small.tr.min(), 2), round(small.tr.max(), 2)]
    S["e2_big_kappa_n"] = int(len(big)); S["e2_big_kappa_ratio"] = [round(big.tr.min(), 2), round(big.tr.max(), 2)]
    S["e2_kappa_max_small"] = round(float(small.kappa.max()), 3)
    r = e2.test_D_mc / e2.train_D_mc
    S["e2_inf_over_train"] = [round(float(r.min()), 1), round(float(r.median()), 1), round(float(r.max()), 1)]
    S["e2_inf_over_train_by_lam"] = {str(l): round(gm(r[e2.lam == l]), 1) for l in sorted(e2.lam.unique())}


def tab_selection(S):
    e3 = load("e3")
    q = e3.pivot_table(index=["dataset", "rep", "mte"], columns=["selection", "method"], values="mse").reset_index()
    q.columns = ["_".join(c).strip("_") for c in q.columns]
    rows = []
    for ds in ORDER:
        cells = [PRETTY[ds]]
        for mt in (16, 64, 256, 1024):
            d = q[(q.dataset == ds) & (q.mte == mt)]
            cells += [f3(d["noise-free_uniform"].mean()), f3(d["shot-aware_entry-2stage"].mean())]
        rows.append(" & ".join(cells) + r" \\")
    R = S["_rev"]
    rows.append(r"\midrule")
    for key, lab in (("e3_sel", "NF / SA, uniform inference"), ("e3_comb", "NF / SA, two-stage inference")):
        rows.append(lab + " & " + " & ".join(r"\multicolumn{2}{c}{" + f"{o['gm']:.2f} ({o['ci_lo']:.2f}--{o['ci_hi']:.2f})" + "}" for o in R[key]) + r" \\")
    tex = r"""\begin{table}[t]
\centering\small
\caption{Shot-aware choice of the regularisation (E3). Upper part: mean test MSE over ten splits of the usual choice (noise-free cross-validation, uniform inference; NF) and of the shot-aware choice with two-stage inference (SA), for $\bar m$ shots per inference entry. Lower part: ratio of the test MSE of NF to that of the shot-aware choice with uniform or two-stage inference, computed per run and averaged geometrically over splits and then data sets, with 95\% two-level bootstrap intervals; it differs slightly from the ratio of the mean errors above. Training kernels from 256 shots, 64 landmarks.}\label{tab:selection}
\begin{tabular}{@{}lrrrrrrrr@{}}\toprule
& \multicolumn{2}{c}{$\bar m=16$} & \multicolumn{2}{c}{$\bar m=64$} & \multicolumn{2}{c}{$\bar m=256$} & \multicolumn{2}{c}{$\bar m=1024$}\\
\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(lr){8-9}
Data set & NF & SA & NF & SA & NF & SA & NF & SA\\\midrule
""" + "\n".join(rows) + r"""
\bottomrule\end{tabular}
\end{table}
"""
    open(os.path.join(TAB, "tab_selection.tex"), "w").write(tex)
    for mt in (16, 64, 256, 1024):
        d = q[q.mte == mt]
        S[f"e3_ratio_sel_{mt}"] = round(gm(d["noise-free_uniform"] / d["shot-aware_uniform"]), 2)
        S[f"e3_ratio_comb_{mt}"] = round(gm(d["noise-free_uniform"] / d["shot-aware_entry-2stage"]), 2)
        S[f"e3_wins_sel_{mt}"] = int((d["shot-aware_uniform"] < d["noise-free_uniform"]).sum())
        S[f"e3_p_sel_{mt}"] = float(wilcoxon(d["noise-free_uniform"], d["shot-aware_uniform"]).pvalue)
    d = q[q.mte == 16]
    S["e3_ratio_comb_16_by_ds"] = {ds: round(gm(d[d.dataset == ds]["noise-free_uniform"] / d[d.dataset == ds]["shot-aware_entry-2stage"]), 2) for ds in ORDER}
    lam = e3.groupby("selection").lam.agg(lambda x: sorted(set(x)))
    S["e3_lams"] = {k: v for k, v in lam.items()}
    a = e3[(e3.method == "uniform") & (e3.mte == 64)].groupby("selection").alpha_l1.mean()
    S["e3_alpha_l1_mte64"] = {k: round(v, 1) for k, v in a.items()}
    S["e3_lam_noise_free_share_at_001"] = round(float((e3[e3.selection == "noise-free"].lam == 0.01).mean()), 2)


def tab_training(S):
    R = S["_rev"]
    rows = []
    def star(o):
        return f2(o["gm"]) + ("$^{\\ast}$" if (o["ci_lo"] > 1 or o["ci_hi"] < 1) else "")
    for prefix, regime, label in (("e4", "small-ridge", "small ridge"), ("e4b", "deployed", "shot-aware ridge")):
        e = load(prefix)
        e["kappa"] = (400 - 64) * e.vbar_C / e.mbar / e.lam
        p = e.pivot_table(index=["dataset", "rep", "mbar"], columns="method", values="D").reset_index()
        for mth in ["landmark x3", "block-oracle", "block-2stage", "entry-oracle", "entry-2stage"]:
            p[mth] = p["uniform"] / p[mth]
        info = e.groupby(["dataset", "rep"]).first()
        S[f"{prefix}_rho_star"] = [round(float(info.rho_star.min()), 2), round(float(info.rho_star.max()), 2)]
        S[f"{prefix}_gain_block_pred_max"] = round(float(info.gain_block_pred.max()), 3)
        S[f"{prefix}_gain_entry_pred"] = [round(float(info.gain_entry_pred.min()), 2), round(float(info.gain_entry_pred.max()), 2)]
        S[f"{prefix}_lams"] = sorted(e.lam.unique().tolist())
        cols = [R[f"{prefix}_landmark x3"], R[f"e4i_{regime}_block-2stage-ind"], R[f"e4i_{regime}_entry-2stage-ind"],
                R[f"e4i_{regime}_entry-2stage"], R[f"e4i_{regime}_entry-oracle"]]
        for i, mb in enumerate(sorted(p.mbar.unique())):
            kap = float(e[(e.mbar == mb) & (e.method == "uniform")].kappa.median())
            cells = [label if i == 0 else "", str(mb), (f"{kap:.0f}" if kap >= 10 else f"{kap:.2g}")]
            cells += [star([o for o in c if o["budget"] == mb][0]) for c in cols]
            rows.append(" & ".join(cells) + r" \\")
            S[f"{prefix}_m{mb}_kappa"] = round(kap, 3)
        rows.append(r"\midrule")
    tex = r"""\begin{table}[t]
\centering\small
\caption{Training allocation (E4): ratio of the shot-induced error $D$ of uniform allocation to that of each rule (above 1: the rule is better), geometric mean over the six data-set means of ten splits, with exact inference kernels. Two-stage rules: inductive versions use the pilot training rows as queries; the last two columns use the exact test inputs and are not available in practice. $\kappa$: median ratio of the shot-induced ridge to the chosen one, \cref{eq:kappa}. $^{\ast}$: 95\% two-level bootstrap interval excludes 1.}\label{tab:training}
\begin{tabular}{@{}llrrrrrr@{}}\toprule
& & & & \multicolumn{2}{c}{inductive two-stage} & \multicolumn{2}{c}{with test inputs}\\
\cmidrule(lr){5-6}\cmidrule(lr){7-8}
Ridge & $\bar M$ & $\kappa$ & landmark $\times3$ & block & entry & entry, two-stage & entry, oracle\\\midrule
""" + "\n".join(rows[:-1]) + r"""
\bottomrule\end{tabular}
\end{table}
"""
    open(os.path.join(TAB, "tab_training.tex"), "w").write(tex)


def tab_robust(S):
    R = S["_rev"]
    rows = []
    def g(key, mb):
        o = [x for x in R[key] if x["budget"] == mb][0]
        return f2(o["gm"]) + ("$^{\\ast}$" if (o["ci_lo"] > 1 or o["ci_hi"] < 1) else "")
    for key, label in (("e7_ideal", "IQP, noiseless"), ("e6_hea", "hardware-efficient"),
                       ("e7_depolarizing", "IQP, depolarising"), ("e7_readout", "IQP, read-out"), ("e7_both", "IQP, both")):
        if f"{key}_D_2stage" not in R:
            continue
        cells = [label] + [g(f"{key}_D_2stage", mb) for mb in (16, 64, 256, 1024)] + [g(f"{key}_comb", mb) for mb in (16, 64, 256)]
        rows.append(" & ".join(cells) + r" \\")
    tex = r"""\begin{table}[t]
\centering\small
\caption{Second embedding and device noise (E6, E7), CCPP and Wine. Left: inference gain $D_{\mathrm{uniform}}/D_{\mathrm{two\text{-}stage}}$ under the shot-aware choice of the regularisation. Right: test MSE of the noise-free choice with uniform inference divided by that of the shot-aware choice with two-stage inference. Geometric means over ten splits and both data sets. $^{\ast}$: 95\% two-level bootstrap interval excludes 1. Depolarising: $p_2=0.005$ per two-qubit gate; read-out: $\varepsilon=0.02$ per qubit.}\label{tab:robust}
\begin{tabular}{@{}lrrrrrrr@{}}\toprule
& \multicolumn{4}{c}{two-stage gain in $D$ at $\bar m$} & \multicolumn{3}{c}{MSE ratio NF\,/\,SA at $\bar m$}\\
\cmidrule(lr){2-5}\cmidrule(lr){6-8}
Kernel & 16 & 64 & 256 & 1024 & 16 & 64 & 256\\\midrule
""" + "\n".join(rows) + r"""
\bottomrule\end{tabular}
\end{table}
"""
    open(os.path.join(TAB, "tab_robust.tex"), "w").write(tex)


def tab_landmarks(S):
    e5 = load("e5")
    if e5 is None:
        return
    rows = []
    best = {}
    for ds in ORDER:
        d = e5[(e5.dataset == ds) & (e5.method == "entry-2stage")]
        if d.empty:
            continue
        g = d.groupby(["budget_per_point", "L"])["mse"].mean().unstack()
        Lstar = g.idxmin(axis=1)
        best[ds] = {int(b): int(L) for b, L in Lstar.items()}
        rows.append(" & ".join([PRETTY[ds]] + [f"{int(Lstar[b])} ({f3(g.loc[b].min())})" for b in sorted(g.index)]) + r" \\")
    S["e5_Lstar"] = best
    u = e5.pivot_table(index=["dataset", "rep", "L", "budget_per_point"], columns="method", values="mse").reset_index()
    S["e5_two_stage_vs_uniform"] = round(gm(u["uniform"] / u["entry-2stage"]), 3)
    budgets = sorted(e5.budget_per_point.unique())
    tex = r"""\begin{table}[t]
\centering\small
\caption{Landmarks versus shots (E5): the number of landmarks $L^\ast\in\{8,\dots,128\}$ with the lowest mean test MSE (in brackets) for an inference budget of $b$ shots per prediction, two-stage inference, training kernels from 64 shots, hyperparameters chosen shot-aware for each $(L,b)$; five splits.}\label{tab:landmarks}
\begin{tabular}{@{}l""" + "r" * len(budgets) + r"""@{}}\toprule
Data set & """ + " & ".join(f"$b={int(b)}$" for b in budgets) + r"""\\\midrule
""" + "\n".join(rows) + r"""
\bottomrule\end{tabular}
\end{table}
"""
    open(os.path.join(TAB, "tab_landmarks.tex"), "w").write(tex)


if __name__ == "__main__":
    os.makedirs(TAB, exist_ok=True)
    import stats_rev
    S = {"_rev": stats_rev.main()}
    for fn in (tab_inference, tab_validity, tab_selection, tab_training, tab_robust, tab_landmarks):
        fn(S)
    S.pop("_rev")
    json.dump(S, open(os.path.join(RES, "summary.json"), "w"), indent=1, default=str)
    print(json.dumps(S, indent=1, default=str))
