import os
import sys
import glob
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mt
from common import ROOT, OUT, FIGURES, ENSEMBLES, TABLE_RULES, D1, BEST, load_results, probability_files, load_npz, nemenyi_cd, round_half_up
import tempered_fusion as tf

plt.rcParams.update({"font.size": 8, "axes.labelsize": 9, "axes.titlesize": 9, "legend.fontsize": 7, "xtick.labelsize": 7,
                     "ytick.labelsize": 7, "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False,
                     "savefig.bbox": "tight", "legend.frameon": False})
OI = ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#56B4E9", "#D55E00"]
MK = ["o", "s", "^", "D", "v"]
ENS_LABEL = {"trees_all_features": "Six tree ensembles", "model_families": "Six model families", "ET_random_halves": "ET, random halves"}
SHORT = {"MejorModelo(F1)": "Best single", "VotoDuro": "Majority vote", "Soft": "Average", "Soft_pesoGlobal": "A1 F1-weighted",
         "A2_PseudoBMA+": "A2 pseudo-BMA+", "PesosOptimos_global": "A3 stacking", "Soft_pesoPorClase_recall": "B1 recall",
         "B3_Soft_contraccion": "B3 recall+shrink", "VotoLogOdds_NitzanParoush": "B2 log-odds vote",
         "C1_Bayes_contraccion": r"C1, $\beta=1$", "C2_Bayes_atemperado_rho": r"C2, $\beta=M_\mathrm{ef}/M$",
         "C2_Bayes_atemperado_opt": r"C2, fitted $\beta$", "D1_LogPool_global_sesgo": "D1 global",
         "D1_LogPool_clase_sesgo": "D1 per class", "Stacking_LogReg": "D2 logistic", "LogPool_signo_libre": "Log-pool, free sign"}
LOGPOOLS = {"D1 global", "D1 per class", "Log-pool, free sign"}


def letter(ax, s, dx=-0.12, dy=1.02):
    ax.text(dx, dy, s, transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom", ha="left")


def figure1():
    E = pd.read_csv(os.path.join(ROOT, "results", "simulations", "exponents.csv"))
    N = pd.read_csv(os.path.join(ROOT, "results", "simulations", "effective_number.csv"))
    names = {"A": "A: two blocks, calibrated", "B": "B: two blocks, mis-calibrated", "C": "C: strong blocks", "D": "D: redundant weak model"}
    fig, ax = plt.subplots(1, 2, figsize=(6.3, 2.8))
    for i, (s, lab) in enumerate(names.items()):
        g = E[E.scenario == s].groupby("model").agg(theory=("theory", "first"), mean=("free", "mean"), sd=("free", "std"))
        ax[0].errorbar(g.theory, g["mean"], yerr=g.sd, fmt=MK[i], ms=4, color=OI[i], mec="k", mew=0.3, label=lab, lw=0.8)
    lim = [E.theory.min() - 0.5, E.theory.max() + 0.5]
    ax[0].plot(lim, lim, color="0.7", lw=0.8, zorder=0)
    ax[0].set_xlabel(r"Theoretical exponent $\tau_m^2(\Sigma^{-1}\mathbf{1})_m$")
    ax[0].set_ylabel("Fitted exponent")
    ax[0].legend(loc="upper left", fontsize=6.5)
    for i, rho in enumerate(sorted(N.rho.unique())):
        g = N[N.rho == rho].groupby("M").agg(Mef=("Mef", "first"), s=("sum_beta", "mean"))
        ax[1].plot(g.Mef, g.s, marker=MK[i], ms=4, color=OI[i], mec="k", mew=0.3, lw=0.8, label=rf"$\rho$ = {rho}")
    m = N.Mef.max() + 0.2
    ax[1].plot([1, m], [1, m], color="0.7", lw=0.8, zorder=0)
    ax[1].set_xlabel(r"$M_\mathrm{ef}=M/[1+(M-1)\rho]$")
    ax[1].set_ylabel("Sum of\nfitted exponents")
    ax[1].legend(loc="upper left")
    letter(ax[0], "a", -0.18)
    letter(ax[1], "b", -0.2)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGURES, "Figure_1.pdf"))
    plt.close(fig)


def figure2():
    dig = pd.read_csv(os.path.join(ROOT, "results", "digits", "rules.csv"))
    dg = pd.read_csv(os.path.join(ROOT, "results", "digits", "diagnostics.csv"))
    w = dig.pivot_table(index=["ensemble", "split"], columns="method", values="acc")
    gd = (w[D1] - w[BEST]).rename("gain").reset_index().merge(dg[["ensemble", "split", "rho_err"]], on=["ensemble", "split"])
    order = ["trees, all features", "six model families", "ExtraTrees, overlapping halves", "ExtraTrees, disjoint sixths"]
    short = dict(zip(order, ["six tree ensembles", "six model families", "ET, random halves", "ET, disjoint sixths"]))
    rules = [("Soft", "Average"), ("PesosOptimos_global", "A3 stacking"), ("C1_Bayes_contraccion", r"C1 product, $\beta=1$"),
             ("C2_Bayes_atemperado_rho", r"C2, $\beta=M_\mathrm{ef}/M$"), ("C2_Bayes_atemperado_opt", r"C2, fitted $\beta$"), (D1, "D1 log-pool")]
    E = dig.groupby(["ensemble", "method"]).ECE.mean()
    yy = np.arange(len(rules))
    fig, ax = plt.subplots(1, 2, figsize=(6.3, 2.9), gridspec_kw=dict(width_ratios=[1, 1.15]))
    for i, e in enumerate(order):
        g = gd[gd.ensemble == e]
        ax[0].scatter(g.rho_err, 100 * g.gain, s=16, marker=MK[i], color=OI[i], edgecolor="k", linewidth=0.3, label=short[e])
        ax[1].scatter([E[(e, r)] for r, _ in rules], yy + (i - 1.5) * 0.15, s=16, marker=MK[i], color=OI[i], edgecolor="k", linewidth=0.3)
    ax[0].axhline(0, color="0.7", lw=0.7, zorder=0)
    ax[0].set_xlabel("Mean error correlation of the six models")
    ax[0].set_ylabel("Accuracy gain over best\nmodel (points)")
    ax[0].legend(loc="upper right", fontsize=7, handletextpad=0.1)
    ax[1].set_yticks(yy)
    ax[1].set_yticklabels([l for _, l in rules])
    ax[1].invert_yaxis()
    ax[1].set_xscale("log")
    ax[1].set_xlabel("Expected calibration error (test)")
    letter(ax[0], "a", -0.26)
    letter(ax[1], "b", -0.55)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGURES, "Figure_2.pdf"))
    plt.close(fig)


def figure3(m):
    k = len(TABLE_RULES)
    q = nemenyi_cd(k, 1) / np.sqrt(k * (k + 1) / 6)
    fig, axes = plt.subplots(3, 1, figsize=(6.3, 8.0))
    for ax, e in zip(axes, ENSEMBLES):
        w = m[m.conjunto == e].pivot(index="dataset", columns="metodo", values="logloss")[TABLE_RULES]
        r = w.rank(axis=1).mean().sort_values()
        N = len(w)
        cd = q * np.sqrt(k * (k + 1) / (6 * N))
        names, vals, half = list(r.index), r.values, (k + 1) // 2
        cl = []
        for i in range(k):
            j = i
            while j + 1 < k and vals[j + 1] - vals[i] < cd:
                j += 1
            if j > i and not any(a <= i and j <= b for a, b in cl):
                cl.append((i, j))
        y0, sp, dy = 0.0, 0.05, 0.17
        ytop = y0 - 0.22 - sp * len(cl)
        ax.set_xlim(0.4, k + 0.6)
        ax.set_ylim(ytop - dy * half - 0.05, 0.75)
        ax.axis("off")
        ax.text(0.5, 0.995, f"{ENS_LABEL[e]} (N = {N} data sets)", transform=ax.transAxes, ha="center", va="top", fontsize=8)
        ax.hlines(y0, 1, k, color="k", lw=0.8)
        for t in range(1, k + 1):
            ax.vlines(t, y0, y0 + 0.05, color="k", lw=0.6)
            ax.text(t, y0 + 0.08, str(t), ha="center", va="bottom", fontsize=7)
        ax.hlines(y0 + 0.36, 1, 1 + cd, color="k", lw=1.2)
        ax.vlines([1, 1 + cd], y0 + 0.33, y0 + 0.39, color="k", lw=1)
        ax.text(1 + cd + 0.15, y0 + 0.36, f"CD = {cd:.1f}", ha="left", va="center", fontsize=7)
        for c, (i, j) in enumerate(cl):
            ax.hlines(y0 - 0.06 - sp * c, vals[i] - 0.05, vals[j] + 0.05, color="k", lw=2.0)
        for i, (nm, v) in enumerate(zip(names, vals)):
            lab = SHORT[nm]
            if i < half:
                yy, xx, ha, x0, x1 = ytop - dy * i, 0.45, "left", 0.45, v
            else:
                yy, xx, ha, x0, x1 = ytop - dy * (k - 1 - i), k + 0.55, "right", v, k + 0.55
            ax.vlines(v, yy, y0, color="0.55", lw=0.5, zorder=0)
            ax.hlines(yy, x0, x1, color="0.55", lw=0.5, zorder=0)
            ax.text(xx, yy + 0.015, f"{lab} ({round_half_up(v):.1f})", ha=ha, va="bottom", fontsize=6.6,
                    fontweight="bold" if lab in LOGPOOLS else "normal")
    for ax, L in zip(axes, "abc"):
        letter(ax, L, dx=0.0, dy=0.94)
    fig.tight_layout(h_pad=0.4)
    fig.savefig(os.path.join(FIGURES, "Figure_3.pdf"))
    plt.close(fig)


def figure4():
    rules = [("Soft", "Linear average", "Avg."), ("PesosOptimos_global", "A3 optimal linear mixture", "A3"),
             ("Stacking_LogReg", "D2 logistic stacking", "D2"), ("C2_Bayes_atemperado_opt", r"C2 tempered product, fitted $\beta$", "C2"),
             (D1, "D1 log-pool", "D1")]
    cols = ["0.45", OI[1], OI[3], OI[2], OI[0]]
    rows = []
    for f in probability_files():
        ens = os.path.basename(f)[:-4].split("__")[1]
        Po, ytr, Pt, yte = load_npz(f)
        for code, _, short in rules:
            p = np.clip(tf.RULES[code]().fit(Po, ytr).predict_proba(Pt), 1e-15, 1)
            p /= p.sum(1, keepdims=True)
            rows.append(pd.DataFrame(dict(ensemble=ens, rule=short, conf=p.max(1), correct=(p.argmax(1) == yte).astype(float), w=1.0 / len(yte))))
    rel = pd.concat(rows, ignore_index=True)
    edges = np.linspace(0, 1, 16)
    fig, ax = plt.subplots(1, 3, figsize=(6.3, 2.6), sharey=True)
    for a, e in zip(ax, ENSEMBLES):
        g0 = rel[rel.ensemble == e]
        a.plot([0, 1], [0, 1], color="0.7", lw=0.8, zorder=0)
        txt = []
        for i, (code, lab, short) in enumerate(rules):
            g = g0[g0.rule == short]
            b = np.clip(np.digitize(g.conf, edges[1:-1]), 0, 14)
            W = np.bincount(b, g.w, 15)
            A = np.bincount(b, g.w * g.correct, 15)
            C = np.bincount(b, g.w * g.conf, 15)
            ece = float(np.sum(np.abs(A[W > 0] - C[W > 0])) / W.sum())
            keep = W / W.sum() >= 0.005
            a.plot(C[keep] / W[keep], A[keep] / W[keep], marker=MK[i], ms=3.2, lw=1.0, color=cols[i], mec="k", mew=0.25, label=lab)
            txt.append(f"{short:<5s}{ece:.3f}")
        a.text(0.97, 0.03, "ECE\n" + "\n".join(txt), transform=a.transAxes, va="bottom", ha="right", fontsize=6.5, family="monospace", linespacing=1.15)
        a.set_title(ENS_LABEL[e])
        a.set_xlim(0.15, 1)
        a.set_ylim(0.15, 1)
        a.set_xlabel("Mean confidence")
    ax[0].set_ylabel("Accuracy")
    h, l = ax[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, fontsize=7, bbox_to_anchor=(0.5, 0.0))
    for a, L in zip(ax, "abc"):
        letter(a, L, dx=-0.16 if L == "a" else -0.08)
    fig.tight_layout(w_pad=0.6, rect=(0, 0.11, 1, 1))
    fig.savefig(os.path.join(FIGURES, "Figure_4.pdf"))
    plt.close(fig)


def figure5():
    G = pd.read_csv(os.path.join(OUT, "gains.csv"), index_col=[0, 1])
    B = pd.read_csv(os.path.join(OUT, "exponent_sums.csv"), index_col=[0, 1])
    fig, ax = plt.subplots(1, 2, figsize=(6.3, 2.8))
    for i, e in enumerate(ENSEMBLES):
        g = G.xs(e, level="conjunto")
        h = B.xs(e, level="conjunto")
        lab = ENS_LABEL[e] if e == "ET_random_halves" else ENS_LABEL[e][0].lower() + ENS_LABEL[e][1:]
        ax[0].scatter(g.rho, 100 * g.gain, s=16, marker=MK[i], color=OI[i], edgecolor="k", linewidth=0.3, label=lab)
        ax[1].scatter(h.overconf, h.sum_free, s=16, marker=MK[i], color=OI[i], edgecolor="k", linewidth=0.3)
    ax[0].axhline(0, color="0.7", lw=0.7, zorder=0)
    ax[0].set_xlabel("Mean error correlation of the six models")
    ax[0].set_ylabel("Accuracy gain over best model (points)")
    ax[0].legend(loc="upper right", fontsize=7, handletextpad=0.1)
    ax[1].axhline(1, color="0.7", lw=0.7, zorder=0)
    ax[1].axvline(0, color="0.85", lw=0.6, zorder=0)
    ax[1].set_yscale("log")
    ax[1].set_yticks([0.1, 0.3, 1, 3, 10, 30])
    ax[1].set_yticklabels(["0.1", "0.3", "1", "3", "10", "30"])
    ax[1].set_xlabel("Mean over-confidence of the members")
    ax[1].set_ylabel("Sum of free-sign exponents (log scale)")
    letter(ax[0], "a", dx=-0.26)
    letter(ax[1], "b", dx=-0.22)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGURES, "Figure_5.pdf"))
    plt.close(fig)


def figure6(m):
    W = {k: m.pivot_table(index=["dataset", "conjunto"], columns="metodo", values=k) for k in ["acc", "logloss"]}
    comps = [("Best single", BEST), ("Average", "Soft"), ("A3", "PesosOptimos_global"), ("D2", "Stacking_LogReg")]
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.7))
    rng = np.random.default_rng(0)
    for ax, met, sc, lab in [(axs[0], "acc", 100, "Accuracy gain of D1 (points)"), (axs[1], "logloss", 1, "Log-loss reduction by D1")]:
        for i, (_, c) in enumerate(comps):
            d = (W[met][D1] - W[met][c]) if met == "acc" else (W[met][c] - W[met][D1])
            v = (sc * d).groupby(level="dataset").mean().values
            ax.scatter(i + rng.uniform(-0.12, 0.12, len(v)), v, s=10, color="0.35", alpha=0.6, lw=0)
            ax.hlines(np.median(v), i - 0.25, i + 0.25, color="k", lw=2)
        ax.set_xticks(range(len(comps)))
        ax.set_xticklabels([c for c, _ in comps])
        ax.axhline(0, color="0.6", lw=0.8, zorder=0)
        ax.set_ylabel(lab)
        ax.set_xlabel("Comparator")
        if met == "logloss":
            ax.set_yscale("symlog", linthresh=0.05, linscale=0.6)
            ax.yaxis.set_major_locator(mt.FixedLocator([-0.05, 0, 0.05, 0.1, 0.2, 0.5, 1]))
            ax.yaxis.set_minor_locator(mt.NullLocator())
            ax.yaxis.set_major_formatter(mt.FuncFormatter(lambda v, p: f"{v:g}"))
    letter(axs[0], "a", -0.18)
    letter(axs[1], "b", -0.18)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGURES, "Figure_6.pdf"))
    plt.close(fig)


if __name__ == "__main__":
    os.makedirs(FIGURES, exist_ok=True)
    res, _ = load_results()
    m = res.groupby(["dataset", "conjunto", "metodo"])[["acc", "logloss", "ECE"]].mean().reset_index()
    which = sys.argv[1:] or ["1", "2", "3", "4", "5", "6"]
    if "1" in which:
        figure1()
    if "2" in which:
        figure2()
    if "3" in which:
        figure3(m)
    if "4" in which:
        figure4()
    if "5" in which:
        figure5()
    if "6" in which:
        figure6(m)
