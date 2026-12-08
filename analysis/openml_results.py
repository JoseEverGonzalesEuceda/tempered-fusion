import json
import os
import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare, wilcoxon, spearmanr
from common import load_results, ENSEMBLES, TABLE_RULES, D1, BEST, FREE, NONNEG, OUT, nemenyi_cd, round_half_up

COMPARISONS = [("D1 vs best single", D1, BEST), ("D1 vs A3", D1, "PesosOptimos_global"), ("D1 vs D2", D1, "Stacking_LogReg"),
               ("D1 vs average", D1, "Soft"), ("C2 fitted vs C2 Mef/M", "C2_Bayes_atemperado_opt", "C2_Bayes_atemperado_rho"),
               ("Free sign vs non-negative", FREE, NONNEG)]


def mean_ranks(m):
    table = {}
    for e in ENSEMBLES:
        for met, asc in [("acc", False), ("logloss", True), ("ECE", True)]:
            w = m[m.conjunto == e].pivot(index="dataset", columns="metodo", values=met)[TABLE_RULES]
            table[(e, met)] = w.rank(axis=1, ascending=asc).mean()
            st = friedmanchisquare(*[w[c].values for c in TABLE_RULES])
            print(f"Friedman {e} {met}: N={len(w)} p={st.pvalue:.1e} CD={nemenyi_cd(len(TABLE_RULES), len(w)):.1f}")
    return pd.DataFrame(table).map(round_half_up)


def effects(m, B=10000, seed=0):
    rng = np.random.default_rng(seed)
    W = {k: m.pivot_table(index=["dataset", "conjunto"], columns="metodo", values=k) for k in ["acc", "logloss", "ECE"]}
    rows = []
    for label, a, b in COMPARISONS:
        for met, scale, sign in [("acc", 100, 1), ("logloss", 1, -1), ("ECE", 1, -1)]:
            d = ((W[met][a] - W[met][b]) * scale * sign).groupby(level="dataset").mean().to_numpy()
            if not np.any(d):
                continue
            idx = rng.integers(0, len(d), (B, len(d)))
            ci_med = np.percentile(np.median(d[idx], axis=1), [2.5, 97.5])
            ci_mean = np.percentile(d[idx].mean(1), [2.5, 97.5])
            rows.append(dict(comparison=label, metric=met, N=len(d), better=int((d > 0).sum()), worse=int((d < 0).sum()),
                             median=np.median(d), median_lo=ci_med[0], median_hi=ci_med[1],
                             mean=d.mean(), mean_lo=ci_mean[0], mean_hi=ci_mean[1], p=wilcoxon(d).pvalue))
    return pd.DataFrame(rows)


def diversity_and_temperature(res, diag):
    key = ["dataset", "conjunto"]
    W = res.pivot_table(index=key, columns="metodo", values="acc")
    dg = diag.groupby(key)[["oraculo", "rho_err", "Mef", "beta_C2_fit"]].mean()
    G = pd.DataFrame({"gain": W[D1] - W[BEST], "headroom": dg.oraculo - W[BEST], "rho": dg.rho_err}).dropna()
    dm = G.groupby(level="dataset").transform(lambda x: x - x.mean())
    print("Within-data-set Spearman, rho vs oracle gap:", round(spearmanr(dm.rho, dm.headroom).statistic, 2),
          "| rho vs D1 gain:", round(spearmanr(dm.rho, dm.gain).statistic, 2))
    print("Median share of the oracle gap captured by D1:", round((G.gain / G.headroom).replace([np.inf, -np.inf], np.nan).median(), 2))
    D = diag.copy()
    D["overconf"] = [np.mean(json.loads(c)) - np.mean(json.loads(a)) for c, a in zip(D.conf_individuales, D.acc_individuales)]
    D["sum_free"] = [np.sum(json.loads(b)) for b in D["betas_" + FREE]]
    D["min_free"] = [np.min(json.loads(b)) for b in D["betas_" + FREE]]
    D["M"] = [len(json.loads(b)) for b in D["betas_" + FREE]]
    Bm = D.groupby(key)[["overconf", "sum_free", "min_free", "beta_C2_fit", "Mef", "M"]].mean()
    print("Spearman, over-confidence vs sum of free exponents:", round(spearmanr(Bm.overconf, Bm.sum_free).statistic, 2))
    print("Spearman, Mef/M vs fitted C2 beta:", round(spearmanr(Bm.Mef / Bm.M, Bm.beta_C2_fit).statistic, 2),
          "| fitted beta > Mef/M in", int((Bm.beta_C2_fit > Bm.Mef / Bm.M).sum()), "of", len(Bm))
    print("Pairs with a negative free exponent:", int((Bm.min_free < 0).sum()), "of", len(Bm))
    return G, Bm


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    res, diag = load_results()
    m = res.groupby(["dataset", "conjunto", "metodo"])[["acc", "logloss", "ECE", "mean_conf"]].mean().reset_index()
    print("Data sets:", res.dataset.nunique(), "| pairs:", m.groupby(["dataset", "conjunto"]).ngroups)
    T = mean_ranks(m)
    T.to_csv(f"{OUT}/table5_mean_ranks.csv")
    print(T.to_string())
    E = effects(m)
    E.to_csv(f"{OUT}/table6_paired_comparisons.csv", index=False)
    print(E.round(4).to_string())
    G, Bm = diversity_and_temperature(m, diag)
    G.to_csv(f"{OUT}/gains.csv")
    Bm.to_csv(f"{OUT}/exponent_sums.csv")
