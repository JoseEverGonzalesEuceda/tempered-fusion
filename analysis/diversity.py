import os
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import spearmanr
from common import load_results, probability_files, OUT, D1, BEST


def pair_measures(f):
    z = np.load(f)
    C = z["P_te"].astype(float).argmax(2) == z["yte"][None]
    Q, dis = [], []
    for i in range(len(C)):
        for j in range(i + 1, len(C)):
            a, b = C[i], C[j]
            n11, n00, n10, n01 = (a & b).sum(), (~a & ~b).sum(), (a & ~b).sum(), (~a & b).sum()
            den = n11 * n00 + n01 * n10
            Q.append((n11 * n00 - n01 * n10) / den if den > 0 else np.nan)
            dis.append((n10 + n01) / len(a))
    acc = C.mean(1)
    return dict(Q=np.nanmean(Q), dis=np.mean(dis), acc_best=acc.max(), acc_mean=acc.mean(), oracle=C.any(0).mean())


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    rows = []
    for f in probability_files():
        ds, ens, s = os.path.basename(f)[:-4].split("__")
        rows.append(dict(dataset=ds, conjunto=ens, **pair_measures(f)))
    D = pd.DataFrame(rows).groupby(["dataset", "conjunto"]).mean(numeric_only=True)
    res, diag = load_results()
    acc = res.groupby(["dataset", "conjunto", "metodo"]).acc.mean().unstack()
    D["gain"] = 100 * (acc[D1] - acc[BEST])
    D["headroom"] = D.oracle - acc[BEST]
    D["rho"] = diag.groupby(["dataset", "conjunto"]).rho_err.mean()
    D["spread"] = D.acc_best - D.acc_mean
    D["err_best"] = 1 - D.acc_best
    cols = ["gain", "headroom", "rho", "Q", "dis", "spread", "err_best"]
    dm = D[cols] - D[cols].groupby(level="dataset").transform("mean")
    for c in ["rho", "Q", "dis"]:
        print(c, "vs oracle gap:", round(spearmanr(dm[c], dm.headroom).statistic, 2), "| vs gain:", round(spearmanr(dm[c], dm.gain).statistic, 2))
    for X in [["rho"], ["rho", "spread", "err_best"]]:
        Z = (dm[X] - dm[X].mean()) / dm[X].std()
        fit = sm.OLS(dm.gain / dm.gain.std(), sm.add_constant(Z)).fit()
        print(X, "R2 =", round(fit.rsquared, 2), fit.params[X].round(2).to_dict())
    D.to_csv(f"{OUT}/diversity.csv")
