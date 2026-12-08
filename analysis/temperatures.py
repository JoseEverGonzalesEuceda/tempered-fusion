import os
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp
from scipy.stats import spearmanr
from common import probability_files, load_npz, OUT
import tempered_fusion as tf


def fitted_temperature(lp, y):
    def nll(logT):
        z = lp / np.exp(logT)
        z = z - logsumexp(z, 1, keepdims=True)
        return -z[np.arange(len(y)), y].mean()
    return float(np.exp(minimize_scalar(nll, bounds=(-3, 3), method="bounded").x))


if __name__ == "__main__":
    rows = []
    for f in probability_files():
        ds, ens, s = os.path.basename(f)[:-4].split("__")
        Po, ytr, _, _ = load_npz(f)
        lp = np.log(Po)
        T = np.array([fitted_temperature(lp[m], ytr) for m in range(len(Po))])
        b, _ = tf.fit_logpool(lp, ytr, Po.shape[2])
        rows.append(dict(dataset=ds, conjunto=ens, semilla=int(s[1:]), inv_T=np.mean(1 / T), sum_free=b.sum()))
    D = pd.DataFrame(rows)
    D.to_csv(f"{OUT}/temperatures.csv", index=False)
    G = D.groupby(["dataset", "conjunto"]).mean(numeric_only=True)
    print("Spearman, sum of free exponents vs mean 1/T:", round(spearmanr(G.sum_free, G.inv_T).statistic, 2))
    dm = G - G.groupby(level="dataset").transform("mean")
    print("Within data sets:", round(spearmanr(dm.sum_free, dm.inv_T).statistic, 2))
