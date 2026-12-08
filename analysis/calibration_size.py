import os
import numpy as np
import pandas as pd
from common import probability_files, load_npz, OUT
import tempered_fusion as tf

SIZES = [50, 100, 200, 500, 1000]
RULES = ["MejorModelo(F1)", "Soft", "PesosOptimos_global", "C2_Bayes_atemperado_opt", "D1_LogPool_global_sesgo", "Stacking_LogReg"]


def stratified_subset(y, n, K, rng):
    counts = np.bincount(y, minlength=K)
    if n < 2 * K or n >= len(y) or (counts < 2).any():
        return None
    alloc = np.minimum(np.maximum(2, np.floor(n * counts / counts.sum()).astype(int)), counts)
    while alloc.sum() > n:
        alloc[np.argmax(alloc)] -= 1
    idx = np.concatenate([rng.choice(np.where(y == k)[0], alloc[k], replace=False) for k in range(K)])
    if alloc.sum() < n:
        rest = np.setdiff1d(np.arange(len(y)), idx)
        idx = np.r_[idx, rng.choice(rest, n - alloc.sum(), replace=False)]
    return idx


if __name__ == "__main__":
    rows = []
    for f in [f for f in probability_files() if f.endswith("__s0.npz")]:
        ds, ens, _ = os.path.basename(f)[:-4].split("__")
        Po, ytr, Pt, yte = load_npz(f)
        K = Po.shape[2]
        for n in SIZES:
            for rep in range(2):
                idx = stratified_subset(ytr, n, K, np.random.default_rng(1000 * rep + n))
                if idx is None:
                    continue
                P, y = Po[:, idx], ytr[idx]
                out = {r: tf.RULES[r]().fit(P, y).predict_proba(Pt) for r in RULES}
                b, c = tf.fit_logpool(np.log(P), y, K)
                out["LogPool_signo_libre"] = tf.apply_pool(np.log(Pt), b, c)
                b, c, _ = tf.fit_logpool_ridge(np.log(P), y, K, seed=rep)
                out["LogPool_signo_libre_ridge"] = tf.apply_pool(np.log(Pt), b, c)
                for r, p in out.items():
                    p = np.clip(p, 1e-15, 1)
                    p /= p.sum(1, keepdims=True)
                    rows.append(dict(dataset=ds, conjunto=ens, n_cal=n, rep=rep, metodo=r, acc=tf.accuracy(p, yte), logloss=tf.logloss(p, yte)))
    df = pd.DataFrame(rows)
    df.to_csv(f"{OUT}/calibration_size.csv", index=False)
    a = df.groupby(["dataset", "conjunto", "n_cal", "metodo"])[["acc", "logloss"]].mean().reset_index()
    for met, sc, sg in [("acc", 100, 1), ("logloss", 1, -1)]:
        W = a.pivot_table(index=["dataset", "conjunto", "n_cal"], columns="metodo", values=met)
        D = {r: ((W["D1_LogPool_global_sesgo"] - W[r]) * sc * sg).groupby(level=["dataset", "n_cal"]).mean().groupby(level="n_cal").median()
             for r in W.columns if r != "D1_LogPool_global_sesgo"}
        print(met)
        print(pd.DataFrame(D).round(3).to_string())
