import glob
import os
import numpy as np
import pandas as pd
from scipy.stats import rankdata, wilcoxon
from common import OUT
import tempered_fusion as tf
from refit import REFIT

SHIFT_RULES = ["MejorModelo(F1)", "Soft", "PesosOptimos_global", "C2_Bayes_atemperado_opt", "D1_LogPool_global_sesgo",
               "LogPool_signo_libre", "Stacking_LogReg"]


def load_refit(f):
    z = np.load(f)
    P = {r: z[f"P_{j}"].astype(float) for j, r in enumerate(z["rules"])}
    for r in P:
        P[r] /= P[r].sum(1, keepdims=True)
    return P, z["yte"], z["prior"]


def hybrid(Q, y):
    yd = Q["D1_LogPool_global_sesgo"].argmax(1)
    yc = Q["C2_Bayes_atemperado_opt"].argmax(1)
    conf = Q["C2_Bayes_atemperado_opt"][np.arange(len(y)), yd]
    return dict(disagree=float((yd != yc).mean()), ece_hybrid=tf.ece_binned(None, y, conf=conf, correct=yd == y),
                ece_D1=tf.ece_binned(Q["D1_LogPool_global_sesgo"], y), ece_C2=tf.ece_binned(Q["C2_Bayes_atemperado_opt"], y))


if __name__ == "__main__":
    metrics, shift, hyb = [], [], []
    for f in sorted(glob.glob(os.path.join(REFIT, "*.npz"))):
        ds, ens, s = os.path.basename(f)[:-4].split("__")
        P, yte, prior = load_refit(f)
        base = dict(dataset=ds, conjunto=ens, semilla=int(s[1:]))
        for r, p in P.items():
            row = dict(base, metodo=r, acc=tf.accuracy(p, yte), logloss=tf.logloss(p, yte), brier=tf.brier(p, yte), cwECE=tf.classwise_ece(p, yte))
            for b in (10, 15, 20, 30):
                row[f"ECE{b}"] = tf.ece_binned(p, yte, bins=b)
            metrics.append(row)
        hyb.append(dict(base, shift=0.0, em=False, **hybrid(P, yte)))
        test_prior = np.bincount(yte, minlength=len(prior)) / len(yte)
        for sh in (0.5, 1.0):
            for d in range(5):
                idx, target = tf.shift_indices(yte, test_prior, sh, np.random.default_rng(10 * d + int(10 * sh)))
                y = yte[idx]
                for em in (False, True):
                    Q = {r: (tf.em_prior_correction(P[r][idx], prior)[0] if em else P[r][idx]) for r in SHIFT_RULES}
                    for r, q in Q.items():
                        shift.append(dict(base, shift=sh, draw=d, em=em, metodo=r, acc=tf.accuracy(q, y), logloss=tf.logloss(q, y),
                                          ECE=tf.ece_binned(q, y), brier=tf.brier(q, y), cwECE=tf.classwise_ece(q, y)))
                    hyb.append(dict(base, shift=sh, em=em, **hybrid(Q, y)))
    M = pd.DataFrame(metrics)
    S = pd.DataFrame(shift)
    H = pd.DataFrame(hyb)
    M.to_csv(f"{OUT}/metrics_in_domain.csv", index=False)
    S.to_csv(f"{OUT}/label_shift.csv", index=False)
    H.to_csv(f"{OUT}/hybrid.csv", index=False)
    A = M.groupby(["dataset", "conjunto", "metodo"]).mean(numeric_only=True).reset_index()
    ranks = {}
    for met in ["brier", "cwECE", "ECE10", "ECE30"]:
        W = A.pivot_table(index=["dataset", "conjunto"], columns="metodo", values=met)
        R = W.apply(lambda r: pd.Series(rankdata(r), index=r.index), axis=1)
        ranks[met] = R.groupby(level="conjunto").mean().T
    T = pd.concat(ranks, axis=1).round(1)
    T.to_csv(f"{OUT}/tableD1_ranks.csv")
    print(T.to_string())
    D = S.groupby(["dataset", "metodo", "shift", "em"]).mean(numeric_only=True).reset_index()
    print(D[D["shift"] == 1.0].groupby(["em", "metodo"])[["acc", "logloss", "ECE", "brier"]].median().round(3).to_string())
    h = H.groupby(["dataset", "shift", "em"]).mean(numeric_only=True).reset_index()
    print(h.groupby(["shift", "em"])[["disagree", "ece_hybrid", "ece_D1", "ece_C2"]].median().round(3).to_string())
