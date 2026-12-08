import os
import sys
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.datasets import load_digits
from sklearn.model_selection import StratifiedKFold, train_test_split

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import tempered_fusion as tf
from ensembles import digits_ensembles, RULES

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "digits")

if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    X, y = load_digits(return_X_y=True)
    K = 10
    rows, diag = [], []
    for split in range(10):
        Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.5, stratify=y, random_state=split)
        skf = StratifiedKFold(5, shuffle=True, random_state=split)
        for name, models in digits_ensembles(split).items():
            Ptr = np.zeros((6, len(ytr), K))
            Pte = np.zeros((6, len(yte), K))
            for m, est in enumerate(models):
                for a, b in skf.split(Xtr, ytr):
                    Ptr[m, b] = clone(est).fit(Xtr[a], ytr[a]).predict_proba(Xtr[b])
                Pte[m] = clone(est).fit(Xtr, ytr).predict_proba(Xte)
            Ptr = np.clip(Ptr, 1e-6, 1)
            Ptr /= Ptr.sum(2, keepdims=True)
            Pte = np.clip(Pte, 1e-6, 1)
            Pte /= Pte.sum(2, keepdims=True)
            out = {}
            for rule in RULES:
                f = tf.RULES[rule]().fit(Ptr, ytr)
                out[rule] = f.predict_proba(Pte)
                if rule == "C2_Bayes_atemperado_opt":
                    beta_c2 = f.beta_
                if rule == "C2_Bayes_atemperado_rho":
                    rho, mef = f.rho_, f.Mef_
            bu, cu = tf.fit_logpool(np.log(Ptr), ytr, K)
            out["LogPool_signo_libre"] = tf.apply_pool(np.log(Pte), bu, cu)
            accs = [tf.accuracy(Pte[m], yte) for m in range(6)]
            diag.append(dict(ensemble=name, split=split, best_single_acc=max(accs), rho_err=rho, Mef=mef, beta_C2fit=beta_c2,
                             sum_beta_free=bu.sum(), min_beta_free=bu.min(), oracle=float((Pte.argmax(2) == yte[None]).any(0).mean())))
            for rule, P in out.items():
                rows.append(dict(ensemble=name, split=split, method=rule, acc=tf.accuracy(P, yte), logloss=tf.logloss(P, yte), ECE=tf.ece(P, yte)))
    pd.DataFrame(rows).to_csv(f"{OUT}/rules.csv", index=False)
    pd.DataFrame(diag).to_csv(f"{OUT}/diagnostics.csv", index=False)
    print(pd.DataFrame(rows).groupby(["method", "ensemble"])[["acc", "logloss"]].mean().unstack().round(3).to_string())
