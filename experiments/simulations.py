import os
import sys
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import tempered_fusion as tf
from latent_model import generate, beta_theory, block_corr

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "simulations")


def log_pool(logP, b, c):
    z = np.einsum("m,mnk->nk", b, logP) + c
    return z - logsumexp(z, 1, keepdims=True)


def ll(lp, y):
    return -lp[np.arange(len(y)), y].mean()


def scenarios(K=7, reps=5, n=20000):
    sig_m = np.array([0.55, 0.60, 0.65, 0.55, 0.60, 0.65])
    Rm = block_corr(6, [[0, 1, 2], [3, 4, 5]], 0.60, 0.20)
    sig = np.array([0.50, 0.60, 0.70, 0.50, 0.60, 0.70])
    Rb = block_corr(6, [[0, 1, 2], [3, 4, 5]], 0.85, 0.30)
    R3 = np.array([[1, .95, .3], [.95, 1, .3], [.3, .3, 1]])
    s3 = np.array([0.45, 0.65, 0.6])
    scen = {"A": (Rm, sig_m, sig_m.copy()),
            "B": (Rm, sig_m, sig_m * np.array([0.6, 1.0, 1.5, 0.7, 1.2, 1.0])),
            "C": (Rb, sig, sig.copy()),
            "D": (R3, s3, s3.copy())}
    rows, betas = [], []
    for name, (R, s, t) in scen.items():
        bt = beta_theory(R, s, t)
        for rep in range(reps):
            rng = np.random.default_rng(100 + rep)
            Ltr, ytr, _ = generate(n, R, s, t, rng, K)
            Lte, yte, lp_exact = generate(n, R, s, t, rng, K)
            res = {"exact posterior": lp_exact, "product, beta=1": log_pool(Lte, np.ones(len(s)), 0)}
            bu, cu = tf.fit_logpool(Ltr, ytr, K)
            res["log-pool, free sign"] = log_pool(Lte, bu, cu)
            bn, cn = tf.fit_logpool(Ltr, ytr, K, nonneg=True)
            res["log-pool, beta>=0"] = log_pool(Lte, bn, cn)
            res["log-pool, theoretical beta"] = log_pool(Lte, bt, 0)
            S = Ltr.sum(0)
            r_ = minimize_scalar(lambda b: ll(S * b - logsumexp(S * b, 1, keepdims=True), ytr), bounds=(0.01, 3), method="bounded")
            res["product, scalar beta fitted"] = log_pool(Lte, np.full(len(s), r_.x), 0)
            Ptr, Pte = np.exp(Ltr), np.exp(Lte)
            res["average"] = np.log(Pte.mean(0) + 1e-300)
            for rule in ["PesosOptimos_global", "C2_Bayes_atemperado_opt", "C2_Bayes_atemperado_rho"]:
                f = tf.RULES[rule]().fit(Ptr, ytr)
                res[rule] = np.log(np.clip(f.predict_proba(Pte), 1e-300, 1))
            res["best single"] = Lte[min(range(len(s)), key=lambda m: ll(Ltr[m], ytr))]
            for rule, lp in res.items():
                P = np.exp(lp)
                rows.append(dict(scenario=name, rep=rep, method=rule, logloss=ll(lp, yte), acc=tf.accuracy(P, yte), ECE=tf.ece(P, yte)))
            for m in range(len(s)):
                betas.append(dict(scenario=name, rep=rep, model=m, theory=bt[m], free=bu[m], nonneg=bn[m]))
    pd.DataFrame(rows).to_csv(f"{OUT}/scenarios.csv", index=False)
    pd.DataFrame(betas).to_csv(f"{OUT}/exponents.csv", index=False)


def effective_number(K=7):
    rows = []
    for M in [2, 3, 4, 6, 8, 12]:
        for rho in [0.2, 0.5, 0.8]:
            R = np.full((M, M), rho)
            np.fill_diagonal(R, 1)
            s = np.full(M, 0.6)
            for rep in range(3):
                Ltr, ytr, _ = generate(10000, R, s, s, np.random.default_rng(1000 + rep), K)
                bu, _ = tf.fit_logpool(Ltr, ytr, K)
                rows.append(dict(M=M, rho=rho, rep=rep, sum_beta=bu.sum(), Mef=M / (1 + (M - 1) * rho)))
    pd.DataFrame(rows).to_csv(f"{OUT}/effective_number.csv", index=False)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    scenarios()
    effective_number()
    S = pd.read_csv(f"{OUT}/scenarios.csv")
    print(S.groupby(["method", "scenario"])[["acc", "logloss"]].mean().unstack().round(3).to_string())
