import os
import numpy as np
from common import probability_files, load_npz, OUT
import tempered_fusion as tf

RULES = ["MejorModelo(F1)", "Soft", "PesosOptimos_global", "C1_Bayes_contraccion", "C2_Bayes_atemperado_rho",
         "C2_Bayes_atemperado_opt", "D1_LogPool_global_sesgo", "Stacking_LogReg"]
REFIT = os.path.join(OUT, "refit")


def refit(f):
    Po, ytr, Pt, yte = load_npz(f)
    K = Po.shape[2]
    out = {}
    for r in RULES:
        p = np.clip(tf.RULES[r]().fit(Po, ytr).predict_proba(Pt), 1e-15, 1)
        out[r] = p / p.sum(1, keepdims=True)
    lPo, lPt = np.log(Po), np.log(Pt)
    b_free, c = tf.fit_logpool(lPo, ytr, K)
    out["LogPool_signo_libre"] = tf.apply_pool(lPt, b_free, c)
    b, c = tf.fit_logpool(lPo, ytr, K, nonneg=True)
    out["LogPool_no_negativo_propio"] = tf.apply_pool(lPt, b, c)
    b_ridge, c, lam = tf.fit_logpool_ridge(lPo, ytr, K)
    out["LogPool_signo_libre_ridge"] = tf.apply_pool(lPt, b_ridge, c)
    prior = np.bincount(ytr, minlength=K) / len(ytr)
    return out, yte, prior, b_free, b_ridge, lam


if __name__ == "__main__":
    os.makedirs(REFIT, exist_ok=True)
    for f in probability_files():
        dst = os.path.join(REFIT, os.path.basename(f))
        if os.path.exists(dst):
            continue
        out, yte, prior, b_free, b_ridge, lam = refit(f)
        np.savez_compressed(dst, yte=yte, prior=prior, rules=np.array(list(out)), beta_free=b_free, beta_ridge=b_ridge, lam_ridge=lam,
                            **{f"P_{j}": p.astype(np.float32) for j, p in enumerate(out.values())})
        print(os.path.basename(f))
