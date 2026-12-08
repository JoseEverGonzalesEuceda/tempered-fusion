import os
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import tempered_fusion as tf
from latent_model import generate, beta_theory

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "simulations")

if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    K = 7
    R = np.array([[1, .95, .3], [.95, 1, .3], [.3, .3, 1]])
    s = np.array([0.45, 0.65, 0.6])
    bt = beta_theory(R, s, s)
    Lte, yte, lp = generate(20000, R, s, s, np.random.default_rng(7), K)
    acc_exact = (lp.argmax(1) == yte).mean()
    rows = []
    for n in [100, 300, 1000, 3000, 10000]:
        for rep in range(20):
            Ltr, ytr, _ = generate(n, R, s, s, np.random.default_rng(1000 * n + rep), K)
            if len(np.unique(ytr)) < K:
                continue
            fits = {"free sign": tf.fit_logpool(Ltr, ytr, K), "non-negative": tf.fit_logpool(Ltr, ytr, K, nonneg=True)}
            b, c, lam = tf.fit_logpool_ridge(Ltr, ytr, K, seed=rep)
            fits["free sign, ridge"] = (b, c)
            for name, (b, c) in fits.items():
                P = tf.apply_pool(Lte, b, c)
                rows.append(dict(n=n, rep=rep, pool=name, beta2=b[1], gap=100 * (acc_exact - tf.accuracy(P, yte))))
    df = pd.DataFrame(rows)
    df.to_csv(f"{OUT}/negative_exponents.csv", index=False)
    print(df.groupby(["pool", "n"]).agg(beta2=("beta2", "mean"), sd=("beta2", "std"), gap=("gap", "mean")).round(2).to_string())
