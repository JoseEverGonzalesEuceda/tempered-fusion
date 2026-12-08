import glob
import json
import os
import numpy as np
import pandas as pd
from common import load_results, OUT
from refit import REFIT

if __name__ == "__main__":
    _, diag = load_results()
    rows = []
    for (ds, e), g in diag.groupby(["dataset", "conjunto"]):
        B = np.vstack([json.loads(b) for b in g.sort_values("semilla")["betas_LogPool_signo_libre"]])
        rows.append(dict(sd=B.std(0, ddof=1).mean(), absmean=np.abs(B).mean(), neg_any=(B < 0).any(0).sum(), neg_all=(B < 0).all(0).sum(),
                         sign_change=bool(((B < 0).any(0) & (B > 0).any(0)).any())))
    S = pd.DataFrame(rows)
    print("Median split-to-split SD of an exponent:", round(S.sd.median(), 2), "| median |exponent|:", round(S.absmean.median(), 2))
    print("Negative in at least one split:", int(S.neg_any.sum()), "| in all three:", int(S.neg_all.sum()))
    print("Pairs with a sign change between splits:", int(S.sign_change.sum()), "of", len(S))
    lam, sums = [], []
    for f in sorted(glob.glob(os.path.join(REFIT, "*.npz"))):
        z = np.load(f)
        ds, ens, _ = os.path.basename(f)[:-4].split("__")
        lam.append(float(z["lam_ridge"]))
        sums.append(dict(dataset=ds, conjunto=ens, free=z["beta_free"].sum(), ridge=z["beta_ridge"].sum(), neg_ridge=(z["beta_ridge"] < 0).any()))
    if lam:
        print("Ridge lambda chosen:", pd.Series(lam).value_counts().sort_index().to_dict())
        T = pd.DataFrame(sums).groupby(["dataset", "conjunto"]).agg(free=("free", "mean"), ridge=("ridge", "mean"), neg=("neg_ridge", "max"))
        print("Pairs with a negative ridge exponent:", int(T.neg.sum()), "of", len(T))
        print(T.loc[["MiceProtein", "analcatdata_authorship"]].round(2).to_string())
