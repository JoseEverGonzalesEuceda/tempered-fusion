import argparse
import json
import os
import shutil
import subprocess
import sys
import time
import warnings
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.datasets import fetch_openml
from sklearn.model_selection import StratifiedKFold, train_test_split

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import tempered_fusion as tf
from ensembles import openml_ensembles, RULES, ORDINAL_RULES

warnings.filterwarnings("ignore")

RUN1 = {
    "car": {"ordinal": True, "orden": ["unacc", "acc", "good", "vgood"]},
    "nursery": {"ordinal": True, "orden": ["not_recom", "recommend", "very_recom", "priority", "spec_prior"]},
    "eucalyptus": {"ordinal": True, "orden": ["none", "low", "average", "good", "best"]},
    "ESL": {"ordinal": True},
    "LEV": {"ordinal": True},
    "SWD": {"ordinal": True},
    "ERA": {"ordinal": True},
    "wine-quality-red": {"ordinal": True},
    "abalone": {"ordinal": True, "bins": 5},
    "satimage": {"ordinal": False},
    "segment": {"ordinal": False},
    "vehicle": {"ordinal": False},
    "page-blocks": {"ordinal": False},
    "optdigits": {"ordinal": False},
    "pendigits": {"ordinal": False},
    "mfeat-factors": {"ordinal": False},
}

RUN2 = {name: {"id": i} for name, i in [
    ("balance-scale", 11), ("mfeat-fourier", 14), ("mfeat-karhunen", 16), ("mfeat-morphological", 18),
    ("mfeat-zernike", 22), ("cmc", 23), ("splice", 46), ("waveform-5000", 60), ("yeast", 181),
    ("analcatdata_authorship", 458), ("analcatdata_dmft", 469), ("artificial-characters", 1459),
    ("cnae-9", 1468), ("first-order-theorem-proving", 1475), ("gas-drift", 1476), ("har", 1478),
    ("wall-robot-navigation", 1497), ("semeion", 1501), ("GesturePhaseSegmentationProcessed", 4538),
    ("dna", 40670), ("MiceProtein", 40966), ("mfeat-pixel", 40979), ("steel-plates-fault", 40982),
    ("jungle_chess_2pcs_raw_endgame_complete", 41027)]}

SEEDS = (0, 1, 2)
MAX_ROWS = 10000


def load(name, info, max_rows=MAX_ROWS, seed=0):
    d = fetch_openml(data_id=info["id"], as_frame=True, parser="auto") if "id" in info else fetch_openml(name=name, as_frame=True, parser="auto")
    Xdf, yser = d.data.copy(), d.target
    for c in Xdf.columns:
        if not pd.api.types.is_numeric_dtype(Xdf[c]):
            Xdf[c] = Xdf[c].astype("category").cat.codes.replace(-1, np.nan)
    X = Xdf.to_numpy(float)
    X = np.where(np.isnan(X), np.nanmedian(X, axis=0), X)
    ys = pd.Series(yser).astype(str).str.strip()
    if info.get("bins"):
        v = pd.to_numeric(ys, errors="coerce")
        y = pd.qcut(v, info["bins"], labels=False, duplicates="drop").to_numpy(int)
        classes = [f"q{i}" for i in range(y.max() + 1)]
    else:
        if info.get("orden"):
            classes = [c for c in info["orden"] if c in set(ys)]
        else:
            try:
                classes = sorted(set(ys), key=float)
            except ValueError:
                classes = sorted(set(ys))
        mapping = {c: i for i, c in enumerate(classes)}
        ok = ys.isin(list(mapping)).to_numpy()
        X, ys = X[ok], ys[ok]
        y = ys.map(mapping).to_numpy().astype(int)
    valid = np.where(np.bincount(y) >= 20)[0]
    ok = np.isin(y, valid)
    X, y = X[ok], y[ok]
    remap = {c: i for i, c in enumerate(valid)}
    y = np.array([remap[v] for v in y])
    classes = [classes[c] for c in valid]
    if len(y) > max_rows:
        idx, _ = train_test_split(np.arange(len(y)), train_size=max_rows, stratify=y, random_state=seed)
        X, y = X[idx], y[idx]
    return X.astype(np.float32), y, classes, bool(info.get("ordinal", False))


def proba(m, X, K):
    p = np.zeros((len(X), K))
    p[:, np.asarray(m.classes_).astype(int)] = m.predict_proba(X)
    return p


def probabilities(models, Xtr, ytr, Xte, K, seed):
    cv = StratifiedKFold(5, shuffle=True, random_state=seed)
    P_oof = np.zeros((len(models), len(ytr), K))
    P_te = np.zeros((len(models), len(Xte), K))
    for i, est in enumerate(models):
        for a, b in cv.split(Xtr, ytr):
            P_oof[i][b] = proba(clone(est).fit(Xtr[a], ytr[a]), Xtr[b], K)
        P_te[i] = proba(clone(est).fit(Xtr, ytr), Xte, K)
    return P_oof, P_te


def run_dataset(name, info, out, gpu):
    if os.path.exists(f"{out}/results/{name}.csv"):
        return
    X, y, classes, ordinal = load(name, info)
    K, d = len(classes), X.shape[1]
    rows, diag = [], []
    rules = RULES + (ORDINAL_RULES if ordinal else [])
    for s in SEEDS:
        tr, te = train_test_split(np.arange(len(y)), test_size=0.5, stratify=y, random_state=s)
        ytr, yte = y[tr], y[te]
        for ens, models in openml_ensembles(s, d, gpu).items():
            P_oof, P_te = probabilities(models, X[tr], ytr, X[te], K, s)
            P_oof = np.clip(P_oof, 1e-6, 1)
            P_oof /= P_oof.sum(2, keepdims=True)
            P_te = np.clip(P_te, 1e-6, 1)
            P_te /= P_te.sum(2, keepdims=True)
            np.savez_compressed(f"{out}/probabilities/{name}__{ens}__s{s}.npz", P_oof=P_oof.astype(np.float16),
                                ytr=ytr.astype(np.int16), P_te=P_te.astype(np.float16), yte=yte.astype(np.int16))
            base = dict(dataset=name, semilla=s, conjunto=ens, K=K, n=len(y), d=d, ordinal=ordinal)
            for m in range(len(models)):
                rows.append({**base, "metodo": f"solo_{m}", **tf.all_metrics(P_te[m], yte, K)})
            extra = {}
            for rule in rules:
                f = tf.RULES[rule]().fit(P_oof, ytr)
                rows.append({**base, "metodo": rule, **tf.all_metrics(f.predict_proba(P_te), yte, K)})
                if rule == "C2_Bayes_atemperado_opt":
                    extra["beta_C2_fit"] = float(f.beta_)
                if rule == "C2_Bayes_atemperado_rho":
                    extra.update(rho_err=float(f.rho_), Mef=float(f.Mef_))
            for nonneg, label in [(False, "LogPool_signo_libre"), (True, "LogPool_no_negativo_propio")]:
                b, c = tf.fit_logpool(np.log(P_oof), ytr, K, nonneg=nonneg)
                rows.append({**base, "metodo": label, **tf.all_metrics(tf.apply_pool(np.log(P_te), b, c), yte, K)})
                extra[f"betas_{label}"] = json.dumps(np.round(b, 4).tolist())
            acc = [tf.accuracy(P_te[m], yte) for m in range(len(models))]
            conf = [float(P_te[m].max(1).mean()) for m in range(len(models))]
            diag.append({**base, "mejor_individual": max(acc), "acc_individuales": json.dumps(acc),
                         "conf_individuales": json.dumps(conf), "oraculo": float(np.mean((P_te.argmax(2) == yte[None]).any(0))), **extra})
    pd.DataFrame(diag).to_csv(f"{out}/results/{name}__diagnostico.csv", index=False)
    pd.DataFrame(rows).to_csv(f"{out}/results/{name}.csv", index=False)
    print(name, "done")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=int, choices=[1, 2], required=True)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    out = a.out or os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", f"openml_run{a.run}_new")
    os.makedirs(f"{out}/results", exist_ok=True)
    os.makedirs(f"{out}/probabilities", exist_ok=True)
    gpu = shutil.which("nvidia-smi") is not None and subprocess.run(["nvidia-smi"], capture_output=True).returncode == 0
    for name, info in (RUN1 if a.run == 1 else RUN2).items():
        run_dataset(name, info, out, gpu)
