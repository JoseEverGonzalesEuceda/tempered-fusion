import numpy as np
from sklearn.metrics import f1_score


def ece(P, y, bins=15):
    conf = P.max(1)
    acc = P.argmax(1) == y
    e = 0
    edges = np.linspace(0, 1, bins + 1)
    for a, b in zip(edges[:-1], edges[1:]):
        m = (conf > a) & (conf <= b)
        if m.any():
            e += m.mean() * abs(acc[m].mean() - conf[m].mean())
    return e


def ece_binned(P, y, bins=15, conf=None, correct=None):
    conf = P.max(1) if conf is None else conf
    correct = (P.argmax(1) == y) if correct is None else correct
    edges = np.linspace(0, 1, bins + 1)
    b = np.clip(np.digitize(conf, edges[1:-1]), 0, bins - 1)
    W = np.bincount(b, minlength=bins)
    A = np.bincount(b, correct, bins)
    C = np.bincount(b, conf, bins)
    ok = W > 0
    return float(np.abs(A[ok] - C[ok]).sum() / len(conf))


def classwise_ece(P, y, bins=15):
    K = P.shape[1]
    edges = np.linspace(0, 1, bins + 1)
    tot = 0.0
    for k in range(K):
        p = P[:, k]
        o = (y == k).astype(float)
        b = np.clip(np.digitize(p, edges[1:-1]), 0, bins - 1)
        A = np.bincount(b, o, bins)
        C = np.bincount(b, p, bins)
        tot += np.abs(A - C).sum() / len(y)
    return float(tot / K)


def accuracy(P, y):
    return float((P.argmax(1) == y).mean())


def logloss(P, y):
    return float(-np.log(np.clip(P[np.arange(len(y)), y], 1e-15, 1)).mean())


def brier(P, y):
    Y = np.zeros_like(P)
    Y[np.arange(len(y)), y] = 1
    return float(((P - Y) ** 2).sum(1).mean())


def all_metrics(P, y, K):
    P = np.clip(P, 1e-15, 1)
    P = P / P.sum(1, keepdims=True)
    return dict(acc=accuracy(P, y),
                F1_macro=float(f1_score(y, P.argmax(1), average="macro", labels=range(K), zero_division=0)),
                logloss=logloss(P, y), ECE=float(ece(P, y)), Brier=brier(P, y), mean_conf=float(P.max(1).mean()))
