import numpy as np
from sklearn.metrics import confusion_matrix, f1_score

EPS = 1e-9
RULES = {}


def register(name):
    def deco(cls):
        RULES[name] = cls
        return cls
    return deco


def variant(base, name, **kw):
    RULES[name] = lambda **k2: RULES[base](**{**kw, **k2})


def normalise(p, axis=-1):
    s = p.sum(axis, keepdims=True)
    s[s == 0] = 1
    return p / s


def softmax(z, axis=-1):
    z = z - z.max(axis, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis, keepdims=True)


def macro_f1(P, y, K):
    return np.asarray([f1_score(y, p, average="macro", labels=range(K), zero_division=0) for p in P.argmax(2)])


def class_metrics(P, y, K, alpha=1.0):
    M = P.shape[0]
    R = np.zeros((M, K))
    Pr = np.zeros((M, K))
    for m in range(M):
        C = confusion_matrix(y, P[m].argmax(1), labels=range(K)).astype(float)
        tp = np.diag(C)
        R[m] = (tp + alpha) / (C.sum(1) + 2 * alpha)
        Pr[m] = (tp + alpha) / (C.sum(0) + 2 * alpha)
    return {"recall": R, "precision": Pr}


class Rule:
    def fit(self, P, y):
        self.K = P.shape[2]
        return self

    def predict(self, P):
        return self.predict_proba(P).argmax(1)
