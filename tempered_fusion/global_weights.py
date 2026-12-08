import numpy as np
from scipy.optimize import minimize
from .base import EPS, Rule, register, softmax, macro_f1


@register("Soft_pesoGlobal")
class F1Weighted(Rule):
    def fit(self, P, y):
        super().fit(P, y)
        w = macro_f1(P, y, self.K)
        self.W = w / w.sum()
        return self

    def predict_proba(self, P):
        return np.tensordot(self.W, P, axes=1)


@register("A2_PseudoBMA+")
class PseudoBMA(Rule):
    def __init__(self, B=1000, seed=0):
        self.B, self.seed = B, seed

    def fit(self, P, y):
        super().fit(P, y)
        n = len(y)
        ll = np.log(P[:, np.arange(n), y] + EPS)
        a = np.random.default_rng(self.seed).dirichlet(np.ones(n), self.B)
        self.W = softmax(n * a @ ll.T, axis=1).mean(0)
        return self

    def predict_proba(self, P):
        return np.tensordot(self.W, P, 1)


@register("PesosOptimos_global")
class Stacking(Rule):
    def fit(self, P, y):
        super().fit(P, y)
        M = P.shape[0]
        idx = np.arange(len(y))
        f = lambda t: -np.log(np.tensordot(softmax(t), P, 1)[idx, y] + EPS).mean()
        self.W = softmax(minimize(f, np.zeros(M), method="L-BFGS-B").x)
        return self

    def predict_proba(self, P):
        return np.tensordot(self.W, P, 1)
