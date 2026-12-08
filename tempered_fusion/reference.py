import numpy as np
from .base import Rule, register, normalise, macro_f1


@register("MejorModelo(F1)")
class BestSingle(Rule):
    def fit(self, P, y):
        super().fit(P, y)
        self.m = int(np.argmax(macro_f1(P, y, self.K)))
        return self

    def predict_proba(self, P):
        return P[self.m]


@register("VotoDuro")
class MajorityVote(Rule):
    def fit(self, P, y=None):
        self.K = P.shape[2]
        return self

    def predict_proba(self, P):
        M, n, K = P.shape
        V = np.zeros((n, K))
        for m in range(M):
            V[np.arange(n), P[m].argmax(1)] += 1
        V += 1e-3 * P.mean(0)
        return normalise(V)


@register("Soft")
class Average(Rule):
    def fit(self, P, y=None):
        self.K = P.shape[2]
        return self

    def predict_proba(self, P):
        return P.mean(0)
