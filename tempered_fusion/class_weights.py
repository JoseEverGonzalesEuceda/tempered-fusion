import numpy as np
from sklearn.model_selection import KFold
from .base import EPS, Rule, register, normalise, softmax, class_metrics


@register("Soft_pesoPorClase_recall")
class RecallWeighted(Rule):
    def fit(self, P, y):
        super().fit(P, y)
        W = class_metrics(P, y, self.K)["recall"]
        self.W = W / W.sum(0, keepdims=True)
        return self

    def predict_proba(self, P):
        return normalise(np.einsum("mk,mnk->nk", self.W, P))


@register("VotoLogOdds_NitzanParoush")
class LogOddsVote(Rule):
    def fit(self, P, y):
        super().fit(P, y)
        pr = np.clip(class_metrics(P, y, self.K)["precision"], 1e-3, 1 - 1e-3)
        self.W = np.log((self.K - 1) * pr / (1 - pr))
        return self

    def predict_proba(self, P):
        M, n, K = P.shape
        S = np.zeros((n, K))
        for m in range(M):
            j = P[m].argmax(1)
            S[np.arange(n), j] += self.W[m, j]
        return softmax(S + 1e-3 * P.mean(0))


@register("B3_Soft_contraccion")
class RecallShrinkage(Rule):
    def __init__(self, grid=(0, 1, 3, 10, 30, 100, 300, 1e4), folds=3, seed=0):
        self.grid, self.folds, self.seed = grid, folds, seed

    def _W(self, P, y, kappa):
        pred = P.argmax(2)
        n_k = np.bincount(y, minlength=self.K).astype(float)
        tp = np.stack([np.bincount(y[pred[m] == y], minlength=self.K) for m in range(P.shape[0])]).astype(float)
        r = (pred == y[None]).mean(1)
        den = n_k[None] + kappa
        R = np.where(den > 0, (tp + kappa * r[:, None]) / np.maximum(den, EPS), r[:, None])
        R = np.maximum(R, 1e-6)
        return R / R.sum(0, keepdims=True)

    def _pred(self, W, P):
        return normalise(np.einsum("mk,mnk->nk", W, P))

    def fit(self, P, y):
        super().fit(P, y)
        cv = KFold(self.folds, shuffle=True, random_state=self.seed)
        loss = []
        for kap in self.grid:
            s = 0
            for tr, te in cv.split(y):
                q = self._pred(self._W(P[:, tr], y[tr], kap), P[:, te])
                s += -np.log(q[np.arange(len(te)), y[te]] + EPS).sum()
            loss.append(s)
        self.kappa_ = self.grid[int(np.argmin(loss))]
        self.W = self._W(P, y, self.kappa_)
        return self

    def predict_proba(self, P):
        return self._pred(self.W, P)
