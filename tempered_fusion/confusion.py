import numpy as np
from scipy.optimize import minimize_scalar
from sklearn.metrics import confusion_matrix
from .base import EPS, Rule, register, variant, softmax


@register("C2_Bayes_atemperado_rho")
class TemperedBayes(Rule):
    def __init__(self, beta="rho", kappa=10.0):
        self.beta, self.kappa = beta, kappa

    def fit(self, P, y):
        super().fit(P, y)
        M, n, K = P.shape
        pred = P.argmax(2)
        n_k = np.bincount(y, minlength=K).astype(float)
        r = (pred == y[None]).mean(1)
        self.C = np.zeros((M, K, K))
        for m in range(M):
            cnt = confusion_matrix(y, pred[m], labels=range(K)).astype(float)
            G = np.full((K, K), (1 - r[m]) / (K - 1))
            np.fill_diagonal(G, r[m])
            self.C[m] = (cnt + self.kappa * G) / (n_k[:, None] + self.kappa)
        self.C = np.maximum(self.C, 1e-6)
        self.C /= self.C.sum(2, keepdims=True)
        self.pi = (n_k + 1) / (n + K)
        E = (pred != y[None]).astype(float)
        if M > 1 and (E.std(1) > 0).sum() > 1:
            R = np.corrcoef(E[E.std(1) > 0])
            self.rho_ = float(np.clip(np.nanmean(R[~np.eye(len(R), dtype=bool)]), 0, 1))
        else:
            self.rho_ = 0.0
        self.Mef_ = M / (1 + (M - 1) * self.rho_)
        if self.beta == "rho":
            self.beta_ = self.Mef_ / M
        elif self.beta == "opt":
            LL = self._loglik(P).sum(0)
            lp = np.log(self.pi)[None]
            f = lambda b: -np.log(softmax(b * lp + b * LL)[np.arange(n), y] + EPS).mean()
            self.beta_ = minimize_scalar(f, bounds=(0.02, 2.0), method="bounded").x
        else:
            self.beta_ = float(self.beta)
        return self

    def _loglik(self, P):
        return np.log(np.einsum("mnj,mkj->mnk", P, self.C) + EPS)

    def predict_proba(self, P):
        return softmax(self.beta_ * np.log(self.pi)[None] + self.beta_ * self._loglik(P).sum(0))


variant("C2_Bayes_atemperado_rho", "C2_Bayes_atemperado_opt", beta="opt")
variant("C2_Bayes_atemperado_rho", "C1_Bayes_contraccion", beta=1.0)
