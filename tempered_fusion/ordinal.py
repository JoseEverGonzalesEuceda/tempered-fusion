import numpy as np
from scipy.optimize import minimize
from sklearn.covariance import LedoitWolf
from .base import EPS, Rule, register, normalise, softmax


@register("E1_Bates_Granger")
class BatesGranger(Rule):
    def fit(self, P, y):
        super().fit(P, y)
        M = P.shape[0]
        self.c_ = np.arange(self.K, dtype=float)
        t = y.astype(float)
        E = P @ self.c_
        e = E - t[None]
        S = LedoitWolf().fit(e.T).covariance_ if M > 1 else np.atleast_2d(e.var())
        w = np.linalg.solve(S, np.ones(M))
        self.W = w / w.sum()
        comb = self.W @ E
        self.a_, self.b_ = np.polyfit(comb, t, 1)[::-1]
        self.sigma_ = max(np.std(t - (self.a_ + self.b_ * comb)), 0.15 * np.median(np.diff(np.sort(np.unique(self.c_)))) if self.K > 1 else 0.3)
        return self

    def predict_proba(self, P):
        t = self.a_ + self.b_ * (self.W @ (P @ self.c_))
        return softmax(-(self.c_[None] - t[:, None]) ** 2 / (2 * self.sigma_ ** 2))


@register("E2_Odds_proporcionales")
class ProportionalOdds(Rule):
    def fit(self, P, y):
        super().fit(P, y)
        M, n, K = P.shape
        X = (P @ np.arange(K, dtype=float)).T
        self.th_ = minimize(lambda th: -np.log(self._probs(th, X, M)[np.arange(n), y]).mean() + 1e-4 * (th ** 2).sum(),
                            np.r_[np.full(M, 1.0 / M), -0.5, np.zeros(K - 2)], method="L-BFGS-B").x
        self.M = M
        return self

    @staticmethod
    def _probs(th, X, M):
        beta = th[:M]
        theta = th[M] + np.r_[0, np.cumsum(np.exp(th[M + 1:]))]
        cdf = 1 / (1 + np.exp(-(theta[None] - (X @ beta)[:, None])))
        return np.clip(np.diff(np.c_[np.zeros(len(X)), cdf, np.ones(len(X))], axis=1), EPS, 1)

    def predict_proba(self, P):
        return normalise(self._probs(self.th_, (P @ np.arange(self.K, dtype=float)).T, self.M))
