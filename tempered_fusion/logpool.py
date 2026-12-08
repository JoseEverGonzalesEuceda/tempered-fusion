import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp
from sklearn.linear_model import LogisticRegression
from .base import EPS, Rule, register, variant, softmax


@register("D1_LogPool_clase_sesgo")
class LogPool(Rule):
    def __init__(self, lam=1e-3, shared=False, floor=1e-4):
        self.lam, self.shared, self.floor = lam, shared, floor

    def _L(self, P):
        return np.log(np.maximum(P, self.floor))

    def _unpack(self, th, M, K):
        nb = M if self.shared else M * K
        beta = th[:nb].reshape(M, 1) * np.ones((1, K)) if self.shared else th[:nb].reshape(M, K)
        return beta, th[nb:]

    def fit(self, P, y):
        super().fit(P, y)
        M, n, K = P.shape
        L = self._L(P)
        Y = np.eye(K)[y]
        nb = M if self.shared else M * K
        th0 = np.r_[np.full(nb, 1.0 / M), np.zeros(K)]

        def f(th):
            beta, b = self._unpack(th, M, K)
            q = softmax(b[None] + np.einsum("mk,mnk->nk", beta, L))
            nll = -np.log(q[np.arange(n), y] + EPS).mean()
            dz = (q - Y) / n
            gB = np.einsum("nk,mnk->mk", dz, L)
            gB = gB.sum(1) if self.shared else gB.ravel()
            reg = self.lam * ((th[:nb] - 1.0 / M) ** 2).sum() + self.lam * (th[nb:] ** 2).sum()
            g = np.r_[gB + 2 * self.lam * (th[:nb] - 1.0 / M), dz.sum(0) + 2 * self.lam * th[nb:]]
            return nll + reg, g

        bounds = [(0, None)] * nb + [(None, None)] * K
        th = minimize(f, th0, jac=True, method="L-BFGS-B", bounds=bounds).x
        self.beta_, self.b_ = self._unpack(th, M, K)
        return self

    def predict_proba(self, P):
        return softmax(self.b_[None] + np.einsum("mk,mnk->nk", self.beta_, self._L(P)))


variant("D1_LogPool_clase_sesgo", "D1_LogPool_global_sesgo", shared=True)


@register("Stacking_LogReg")
class LogisticStacking(Rule):
    def __init__(self, C=1.0):
        self.C = C

    def _Z(self, P):
        return np.log(P + EPS).transpose(1, 0, 2).reshape(P.shape[1], -1)

    def fit(self, P, y):
        super().fit(P, y)
        self.clf = LogisticRegression(C=self.C, max_iter=5000).fit(self._Z(P), y)
        return self

    def predict_proba(self, P):
        out = np.zeros((P.shape[1], self.K))
        out[:, self.clf.classes_] = self.clf.predict_proba(self._Z(P))
        return out


def fit_logpool(logP, y, K, nonneg=False, lam=0.0):
    M = logP.shape[0]
    n = len(y)

    def f(th):
        b = th[:M]
        c = np.r_[0, th[M:]]
        z = np.einsum("m,mnk->nk", b, logP) + c
        lz = z - logsumexp(z, 1, keepdims=True)
        g = np.exp(lz)
        g[np.arange(n), y] -= 1
        g /= n
        val = -lz[np.arange(n), y].mean() + lam * np.sum((b - 1 / M) ** 2)
        gb = np.einsum("nk,mnk->m", g, logP) + 2 * lam * (b - 1 / M)
        return val, np.r_[gb, g.sum(0)[1:]]

    bounds = [(0, None)] * M + [(None, None)] * (K - 1) if nonneg else None
    r = minimize(f, np.r_[np.full(M, 1 / M), np.zeros(K - 1)], jac=True, method="L-BFGS-B", bounds=bounds)
    return r.x[:M], np.r_[0, r.x[M:]]


def apply_pool(logP, b, c):
    z = np.einsum("m,mnk->nk", b, logP) + c
    return np.exp(z - logsumexp(z, 1, keepdims=True))


def fit_logpool_ridge(logP, y, K, lambdas=(0.0, 1e-3, 1e-2, 1e-1, 1.0), folds=3, seed=0):
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(y))
    parts = np.array_split(idx, folds)
    cv = []
    for lam in lambdas:
        s = 0.0
        for j in range(folds):
            te = parts[j]
            tr = np.setdiff1d(idx, te)
            if len(np.unique(y[tr])) < K:
                s = np.inf
                break
            b, c = fit_logpool(logP[:, tr], y[tr], K, lam=lam)
            s += -np.log(apply_pool(logP[:, te], b, c)[np.arange(len(te)), y[te]] + 1e-15).sum()
        cv.append(s)
    lam = lambdas[int(np.argmin(cv))]
    b, c = fit_logpool(logP, y, K, lam=lam)
    return b, c, lam
