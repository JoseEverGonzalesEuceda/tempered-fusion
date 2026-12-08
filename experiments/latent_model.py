import numpy as np
from scipy.special import logsumexp


def generate(n, R, sig, tau, rng, K):
    kk = np.arange(K)
    M = len(sig)
    C = np.diag(sig) @ R @ np.diag(sig)
    y = rng.integers(0, K, n)
    z = y[:, None] + rng.multivariate_normal(np.zeros(M), C, size=n)
    L = -(kk[None, None, :] - z[:, :, None]) ** 2 / (2 * np.asarray(tau)[None, :, None] ** 2)
    logP = L - logsumexp(L, axis=2, keepdims=True)
    Ci = np.linalg.inv(C)
    lp = np.stack([-(0.5 * np.einsum("nm,ml,nl->n", z - k, Ci, z - k)) for k in kk], 1)
    lp -= logsumexp(lp, 1, keepdims=True)
    return np.transpose(logP, (1, 0, 2)), y, lp


def beta_theory(R, sig, tau):
    C = np.diag(sig) @ R @ np.diag(sig)
    return np.asarray(tau) ** 2 * np.linalg.inv(C).sum(1)


def block_corr(M, groups, rw, rb):
    R = np.full((M, M), rb)
    for g in groups:
        for i in g:
            for j in g:
                R[i, j] = rw
    np.fill_diagonal(R, 1)
    return R
