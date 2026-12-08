import numpy as np


def em_prior_correction(P, prior_train, iters=200, tol=1e-8):
    pi = prior_train.copy()
    for _ in range(iters):
        Q = P * (pi / prior_train)
        Q /= Q.sum(1, keepdims=True)
        new = Q.mean(0)
        if np.abs(new - pi).max() < tol:
            pi = new
            break
        pi = new
    Q = P * (pi / prior_train)
    return Q / Q.sum(1, keepdims=True), pi


def shift_indices(y, prior, s, rng):
    target = prior ** (1 - 2 * s)
    target /= target.sum()
    w = target[y] / prior[y]
    w /= w.sum()
    return rng.choice(len(y), size=len(y), replace=True, p=w), target
