import os
import sys
import numpy as np
from scipy.special import logsumexp

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "experiments"))
from latent_model import generate, beta_theory


def check(R, sig, tau, K=7, n=2000, seed=0):
    logP, y, exact = generate(n, np.asarray(R), np.asarray(sig), np.asarray(tau), np.random.default_rng(seed), K)
    b = beta_theory(np.asarray(R), np.asarray(sig), np.asarray(tau))
    z = np.einsum("m,mnk->nk", b, logP)
    pool = z - logsumexp(z, 1, keepdims=True)
    return np.abs(np.exp(pool) - np.exp(exact)).max(), b


def test_equicorrelated():
    M, rho = 4, 0.5
    err, b = check((1 - rho) * np.eye(M) + rho, [1.0] * M, [1.0] * M)
    assert err < 1e-8
    assert np.allclose(b, 1 / (1 + (M - 1) * rho))


def test_negative_exponent():
    err, b = check(np.array([[1, .9, .2], [.9, 1, .3], [.2, .3, 1]]), [0.8, 1.5, 1.0], [0.6, 1.2, 1.0])
    assert err < 1e-8 and b.min() < 0


if __name__ == "__main__":
    test_equicorrelated()
    test_negative_exponent()
    print("ok")
