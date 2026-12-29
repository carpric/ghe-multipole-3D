"""Expansion in depth with continuity at the two ends of the active interval."""

import numpy as np
from scipy.linalg import eigh, null_space
from numpy.polynomial.legendre import legvander


def basis(L, n, edge=1.0):
    j = np.arange(n)
    w = np.sqrt((2 * j + 1) / L)
    d = 2 * np.outer(w, w) * np.tril((j[:, None] - j) % 2, -1)
    if edge != 1.0:
        # Equivalent coordinate change within each slab. Cluster near the two ends.
        assert 0 < edge < 1
        xi, q = np.polynomial.legendre.leggauss(3 * n + 30)
        s = (xi + 1) / 2
        P = legvander(xi, n - 1) * w
        jac = edge + 6 * (1 - edge) * s * (1 - s)
        M = P.T @ ((L * q * 0.5 * jac)[:, None] * P)
        K = d @ (P.T @ ((L * q * 0.5 / jac)[:, None] * P)) @ d.T
        lam, V = eigh(K, M)
        lam[0] = 0.0

        def sample(z):
            # Invert z/L = edge*s + (1-edge)*s^2*(3-2*s).
            goal = np.atleast_1d(z) / L
            lo, hi = np.zeros_like(goal), np.ones_like(goal)
            for _ in range(53):
                r = (lo + hi) * 0.5
                above = edge * r + (1 - edge) * r**2 * (3 - 2 * r) > goal
                lo, hi = np.where(above, lo, r), np.where(above, r, hi)
            return (legvander(2 * r - 1, n - 1) * w) @ V

        return lam, V.T @ d @ V, sample
    lam, V = eigh(d @ d.T)
    lam[0] = 0.0

    def sample(z):
        return (legvander(2 * np.atleast_1d(z) / L - 1, n - 1) * w) @ V

    return lam, V.T @ d @ V, sample


def ax(p, n, nt, nb, edge, ins, cover=4.0):
    l, _, sample = basis(p.L, n, edge)
    if ins:
        return l, sample, np.zeros((0, n)), np.eye(n), l
    u, _, up = basis(cover, nt + 1, edge)
    V = null_space(up(0))
    u, Q = eigh((V.T * u) @ V)
    b, _, low = basis(200.0, nb, edge)
    lam = np.r_[l, u, b]
    C = np.zeros((2, len(lam)))
    C[:, :n] = sample([0, p.L])
    C[0, n : n + nt] = -up(cover)[0] @ V @ Q
    C[1, n + nt :] = -low(0)
    P = null_space(C)
    gamma, W = eigh((P.T * lam) @ P)
    return lam, sample, C, P @ W, gamma
