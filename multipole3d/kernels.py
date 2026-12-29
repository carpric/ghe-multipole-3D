"""Scaled Bessel functions and integration of the heat potentials in real time."""

import numpy as np
from numpy import pi
from scipy.special import ive, roots_legendre


def bessel(z, m):
    # Return e^-z I_m and z times its derivative, with non-canceling limits.
    z = np.asarray(z)
    m = np.asarray(m)
    zz = np.minimum(z, 1.0e4)
    v = ive(m, zz)
    d = zz * ive(m + 1, zz) + (m - zz) * v
    hi = z > 1.0e4
    if np.any(hi):
        zz = np.maximum(z, 1.0e4)
        a = (2 * pi * zz) ** -0.5
        f = a
        g = -0.5 * a
        for k in range(1, 7):
            a = a * ((2 * k - 1) ** 2 - 4 * m * m) / (8 * k * zz)
            f = f + a
            g = g - (k + 0.5) * a
        v = np.where(hi, f, v)
        d = np.where(hi, g, d)
    return v, d


def rule(order):
    # Gauss in sqrt(u/t) on geometric panels; additional splits near t'=0.
    x, w = roots_legendre(order)
    e = np.unique(
        np.r_[
            0.0,
            2.0 ** np.arange(-14.0, 0.0, 1.0),
            np.sqrt(1 - 2.0 ** (-np.arange(1, 18))),
            1.0,
        ]
    )
    l = (e[1:] - e[:-1]) / 2
    v = (e[:-1, None] + l[:, None] * (x + 1)).ravel()
    return v * v, 2 * v * (l[:, None] * w).ravel()


def lag_interpolation(time, i, c, degree=1):
    # Interpolate in sqrt(t') on the step grid. No future values appear.
    s = time[i] * (1 - c)
    n = min(i + 1, degree + 1)
    a = np.maximum(0, np.minimum(i + 1 - n, np.searchsorted(time[: i + 1], s) - n // 2))
    j = a[:, None] + np.arange(n)
    v = np.sqrt(time[j] / time[i])
    x = np.sqrt(1 - c)
    w = np.ones_like(v)
    for k in range(n):
        for r in range(n):
            if k != r:
                w[:, k] *= (x - v[:, r]) / (v[:, k] - v[:, r])
    return j, w
