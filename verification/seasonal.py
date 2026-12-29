"""Duhamel superposition over a prescribed 365-day cycle from DOLFINx step histories."""

import numpy as np
from scipy.interpolate import CubicSpline
from numpy.polynomial.legendre import leggauss


def temperatures(df, imbalance=0.2, per_year=2048):
    # Integral of exp(-i omega t) dR(t) on the joined set of sample and solver times.
    # Interpolate only positive lags, resolving the sign changes exactly.
    n = per_year // 2
    t = np.arange(25 * per_year + 1) / per_year
    x = np.r_[0.0, df.year.values]
    y = np.r_[0.0, df.return_K.values] / 40.0
    u = np.unique(np.r_[x, t])
    mid = (u[:-1] + u[1:]) / 2
    radius = np.diff(u) / 2
    q, w = leggauss(4)
    s = mid[:, None] + radius[:, None] * q
    derivative = CubicSpline(x, y)(s, 1)
    primitive = np.r_[
        0.0, np.cumsum(radius * ((derivative * np.exp(-2j * np.pi * s)) @ w))
    ]
    A = primitive[np.searchsorted(u, t)]
    alt = A.copy()
    # For |sin|, split at ages t-jP/2. Summing adjacent signed intervals
    # gives A(t) - 2A(t-P/2) + 2A(t-P) - ...
    for j in range(1, 50):
        alt[j * n :] += 2 * (-1) ** j * A[: -j * n]
    return 7 * np.pi * (np.exp(2j * np.pi * t) * (-A + imbalance * alt)).imag
