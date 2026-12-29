"""Depth and angular average of the moving finite line source, including its surface image."""

from multipole3d.setups import SPEEDS as velocities, LENGTHS as lengths, YEAR as yr
from locations import SEASON as out
import numpy as np
from scipy.special import erfc, i0, roots_legendre
import pandas as pd
from .season import Season

r, ks, alpha, depth, day = 0.075, 2.5, 1e-6, 4.0, 86400.0


def axial(u, L, D=depth):
    """Dirichlet half-space on the vertical coordinate, averaged over two depths."""
    w = 2 * r * np.sqrt(u)
    b = L / w
    y = 2 * D / w

    def f(a):
        return np.exp(-a * a) / np.sqrt(np.pi) - a * erfc(a)

    deficit = erfc(b) - np.expm1(-b * b) / (b * np.sqrt(np.pi))
    image = (f(y + 2 * b) - 2 * f(y + b) + f(y)) / (2 * b)
    return 1 - deficit - image


def line_step(L, p, sub):
    # Refine a short-time log grid and a uniform long-time grid independently.
    sec = np.r_[
        np.geomspace(0.001, 10 * day, 260 * sub),
        np.linspace(10 * day, 25 * yr, 3650 * sub + 1)[1:],
    ]
    nodes, w = roots_legendre(6)
    edges = np.log(sec)
    hw = np.diff(edges)[:, None] / 2
    u = np.exp(edges[:-1, None] + hw * (1 + nodes)) * alpha / r**2
    imp = (
        (1 - axial(u, L))
        * i0(0.5 * p)
        * np.exp(-0.25 / u - 0.25 * p * p * u)
        / (4 * np.pi * ks)
    )
    g = np.r_[0.0, 0.0, np.cumsum((imp @ w) * hw[:, 0])]
    return np.r_[0.0, sec], g


def screen():
    records = []
    for L in lengths:
        for pe in velocities:
            x, g = line_step(L, pe, 2)
            value, _ = Season(x, g).window(0, 25).maximum(0.60)
            records.append(dict(L=L, pe=pe, year=25, line_60=abs(value)))
    pd.DataFrame(records).to_csv(out / "line_screen.csv", index=False)
