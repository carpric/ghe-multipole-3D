"""Axially shifted, open radial spectral measure. No outer wall or radial mesh."""

from functools import lru_cache
import numpy as np
from scipy.special import roots_legendre, hankel1, kve
from scipy.linalg import eigh

from .measure import OpenMode


def angles(harmonics, pe, extra=5):
    # Fourier functions have unit mean square.
    if pe == 0.0:
        n = len(harmonics)
        return np.eye(n), np.eye(n), np.array([j * j for j, _ in harmonics], float)
    m = max(j for j, _ in harmonics)
    nh = m + extra + int(np.ceil(2 * abs(pe)))
    full = any(s for j, s in harmonics)
    grid = [(0, 0)] + [(j, s) for j in range(1, nh + 1) for s in range(1 + full)]
    theta = np.arange(16 * nh + 32) * 2 * np.pi / (16 * nh + 32)
    f = np.stack(
        [
            (np.sqrt(2) if j else 1) * (np.sin if s else np.cos)(j * theta)
            for j, s in grid
        ],
        1,
    )
    g = f[:, : len(harmonics)]
    a, V = eigh(
        np.diag([float(j * j) for j, _ in grid])
        - 0.5 * pe**2 * ((f.T * np.cos(2 * theta)) @ f) / len(f)
    )
    u = f @ V
    gauge = np.exp(pe * np.cos(theta))
    return (u.T / gauge) @ g / len(f), (g.T * gauge) @ u / len(f), a


@lru_cache(maxsize=100)
def data(pe, a, order):
    k = abs(pe) / 2
    mode = OpenMode(k, a, order=26, matching=54)
    # Integrate d rho / eta over log(wavenumber).
    hmin = 1e-10
    hmax = 1e7
    if k:
        h, eta, rho, wt = mode.quadrature(hmin, hmax, order)
    else:
        nodes, w = roots_legendre(order)
        edges = np.linspace(np.log(hmin), np.log(hmax), 24)
        hw = np.diff(edges)[:, None] / 2
        h = np.exp((edges[:-1, None] + (1 + nodes) * hw).ravel())
        eta = h * h
        wt = 4 / (np.pi**2 * abs(hankel1(np.sqrt(a), h)) ** 2) * (w * hw).ravel()
    extra = []
    if k:
        for _, x, mass in mode.poles(hmin):
            extra.append((x, mass / x))
    if not k and a == 0:
        # Analytical low-frequency mass. Retain it as a zero-rate contribution.
        ell = np.log(2 / hmin) - np.euler_gamma
        extra.append((0.0, 2 / np.pi * np.arctan(np.pi / (2 * ell))))
    # One effective point for the far tail, matching int 2/(pi*h^2) dh
    extra.append((3 * hmax**2, 6 * hmax / np.pi))
    return (
        mode.steady(),
        np.r_[eta, [x for x, y in extra]],
        np.r_[wt, [y for x, y in extra]],
    )


class Radial:
    def __init__(self, p, harmonics, lam, pe, order):
        rb = p.rb + p.sleeve
        self.timescale = rb**2 * p.cs / p.ks
        self.k = p.ks * 2 * np.pi
        self.into, self.back, a = angles(harmonics, pe)
        self.dim = (len(lam), len(harmonics))
        D = (lam * rb**2)[:, None]
        self.delta = D[:, 0]
        tab = [data(pe, x, order) for x in a]
        self.angular = a
        shape = (len(lam), len(a), max(len(x[1]) for x in tab))
        self.rates = np.ones(shape)
        self.weights = np.zeros(shape)
        self.static = np.zeros(shape[:2])
        for m, (Z, eta, w) in enumerate(tab):
            den = eta + D
            d = np.divide(D, den, out=np.zeros_like(den), where=den != 0)
            self.static[:, m] = Z + d @ w
            self.rates[:, m, : len(w)] = den
            self.weights[:, m, : len(w)] = (1 - d) * w
        self.state = np.zeros(shape)
        self.prev = np.zeros(shape[:2])
        self.maxerr = 0
        if not pe:
            x = np.sqrt(self.delta)
            hot = x > 0
            for i, aa in enumerate(a):
                j = np.sqrt(aa)
                exact = x[hot] * kve(j + 1, x[hot]) / kve(j, x[hot]) - j
                self.maxerr = max(
                    self.maxerr, np.max(abs(exact - self.static[hot, i]), initial=0)
                )

    def interval(self, h):
        b = (h / self.timescale) * self.rates
        self.decay = np.exp(-b)
        self.ramp = np.divide(-np.expm1(-b), b, where=b != 0, out=np.ones_like(b))
        self.slope = (self.weights * self.ramp).sum(2)
        return self.k * ((self.static + self.slope)[:, None, :] * self.back) @ self.into

    def past(self):
        a = (
            np.einsum("ijk,ijk->ij", self.state, self.weights * self.ramp)
            - self.prev * self.slope
        )
        return self.k * a @ self.back.T

    def advance(self, b):
        new = b @ self.into.T
        self.state = self.decay * (self.state + (new - self.prev)[:, :, None])
        self.prev = new
