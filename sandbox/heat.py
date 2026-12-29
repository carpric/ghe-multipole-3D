"""Real time circular heat layers for the insulated, symmetric Beier experiment.
Units m, s, W and K. Densities are powers per length, not physical pipe loads.
"""

import numpy as np
from numpy import pi
from scipy.special import roots_legendre, exprel
from scipy.linalg import eigh
from scipy.interpolate import CubicSpline

radii = np.array([0.305, 0.505, 0.715, 0.915])

from multipole3d.kernels import bessel, rule, lag_interpolation


def self_layer(t, a, m, k, c, sgn):
    z = a * a * c / (2 * k * t[:, None])
    v, d = bessel(z, m)
    return v / (4 * pi * k * t[:, None]), sgn * d / (2 * t[:, None])


def transfer(t, m, source, target, alpha, k, orientation, nangle):
    # Centers lie on one line. Reflection across that line removes the sines.
    c, a = source
    b, r = target
    ang = (np.arange(nangle) + 0.5) * pi / nangle
    ca = np.cos(ang)
    sa = np.sin(ang)
    x = b - c + r * ca
    y = r * sa
    rho = np.hypot(x, y)
    phi = np.arctan2(y, x)
    rdot = (x * ca + y * sa) / rho
    pdot = (x * sa - y * ca) / (rho * rho)
    order = np.arange(m + 1)
    norm = np.where(order, 2.0**0.5, 1.0)
    base = norm * np.cos(phi[:, None] * order)
    dbase = -norm * order * np.sin(phi[:, None] * order)
    project = (norm * np.cos(ang[:, None] * order)).T / nangle
    T = np.zeros((len(t), m + 1, m + 1))
    D = np.zeros_like(T)
    ix = np.flatnonzero(np.min(abs(rho - a)) ** 2 / (4 * alpha * t) < 60)
    for first in range(0, len(ix), 64):
        ii = ix[first : first + 64]
        u = t[ii, None, None]
        z = rho[None, :, None] * a / (2 * alpha * u)
        v, d = bessel(z, order)
        fac = np.exp(-(rho - a)[None, :, None] ** 2 / (4 * alpha * u)) / (
            4 * pi * k * u
        )
        T[ii] = project @ (fac * v * base)
        radial = d / rho[None, :, None] - (rho - a)[None, :, None] * v / (2 * alpha * u)
        D[ii] = (
            orientation
            * 2
            * pi
            * r
            * k
            * (
                project
                @ (fac * (radial * base * rdot[:, None] + v * dbase * pdot[:, None]))
            )
        )
    return T, D


def sleeve(m, lam, p):
    # T varies linearly across sleeve thickness, exactly as in the volume model.
    x, q = roots_legendre(10)
    r = p.rb + 0.5 * (1 + x) * p.sleeve
    w = q * pi * p.sleeve
    f = np.array([(1 - x) / 2, (1 + x) / 2])
    df = np.array([-1, 1]) / p.sleeve
    M = (f * (r * w)) @ f.T
    d = np.outer(df, df) * (r @ w)
    g = (f * (w / r)) @ f.T
    K = p.km * (d + m[None, :, None, None] ** 2 * g + lam[:, None, None, None] * M)
    return p.cm * M, K


def geometric_nodes(step, stop=3106 * 60):
    return np.r_[
        0.0,
        stop
        * np.exp(-step * np.arange(int(np.ceil(np.log(stop / 1e-5) / step)), -1, -1)),
    ]


class Sleeve:
    """Solve the two-temperature metal balance exactly for a linear flux history."""

    def __init__(self, k, lam, p):
        mass, stiffness = sleeve(k, lam, p)
        Z = np.zeros_like(stiffness)
        mu = np.zeros(Z.shape[:-1])
        for i, A in enumerate(stiffness):
            for j, B in enumerate(A):
                mu[i, j], Z[i, j] = eigh(B, mass)
        if k[0] == 0:
            mu[0, 0, 0] = 0.0
        self.Z = Z
        self.mu = mu
        self.val = np.zeros_like(mu)
        self.load = np.zeros_like(mu)

    def prepare(self, dt):
        x = self.mu * dt
        E = exprel(-x)
        # Integral of exp(-x(1-s))*s, s=0..1.
        b = np.divide(1 - E, x, out=np.zeros_like(x), where=x >= 1.0e-3)
        b = np.where(
            x < 1.0e-3, 0.5 - x * (1 / 6 - x * (1 / 24 - x * (1 / 120 - x / 720))), b
        )
        self.rhs = np.exp(-x) * self.val - dt * (E - b) * self.load
        self.slope = dt * b
        return (
            (self.Z @ self.rhs[..., None])[..., 0],
            (self.Z * self.slope[..., None, :]) @ self.Z.swapaxes(-1, -2),
        )

    def advance(self, flux):
        self.load = (self.Z.swapaxes(-1, -2) @ flux[..., None])[..., 0]
        self.val = self.rhs - self.slope * self.load


class Matrix:
    def __init__(self, p, m, nangle):
        self.p, self.m = p, m
        a = p.ro
        b = p.rb
        R = b + p.sleeve
        j = np.arange(m + 1)
        pos = (p.centres[1], a)
        neg = (p.centres[0], a)
        wall = (0.0, b)
        # High-order interpolation of the *geometry only* on logarithmic lags.
        self.grid = np.linspace(-41, 12.2, 2300)
        t = np.exp(self.grid)
        # 0,1: pipe, 2,3: borehole, 4,5: exterior
        self.diag = []
        for r, k, c, sgn in [
            (a, p.kg, p.cg, -1),
            (b, p.kg, p.cg, 1),
            (R, p.ks, p.cs, -1),
        ]:
            for A in self_layer(t, r, j, k, c, sgn):
                self.diag.append(CubicSpline(self.grid, A * np.sqrt(t[:, None])))
        self.cross = []
        for source, target, sgn in [(neg, pos, -1), (wall, pos, -1), (pos, wall, 1)]:
            for A in transfer(t, m, source, target, p.kg / p.cg, p.kg, sgn, nangle):
                self.cross.append(CubicSpline(self.grid, A * np.sqrt(t[:, None, None])))
        r = radii[None, :, None]
        u = t[:, None, None]
        b0, _ = bessel(r * R * p.cs / (2 * p.ks * u), j)
        val = (
            np.exp(-((r - R) ** 2) * p.cs / (4 * p.ks * u))
            * b0
            / (4 * pi * p.ks * np.sqrt(u))
        )
        self.probe = CubicSpline(self.grid, val)

    def layer(self, u, parity):
        j = np.arange(self.m + 1)
        k = j[(-1.0) ** j == parity]
        h = len(j)
        r = len(k)
        d = h + 2 * r
        B = np.zeros((len(u), 2 * d + 4, d))
        x = np.log(u)
        vals = [f(x) for f in self.diag]
        neg = parity * (-1.0) ** j
        for l in [0, 1]:
            H = B[:, d * l : d * (l + 1)]
            H[:, :h, :h] = self.cross[l](x) * neg
            H[:, j, j] += vals[l]
            H[:, h + np.arange(r), h + np.arange(r)] = vals[2 + l][:, k]
            H[:, h + r + np.arange(r), h + r + np.arange(r)] = vals[4 + l][:, k]
            H[:, :h, h : h + r] = self.cross[2 + l](x)[:, :, k]
            H[:, h : h + r, :h] = 2 * self.cross[4 + l](x)[:, k, :]
        B[:, 2 * d :, h + r :] = (
            self.probe(x)[:, :, k] * np.where(k, np.sqrt(2), 1) * parity
        )
        return B, k


def solid(
    p,
    m,
    n,
    step=0.08,
    order=5,
    nangle=64,
    stop=3106 * 60,
    parities=(1, -1),
    detailed=False,
):
    # Unit step on the positive-x leg. The negative-x leg has sign 'parity'.
    geom = Matrix(p, m, nangle)
    lam = (pi * np.arange(n) / p.L) ** 2
    time = geometric_nodes(step, stop)
    c, wt = rule(order)
    nq = len(wt)
    result = np.zeros((len(time), n, len(parities), 6))
    diagnostic = []
    for mode, parity in enumerate(parities):
        h = m + 1
        k = np.arange(0 if parity == 1 else 1, m + 1, 2)
        r = len(k)
        d = h + 2 * r
        on = np.arange(d)
        idx = (h + np.arange(r)[:, None] + np.arange(2) * r).ravel()
        outer = h + r + np.arange(r)
        vec = np.where(k, np.sqrt(2), 1) * parity

        metal = Sleeve(k, lam, p)
        hist = np.zeros((len(time), n, d))
        hist[0, :, 0] = 2 / p.R

        err = np.zeros(3)
        for i, t in enumerate(time[1:], 1):
            u = t * c
            B, _ = geom.layer(u, parity)
            B *= (t * wt / np.sqrt(u))[:, None, None]
            j, w = lag_interpolation(time, i, c)
            wnew = (w * (j == i)).sum(1)
            old = np.zeros((nq, n, d))
            for l in range(j.shape[1]):
                old += w[:, l, None, None] * hist[j[:, l]]
            E = np.exp(-u[:, None] * lam[None, :] * (p.kg / p.cg))
            L = np.exp(-u[:, None] * lam[None, :] * (p.ks / p.cs))
            old[:, :, : h + r] *= E[:, :, None]
            old[:, :, h + r :] *= L[:, :, None]
            # Integrals of previous densities and coefficients of the current density.
            past = np.einsum("qij,qnj->ni", B, old, optimize=True)
            mat = np.empty((n, 2 * d + 4, d))
            for sl, atten in [(slice(0, h + r), E), (slice(h + r, d), L)]:
                mat[:, :, sl] = (
                    (atten.T * wnew) @ B[:, :, sl].reshape(nq, -1)
                ).reshape(n, 2 * d + 4, -1)
            mat[:, d + on, on] += 0.5
            # Pipe Robin condition and the two sleeve balances, for every harmonic.
            J = mat[:, d : 2 * d].copy()
            rhs = -past[:, d : 2 * d].copy()
            J[:, :h] += mat[:, :h] / p.R
            rhs[:, :h] -= past[:, :h] / p.R
            rhs[:, 0] += 1 / p.R
            temp, imp = metal.prepare(t - time[i - 1])
            J[:, idx] = mat[:, idx] + (
                imp @ mat[:, d + idx].reshape(n, r, 2, d)
            ).reshape(n, 2 * r, d)
            rhs[:, idx] = (
                temp.reshape(n, 2 * r)
                - past[:, idx]
                - (imp @ past[:, d + idx].reshape(n, r, 2, 1)).reshape(n, 2 * r)
            )
            hist[i] = np.linalg.solve(J, rhs[:, :, None])[:, :, 0]
            values = past + (mat @ hist[i, :, :, None])[:, :, 0]
            metal.advance(values[:, d + idx].reshape(n, r, 2))
            result[i, :, mode, 0] = values[:, 0]
            result[i, :, mode, 1] = values[:, outer] @ vec
            result[i, :, mode, 2:] = values[:, 2 * d :]
            err = np.maximum(
                err,
                [
                    np.max(abs((J @ hist[i, :, :, None])[:, :, 0] - rhs)),
                    np.max(abs(hist[i])),
                    np.max(abs(values[:, 0])),
                ],
            )
            if not np.isfinite(values).all():
                raise FloatingPointError((i, t))
        if detailed:
            print(
                "parity",
                parity,
                "n_time",
                len(time),
                "residual, density, trace",
                err,
                "last",
                result[-1, 0, mode],
                flush=True,
            )
        diagnostic.append(err)
    return time, result, np.array(diagnostic)
