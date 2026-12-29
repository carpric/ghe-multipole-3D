"""Analytical seasonal convolution, extrema and admissible load intervals."""

import numpy as np
from multipole3d.setups import YEAR as yr

om = 2 * np.pi / yr
half = yr / 2
amp = 7 * np.pi


class Season:
    def __init__(self, x, g):
        # Every historical half-year sees the same phase within its half-cycle.
        # M(u)=integral_{[0,u]} exp(-i omega v) dg(v), including the direct jump.
        assert x[0] == 0 and x[-1] == 25 * yr and all(np.diff(x) > 0)
        marks = np.unique(np.r_[0.0, np.round(x % half, 6), half])
        phase = (marks[:-1] + marks[1:]) / 2
        n = np.arange(50)[:, None]
        s = (-1.0) ** n
        j = np.searchsorted(x, n * half + phase, "right") - 1
        rate = np.diff(g) / np.diff(x)
        C = 1j / om * rate * np.exp(-1j * om * x[:-1])
        prefix = g[0] + np.r_[0, np.cumsum(C * np.expm1(-1j * om * np.diff(x)))]
        M = (prefix[:-1] - C)[j]
        # Imaginary part of exp(i omega phase)*M plus the constant from g'.
        v = np.stack([s * rate[j] / om, M.real, M.imag], axis=-1)
        u = s[:, :, None] * v
        self.coef = amp * np.stack([-u, 2 * np.cumsum(u, axis=0) - u], axis=-2)
        self.theta = marks * om
        self.L = np.stack(
            [np.ones(len(phase)), np.sin(self.theta[:-1]), np.cos(self.theta[:-1])],
            axis=1,
        )
        self.R = np.stack(
            [np.ones(len(phase)), np.sin(self.theta[1:]), np.cos(self.theta[1:])],
            axis=1,
        )
        left = (self.coef * self.L[None, :, None, :]).sum(axis=-1)
        right = (self.coef * self.R[None, :, None, :]).sum(axis=-1)
        np.testing.assert_allclose(
            left.reshape(-1, 2)[1:], right.reshape(-1, 2)[:-1], atol=1.0e-8, rtol=1.0e-9
        )
        self.left, self.right = left, right

    def at(self, t):
        t = np.asarray(t)
        k = np.minimum((t / half).astype(int), 49)
        a = (t - k * half) * om
        j = np.minimum(np.searchsorted(self.theta, a, "right") - 1, len(self.L) - 1)
        w = self.coef[k, j]
        return (
            w[..., 0]
            + w[..., 1] * np.sin(a)[..., None]
            + w[..., 2] * np.cos(a)[..., None]
        )

    def window(self, lo, end):
        return Envelope(self, slice(2 * lo, 2 * end))


class Envelope:
    def __init__(self, c, years):
        self.coeff = c.coef[years].reshape(-1, 2, 3)
        self.phase = c.theta
        self.left = c.left[years].reshape(-1, 2)
        self.right = c.right[years].reshape(-1, 2)
        self.N = self.left.shape[0]
        self.m = len(c.L)
        self.start = years.start
        self.d0 = self.der(c.L)
        self.d1 = self.der(c.R)

    def der(self, point):
        v = self.coeff.reshape(-1, self.m, 2, 3)
        return (
            v[:, :, :, 1] * point[None, :, None, 2]
            - v[:, :, :, 2] * point[None, :, None, 1]
        ).reshape(-1, 2)

    def candidate(self, I):
        # One trigonometric extremum at most inside a segment of width < pi.
        d0 = self.d0[:, 0] + I * self.d0[:, 1]
        d1 = self.d1[:, 0] + I * self.d1[:, 1]
        j = np.flatnonzero(d0 * d1 < 0)
        u = self.coeff[j, 0] + I * self.coeff[j, 1]
        ph = np.arctan2(u[:, 1], u[:, 2]) % np.pi
        V = self.coeff[j]
        v = (
            V[:, :, 0]
            + V[:, :, 1] * np.sin(ph)[:, None]
            + V[:, :, 2] * np.cos(ph)[:, None]
        )
        return j, ph, v

    def extrema(self, I):
        j, ph, v = self.candidate(I)
        P = np.vstack([self.left, self.right[-1:], v])
        temp = P[:, 0] + I * P[:, 1]
        extrema = []
        for i in (np.argmin(temp), np.argmax(temp)):
            ix, a = (
                (i, self.phase[i % self.m])
                if i < self.N
                else (
                    (self.N - 1, np.pi)
                    if i == self.N
                    else (j[i - self.N - 1], ph[i - self.N - 1])
                )
            )
            t = (self.start + ix // self.m + a / np.pi) * half
            extrema.append((temp[i], t))
        return extrema

    def maximum(self, I):
        pair = self.extrema(I)
        return max(pair, key=lambda a: abs(a[0]))

    def interval(self, tol, positive=False):
        # Each time gives a half-space or strip in I. Start with the knots.
        # Add any violating interior extremum until both endpoints are feasible.
        lo = -1.0
        hi = 1.0

        def tighten(z, left, right):
            a, b = z.T
            for sign in [-1.0] if positive else [-1.0, 1.0]:
                r = tol - sign * a
                h = sign * b
                if np.any((abs(h) < 1.0e-13) & (r < -1.0e-11)):
                    return 1.0, -1.0
                select = h > 1.0e-13
                right = min(right, np.min(r[select] / h[select], initial=np.inf))
                select = h < -1.0e-13
                left = max(left, np.max(r[select] / h[select], initial=-np.inf))
            return left, right

        lo, hi = tighten(np.vstack([self.left, self.right[-1]]), lo, hi)
        for _ in range(12):
            if lo > hi:
                return np.nan, np.nan
            l, h = lo, hi
            for x in (lo, hi):
                j, ph, z = self.candidate(x)
                lo, hi = tighten(z, lo, hi)
            if max(abs(lo - l), abs(hi - h)) < 2.0e-11 and lo <= hi:
                for x in (lo, hi):
                    u, v = self.extrema(x)
                    assert u[0] >= -tol - 2e-9 and (positive or v[0] <= tol + 2e-9)
                return lo, hi
        raise RuntimeError("Threshold did not converge")
