"""Piecewise-constant temperature coupling with exact characteristic integrals.
The internal fluid temperature stays continuous along a characteristic at an ideal bend.
For uniform transit interval g the state in a piece is A+B*exp(-b*s), 0<s<g.
"""

import numpy as np
from scipy.signal import lfilter
from scipy.special import exprel, roots_legendre
from fractions import Fraction
from math import gcd, lcm


def clock_ratio(fractions):
    periods = [1 / Fraction(float(f)).limit_denominator(1000) for f in fractions]
    if any(abs(1 / float(t) - f) > 1e-12 for t, f in zip(periods, fractions)):
        raise ValueError("Use flow fractions with a common clock, e.g. 0.35 and 0.65.")
    return gcd(*(t.numerator for t in periods)) / lcm(*(t.denominator for t in periods))


def mapped_means(sample, edge, n, length, m):
    # In mapped coordinates every integrand is a polynomial of degree <= n+1.
    x = np.linspace(0, 1, m + 1)
    l, r = np.zeros_like(x), np.ones_like(x)
    for _ in range(55):
        s = (l + r) / 2
        left = edge * s + (1 - edge) * s * s * (3 - 2 * s) < x
        l, r = np.where(left, s, l), np.where(left, r, s)
    y = (l + r) / 2
    y[0] = 0.0
    y[-1] = 1.0
    a, w = roots_legendre((n + 3) // 2)
    dy = np.diff(y) / 2
    t = y[:-1, None] + dy[:, None] * (a + 1)
    z = length * (edge * t + (1 - edge) * t * t * (3 - 2 * t))
    Y = sample(z.ravel()).reshape(m, len(w), n)
    return np.einsum(
        "im,imn->in", m * dy[:, None] * (edge + 6 * (1 - edge) * t * (1 - t)) * w, Y
    )


class Fluid:
    def __init__(self, col, grid, edge, flow, load):
        self.col = col
        p = col.p
        self.weights = w = col.frac
        self.C = p.C
        self.H = flow * p.cp
        self.b = 1 / (p.R * p.C)
        self.dt = p.L * p.C / self.H * clock_ratio(w) / grid
        self.jump = load * p.L / self.H
        self.z = self.b * self.dt
        self.a = np.exp(-self.z)
        self.counts = m = np.rint(p.L * p.C / self.H / w / self.dt).astype(int)
        assert np.max(abs(m * self.dt - p.L * p.C / self.H / w)) < 1.0e-9
        if m.sum() > 20000 or min(m) < 1:
            raise ValueError(
                "The split requires too many travel intervals. Use simpler branch fractions."
            )
        self.first = np.r_[0, 2 * m.cumsum()[:-1]]
        self.last = 2 * m.cumsum() - 1
        self.ids = np.arange(2 * m.sum())
        self.P0 = np.zeros((len(self.ids), col.P))
        self.dl = np.empty(len(self.ids))
        for j, k in enumerate(m):
            T = mapped_means(col.sample, edge, col.n, p.L, k)
            i = self.first[j]
            self.P0[i : i + k, 2 * j :: col.N] = T
            self.P0[i + k : i + 2 * k, 2 * j + 1 :: col.N] = T[::-1]
            self.dl[i : i + 2 * k] = p.L / k
        self.proj = self.P0.T * self.dl
        np.testing.assert_allclose(
            self.proj.sum(1), np.repeat(col.average, col.N), atol=1.0e-9
        )
        self.norm = np.linalg.eigvalsh(self.proj @ self.P0)[-1]
        assert self.norm < 1 + 1.0e-9
        self.current = np.zeros((len(self.ids), 2))
        self.balance = 0.0
        self.passivity = 0.0
        self.stored = 0.0
        self.E = exprel(-self.z)
        self.E1 = (self.E - self.a) / self.z
        self.I2 = exprel(-2 * self.z)
        self.h0 = np.zeros((len(self.ids), 1))
        self.h0[self.first] = self.jump
        self.gain = np.exp(-self.z * (2 * m)) @ w

    def shift(self, V):
        Y = np.roll(V, 1, axis=0)
        Y[self.first] = self.weights @ V[self.last]
        return Y

    def inv(self, Y):
        # Solve U = a P U + Y along each loop, then apply the mixed header.
        out = np.empty_like(Y)
        for i, j in zip(self.first, self.last):
            out[i : j + 1] = lfilter([1.0], [1.0, -self.a], Y[i : j + 1], axis=0)
        inlet = (self.weights @ out[self.last]) / (1 - self.gain)
        for i, j in zip(self.first, self.last):
            out[i : j + 1] += np.exp(-self.z * np.arange(1, j - i + 2))[:, None] * inlet
        return out

    def transport(self, Y):
        # Apply (a P)^m by shifting through whole paths. No physical diffusion.
        if self.decay == 0:
            return np.zeros_like(Y)
        m = self.steps
        if len(self.weights) == 1:
            return self.decay * np.roll(Y, m, axis=0)
        # Expand only at header crossings. Distinct lengths are multiples of
        # the common travel increment and identical sums are merged.
        out = np.zeros_like(Y)
        for i, n in zip(self.first, 2 * self.counts):
            if m < n:
                out[i + m : i + n] = Y[i : i + n - m]
            q = min(m, n)
            out[i : i + q] = self.mix[:q] @ Y
        return self.decay * out

    def mix_table(self):
        from scipy.sparse import csr_matrix

        m = self.steps
        from math import comb

        a, b = 2 * self.counts
        w1, w2 = self.weights
        # Reconstruct header samples H[t] = sum w_j Y_j[end-t]
        # before the first transit. Later samples inherit H[t-delay_j].
        rr = []
        cc = []
        values = []
        for i in range((m - 1) // a + 1):
            for j in range((m - 1 - i * a) // b + 1):
                d = i * a + j * b
                h = comb(i + j, i) * w1**i * w2**j
                for length, last, w in zip([a, b], self.last, self.weights):
                    lo = max(0, m - d - length)
                    hi = min(max(a, b), m - d)
                    if hi <= lo:
                        continue
                    r = np.arange(lo, hi)
                    rr.append(r)
                    cc.append(last - (m - d - 1 - r))
                    values.append(np.full(len(r), h * w))
        self.mix = csr_matrix(
            (np.concatenate(values), (np.concatenate(rr), np.concatenate(cc))),
            shape=(max(a, b), len(self.ids)),
        )
        np.testing.assert_allclose(
            self.mix[: min(m, max(a, b))].sum(1), 1.0, atol=1.0e-11
        )

    def response(self, G, Q, X, Y):
        D = G - X / (self.b * self.h)
        src = (1 - self.a) * D - self.dt * self.a / self.h * Y
        U = self.inv(self.shift(src) + Q)
        bar = D + (U - D) * self.E - (self.dt * self.E1 / self.h) * Y
        return self.proj @ bar, bar, self.a * U[self.last] + src[self.last]

    def panel(self, h):
        self.h = h
        self.decay = np.exp(-self.b * h) if self.b * h < 46 else 0.0
        self.steps = int(round(h / self.dt))
        if self.decay:
            assert abs(h - self.steps * self.dt) < 1e-7
            if len(self.weights) > 1:
                self.mix_table()
        G = np.column_stack((self.P0, np.zeros(len(self.ids))))
        Q = np.zeros_like(G)
        Q[:, -1:] = self.h0
        B = self.inv(self.shift(G) - G + Q)
        X, Y = G - self.transport(G), B - self.transport(B)
        self.X, self.Y = X, Y
        M, self.solid, self.exits = self.response(G, Q, X, Y)
        self.P = M[:, :-1]
        self.rhs = M[:, -1]

    def forcing(self, t):
        Y = self.transport(self.current) - self.current
        self.change = Y
        p, self.prior, self.outs = self.response(0.0, 0.0, Y[:, :1], Y[:, 1:])
        return self.rhs + p[:, 0]

    def update(self, G):
        y = np.r_[G, 1.0]
        X = self.X @ y + self.change[:, 0]
        Y = self.Y @ y + self.change[:, 1]
        V = self.current
        previous = self.stored
        V[:, 0] += X
        V[:, 1] += Y
        self.stored = (
            self.C
            * (
                self.dl
                @ (
                    V[:, 0] ** 2
                    + 2 * self.E * V[:, 0] * V[:, 1]
                    + self.I2 * V[:, 1] ** 2
                )
            )
            / 2
        )
        F = self.solid @ y + self.prior[:, 0]
        mean = self.P0 @ G
        rms = self.dl @ (X + self.E * Y) * self.C / self.h
        e = rms + (self.dl @ (F - mean)) / self.col.p.R - self.jump * self.H
        self.balance = max(self.balance, abs(e))
        ret = self.exits @ y + self.outs[:, 0]
        # Integrated fluid squared temperature balance with Jensen lower bounds.
        vals = self.col.p.R
        bad = (self.stored - previous) / self.h + self.dl @ (F * (F - mean)) / vals
        bad += (
            0.5
            * self.H
            * (
                self.weights @ ((ret - self.weights @ ret) ** 2)
                - 2 * self.jump * (self.weights @ ret)
                - self.jump**2
            )
        )
        self.passivity = max(self.passivity, bad)
        return ret
