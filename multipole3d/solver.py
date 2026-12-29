"""Real time-domain evolution. At each interval both face powers are unknown."""

from dataclasses import replace
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, block_diag
from scipy.linalg import lu_factor, lu_solve
from scipy.special import exprel, roots_legendre
from .modes import table
from .axial import ax
from .setups import YEAR
from .radial import Radial
from .fluid import Fluid


class Memory:
    def __init__(self, rate, weight, lam, R, k, c, zero=None):
        if zero is not None:
            rate = np.r_[0, rate]
            weight = np.concatenate([zero[None], weight], axis=0)
        self.tau = R * R * c / k
        self.sigma = lam[:, None] * R**2 + rate
        self.source = rate.copy()
        if zero is not None:
            self.source[0] = 1.0

        self.X = np.zeros((len(lam), len(rate), weight.shape[1]))
        self.M = (weight / k).reshape(-1, weight.shape[2])

    def panel(self, h):
        u = h / self.tau
        z = self.sigma * u
        self.decay = np.exp(-z)[:, :, None]
        E = exprel(-z)
        val = np.divide(1 - E, z, out=np.zeros_like(z), where=z > 0)
        s = z < 1e-3
        t = z[s]
        val[s] = 0.5 - t * (1 / 6 - t * (1 / 24 - t * (1 / 120 - t / 720)))
        self.a = ((E - val) * u * self.source)[:, :, None]
        self.b = (val * u * self.source)[:, :, None]
        self.mean = self.b + self.a
        self.E = self.mean / (self.source * h / self.tau)[None, :, None]
        n, m, d = self.X.shape
        return (self.b[:, :, 0] @ self.M.reshape(m, -1)).reshape(n, d, d)

    def past(self):
        return (self.E * self.X).reshape(len(self.X), -1) @ self.M

    def advance(self, u):
        self.X *= self.decay
        self.X += self.mean * u[:, None, :]


def schedule(net, k):
    t = 0.0
    for span, count in [
        (1800, 320),
        (3600, 160),
        (12 * 3600, 160),
        (86400, 56),
        (7 * 86400, 70),
        (30 * 86400, 58),
        (120 * 86400, 55),
        (YEAR, 60),
        (3 * YEAR, 48),
        (6 * YEAR, 48),
        (10 * YEAR, 50),
        (15 * YEAR, 50),
        (20 * YEAR, 50),
        (25 * YEAR, 50),
    ]:
        h = (span - t) / (k * count)
        if h * net.b < 48:
            m = max(1, round(h / net.dt))
            h = m * net.dt
            n = round((span - t) / h)
        else:
            n = k * count
        if n > 0:
            yield h, n
        t += h * n
    assert abs(t / YEAR - 25) < 1e-8


levels = {
    "main": (46, 16, 46, 0.065, 13),
    "higher": (66, 22, 68, 0.04, 15),
    "parallel": (38, 15, 40, 0.06, 13),
    "face30": (90, 28, 100, 0.016, 15),
}


def diag_blocks(local):
    from scipy.sparse import bsr_matrix

    k = len(local)
    return bsr_matrix((local, np.arange(k), np.arange(k + 1)))


class Model:
    def __init__(
        self,
        pe,
        L=100,
        ins=False,
        key="main",
        k=1,
        path=1,
        flow=0.30,
        load=40.0,
        cover=4.0,
        eta=1.0,
        parameters=None,
        fractions=None,
        cache=None,
        contact=True,
        enhance=None,
    ):
        tr, data = table(key, parameters, cache)
        self.tr = tr
        self.N = N = tr.N
        self.frac = np.asarray(
            fractions if fractions is not None else ([1.0] if N == 2 else [0.35, 0.65])
        )
        if (
            len(self.frac) * 2 != N
            or np.any(self.frac <= 0)
            or not np.isclose(self.frac.sum(), 1, rtol=0, atol=1e-12)
        ):
            raise ValueError(
                "Provide one positive fraction per U-tube, summing to one."
            )
        self.p = p = replace(tr.p, L=float(L))
        if enhance is None and key == "main":
            enhance = (46 + int(max(L - 100, 0) // 25), 16, 46, 0.065, 13)
        n, nt, nb, edge, ordr = enhance or levels[key]
        self.n = n
        lam, self.sample, C, self.U, gamma = ax(p, n, nt, nb, edge, ins, cover)
        self.C = C
        self.average = np.zeros(n)
        self.average[0] = np.sign(self.sample(0)[0, 0]) * np.sqrt(p.L)
        self.a = a = len(lam)
        self.rad = Radial(p, tr.wall, np.maximum(gamma, 0.0), pe, ordr)
        self.w = w = tr.w
        self.f = f = tr.f if contact and eta != 0 and not ins else 0
        self.P = P = n * N
        self.W = W = P + a * w
        self.d = W + len(C) * f
        self.na = n * (N + w + f)
        self.J = N + w + f
        # Local inputs [fluid/Rp, inward wall rate, contact coefficients].
        # The same face coefficient enters the ground and grout with opposite signs.
        loc = np.zeros((self.na + (a - n) * (w + f), self.d))
        for i in range(a):
            off = (i if i < n else n) * N + i * (w + f)
            if i < n:
                loc[off : off + N, i * N : (i + 1) * N] = np.eye(N)
                off += N
            loc[off : off + w, P + i * w : P + (i + 1) * w] = np.eye(w)
            for j, row in enumerate(C):
                loc[off + w : off + w + f, W + j * f : W + (j + 1) * f] = row[
                    i
                ] * np.eye(f)
        self.L = csr_matrix(loc)
        self.LT = self.L.T.tocsr()
        self.diagnostics = data["diagnostics"]
        self.g = Memory(
            data["rate"], data["G"][:, : self.J, : self.J], lam[:n], p.rb, p.kg, p.cg
        )
        if eta != 1:
            self.g.sigma = self.g.source[None, :] + eta * (
                self.g.sigma - self.g.source[None, :]
            )
        self.cap = None
        if not ins:
            j = w + f
            self.cap = Memory(
                data["rate"],
                data["P"][:, :j, :j],
                lam[n:],
                p.rb,
                p.ks,
                p.cs,
                data["mass"][:j, :j],
            )

        self.net = Fluid(self, (140 if self.N == 2 else 18) * path, edge, flow, load)
        x, weight = roots_legendre(80)
        self.spans = np.vstack(
            [
                0.5 * weight @ self.sample(p.L - (1 + x) * r / 2)
                for r in [0.007287751536050324, 0.016, 0.032, 0.064, 1.0]
            ]
        )

        self.schedule = list(schedule(self.net, k))
        self.grams = tr.gram[0, :f]

    def panel(self, h):
        self.net.panel(h)
        U = self.U
        # Inward power W. T + U Z^-1 U^T W = -U Z^-1 memory.
        self.Zi = Zi = np.linalg.inv(self.rad.interval(h))
        a, w = self.a, self.w
        B = U @ (Zi.reshape(len(Zi), -1)[:, :, None] * U.T[:, None, :]).reshape(
            len(Zi), -1
        )
        B = B.reshape(a, w, w, a).transpose(0, 1, 3, 2).reshape(a * w, a * w)
        op = diag_blocks(self.g.panel(h))
        if self.cap:
            op = block_diag([op, diag_blocks(self.cap.panel(h))], format="csr")
        left = self.LT @ op
        self.A = (left @ self.L).toarray()
        self.op = op
        M = self.A.copy()
        M[self.P : self.W, self.P : self.W] += B
        M[: self.P] = -self.net.P @ M[: self.P]
        idx = np.arange(self.P)
        M[idx, idx] += self.p.R
        self.factor = lu_factor(M)
        self.mat = M

    def step(self, t, check):
        P, W, w = self.P, self.W, self.w
        g0 = self.g.past().ravel()
        if self.cap:
            g0 = np.r_[g0, self.cap.past().ravel()]
        y = self.LT @ g0
        hist = self.rad.past()
        shift = self.U @ np.einsum("ijk,ik->ij", self.Zi, hist)
        rhs = -y
        rhs[P:W] -= shift.ravel()
        rhs[:P] = self.net.forcing(t) + self.net.P @ y[:P]
        u = lu_solve(self.factor, rhs)
        src = self.L @ u
        self.g.advance(src[: self.na].reshape(self.n, self.J))
        if self.cap:
            self.cap.advance(src[self.na :].reshape(-1, w + self.f))
        T = g0 + self.op @ src
        if hasattr(self, "observe"):
            self.observe(t, src, T)
        G = T[: self.na].reshape(self.n, self.J)[:, : self.N].ravel()
        b = (self.LT @ T)[P:W].reshape(self.a, w)
        self.rad.advance(self.U.T @ b)
        ret = self.net.update(G)
        q = (u[:P] - G / self.p.R).reshape(self.n, self.N)
        E = -u[W:].reshape(len(self.C), self.f) @ self.grams if self.f else np.zeros(2)
        if check:
            test = self.mat @ u - rhs
            rim = np.max(abs(self.C @ b), initial=0)
            face = np.max(abs(self.LT[W:] @ T), initial=0)
            self.err = np.maximum(self.err, [np.max(abs(test)), rim, face])
        return [
            t,
            self.frac @ ret,
            (self.average @ b[: self.n, 0]) / self.p.L,
            *ret,
            *E,
            *(self.average @ q / self.p.L),
            *(self.spans @ q).ravel(),
        ]

    def run(self):
        rows = []
        self.err = np.zeros(3)
        t = 0.0

        for h, count in self.schedule:
            self.panel(h)
            for j in range(count):
                rows.append(
                    self.step(t + h * (j + 1), j in [0, count - 1] or j % 83 == 0)
                )
            t += h * count

            if not np.isfinite(rows[-1]).all() or self.err.max() > 1e-4:
                raise ArithmeticError("nonfinite or large residual")
        assert abs(t / YEAR - 25) < 1.0e-9
        labels = (
            ["s", "mixed", "wall"]
            + ["return%d" % i for i in range(len(self.frac))]
            + ["top_W", "base_W"]
            + [
                "q%d_%s" % (j, k)
                for k in ("mean", "7mm", "16mm", "32mm", "64mm", "1m")
                for j in range(self.N)
            ]
        )
        return pd.DataFrame(rows, columns=labels)
