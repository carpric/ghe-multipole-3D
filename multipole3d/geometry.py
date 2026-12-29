"""Circle harmonics and end-face functions restricted to the grout."""

import numpy as np
from scipy.special import jnp_zeros, jv, jvp, roots_legendre

pi = np.pi


def orders(m, full):
    return [(0, 0)] + [(j, i) for j in range(1, m + 1) for i in range(1 + full)]


class Layers:
    def __init__(self, p, m, mw, bcut, full=None):
        if full is None:
            full = any(complex(c).imag for c in p.centres)
        self.p, self.full, self.m = p, full, m
        self.cent = np.array([0j, *p.centres]) / p.rb
        self.rad = np.array([1] + [p.ro / p.rb] * len(p.centres))
        self.N = len(p.centres)
        self.harm = orders(m, full)
        self.wall = orders(mw, full)
        self.w = len(self.wall)
        self.h = len(self.harm)
        self.J = self.h * (1 + self.N)
        self.r = np.repeat(self.rad, self.h)

        self.mm = np.array([z[0] for z in self.harm])
        self.flux_modes(bcut)

    def flux_modes(self, bcut):
        # Basis on a perforated end face. Unit mean square on the unperforated disk.
        modes = []
        if bcut >= 0:
            modes = [(0.0, 0, 0)]
            for j, l in orders(int(bcut), self.full):
                modes.extend(
                    (b, j, l) for b in jnp_zeros(j, int(bcut / pi) + 2) if b <= bcut
                )
        modes.sort()
        self.f = len(modes)
        self.b2 = np.array([b * b for b, j, l in modes])
        self.gram = pi * np.eye(self.f)
        self.val = np.zeros((self.J, self.f))
        self.der = np.zeros_like(self.val)
        if self.f == 0:
            return
        t = np.arange(96) * 2 * pi / 96
        ang = np.stack(
            [
                (np.sin if l else np.cos)(t * j) * (np.sqrt(2) if j else 1)
                for j, l in self.harm
            ],
            1,
        )

        def fun(x, normal=None):
            z = []
            r = np.abs(x)
            a = np.angle(x)
            for b, j, l in modes:
                norm = (np.sqrt(2) if j else 1) / (
                    abs(jv(j, b)) * np.sqrt(1 - (j / b) ** 2) if b else 1
                )
                y = (np.sin if l else np.cos)(j * a)
                if normal is None:
                    z.append(norm * y * jv(j, b * r))
                else:
                    g = normal * np.exp(-1j * a)
                    dy = j * (np.cos(j * a) if l else -np.sin(j * a))
                    z.append(
                        norm
                        * (
                            g.real * b * jvp(j, b * r) * y
                            + g.imag * dy * jv(j, b * r) / r
                        )
                    )
            return np.array(z).T

        x, q = roots_legendre(22)
        for i, (c, r) in enumerate(zip(self.cent, self.rad)):
            sl = slice(i * self.h, (i + 1) * self.h)
            y = np.exp(1j * t)
            self.val[sl] = ang.T @ fun(c + r * y) / len(t)
            self.der[sl] = ang.T @ fun(c + r * y, y * (-1 if i else 1)) / len(t)
            if i:
                u = (x + 1) * r / 2
                data = fun((c + u[:, None] * y).ravel())
                wt = np.repeat(q * r / 2 * u * 2 * pi / len(t), len(t))
                self.gram -= data.T @ (wt[:, None] * data)
        assert np.linalg.eigvalsh(self.gram).min() > 1e-9


def modes(cut, full):
    a = [(0.0, 0, 0)]
    for j, l in orders(int(cut), full):
        a.extend((b, j, l) for b in jnp_zeros(j, int(cut / pi) + 2) if b <= cut)
    return sorted(a)


def basis(theta, harm, der=False):
    return np.stack(
        [
            (np.cos if s == int(der) else np.sin)(n * theta)
            * (np.sqrt(2) if n else 1)
            * ((n if s else -n) if der else 1)
            for n, s in harm
        ],
        -1,
    )


def diag(tr):
    h = tr.h
    B = np.zeros((tr.J, tr.N + tr.w))
    B[: tr.w, tr.N :] = np.eye(tr.w)
    B[h::h, : tr.N] = np.eye(tr.N)
    H = np.zeros(tr.J)
    H[h:] = 1 / (tr.p.kg * tr.p.R)
    return B, H
