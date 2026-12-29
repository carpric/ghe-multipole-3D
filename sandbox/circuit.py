"""Real analytical moments of the heat transfer along a characteristic."""

import numpy as np
from types import SimpleNamespace

from scipy.sparse import csr_matrix
from scipy.special import roots_legendre


def geom(P):
    # S_{2m}=S_m+P^m S_m. Bound the entire remainder with one power.
    S = np.broadcast_to(np.eye(P.shape[-1]), P.shape).copy()
    for i in range(47):
        cert = np.max(np.sum(abs(P), axis=-1))
        if cert < 2.0e-13:
            return S, i, cert
        if not np.isfinite(cert) or cert > 1.0e10:
            break
        S += P @ S
        P = P @ P
    raise ArithmeticError(("power growth", i, cert))


def interpolation(m, x):
    # Interpolate the continuous remainder only. Do not interpolate the transported step.
    i = np.clip(np.floor(x).astype(int) - 1, 0, m - 3)
    u = x - i
    weights = np.stack(
        [
            -(u - 1) * (u - 2) * (u - 3) / 6,
            u * (u - 2) * (u - 3) / 2,
            -u * (u - 1) * (u - 3) / 2,
            u * (u - 1) * (u - 2) / 6,
        ],
        1,
    )
    return csr_matrix(
        (
            weights.ravel(),
            (i[:, None] + np.arange(4)).ravel(),
            4 * np.arange(len(x) + 1),
        ),
        shape=(len(x), m + 1),
    )


def integral_table(sample, L, m, g, b):
    # Local integrals in the travel-time coordinate. Split the end cells for the clustered axial expansion.
    q, w = roots_legendre(10)
    e = np.unique(
        np.r_[
            np.arange(m + 1),
            np.geomspace(1.0e-5, 1.0, 26),
            m - np.geomspace(1.0e-5, 1.0, 26),
        ]
    )
    r = np.diff(e) * 0.5
    x = (e[:-1, None] + r[:, None] * (1 + q)).ravel()
    weights = (r[:, None] * w).ravel()
    ix = np.floor(x).astype(int)
    u = x * (L / m)
    Z = sample(u) * weights[:, None]
    projection = (interpolation(m, x).T @ Z).T * (L / m)

    def sumcell(a):
        out = np.zeros((m, a.shape[1]))
        np.add.at(out, ix, a)
        return out

    def half(backwards):
        l = np.where(backwards, m - x, x)
        age = (np.floor(l) + 1 - l) * g
        H = Z * (g * b * np.exp(-b * age))[:, None]
        J = Z * ((L / m) * np.exp(-b * g * l))[:, None]
        order = slice(None, None, -1 if backwards else 1)
        return (
            sumcell(H)[order],
            sumcell(age[:, None] * H)[order],
            np.vstack(
                [np.zeros((1, Z.shape[1])), np.cumsum(sumcell(J)[order], axis=0)]
            ),
        )

    return projection, half(False), half(True)


def moments(c, m):
    R = integral_table(c.sample, c.p.L, m, 1.0 / m, 1.0)[0]
    P = np.zeros((2 * c.n, 2 * m + 1))
    P[::2, : m + 1] = R
    P[1::2, m:] = R[:, ::-1]
    return P


def lag_integrals(col, h, x, v):
    p = col.p
    b = 1 / (p.R * p.C)
    d = np.arange(col.n) * np.pi / p.L
    norm = np.sqrt(np.where(d == 0, 1.0, 2.0) / p.L)
    w = v * d

    # On the rising leg cos(d*(2L-X))=cos(d*X). Only the coefficients change.
    def inverse(c, s):
        return (-b * c - w * s) / (b * b + w * w), (w * c - b * s) / (b * b + w * w)

    def endpoint(x, u):
        phi = (x[:, None] - v * u) * d
        e = np.exp(-b * u)
        return e * np.cos(phi), e * np.sin(phi)

    age = np.minimum(x / v, h)
    turn = np.clip((x - p.L) / v, 0, h)
    old = np.zeros((len(x), 2 * col.n))
    new = np.zeros_like(old)
    for j, lo, hi in [(0, turn, age), (1, np.zeros_like(x), turn)]:
        ix = np.flatnonzero(hi > lo)
        a = lo[ix, None]
        z = hi[ix, None]
        c0, s0 = endpoint(x[ix], a)
        c1, s1 = endpoint(x[ix], z)
        r, t = inverse(c1 - c0, s1 - s0)
        q, _ = inverse(z * c1 - a * c0 - r, z * s1 - a * s0 - t)
        old[ix, j::2] = norm * b * q / h
        new[ix, j::2] = norm * b * (r - q / h)
    return old, new


def step_parts(col, h, x, P, v, J):
    p = col.p
    H = v * p.C
    assert h < 2 * p.L / v
    left, right = lag_integrals(col, h, x, v)
    # Old foot on the interior or on the inlet. Include heater response to R(t+h).
    leftidx = np.searchsorted(x, h * v, side="left")
    feet = x[leftidx:] - h * v
    shift = interpolation(len(x) - 1, feet / x[1]) * np.exp(-h / (p.R * p.C))
    dur = h - x[:leftidx] / v
    f = np.exp(-(h - dur) / (p.R * p.C))
    z = dur * H / p.tank
    B = -np.expm1(-z)
    coef = (dur - B * p.tank / H) / h
    in_old = f * (1 - B)
    in_load = f * B
    in_change = f * coef
    right[:leftidx] += np.outer(in_change, right[-1])
    Z = P @ right
    S, _, tail = geom(Z @ J)
    return SimpleNamespace(
        left=left,
        right=right,
        shift=shift,
        i=leftidx,
        a=in_old,
        b=in_load,
        c=in_change,
        H=H,
        S=S,
        Z=Z,
        tail=tail,
    )
