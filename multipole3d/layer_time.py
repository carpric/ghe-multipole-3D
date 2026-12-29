"""Real circular heat potentials for the Robin interior on the perforated disk."""

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.special import roots_legendre
from .geometry import pi, basis, diag
from .kernels import bessel, rule, lag_interpolation


def kernels(tr, na=64):
    # Return sqrt(u) times the trace and inward power for conductivity one.
    # u is elapsed time multiplied by alpha/Rb^2.
    grid = np.linspace(-42, 3.6, 1780)
    t = np.exp(grid)
    h = tr.h
    kernels = np.zeros((len(grid), 2 * tr.J, tr.J))
    th = (np.arange(na) + 0.5) * (2 * pi / na)
    ph = basis(th, tr.harm).T / na
    v = np.exp(1j * th)
    for i, (a, ci) in enumerate(zip(tr.rad, tr.cent)):
        target = i * h + np.arange(h)
        normal = 1 if i == 0 else -1
        u = t[:, None]
        f, d = bessel(a * a / (2 * u), tr.mm)
        kernels[:, target, target] = f / (4 * pi * np.sqrt(u))
        kernels[:, target + tr.J, target] = normal * d / (2 * np.sqrt(u))
        for j, (r, cj) in enumerate(zip(tr.rad, tr.cent)):
            if i == j:
                continue
            source = slice(j * h, (j + 1) * h)
            z = ci - cj + a * v
            R = abs(z)
            C = basis(np.angle(z), tr.harm)
            Cp = basis(np.angle(z), tr.harm, True)
            dot = (v / z).real * R
            ang = (v / z).imag
            ids = np.flatnonzero(np.min(abs(r - R)) ** 2 < 4 * t * 52)
            for k in range(0, len(ids), 32):
                ii = ids[k : k + 32]
                u = t[ii, None, None]
                rr = R[None, :, None]
                F, D = bessel(rr * r / (2 * u), np.arange(tr.m + 1))
                F, D = F[:, :, tr.mm], D[:, :, tr.mm]
                K = np.exp(-((rr - r) ** 2) / (4 * u)) / (4 * pi * np.sqrt(u))
                radial = D / rr - F * (rr - r) / (2 * u)
                kernels[ii, i * h : (i + 1) * h, source] = ph @ (K * F * C)
                kernels[ii, tr.J + i * h : tr.J + (i + 1) * h, source] = (
                    2
                    * pi
                    * a
                    * normal
                    * (ph @ (K * (radial * dot[:, None] * C + F * Cp * ang[:, None])))
                )
    return CubicSpline(grid, kernels)


def time_table(tr, delta=0.045, degree=3, order=8, last=19.0, na=64):
    # Step inputs: prescribed pipe F/R, inward wall power, end-flux coefficients.
    # The returned matrix must be divided by the conductivity.
    S = kernels(tr, na)
    B, H = diag(tr)
    J, g, f = tr.J, len(B.T), tr.f
    t = np.r_[
        0,
        last
        * np.exp(delta * np.arange(-int(np.ceil(np.log(last / 1.0e-10) / delta)), 1)),
    ]
    F = np.zeros((len(t), J, g + f))
    T = np.zeros_like(F)
    F[0, :, :g] = 2 * B
    x, w = rule(order)
    dval = tr.der * (2 * pi * tr.r[:, None])
    source = dval + H[:, None] * tr.val
    for i, t0 in enumerate(t[1:], 1):
        A = S(np.log(t0 * x)) * (np.sqrt(t0 / x) * w)[:, None, None]
        idx, wt = lag_interpolation(t, i, x, degree)
        new = np.einsum("ij,ij->i", wt, idx == i)
        hist = sum(wt[:, j, None, None] * F[idx[:, j]] for j in range(idx.shape[1]))
        prev = A.transpose(1, 0, 2).reshape(2 * J, -1) @ hist.reshape(-1, g + f)
        curr = (new @ A.reshape(len(x), -1)).reshape(2 * J, J)
        U, V = prev[:J], prev[J:]
        L, K = curr[:J], curr[J:]
        # Particular solution of the nonhomogeneous heat equation for a face step.
        u = t0 * tr.b2
        amp = np.divide(-np.expm1(-u), tr.b2, out=np.full_like(u, t0), where=u > 0)
        rhs = -V - H[:, None] * U
        rhs[:, :g] += B
        rhs[:, g:] -= source * amp
        F[i] = np.linalg.solve(0.5 * np.eye(J) + K + H[:, None] * L, rhs)
        T[i] = U + L @ F[i]
        T[i, :, g:] += tr.val * amp
    # End temperature moments follow a scalar balance from Green's identity.
    out = np.zeros((len(t), g + f, g + f))
    out[:, :g] = B.T @ T
    D = -H[None, :, None] * T
    D[:, :, :g] += B
    forcing = tr.val.T @ D - dval.T @ T
    forcing[:, :, g:] += tr.gram
    # Integrate the spline of the forcing in sqrt(time) against the real exponential.
    spl = CubicSpline(np.sqrt(t), forcing)
    nodes, wt = roots_legendre(12)
    for i, b2 in enumerate(tr.b2):
        y = out[:, g + i, :]
        dt = np.diff(t)
        u = np.minimum(b2 * dt, 42.0) if b2 else dt
        length = u / b2 if b2 else dt
        lag = length[:, None] * (1 + nodes) / 2
        # Integrate in panels, resolving the square-root behavior at startup.
        x0 = np.sqrt(t[:-1])[:, None]
        x1 = np.sqrt(t[1:, None] - lag) - x0
        c = spl.c[:, :, i, :]
        z = (
            (x1[:, :, None] * c[0, :, None] + c[1, :, None]) * x1[:, :, None]
            + c[2, :, None]
        ) * x1[:, :, None] + c[3, :, None]
        inc = np.einsum("tq,tqd->td", np.exp(-b2 * lag) * wt * length[:, None] / 2, z)
        decay = np.exp(-b2 * dt)
        for l, v in enumerate(decay):
            y[l + 1] = v * y[l] + inc[l]
    return t, out
