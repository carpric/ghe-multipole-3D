"""Time-lag interpolation of a causal heat layer. Real Neumann disk modes in the two ends."""

from pathlib import Path
import numpy as np
from scipy.special import jv, jnp_zeros
from .geometry import pi, modes, Layers, diag, orders
from .setups import case
from .layer_time import time_table
from scipy.linalg import lstsq


def pad(tr, t, limit=110):
    # Unit power on each wall harmonic, and face basis functions extended by zero
    # across the pipe disks. Retain the uniform spatial mode separately.
    g = tr.w
    f = tr.f
    size = g + f
    cut = max(np.sqrt(tr.b2), default=0.0) + 1e-8
    funcs = modes(cut, tr.full)
    assert len(funcs) == f
    u = np.r_[1.0, np.zeros(g - 1), tr.gram[0]]
    mass = np.outer(u, u) / pi
    H = np.zeros((len(t), size * size))
    # Use Green's identity on each hole for the cross terms with higher modes.
    th = np.arange(168) * 2 * pi / 168
    ray = np.exp(1j * th)
    loc = np.concatenate([c + r * ray for c, r in zip(tr.cent[1:], tr.rad[1:])])
    locr = abs(loc)
    angles = np.angle(loc)
    norm = -np.tile(ray, tr.N) * np.exp(-1j * angles)
    per = np.repeat(2 * pi * tr.rad[1:] / len(ray), len(ray))

    def evals(m, s, b):
        sc = (
            (2 if m else 1.0) ** 0.5 / (np.abs(jv(m, b)) * np.sqrt(1 - (m / b) ** 2))
        )[:, None]
        a = (np.sin if s else np.cos)(m * angles)
        ap = m * (np.cos(m * angles) if s else -np.sin(m * angles))
        B = b[:, None] * locr
        v = sc * jv(m, B)
        d = (m * v / locr - sc * b[:, None] * jv(m + 1, B)) * norm.real * a + v * (
            ap * norm.imag / locr
        )
        return np.concatenate((a * v, d), 1)

    traces = [np.r_[np.ones(len(loc)), np.zeros(len(loc))]]
    for b, m, s in funcs[1:]:
        traces.append(evals(m, s, np.array([b]))[0])
    val, der = np.split(np.array(traces), 2, axis=1)
    Q = np.vstack((der.T * per[:, None], -val.T * per[:, None]))
    maxang = int(cut) + 10
    for m, s in orders(maxang, tr.full):
        iw = tr.wall.index((m, s)) if (m, s) in tr.wall else None
        bet = jnp_zeros(m, 280 if iw is not None else int(limit / pi) + 3)
        if iw is None:
            bet = bet[bet < limit]
        W = np.zeros((len(bet), size))
        if iw is not None:
            W[:, iw] = np.sign(jv(m, bet)) * np.sqrt(1 / (1 - (m / bet) ** 2))
        for row, b in enumerate(bet):
            if b <= cut:
                pos = funcs.index((b, m, s))
                W[row, g:] = tr.gram[pos]
        mask = (bet > cut) & (bet < limit)
        if mask.any():
            b = bet[mask]
            W[mask, g:] = (evals(m, s, b) @ Q) / (b[:, None] ** 2 - tr.b2)
        vals = (W[:, :, None] * W[:, None, :] / (pi * bet[:, None, None] ** 2)).reshape(
            len(bet), -1
        )
        H += (-np.expm1(-np.outer(t, bet**2))) @ vals
        if iw is not None:
            pos = iw * size + iw
            tail = (1 / (2 * pi * m) if m else 1 / (8 * pi)) - vals[:, pos].sum()
            H[:, pos] += tail * (-np.expm1(-3 * bet[-1] ** 2 * t))
    return H.reshape(len(t), size, size), mass


def interpolate(t, H, spacing):
    # Approximate the matrix step in real elapsed time. Preserve its end value.
    # Alternate samples are held out when estimating the interpolation error.
    rates = np.exp(np.arange(-0.35, 24, spacing))
    l = len(rates)
    A = -np.expm1(-np.outer(t, rates))
    B = H.reshape(len(t), -1)
    training = np.arange(1, len(t), 2)
    X = A[:, :-1] - A[:, [-1]]
    R = B - A[:, [-1]] * B[-1]
    V, _, rank, s = lstsq(X[training], R[training], cond=1.0e-9)
    V = np.vstack((V, B[-1] - V.sum(0)))
    test = (A @ V - B)[2::2]
    return rates, V.reshape(l, *H.shape[1:]), np.max(abs(test)), np.max(abs(V))


def generate(file, tr, delta, spacing, degree=4, order=12, limit=110):
    t, H = time_table(
        tr,
        delta,
        degree,
        order,
        last=5.0 if tr.N == 4 else 10.5,
        na=96 if tr.N == 4 else 84,
    )
    B, h = diag(tr)
    s = np.r_[np.ones(tr.N + 1), np.zeros(tr.w - 1), tr.gram[0]]
    uniform = np.max(abs(H[-1, :, : tr.N].sum(1) * h[-1] - s))
    reciprocity = np.max(abs(H - H.swapaxes(1, 2)))
    drift = np.max(abs(H[-1] - H[-3]))
    print(
        (file.stem if file else "custom"),
        "lag samples",
        len(t),
        "steady/recip/drift",
        uniform,
        reciprocity,
        drift,
        flush=True,
    )
    if max(uniform, drift, reciprocity) > 1e-4:
        raise ArithmeticError("Refine lag integration")
    D, mass = pad(tr, t, limit)
    rh = (H + H.swapaxes(1, 2)) / 2
    rate, G, err, mg = interpolate(t, rh, spacing)
    rate, P, errp, mp = interpolate(t, D, spacing)
    print(
        (file.stem if file else "custom"),
        "weights",
        len(rate),
        "errors",
        err,
        errp,
        "maxima",
        mg,
        mp,
        flush=True,
    )
    data = dict(
        rate=rate,
        G=G,
        P=P,
        mass=mass,
        diagnostics=[uniform, reciprocity, drift, err, errp, mg, mp],
        t=t,
    )

    if file is not None:
        np.savez(file, **data)
    return data


spec = {
    "face30": (False, 11, 7, 30, 0.024, 0.31, 4, 14, 165),
    "main": (False, 6, 5, 10, 0.035, 0.34),
    "higher": (False, 8, 6, 13, 0.028, 0.32),
    "parallel": (True, 5, 4, 8, 0.025, 0.33, 3, 12),
}


def table(key, parameters=None, cache=None):
    """Build real-time step responses. Custom cases never use a study cache."""
    double, m, w, cut, *options = spec[key]
    p = case(double) if parameters is None else parameters
    tr = Layers(p, m, w, cut)
    if parameters is None:
        folder = Path(cache) if cache is not None else Path("build/kernels")
        folder.mkdir(parents=True, exist_ok=True)
        file = folder / (key + ".npz")
        if not file.exists():
            from tempfile import TemporaryDirectory

            with TemporaryDirectory(dir=folder) as d:
                tmp = Path(d) / file.name
                generate(tmp, tr, *options)
                tmp.replace(file)
        with np.load(file, allow_pickle=False) as z:
            return tr, dict(z)
    return tr, generate(None, tr, *options)
