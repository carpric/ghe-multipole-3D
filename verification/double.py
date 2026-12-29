"""Parallel U-tubes sharing one supply and a mixed return. Heat rates are outputs."""

import sys, gc
import numpy as np
import pandas as pd
import scipy.sparse as sp
from .forms import axial_solid, circuit, R, heat, C, ks, cs, cache
from .experiment import Stepper, DAY, YR, subspace
from .sections import section

L = 100.0
span = 50 * (1 - np.cos(np.pi / 184))
fractions = np.array([0.35, 0.65])
# Transverse triangle size factor, half width, padding, section ranks, axial grading.
settings = {
    "b": (0.78, 275, 210, 80, 20, 2),
    "c": (0.52, 320, 240, 98, 28, 4),
    "local": (0.52, 320, 240, 98, 28, 4),
}


def half(stop, u, refine):
    base = np.array(
        [
            0.0,
            span,
            0.016,
            0.032,
            0.064,
            0.128,
            0.256,
            0.5,
            1,
            2,
            4,
            8,
            16,
            32,
            50,
            90,
            150,
        ]
    )
    a = np.r_[base[base < stop], stop]
    counts = [
        u * (2 if i == 0 else 3 if i < 10 else 6) * (2 if i < 4 and refine else 1)
        for i in range(len(a) - 1)
    ]
    return np.r_[
        0,
        np.concatenate(
            [np.linspace(x, y, k + 1)[1:] for x, y, k in zip(a, a[1:], counts)]
        ),
    ]


def build(level, ins):
    scale, width, pad, rank, extra, u = settings[level]
    fname = cache / f"parallel_{scale}.npz"
    if not fname.is_file():
        d = subspace(section(width, scale, False), rank, extra)
        np.savez(fname, **d)
    with np.load(fname) as a:
        d = {k: a[k] for k in a.files}
    e = lambda stop: half(stop, u, level == "local")
    side = e(L / 2)
    z = np.r_[side, L - side[-2::-1]]
    pre = 0 if ins else len(e(4)) - 1
    post = 0 if ins else len(e(pad)) - 1
    nodes = pre + len(z) + post

    def extend(A, offset):
        ix = np.arange(A.shape[0])
        lift = sp.csr_matrix(
            (np.ones(len(ix)), (ix + offset, ix)), shape=(nodes, len(ix))
        )
        return lift @ A @ lift.T

    def kron(a, b):
        return sp.kron(a, b, format="csr")

    mass, stiff = axial_solid(z)
    M = extend(mass, pre)
    K = extend(stiff, pre)
    solid_M = kron(M, d["M"])
    solid_A = kron(M, d["A"]) + kron(K, d["Y"] + d["Z"])
    if not ins:
        mt, kt = axial_solid(4.0 - e(4)[::-1])
        mb, kb = axial_solid(e(pad))
        mx = extend(mt, 0) + extend(mb, pre + len(z) - 1)
        kx = extend(kt, 0) + extend(kb, pre + len(z) - 1)
        solid_M += kron(mx, d["U"])
        solid_A += kron(mx, d["E"]) + kron(kx, ks / cs * d["U"])
    keep = np.ones((nodes, rank + extra), bool)
    keep[pre + int(not ins) : nodes - post - int(not ins), rank:] = False
    if not ins:
        keep[0] = False
    keep = keep.ravel()
    solid_A = solid_A[keep][:, keep]
    solid_M = solid_M[keep][:, keep]
    F, D, J, h, _ = circuit(z)
    F = sp.block_diag([F, F], format="csr")
    # Eliminate the common supply S = sum(f_i R_i) + Q / C.
    enter = np.r_[h, 0 * h]
    leave = np.r_[0 * h, h]
    opened = D + sp.csr_matrix(np.outer(enter, leave))
    head = np.kron(fractions, enter)
    mix = np.kron(fractions, leave)
    drift = C * (
        sp.block_diag([f * opened for f in fractions])
        - sp.csr_matrix(np.outer(head, mix))
    )
    np.testing.assert_allclose(drift @ np.ones(len(head)), 0, atol=1e-9)
    np.testing.assert_allclose(drift.sum(axis=0), 0, atol=1e-9)
    I = sp.eye(nodes, format="csr")[:, pre : pre + len(z)]
    Cpl = sp.hstack([kron(I @ J, -b[:, None]) for b in d["B"].T], format="csr")[keep]
    A = sp.bmat([[solid_A, Cpl], [Cpl.T, F / R + drift]], format="csr")
    M = sp.block_diag([solid_M, heat * F], format="csr")
    n = keep.sum()
    b = np.r_[np.zeros(n), L * head]
    w = J.T @ np.ones(len(z))
    local = (J.T @ z) / w > L - span
    np.testing.assert_allclose(w @ local, span, rtol=1e-9)
    out = {}
    for i in range(2):
        out[f"return{i}"] = np.r_[np.zeros(n), np.kron(np.eye(2)[i], leave)]
    for j in range(4):
        for name, mask in [("last", local / span), ("total", np.ones(len(w)))]:
            grout = -np.kron(I @ (J @ mask), d["B"][:, j])[keep]
            fluid = np.kron(np.eye(4)[j], w * mask / R)
            out[f"{name}{j}"] = np.r_[grout, fluid]
    np.testing.assert_allclose(
        np.r_[np.zeros(n), np.ones(len(head))] @ A,
        sum(out[f"total{i}"] for i in range(4)),
        atol=1e-9,
    )
    print("assembled", level, ins, len(b), A.nnz, flush=True)
    return (
        M,
        A,
        b,
        out,
        dict(triangles=int(d["triangles"]), axial=nodes - 1, dofs=len(b)),
    )


def solve(level, ins):
    M, A, b, obs, info = build(level, ins)
    t = 0
    x = np.zeros(len(b))
    rows = []
    for stop, n in [
        (600, 60),
        (3600, 30),
        (6 * 3600, 24),
        (DAY, 18),
        (7 * DAY, 24),
        (30 * DAY, 23),
        (120 * DAY, 30),
        (YR, 35),
        (5 * YR, 48),
        (25 * YR, 120),
    ]:
        dt = (stop - t) / n
        step = Stepper(M, A, b, dt)
        for i in range(n):
            x = step.advance(x, 40.0, 40.0)
            t += dt
            if i == n - 1 or t in (3 * YR, 6 * YR, 10 * YR, 15 * YR, 20 * YR):
                y = {k: float(v @ x) for k, v in obs.items()}
                mix = sum(f * y[f"return{j}"] for j, f in enumerate(fractions))
                y.update(
                    s=t,
                    mixed=mix,
                    supply=mix + 40 * L / C,
                    level=level,
                    ins=ins,
                    **info,
                )
                for j, f in enumerate(fractions):
                    y[f"branch{j}"] = f * C * (y["supply"] - y[f"return{j}"])
                    y[f"pipe{j}"] = y[f"total{2*j}"] + y[f"total{2*j+1}"]
                assert abs(y["branch0"] + y["branch1"] - 4000) < 1e-8
                rows.append(y)
        print(level, ins, stop / YR, y["supply"], y["branch0"], y["last0"], flush=True)
        step.close()
    assert max(abs(y[f"pipe{j}"] - y[f"branch{j}"]) for j in (0, 1)) < 0.02
    pd.DataFrame(rows).to_csv(cache / f"double_{level}_{int(ins)}.csv", index=False)


if __name__ == "__main__":
    for level in sys.argv[1:]:
        for insulated in [False] if level == "local" else [True, False]:
            if not (cache / f"double_{level}_{int(insulated)}.csv").exists():
                solve(level, insulated)
                gc.collect()
