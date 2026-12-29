"""Transient heater and U-tube experiment, driven by the measured power and flow only."""

import sys
from functools import lru_cache
import numpy as np
from scipy import sparse as sp
from scipy.linalg import eigh, lu_factor, lu_solve
from scipy.sparse.linalg import splu
import pandas as pd
from .sections import section
from .forms import axial_solid, circuit, cache

from locations import BOOK

L = 18.32
cw = 33293 / 0.008
resist = np.log(0.0167 / 0.013665) / (2 * np.pi * 0.36346)
T0 = 22.068
ports = ["supply", "return", "sleeve", "305", "505", "715", "915"]


def forcing():
    import xlrd

    sheet = xlrd.open_workbook(str(BOOK), on_demand=True).sheet_by_name("TRT degC")
    t = np.array(sheet.col_values(0)[1:])
    assert t[0] == 1 and t[-1] == 3106 and np.all(np.diff(t) > 0)
    return [np.interp(np.arange(1, 3107), t, sheet.col_values(j)[1:]) for j in [4, 5]]


def project(width, scale, r, sleeve_mesh):
    M, A, G, B, probes, tri = section(width, scale, True, sleeve_mesh)
    w = np.sqrt(M @ np.ones(M.shape[0]))
    col = []
    for term in [0.0, (3 * np.pi / L) ** 2, (15 * np.pi / L) ** 2]:
        for s in np.geomspace(3e-8, 3, 20):
            col.append(splu(A + s * M + term * G).solve(B))
    U = w[:, None] * np.column_stack(col)
    # Include the constant test field exactly to track the stored energy.
    c = w / np.linalg.norm(w)
    U -= np.outer(c, c @ U)
    V = np.linalg.svd(U / np.linalg.norm(U, axis=0), full_matrices=False)[0]
    V = np.column_stack([c, V[:, : r - 1]]) / w[:, None]
    print("reduction", tri, r, "dimension", len(w), flush=True)
    return [V.T @ (q @ V) for q in (M, A, G)] + [V.T @ B, probes @ V, (w * w) @ V]


def test(side, level, sleeve_mesh):
    n, scale, r, h = [
        (25, 1.45, 24, 5),
        (46, 0.95, 36, 2),
        (72, 0.68, 47, 1),
        (96, 0.50, 62, 1),
    ][level]
    M, A, G, B, sensors, heat = project(side, scale, r, sleeve_mesh)
    z = np.linspace(0, L, n + 1)
    mass, stiff = axial_solid(z)
    F, D, J, head, bend = circuit(z)
    # Diagonalize the DOLFINx axial solid matrices, retaining every axial mode.
    lam, Z = eigh(stiff.toarray(), mass.toarray())
    shape = np.stack([np.interp([0.91, 6.41, 11.91, 17.41], z, v) for v in Z.T]).mean(
        axis=1
    )
    mode = [eigh(A + l * G, M) for l in lam]
    ev = np.array([k for k, P in mode])
    P = np.stack([P for k, P in mode])
    assert ev.min() > 0
    draw = np.einsum("pn,knr,k->pkr", sensors, P, shape).reshape(5, -1)
    energy = np.einsum("n,knr,k->kr", heat, P, Z.T @ mass.sum(axis=1).A1)
    gamma = 1 - 1 / np.sqrt(2)
    d = gamma * h
    decay = 1 / (1 + d * ev)
    U = np.stack([p.T @ B for p in P])
    Q = Z.T @ J
    Lmat = np.einsum("kri,kj->krij", U, Q).reshape((n + 1) * r, -1)
    # Close the circulation path through a mixed heater rather than an imposed inlet.
    N = len(head)
    mass_f = sp.block_diag(
        [cw * np.pi * 0.013665**2 * F, sp.csr_matrix([[33293.0]])], format="csr"
    )
    transport = np.zeros((2 * N + 1, 2 * N + 1))
    transport[:-1, :-1] = D.toarray()
    transport[:N, N : 2 * N] += np.outer(head, head)
    transport[:N, -1] = -head
    transport[-1, N : 2 * N] = -head
    transport[-1, -1] = 1
    assert (
        np.max(abs(transport.sum(axis=0))) < 1e-10
        and np.max(abs(transport.sum(axis=1))) < 1e-10
    )
    Lmat = np.pad(Lmat, ((0, 0), (0, 1)))
    H = mass_f.toarray() - d * d * (Lmat.T @ (decay.reshape(-1, 1) * Lmat))
    H[:-1, :-1] += d * F.toarray() / resist

    @lru_cache(64)
    def prepare(flow):
        return lu_factor(H + (flow * 0.001 * cw * d) * transport, check_finite=False)

    X = np.zeros((n + 1, r))
    F0 = np.zeros(2 * N + 1)
    centroid = (J.T @ z) / (J.T @ np.ones(n + 1))
    locations = np.zeros(N)
    locations[np.argsort(centroid)] = np.column_stack((z[:-1], z[1:])).ravel()
    for j, along in enumerate([locations, 2 * L - locations]):
        F0[N * j : N * (j + 1)] = 22.211 - T0 + (21.978 - 22.211) * along / (2 * L)
    F0[-1] = 22.211 - T0
    capacity = mass_f.sum(axis=0).A1
    initial = capacity @ F0
    rows = []
    injected = 0

    def stage(x, y):
        tmp = decay * x
        rhs = mass_f @ y
        rhs[:-1] += d * (np.einsum("kri,kr->ik", U, tmp) @ Q).ravel()
        rhs[-1] += d * power
        ynew = lu_solve(lu, rhs, check_finite=False)
        load = Q @ ynew[:-1].reshape(2, N).T
        xnew = tmp + d * decay * np.einsum("kri,ki->kr", U, load)
        return xnew, ynew

    print("integrating", side, n, h, flush=True)
    for minute, (flow, power) in enumerate(zip(*forcing()), start=1):
        lu = prepare(flow)
        for j in range(60 // h):
            x1, y1 = stage(X, F0)
            X, F0 = stage(
                X + ((1 - gamma) / gamma) * (x1 - X),
                F0 + ((1 - gamma) / gamma) * (y1 - F0),
            )
        injected += 60 * power
        error = (np.sum(energy * X) + capacity @ F0 - initial - injected) / injected
        row = [
            minute,
            *(T0 + np.r_[F0[-1], head @ F0[N : 2 * N], draw @ X.ravel()]),
            error,
        ]
        if minute in (1, 60, 1440, 3106):
            print("minute", row, flush=True)
        rows.append(row)
    out = pd.DataFrame(rows, columns=["minute", *ports, "relative_energy_residual"])
    assert (
        np.isfinite(out.values).all()
        and out.relative_energy_residual.abs().max() < 1e-6
    )
    key = "sleeve" if sleeve_mesh else "box"
    out.to_csv(cache / f"{key}_{side:g}_{level}.csv", index=False)


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        if arg == "--coarse":
            continue
        side, l = arg.split(",")
        test(float(side), int(l), "--coarse" not in sys.argv)
