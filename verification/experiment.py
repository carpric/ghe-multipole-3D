"""Finite prism DOLFINx tensor product with PETSc implicit solves. No reference input."""

import sys, time
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu
import pandas as pd
from .forms import axial_solid, transverse, circuit, R, heat, C, ks, cs, cache, comm
from petsc4py import PETSc

DAY = 86400.0
YR = 365 * DAY
levels = {
    "a": (1.06, 230, 175, 1, 60, 8, 18),
    "b": (0.69, 290, 215, 2, 86, 12, 24),
    "c": (0.46, 335, 250, 3, 112, 16, 32),
}


def subspace(d, r, disks):
    # Galerkin reduction in x,y only. Generate responses of the two cross sections
    # to pipe loads at geometric shifts. No 3D snapshots or analytical fields.
    A, E, M, U, Z, Y, B = (d[k] for k in ["A", "E", "M", "U", "Z", "Y", "B"])
    live = M.diagonal() > 0
    dead = ~live
    sub = lambda a: a[live][:, live].tocsc()
    a, m = sub(A), sub(M)
    lift = splu(E[dead][:, dead].tocsc())
    into = E[dead][:, live]
    snapshots = []
    extra = []
    for shift in np.geomspace(1.0e-11, 150, 26):
        active = splu(a + shift * m)
        pad = splu((E + shift * U).tocsc())
        temp = np.zeros_like(B)
        temp[live] = active.solve(B[live])
        temp[dead] = lift.solve(-into @ temp[live])
        caps = pad.solve(B)
        spread = pad.solve(shift * (U @ temp))
        extra.append(
            np.column_stack(
                [
                    caps[dead] + lift.solve(into @ caps[live]),
                    spread[dead] + lift.solve(into @ spread[live]),
                ]
            )
        )
        snapshots.extend([temp[live], caps[live], spread[live]])
        if (a - a.T).nnz:
            snapshots.append(active.solve(B[live], trans="T"))

    def modes(x, w, k):
        mat = np.column_stack(x) * w[:, None]
        mat = mat / np.maximum(np.linalg.norm(mat, axis=0), 1e-30)
        # LAPACK, weighted by the row sums of the thermal mass matrix.
        p, s, _ = np.linalg.svd(mat, full_matrices=False)
        return p[:, :k] / w[:, None]

    weight = np.sqrt(np.array(U.sum(axis=1)).ravel())
    V = np.zeros((len(B), r + disks))
    V[live, :r] = modes(snapshots, weight[live], r)
    V[dead, :r] = lift.solve(-into @ V[live, :r])
    V[dead, r:] = modes(extra, weight[dead], disks)
    pro = lambda X: V.T @ (X @ V)
    return {
        **{k: pro(d[k]) for k in ["A", "E", "M", "U", "Z", "Y"]},
        "B": V.T @ B,
        "wall": V.T @ d["wall"],
        "triangles": d["triangles"],
        "nodes": d["nodes"],
    }


def section(pe, level):
    f, X, depth, sub, rank, extra, s = levels[level]
    if pe >= 0.02:
        X = min(X, s * 0.075 / pe)
    name = cache / f"section_{pe:g}_{level}.npz"
    if not name.exists():
        d = transverse(f, X, pe)
        reduced = subspace(d, rank, extra)
        np.savez(name, **reduced)
    with np.load(name) as z:
        return {k: z[k] for k in z.files}


def half(length, n, matched=False):
    # Grade from a grout end into the solid. Include the local sampling boundaries.
    intervals = np.array(
        [
            0,
            0.002,
            0.007287751536050324,
            0.020,
            0.064,
            0.20,
            0.50,
            1.0,
            2.0,
            4.0,
            8.0,
            16.0,
            32.0,
            64.0,
            120.0,
            200.0,
        ]
    )
    if matched:
        intervals = np.array(
            [
                0.0,
                0.006,
                0.018,
                0.05,
                0.14,
                0.4,
                1.0,
                2.0,
                4.0,
                8.0,
                16.0,
                32.0,
                60.0,
                100.0,
                150.0,
                230.0,
                360.0,
            ]
        )
    limits = np.r_[intervals[intervals < length], length]
    return np.r_[
        0.0,
        np.concatenate(
            [
                np.linspace(a, b, (2 if a < 1.0 else 4) * n + 1)[1:]
                for a, b in zip(limits, limits[1:])
            ]
        ),
    ]


def assemble(length, pe, level, ratio, ins, profile=None):
    matched = level.endswith("m")
    level = level.removesuffix("m")
    d = section(pe, level)
    _, _, base, n, rank, extra, _ = levels[level]
    P = rank + extra
    side = half(length / 2, n, matched)
    z = np.r_[side, length - side[-2::-1]]
    mass, stiff = axial_solid(z)
    F, D, J, head, bend = circuit(z)
    if ins:
        pre = post = 0
    else:
        top = half(4.0, n, matched)
        bottom = half(base, n, matched)
        pre, post = len(top) - 1, len(bottom) - 1
    N = pre + post + len(z)

    def extend(A, shift):
        I = np.arange(A.shape[0])
        T = sp.csr_matrix((np.ones(len(I)), (I + shift, I)), shape=(N, len(I)))
        return T @ A @ T.T

    M = extend(mass, pre)
    K = extend(stiff, pre)
    kron = lambda a, b: sp.kron(a, b, format="csr")
    solidM = kron(M, d["M"])
    solidA = kron(M, d["A"]) + kron(K, d["Z"] + ratio * d["Y"])
    if not ins:
        Mt, Kt = axial_solid(4.0 - top[::-1])
        Mb, Kb = axial_solid(bottom)
        padM = extend(Mt, 0) + extend(Mb, N - len(bottom))
        padK = extend(Kt, 0) + extend(Kb, N - len(bottom))
        solidM += kron(padM, d["U"])
        solidA += kron(padM, d["E"]) + kron(padK, d["U"] * (ks / cs))
    # Continuous P1 in the solid. The extra modes inside the pipe footprints
    # exist only above and below the active section. Prescribed ambient at z=0.
    keep = np.ones((N, P), bool)
    keep[pre + int(not ins) : N - post - int(not ins), rank:] = False
    if not ins:
        keep[0] = False
    keep = keep.ravel()
    cut = lambda a: a[keep][:, keep]
    pick = sp.csr_matrix(
        (np.ones(len(z)), (np.arange(len(z)) + pre, np.arange(len(z)))),
        shape=(N, len(z)),
    )
    Cpl = sp.hstack([kron(pick @ J, -q[:, None]) for q in d["B"].T], format="csr")[keep]
    dyn = sp.block_diag([cut(solidM), heat * F], format="csr")
    op = sp.bmat([[cut(solidA), Cpl], [Cpl.T, F / R + C * D]], format="csr")
    # Supply - return = L*q'/C. DG connections impose this inflow and an ideal bend.
    v = np.zeros(sum(keep))
    b = np.r_[v, length * head, 0 * head]
    w = np.kron(pick @ np.asarray(mass.sum(axis=1)).ravel() / length, d["wall"])[keep]
    obs = {
        "return_K": np.r_[v, 0 * head, head],
        "wall_K": np.r_[w, np.zeros(F.shape[0])],
        "bend_K": np.r_[v, bend, 0 * bend],
    }
    weight = J.T @ np.ones(len(z))
    centroid = (J.T @ z) / weight
    windows = [(length, "all"), (1.0, "1m"), (0.064, "64mm")]
    if profile is not None:
        profile.update(z=z, order=np.argsort(centroid))
        windows.extend(
            [(0.007287751536050324, "7mm"), (0.016, "16mm"), (0.032, "32mm")]
        )
    for span, label in windows:
        # DG1 coefficients of the L2 projection of 1 on [L-span,L].
        # Exact for a linear rate even if the window cuts the last element.
        f = np.clip((length - span - z[:-1]) / np.diff(z), 0.0, 1.0)
        mask = np.empty_like(centroid)
        mask[np.argsort(centroid)] = np.stack(
            [(1 - f) * (1 - 3 * f), (1 - f) * (1 + 3 * f)], axis=1
        ).ravel()
        assert abs(weight @ mask - span) < 1e-8
        for j, leg in enumerate(["down", "up"]):
            t = np.kron(pick @ (J @ mask), -d["B"][:, j])[keep]
            legs = np.zeros((2, len(weight)))
            legs[j] = weight * mask / R
            obs[leg + "_" + label + "_Wm"] = np.r_[t, legs.ravel()] / span
    # Pipe energy conservation (weak test equal to one on both legs).
    ones = np.r_[v, np.ones(F.shape[0])]
    np.testing.assert_allclose(
        ones @ op, length * (obs["down_all_Wm"] + obs["up_all_Wm"]), atol=5e-11
    )
    np.testing.assert_allclose(ones @ b, length)
    print("system", length, pe, level, ratio, ins, len(b), op.nnz, flush=True)
    return (
        dyn,
        op,
        b,
        obs,
        dict(triangles=int(d["triangles"]), axial=N - 1, dimension=len(b)),
    )


def petsc_mat(m):
    m = m.tocsr()
    m.sort_indices()
    return PETSc.Mat().createAIJ(
        m.shape,
        csr=(m.indptr.astype(PETSc.IntType), m.indices.astype(PETSc.IntType), m.data),
        comm=comm,
    )


class Stepper:
    # L-stable two-stage DIRK. One PETSc factorization per step size.
    def __init__(self, M, A, b, h):
        self.alpha = 1 - 1 / np.sqrt(2)
        self.M = M
        self.step = self.alpha * h
        self.forcing = self.step * b
        system = M + self.step * A
        # The sparse direct solver selects its own fill-reducing ordering.
        self.P = petsc_mat(system)
        self.ksp = PETSc.KSP().create(comm)
        self.ksp.setType("preonly")
        self.ksp.setOperators(self.P)
        pc = self.ksp.getPC()
        pc.setType("lu")
        pc.setFactorSolverType("mumps")
        self.ksp.setErrorIfNotConverged(True)
        self.rhs, self.sol = self.P.createVecs()
        self.ksp.setUp()

    def solve(self, x, q):
        self.rhs.array[:] = self.M @ x + q * self.forcing
        self.ksp.solve(self.rhs, self.sol)
        return self.sol.array.copy()

    def advance(self, x, q1, q2):
        stage = self.solve(x, q1)
        return self.solve(x + (stage - x) * ((1 - self.alpha) / self.alpha), q2)

    def close(self):
        for v in [self.rhs, self.sol, self.ksp, self.P]:
            v.destroy()


def run(L, pe, level, ratio=1.0, ins=False, refine=1, profile=None):
    M, A, b, O, info = assemble(L, pe, level, ratio, ins, profile)
    read = np.stack(list(O.values()))
    t = 0
    x = np.zeros(len(b))
    rows = []
    start = time.monotonic()
    for end, N in [
        (DAY, 24),
        (15 * DAY, 28),
        (85 * DAY, 20),
        (YR, 40),
        (5 * YR, 48),
        (25 * YR, 120),
    ]:
        dt = (end - t) / (N * refine)
        step = Stepper(M, A, b, dt)
        for j in range(N * refine):
            x = step.advance(x, 40.0, 40.0)
            t += dt
            row = dict(
                L=L,
                pe=pe,
                level=level,
                axial_fraction=ratio,
                ins=int(ins),
                refine=refine,
                year=t / YR,
                **info,
                **dict(zip(O, read @ x)),
            )
            rows.append(row)
        print(
            "year",
            t / YR,
            "return",
            rows[-1]["return_K"],
            "elapsed",
            round(time.monotonic() - start, 1),
            flush=True,
        )
        step.close()
    df = pd.DataFrame(rows)
    df["supply_K"] = df.return_K + 40 * L / C
    assert np.isfinite(df.return_K).all()
    assert abs(df.iloc[-1].down_all_Wm + df.iloc[-1].up_all_Wm - 40) < 0.0002
    if profile is not None:
        z, ix = profile["z"], profile["order"]
        a, b = x[-2 * len(ix) :].reshape(2, -1)[:, ix].reshape(2, -1, 2).mean(axis=2)
        profile["legs"] = pd.DataFrame(dict(z0=z[:-1], z1=z[1:], down=a, up=b))
    return df


if __name__ == "__main__":
    L, pe, lev, ratio, ins, refine = sys.argv[1:]
    d = run(int(L), float(pe), lev, float(ratio), bool(int(ins)), int(refine))
    d.to_csv(cache / ("_".join(sys.argv[1:]) + ".csv"), index=False)
