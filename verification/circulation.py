"""DOLFINx verification in physical coordinates. No multipole or characteristic history input."""

import sys, time
import numpy as np
import pandas as pd
import scipy.sparse as sp

from locations import CIRC, FE
from . import forms, experiment as single, double

CIRC.mkdir(exist_ok=True, parents=True)
orig = forms.circuit


def refine_circuit(z):
    """Nested fluid grid with exact CG1 interpolation of the solid on each subinterval."""
    zz = np.r_[
        0.0,
        np.concatenate(
            [
                np.linspace(a, b, int(np.ceil((b - a) / max_dz)) + 1)[1:]
                for a, b in zip(z, z[1:])
            ]
        ),
    ]
    mass, advection, J, head, bend = orig(zz)
    idx = np.clip(np.searchsorted(z, zz) - 1, 0, len(z) - 2)
    f = (zz - z[idx]) / (z[idx + 1] - z[idx])
    W = sp.csr_matrix(
        (
            np.stack((1 - f, f), 1).ravel(),
            np.stack((idx, idx + 1), 1).ravel(),
            np.arange(len(zz) + 1) * 2,
        ),
        shape=(len(zz), len(z)),
    )
    np.testing.assert_allclose(W @ z, zz, atol=1.0e-12)
    print("DG1", len(zz) - 1, np.max(np.diff(zz)), flush=True)
    return mass, advection, W.T @ J, head, bend


from .experiment import half, section, levels, axial_solid, heat, R, C, ks, cs


def assemble(length, pe, level, ratio, ins):
    matched = level.endswith("m")
    level = level.removesuffix("m")
    d = section(pe, level)
    _, _, base, n, rank, extra, _ = levels[level]
    P = rank + extra
    side = half(length / 2, n, matched)
    z = np.r_[side, length - side[-2::-1]]
    mass, stiff = axial_solid(z)
    F, D, J, head, bend = single.circuit(z)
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
    return dyn, op, b, obs, dict(axial=N - 1, dimension=len(b))


def run(case, level):
    global max_dz
    target = CIRC / f"fe_{case}_{level}.csv"
    coarse = level == "coarse"
    if not coarse:
        max_dz = 0.18 if level == "fine" else 0.075
    single.circuit = double.circuit = orig if coarse else refine_circuit
    branch = case in ("parallel", "both")
    if case == "both":
        from .flow_section import prepare

        prepare()
    else:
        double.cache = single.cache = FE
        double.settings["c"] = (0.52, 320, 240, 98, 28, 4)
    start = time.monotonic()
    if branch:
        M, A, b, obs, meta = double.build("c", False)
        w = np.array([0.35, 0.65])
    else:
        M, A, b, obs, meta = assemble(
            100, 0.02 if case == "flow" else 0.0, "c", 1.0, False
        )
        w = np.ones(1)
        obs["return0"] = obs.pop("return_K")
    print(meta, flush=True)
    state = np.zeros(len(b))
    C = np.stack([obs[f"return{i}"] for i in range(len(w))])
    if case == "both":
        obs_Q = np.stack([obs[f"total{i}"] for i in range(4)])
    t = 0
    rows = []
    day = 86400
    yr = day * 365
    t0 = 1200 if branch else 600
    dt = {"coarse": 2.0, "fine": 0.5, "extra": 0.25}[level]
    # Resolve the first fronts with small time steps and compare the slowly varying response through year 25.
    stages = [(t0, int(t0 / dt))]
    if level == "fine" or case == "flow":
        stages += [
            (2400, (2400 - t0) // 4),
            (3600, 60),
            (6 * 3600, 60),
            (day, 36),
            (7 * day, 36),
            (30 * day, 46),
            (120 * day, 45),
            (yr, 49),
            (5 * yr, 48),
            (25 * yr, 120),
        ]
    for stop, n in stages:
        h = (stop - t) / n
        st = single.Stepper(M, A, b, h)
        for i in range(n):
            state = st.advance(state, 40.0, 40.0)
            R = C @ state
            mixed = w @ R
            rows.append([t + (i + 1) * h, mixed, mixed + 4000 / 1254, *R])
            if case == "both":
                rows[-1].extend(obs_Q @ state)
            if (i + 1) % 400 == 0:
                print(
                    case,
                    level,
                    i + 1,
                    rows[-1][:2],
                    round(time.monotonic() - start, 2),
                    flush=True,
                )
        st.close()
        t = stop
        print(
            case,
            level,
            stop,
            rows[-1][1],
            round(time.monotonic() - start, 2),
            flush=True,
        )
        pd.DataFrame(
            rows,
            columns=[
                "s",
                "mixed",
                "supply",
                *["return" + str(i) for i in range(len(w))],
            ]
            + ([f"Q{j}" for j in range(4)] if case == "both" else []),
        ).to_csv(FE / target.name, index=False)
    (FE / target.name).replace(target)


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        run(*arg.split("-"))
