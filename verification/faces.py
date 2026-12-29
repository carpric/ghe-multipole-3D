"""Auxiliary FE output for the end rates. Reuses the independent variational forms."""

import numpy as np
import sys
from verification import experiment as fe
from locations import FE
from functools import lru_cache

original = fe.assemble
half_grid = fe.half
refinement = 1


@lru_cache(None)
def section(pe, level):
    # Add the area integral of the temperature in the grout as an observation
    # before the independent transverse reduction. It does not enter the PDE.
    scale, X, depth, sub, rank, extra, size = fe.levels[level]
    if pe >= 0.02:
        X = min(X, size * 0.075 / pe)
    d = fe.transverse(scale, X, pe)
    gg = np.asarray(d["Y"].sum(axis=0)).ravel()
    d["wall"] = np.column_stack([d["wall"], gg])
    small = fe.subspace(d, rank, extra)
    small["wall"], small["area"] = small["wall"].T
    return small


def half(h, n, matched=False):
    grid = half_grid(h, n, matched)
    if refinement == 1:
        return grid
    return np.r_[np.linspace(0.0, grid[1], refinement + 1)[:-1], grid[1:]]


def with_faces(L, pe, level, ratio, ins, profile):
    M, A, b, O, info = original(L, pe, level, ratio, ins, profile)
    d = section(pe, level)
    _, _, depth, n, rank, extra, _ = fe.levels[level]
    z = half(L / 2, n)
    h = z[1]
    # Adjacent active nodes contain only the live modes. Two endpoint nodes
    # include extra functions whose support is confined to the pipe disks.
    top = (len(half(4.0, n)) - 2) * (rank + extra)
    base = top + (rank + extra) + (2 * len(z) - 3) * rank
    area = d["area"][:rank] / h
    for label, start, interior in [
        ("top_W", top, top + rank + extra),
        ("base_W", base, base - rank),
    ]:
        v = np.zeros(len(b))
        v[start : start + rank] = -area
        v[interior : interior + rank] = area
        O[label] = v
    info["grout_spacing_m"] = h
    return M, A, b, O, info


fe.section = section
fe.half = half
fe.assemble = with_faces
if __name__ == "__main__":
    for spec in sys.argv[1:]:
        L, pe, ref = spec.split(",")
        refinement = int(ref)
        df = fe.run(float(L), float(pe), "c", 1.0, False, 1)
        print(df[["return_K", "top_W", "base_W"]].tail(1))
        df.to_csv(FE / f"faces_{L}_{pe}_{ref}.csv", index=False)
