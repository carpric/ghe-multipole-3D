"""DOLFINx reference cases. Run serially, with one process per study."""

import sys
import numpy as np
from locations import FE, DEPTH
from . import experiment as ex


def histories():
    for pe in (0.0, 0.002, 0.005, 0.01, 0.02, 0.05, 0.2, 1.0):
        for L in (50, 75, 100, 150, 200, 300):
            meshes = "abc" if L == 100 and pe in (0, 0.02, 1.0) else "c"
            for level in meshes:
                for insulated in (0, 1):
                    name = FE / f"{L}_{pe:g}_{level}_1_{insulated}_1.csv"
                    ex.run(L, pe, level, ins=bool(insulated)).to_csv(name, index=False)


def depth():
    initial = ex.half

    def finer(length, n, matched=False):
        x = initial(length, n, matched)
        return np.sort(np.r_[x, (x[1:] + x[:-1])[x[1:] <= 0.06400001] / 2])

    for mesh in ("b", "c"):
        ex.run(100, 0.0, mesh, ratio=0.0).to_csv(
            DEPTH / f"grout_off_{mesh}.csv", index=False
        )
    ex.run(100, 0.0, "c", ratio=0.0, ins=True).to_csv(
        DEPTH / "grout_off_c_ins.csv", index=False
    )
    for label, grid in [("base", initial), ("fine", finer)]:
        ex.half = grid
        for pe in (0.0, 0.02):
            profile = {}
            d = ex.run(100, pe, "c", profile=profile)
            profile["legs"].to_csv(DEPTH / f"profile_{pe:g}_{label}.csv", index=False)
            d.to_csv(DEPTH / f"windows_{pe:g}_{label}.csv", index=False)
    ex.half = initial


def refinement():
    for L, pe in [(75, 0.05), (100, 0.05), (150, 0.01)]:
        for end in (0, 1):
            d = ex.run(L, pe, "c", ins=bool(end), refine=2)
            d.to_csv(FE / f"{L}_{pe:g}_c_1_{end}_2.csv", index=False)
    sections = {pe: ex.section(pe, "c") for pe in (0.0, 0.02, 0.05)}

    def restrict(pe, level):
        # Retain the first 86 transverse functions and 12 additional end functions.
        keep = np.r_[0:86, 112:124]
        d = sections[pe]
        reduced = {k: d[k][np.ix_(keep, keep)] for k in ("M", "A", "Y", "Z", "E", "U")}
        reduced.update(
            B=d["B"][keep], wall=d["wall"][keep], triangles=int(d["triangles"])
        )
        return reduced

    ex.section = restrict
    a, b, c, d, _, _, e = ex.levels["c"]
    ex.levels["c"] = a, b, c, d, 86, 12, e
    for L, pe in [(100, 0.0), (100, 0.02), (75, 0.05)]:
        for end in (0, 1):
            d = ex.run(L, pe, "c", ins=bool(end))
            d.to_csv(FE / f"rank_{L}_{pe:g}_{end}.csv", index=False)


if __name__ == "__main__":
    DEPTH.mkdir(parents=True, exist_ok=True)
    {"histories": histories, "depth": depth, "refinement": refinement}[sys.argv[1]]()
