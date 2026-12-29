"""Independent forcing and spatial/time resolution checks."""

import sys
from locations import FE

import pandas as pd
import numpy as np
from .seasons import cache, out, unit, pathbasis, freq, Ivals


def direct():
    with np.load(cache / "direct_comparison.npz") as z:
        u = z["series"] @ np.array([1, 0.2])
        y = z["FE"] @ np.array([1, 0.2])
        t = z["t"]
    records = []
    for N in (64, 128):
        sel = slice(None, None, freq // N)
        d = []
        for i in range(2):
            a = pd.read_csv(FE / f"direct_{N}_{i}.csv")
            np.testing.assert_allclose(a.year, t[sel])
            d.append(a[["return_K", "wall_K"]].values)
        f = np.array(d)
        view = {"year": t[sel]}
        for name, x in [
            ("multipoles", u[:, sel]),
            ("FE_step", y[:, sel]),
            ("FE_direct", f),
        ]:
            for field, v in [
                ("return", x[0, :, 0]),
                ("wall", x[0, :, 1]),
                ("ends", x[1, :, 0] - x[0, :, 0]),
            ]:
                view[name + "_" + field] = v
        a = pd.DataFrame(view)
        a.to_csv(out / f"direct_{N}.csv", index=False, float_format="%.12g")
        for method in ("multipoles", "FE_step"):
            for field in ("return", "wall", "ends"):
                err = a[f"{method}_{field}"] - a[f"FE_direct_{field}"]
                records.append(
                    dict(
                        N=N,
                        method=method,
                        field=field,
                        rms=np.mean(err**2) ** 0.5,
                        max_abs=abs(err).max(),
                        t_abs=a.year[abs(err).idxmax()],
                    )
                )
        print(
            N,
            "crossing",
            a[a.FE_direct_ends.abs() > 0.1].year.min(),
            a.FE_direct_ends.abs().max(),
        )
    print(pd.DataFrame(records).to_string(index=False))
    pd.DataFrame(records).to_csv(out / "direct.csv", index=False)


def refine():
    r = pd.read_csv(out / "refined_intervals.csv")
    m = pd.read_csv(out / "intervals.csv")
    records = []
    for L, pe in r[["L", "pe"]].drop_duplicates().values:
        L = int(L)
        b = []
        for ref in (1, 2):
            b.append(np.array([pathbasis(*unit(L, pe, j, ref), L) for j in [0, 1]]))
        d = b[1] - b[0]
        f = r[(r.L == L) & (r.pe == pe)]
        g = m[(m.L == L) & (m.pe == pe)]
        for i in Ivals:
            err = d @ np.array([1.0, i])
            records.append(
                dict(
                    L=L,
                    pe=pe,
                    I=i,
                    refinement_return_K=abs(err[0, :, 0]).max(),
                    refinement_wall_K=abs(err[0, :, 1]).max(),
                    refinement_end_K=abs(err[1, :, 0] - err[0, :, 0]).max(),
                    max_limit_change_pp=100
                    * abs(
                        f[["analytical_lo", "analytical_hi"]].values
                        - g[["analytical_lo", "analytical_hi"]].values
                    ).max(),
                )
            )
    a = pd.DataFrame(records)
    assert len(a) == 84
    print(a.max())
    a.to_csv(out / "refinement.csv", index=False)


if __name__ == "__main__":
    for k in sys.argv[1:]:
        {"direct": direct, "refine": refine}[k]()
