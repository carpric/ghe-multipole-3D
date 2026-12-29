"""Evaluate end-face fluxes and branch heat rates using the same load at the head."""

import numpy as np
import pandas as pd
from locations import DEPTH, FE, RAW, REFERENCE, STEPS
from multipole3d.setups import YEAR
from .histories import nodes
from .season import Season


def compare(fresh):
    fe = pd.read_csv(FE / "faces_100_0.02_16.csv")
    fe = fe.loc[fe.year >= 24]
    rows = []
    for pe in [0, 0.02]:
        file = f"fine_100_{pe:g}_3.csv" if fresh else f"end_rates_{pe:g}.csv"
        hist = pd.read_csv(DEPTH / file)
        y = hist.s.to_numpy() / YEAR
        weights = np.clip(y - 24, 0, np.diff(np.r_[0, y]))
        np.testing.assert_allclose(weights.sum(), 1)
        for face in ["top_W", "base_W"]:
            avg = np.trapezoid(fe[face], fe.year) if pe else np.nan
            rows.append((pe, face, weights @ hist[face], avg))
    pd.DataFrame(rows, columns=["pe", "face", "mean_W", "FE_mean_W"]).to_csv(
        DEPTH / "end_flux.csv", index=False
    )

    folder = RAW if fresh else REFERENCE / "depth"
    rows = []
    for ins in [0, 1]:
        d = pd.read_csv(folder / f"100_0_{ins}_dbl1.csv")
        mixed = nodes(d, "mixed")[1][-1]
        supply = mixed + 4000 / 1254
        ref = pd.read_csv(DEPTH / f"double_c_{ins}.csv").iloc[-1]
        for i, frac in enumerate([0.35, 0.65]):
            drop = supply - nodes(d, f"return{i}")[1][-1]
            rows.append(
                (
                    ins,
                    i,
                    frac,
                    supply,
                    ref.supply,
                    mixed,
                    ref.mixed,
                    drop,
                    frac * 1254 * drop,
                    ref[f"branch{i}"],
                )
            )
    branches = pd.DataFrame(
        rows,
        columns="ins branch fraction supply_K FE_supply_K mixed_K FE_mixed_K drop_K power_W FE_power_W".split(),
    )
    np.testing.assert_allclose(branches.groupby("ins").power_W.sum(), 4000, atol=1e-6)
    branches.to_csv(DEPTH / "branches.csv", index=False)

    closed = nodes(pd.read_csv(folder / "100_0_0_closed1.csv"), "mixed")[1][-1]
    finite = pd.read_csv(STEPS / "100_0_0_1.csv").return_K.iloc[-1]
    fast = [
        nodes(pd.read_csv(folder / f"300_0_{ins}_fast1.csv"), "mixed") for ins in (0, 1)
    ]
    np.testing.assert_allclose(fast[0][0], fast[1][0])
    response = Season(np.r_[0, fast[0][0]], np.r_[0, (fast[1][1] - fast[0][1]) / 40])
    lo, hi = response.window(0, 25).interval(0.10)
    local = []
    for eta in (1, 0):
        with np.load(DEPTH / f"rate{eta}.npz", allow_pickle=False) as d:
            local.append(d["local"][3, 0])
    pd.DataFrame(
        [
            dict(
                closed_faces_K=closed - finite,
                flow_090_lower=lo,
                flow_090_upper=hi,
                down_64mm_Wm=local[0],
                off_64mm_Wm=local[1],
                reduction_percent=100 * (1 - local[1] / local[0]),
            )
        ]
    ).to_csv(DEPTH / "sensitivity.csv", index=False)
