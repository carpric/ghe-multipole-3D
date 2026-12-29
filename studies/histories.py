"""Remove the advected jumps before interpolating interval averages."""

import numpy as np
import pandas as pd
from locations import RAW, STEPS, CIRC
from multipole3d.setups import SPEEDS, LENGTHS, case
from . import seasons, arrival


def history(l, p, ins, tag=""):
    return pd.read_csv(RAW / f"{l}_{p:g}_{int(ins)}_{tag}1.csv")


def nodes(d, field, steps=None):
    right = d.s.to_numpy()
    left = np.r_[0.0, right[:-1]]
    x = (left + right) / 2
    y = d[field].to_numpy().copy()
    z = np.r_[x, right[-1]]
    add = np.zeros_like(z)
    for t, a in (steps or {}).items():
        y -= a * np.clip((right - t) / (right - left), 0.0, 1.0)
        add[z >= t - 1.0e-6] += a
    return (
        z,
        np.r_[y, y[-1] + (y[-1] - y[-2]) * (z[-1] - x[-1]) / (x[-1] - x[-2])] + add,
    )


def frames(ref):
    for l in LENGTHS:
        for p in SPEEDS:
            for ins in (0, 1):
                for tag in ["r"] if ref == 2 else ["", "ax"]:
                    if tag == "r" and not (RAW / f"{l}_{p:g}_{ins}_r1.csv").exists():
                        continue
                    d = history(l, p, ins, tag)
                    H = 1254
                    w = np.arange(1, 55)
                    a = 40 * l / H * np.exp(-2 * l * w / (case().R * H))
                    x, y = nodes(d, "mixed", dict(zip(2 * l * w * case().C / H, a)))
                    name = (
                        ("ins_" if ins else "") + f"off_{l}_{p:g}_1"
                        if tag == "ax"
                        else seasons.stem(l, p, ins, ref)
                    )
                    pd.DataFrame(
                        dict(s=x, return_K=y, wall_K=nodes(d, "wall")[1])
                    ).to_csv(STEPS / (name + ".csv"), index=False)


def circ():
    for name in arrival.cases:
        w, delay, a = arrival.setup(name)
        p = 0.02 if name in ("flow", "both") else 0.0
        d = history(100, p, 0, "circdb" if len(w) > 1 else "circ")
        ts, wall = nodes(d, "wall")
        q = pd.DataFrame(dict(s=ts, wall=wall))
        cols = [f"return{j}" for j in range(len(w))]
        for col in cols:
            q[col] = nodes(d, col, arrival.jumps(name, col, 13000))[1]
        q["mixed"] = q[cols].values @ w
        q["supply"] = q.mixed + 4000 / 1254
        for j in range(len(w) * 2):
            q[f"Q{j}"] = nodes(d, f"q{j}_mean")[1] * 100
        q.to_csv(CIRC / f"path_{name}_fine.csv", index=False)
