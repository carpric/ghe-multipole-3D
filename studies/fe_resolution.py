"""Separate transverse dimension and time-step effects at fixed physical meshes."""

from locations import FE
import numpy as np
import pandas as pd
from .seasons import interval
from .assessment_seasonal import basis

n = 2048


def read(folder, key):
    return pd.read_csv(folder / (key + ".csv"))


def compare():
    out = []
    for param, cases in [
        ("dimension", [(100, 0.0), (100, 0.02), (75, 0.05)]),
        ("step", [(75, 0.05), (100, 0.05), (150, 0.01)]),
    ]:
        for L, p in cases:
            pairs = []
            for ins in [0, 1]:
                key = f"{L}_{p:g}_c_1_{ins}"
                ref = read(FE, key + "_1")
                other = (
                    read(FE, f"rank_{L}_{p:g}_{ins}")
                    if param == "dimension"
                    else read(FE, key + "_2")
                )
                pairs.append((basis(ref), basis(other)))
            (a, b), (c, d) = pairs
            end0, end1 = (c - a)[:, 0], (d - b)[:, 0]
            for t in (10, 15, 20, 25):
                k = n * t + 1
                intervals = np.array([interval(x[:k]) for x in [end0, end1]])
                loads = np.array([[1, 1], [-1, 1]])
                differences = [abs((a - b)[:k, j] @ loads).max() for j in [0, 1]]
                out.append(
                    dict(
                        what=param,
                        L=L,
                        pe=p,
                        year=t,
                        return_K=differences[0],
                        wall_K=differences[1],
                        end_K=abs((end0 - end1)[:k] @ loads).max(),
                        interval_pp=100 * abs(np.diff(intervals, axis=0)).max(),
                    )
                )
    x = pd.DataFrame(out)
    x.to_csv(FE / "sensitivity.csv", index=False)
    print(x.groupby(["what", "L", "pe"]).max().to_string())
