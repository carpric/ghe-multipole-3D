"""Recompute independent reference solutions with DOLFINx and the FE circuit."""

import subprocess
import sys
import pandas as pd
from locations import FE, CIRC, DEPTH, ROOT


def run(name, *args):
    subprocess.run(
        [sys.executable, "-m", "verification." + name, *args], check=True, cwd=ROOT
    )


def endpoints():
    rows = []
    for key, pe in [("single", "0"), ("flow", "0.02")]:
        data = pd.read_csv(DEPTH / f"windows_{pe}_base.csv").iloc[-1]
        rows.extend(
            [
                (key, "wall", data.wall_K),
                (key, "Q0", 100 * data.down_all_Wm),
                (key, "Q1", 100 * data.up_all_Wm),
            ]
        )
    d = pd.read_csv(DEPTH / "double_c_0.csv").iloc[-1]
    rows.extend(("parallel", f"Q{j}", d[f"total{j}"]) for j in range(4))
    pd.DataFrame(rows, columns=["case", "col", "fe"]).to_csv(
        CIRC / "reference_endpoints.csv", index=False
    )


def all_cases():
    for group in ["histories", "depth", "refinement"]:
        run("panel", group)
    for steps in [64, 128]:
        for ins in (0, 1):
            run("direct", f"{steps}_{ins}")
    run("double", "b", "c", "local")
    for file in FE.glob("double_*.csv"):
        file.replace(DEPTH / file.name)
    run(
        "circulation",
        "single-coarse",
        "single-fine",
        "single-extra",
        "flow-fine",
        "parallel-coarse",
        "parallel-fine",
        "parallel-extra",
        "both-fine",
    )
    run("faces", "100,0.02,16")
    endpoints()
