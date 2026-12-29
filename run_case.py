"""Compute a continuous step load for a buried single or parallel U-tube."""

import argparse
from dataclasses import replace
import json
import os
from pathlib import Path

for key in (
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "MKL_NUM_THREADS",
):
    os.environ[key] = "1"

import numpy as np
from locations import OUT
from multipole3d.setups import case
from multipole3d.solver import Model

FIELDS = {
    "length_m": "L",
    "radius_m": "rb",
    "inner_radius_m": "ri",
    "outer_radius_m": "ro",
    "pipe_resistance_mK_W": "R",
    "ground_conductivity_W_mK": "ks",
    "grout_conductivity_W_mK": "kg",
    "ground_capacity_J_m3K": "cs",
    "grout_capacity_J_m3K": "cg",
    "fluid_capacity_J_m3K": "water",
    "fluid_specific_heat_J_kgK": "cp",
    "initial_C": "T0",
}


def parameters(c):
    expected = set(FIELDS) | {
        "cover_m",
        "pipe_centers_m",
        "flow_kg_s",
        "fractions",
        "Pe",
        "heat_W_m",
        "ends",
    }
    if set(c) != expected:
        raise ValueError(f"Check missing or unexpected keys {sorted(set(c)^expected)}")
    for k in expected - {"ends", "fractions", "pipe_centers_m"}:
        if not np.isfinite(c[k]) or (
            k not in {"initial_C", "Pe", "heat_W_m"} and c[k] <= 0
        ):
            raise ValueError(f"Invalid {k}")
    if c["ends"] not in ("finite", "insulated") or not 0 <= c["Pe"] <= 1:
        raise ValueError("Use finite or insulated ends and Pe from zero to one.")
    coords = np.asarray(c["pipe_centers_m"], float)
    if coords.shape not in ((2, 2), (4, 2)) or not np.isfinite(coords).all():
        raise ValueError("Supply two or four [x,y] pipe centers in meters.")
    weights = np.asarray(c["fractions"], float)
    if (
        weights.shape != (len(coords) // 2,)
        or not np.isfinite(weights).all()
        or min(weights) <= 0
        or abs(sum(weights) - 1) > 1e-12
    ):
        raise ValueError("Provide a positive flow fraction per branch, summing to one.")
    centers = tuple(complex(x, y) for x, y in coords)
    p = replace(
        case(len(coords) == 4),
        centres=centers,
        **{field: float(c[key]) for key, field in FIELDS.items()},
    )
    if p.ri >= p.ro or p.L <= 1:
        raise ValueError("Use inner radius < outer radius and active length > 1 m.")
    for i, a in enumerate(centers):
        if abs(a) + p.ro >= p.rb or any(abs(a - b) <= 2 * p.ro for b in centers[:i]):
            raise ValueError("Each pipe must clear the wall and all other pipes.")
    return p


def solve(c):
    p = parameters(c)
    model = Model(
        c["Pe"],
        p.L,
        c["ends"] == "insulated",
        key="parallel" if len(p.centres) == 4 else "main",
        parameters=p,
        flow=c["flow_kg_s"],
        load=c["heat_W_m"],
        cover=c["cover_m"],
        fractions=c["fractions"],
    )
    d = model.run()
    d = d.rename(
        columns={
            "s": "end_s",
            "mixed": "return_rise_K",
            "wall": "wall_rise_K",
            **{f"return{i}": f"branch{i}_rise_K" for i in range(len(c["fractions"]))},
        }
    )
    d.insert(0, "start_s", np.r_[0, d.end_s.to_numpy()[:-1]])
    d["return_C"] = p.T0 + d.return_rise_K
    d["supply_C"] = d.return_C + model.net.jump
    return d


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("case", type=Path)
    cli.add_argument("--out", type=Path)
    args = cli.parse_args()
    dest = args.out or OUT / args.case.stem
    config = json.loads(args.case.read_text())
    d = solve(config)
    dest.mkdir(parents=True, exist_ok=True)
    d.to_csv(dest / "intervals.csv", index=False)
    (dest / "inputs.json").write_text(json.dumps(config, indent=2) + "\n")
    print(
        "Last interval mean return temperature (deg C)", round(d.return_C.iloc[-1], 5)
    )
    print(dest / "intervals.csv")


if __name__ == "__main__":
    main()
