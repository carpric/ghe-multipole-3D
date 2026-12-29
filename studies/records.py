"""Recompute the seasonal statistics from archived time histories."""

import numpy as np
import pandas as pd
from locations import STEPS, FE, DEPTH, REFERENCE


def unpack(include_model=True, include_fe=True):
    folder = REFERENCE / "seasonal"
    for file, dst, time in [
        ("step_histories", STEPS, "s"),
        ("fe_histories", FE, "year"),
    ]:
        if (not include_model and dst == STEPS) or (not include_fe and dst == FE):
            continue
        with np.load(folder / (file + ".npz"), allow_pickle=False) as fields:
            for label in fields.files:
                path = dst / (label + ".csv")
                table = pd.DataFrame(
                    fields[label], columns=[time, "return_K", "wall_K"]
                )
                if not np.isfinite(table.values).all() or np.any(
                    np.diff(table[time]) <= 0
                ):
                    raise ValueError(f"Invalid history {label}")
                table.to_csv(path, index=False)


def prepare_inputs(fresh=False, new_fe=False):
    """Unpack only the histories that will not be recomputed."""
    from locations import CIRC
    from shutil import copyfile

    unpack(include_model=not fresh, include_fe=not new_fe)

    def copy(source, dest, *patterns):
        for pattern in patterns:
            for file in (REFERENCE / source).glob(pattern):
                copyfile(file, dest / file.name)

    if not new_fe:
        copy("circulation", CIRC, "fe_*.csv", "reference_endpoints.csv")
        copy(
            "depth",
            DEPTH,
            "profile*.csv",
            "windows*.csv",
            "grout_off*.csv",
            "double*.csv",
        )
        copy("depth", FE, "faces*.csv")
    if not fresh:
        copy("circulation", CIRC, "path_*.csv")
        copy("depth", DEPTH, "*.npz", "end_rates*.csv")
