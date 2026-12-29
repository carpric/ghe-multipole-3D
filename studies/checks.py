"""Check the saved study outputs only after the predictions have been computed."""

import pandas as pd
import numpy as np
from locations import LAB, CIRC, DEPTH, SEASON, FE, REFERENCE


def check_table(folder, name, expected=None):
    file = folder / (name + ".csv")
    target = expected or REFERENCE / folder.name / file.name
    actual = pd.read_csv(file)
    baseline = pd.read_csv(target)
    # The peak time is undetermined when all differences are at roundoff.
    if "peak_minute" in actual:
        for frame in (baseline, actual):
            frame.loc[frame.max_abs_K < 1e-10, "peak_minute"] = np.nan
    pd.testing.assert_frame_equal(
        actual,
        baseline,
        check_dtype=False,
        check_exact=False,
        atol=2e-7,
        rtol=2e-7,
        obj=name,
    )


def main():
    for name in (
        "seasonal",
        "refinement",
        "intervals",
        "MFLS",
        "metrics",
        "mesh_steps",
        "annual_peaks",
        "grout",
        "grout_crossing",
        "direct",
    ):
        check_table(SEASON, name)
    check_table(FE, "sensitivity", REFERENCE / "seasonal/fe_sensitivity.csv")
    for name in ("arrivals", "front", "solid"):
        check_table(CIRC, name)
    check_table(DEPTH, "end_flux")
    branches = pd.read_csv(DEPTH / "branches.csv")
    np.testing.assert_allclose(
        branches.power_W.iloc[:2], [1587.0093, 2412.9907], rtol=0, atol=0.0001
    )
    local = pd.read_csv(DEPTH / "sensitivity.csv").iloc[0]
    np.testing.assert_allclose(
        [
            local.closed_faces_K,
            local.flow_090_upper,
            local.down_64mm_Wm,
            local.off_64mm_Wm,
        ],
        [0.00837987, 0.66075909, 41.94599029, 34.09111589],
        rtol=0,
        atol=2e-7,
    )
    d = pd.read_csv(SEASON / "seasonal.csv")
    np.testing.assert_array_equal(d.within, d.FE_within)
    print("Seasonal comparisons checked", len(d))
    print("Cases within 0.10 K by year", d.groupby("year").within.sum().to_dict())
    print(
        "Largest RMS difference in return temperature (K)", d.finite_return_rms_K.max()
    )


def experiment():
    check_table(LAB, "comparison")
    print("Beier temperature comparisons checked")
