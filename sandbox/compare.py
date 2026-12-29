"""Pair the Beier predictions with the recorded sensor times."""

import numpy as np
import pandas as pd
from locations import LAB, REFERENCE, FE
from multipole3d.setups import Rig
from .data import record, measured, names


def compare(fresh=False, new_fe=False):
    _, sample, inputs = record()
    flow, power = inputs
    minutes = np.arange(1, len(flow) + 1)
    folder = REFERENCE / "sandbox"
    model = LAB if fresh else folder
    ref = FE if new_fe else folder
    series = {"observed": measured()}
    history = pd.DataFrame(
        dict(minute=minutes, recorded=np.isin(minutes, sample), flow=flow, power=power)
    )
    for key in ("fine", "finer", "mean", "FE"):
        data = pd.read_csv(
            ref / "sleeve_3_2.csv" if key == "FE" else model / f"{key}.csv"
        )
        np.testing.assert_array_equal(data.minute, minutes)
        if key == "fine" and fresh:
            np.testing.assert_allclose(
                data[["flow", "power"]].values.T, inputs, rtol=1e-12
            )
        series[key] = data[names].to_numpy()
    for key, suffix in [
        ("fine", "path"),
        ("mean", "mean"),
        ("observed", "measured"),
        ("FE", "FE"),
    ]:
        for j, name in enumerate(names):
            history[f"{name}_{suffix}"] = series[key][:, j]
    p = Rig()
    history["heater_fraction"] = (
        p.tank * (history.supply_path - 22.211) / (60 * power.cumsum())
    )
    history.to_csv(LAB / "lab_history.csv", index=False)
    summary = dict(
        mean_flow_L_s=flow.mean(),
        first_minute_input_J=60 * power[0],
        first_minute_stored_J=60 * power[0] * history.heater_fraction.iloc[0],
        max_return_change_K=np.max(abs(history.return_path - history.return_mean)),
    )
    for key, rate in [("recorded", flow), ("mean", np.full_like(flow, flow.mean()))]:
        distance = np.r_[0, np.cumsum(60 * rate * 0.001 * p.water / p.C)]
        summary[key + "_transit_s"] = np.interp(
            2 * p.L, distance, 60 * np.arange(len(distance))
        )
    for minute in [1, 60, 3106]:
        summary[f"stored_fraction_{minute}min"] = history.heater_fraction.iloc[
            minute - 1
        ]
    coarse = pd.read_csv(ref / "sleeve_3_1.csv")
    for i, key in enumerate(("supply", "return")):
        summary[key + "_FE_refinement_K"] = np.sqrt(
            np.mean((series["FE"][:, i] - coarse[key].to_numpy()) ** 2)
        )
    pd.DataFrame([summary]).to_csv(LAB / "energy.csv", index=False)
    rows = []
    for a, b in [
        ("fine", "observed"),
        ("FE", "observed"),
        ("fine", "FE"),
        ("fine", "finer"),
    ]:
        diff = series[a] - series[b]
        for label, mask in [
            ("full", minutes > 0),
            ("first10", minutes <= 10),
            ("first60", minutes <= 60),
            ("after24h", minutes > 1440),
        ]:
            for col, sensor in enumerate(names):
                valid = mask & np.isfinite(diff[:, col])
                d = diff[valid, col]
                if d.size:
                    peak = np.abs(d).argmax()
                    rows.append(
                        (
                            a,
                            b,
                            label,
                            sensor,
                            d.size,
                            np.sqrt(np.mean(d**2)),
                            d.mean(),
                            abs(d[peak]),
                            minutes[valid][peak],
                        )
                    )
    table = pd.DataFrame(
        rows,
        columns="calculation reference window sensor n rms_K bias_K max_abs_K peak_minute".split(),
    )
    table.to_csv(LAB / "comparison.csv", index=False)
    print("Measured inlet and outlet RMS differences (K)", *table.rms_K.iloc[:2])
