"""Compare the path solutions with the independently integrated finite-element histories."""

import numpy as np
import pandas as pd
from locations import SEASON as dst, STEPS, DEPTH
from .seasons import (
    YEAR,
    times,
    Season,
    unit,
    pathbasis,
    Ivals,
    ends,
    LENGTHS,
    SPEEDS,
    temperatures,
    read_fe,
    freq,
    target,
)

f0 = times / YEAR


def save(a, tag):
    a.to_csv(dst / (tag + ".csv"), index=False, float_format="%.12g")


def step(L, p, ins, level):
    a = read_fe(L, p, ins, level)
    assert a.year.max() >= 25.0 - 1.0e-9
    return a


def basis(a):
    both = []
    for k in ["return_K", "wall_K"]:
        d = a.assign(return_K=a[k])
        x = temperatures(d, 0, 2048)
        both.append(np.stack([x, temperatures(d, 1, 2048) - x], axis=1))
    return np.stack(both, axis=1)


def extra(L, p, mode, ins):
    fn = STEPS / f"{'ins_' if ins else ''}{mode}_{L}_{p:g}_1.csv"
    a = pd.read_csv(fn)
    x = np.r_[0, a.s]
    x[-1] = 25 * YEAR
    return x, np.vstack([np.zeros(2), a[["return_K", "wall_K"]].values / 40])


def grout_crossing():
    """Compare the four end-effect histories at 20% net injection, L=100 m, Pe=0."""
    annual = pd.read_csv(dst / "annual.csv").query("L == 100 and pe == 0 and I == 0.2")
    table = annual.sort_values("year")[["year", "peak_K", "FE_peak_K"]].copy()
    np.testing.assert_array_equal(table.year, np.arange(1, 26))
    t, finite = extra(100, 0, "off", False)
    u, insulated = extra(100, 0, "off", True)
    np.testing.assert_allclose(t, u)
    response = Season(t, insulated[:, 0] - finite[:, 0])
    table["off_K"] = [
        abs(response.window(y - 1, y).maximum(0.2)[0]) for y in table.year
    ]
    fe = [pd.read_csv(DEPTH / f"grout_off_c{suffix}.csv") for suffix in ("", "_ins")]
    diff = temperatures(fe[1], 0.2, freq) - temperatures(fe[0], 0.2, freq)
    table["FE_off_K"] = [
        abs(diff[(y - 1) * freq : y * freq + 1]).max() for y in table.year
    ]
    for name in ("peak_K", "FE_peak_K", "off_K", "FE_off_K"):
        table[name] = table[name].cummax()
        first = table.loc[table[name] > target, "year"].min()
        assert first == (20 if "off" in name else 19), (name, first)
    save(table, "grout_crossing")
    print(
        "Both solutions first exceed 0.10 K in year 19 with axial grout conduction and year 20 without."
    )


def sens():
    rows = []
    for L in LENGTHS:
        for p in SPEEDS:
            x, a = extra(L, p, "off", False)
            u, b = extra(L, p, "off", True)
            np.testing.assert_allclose(x, u)
            q = Season(x, b[:, 0] - a[:, 0])
            w = q.window(0, 25)
            t, g = unit(L, p, False)
            np.testing.assert_allclose(t, x)
            rise = 40 * (a[-1, 0] - g[-1, 0])
            for i in Ivals:
                rows.append(
                    dict(
                        L=L,
                        pe=p,
                        I=i,
                        return_change_K=rise,
                        percent=100 * rise / (40 * g[-1, 0]),
                        peak_off=abs(w.maximum(i)[0]),
                    )
                )
    a = pd.DataFrame(rows).merge(
        pd.read_csv(dst / "seasonal.csv").query("year==25")[["L", "pe", "I", "peak_K"]],
        on=["L", "pe", "I"],
    )
    assert len(a) == 336
    print("percent", a.percent.min(), a.percent.max())
    print(a[(a.peak_off > 0.1) != (a.peak_K > 0.1)].to_string(index=False))
    save(a, "grout")


def full():
    rows, base, examples, ctrl = [], [], [], []
    v = pd.read_csv(dst / "seasonal.csv").query("year==25").set_index(["L", "pe", "I"])
    a1 = pd.read_csv(dst / "line_screen.csv").query("year==25").set_index(["L", "pe"])
    for L in LENGTHS:
        for p in SPEEDS:
            x, g = unit(L, p, False)
            x1, g1 = unit(L, p, True)
            np.testing.assert_allclose(x, x1)
            q = pathbasis(x, g, L)
            dg = pathbasis(x, g1, L) - q
            for lev in ["a", "b", "c"] if L == 100 and p in [0, 0.02, 1.0] else ["c"]:
                fe = step(L, p, 0, lev)
                ins = step(L, p, 1, lev)
                r = basis(fe)
                dr = basis(ins) - r
                for yr in ends:
                    m, w = [np.interp(yr * YEAR, x, 40 * z) for z in g.T]
                    e = np.interp(yr * YEAR, x, 40 * (g1 - g)[:, 0])
                    fr, fw = [
                        np.interp(yr, fe.year, fe[k]) for k in ["return_K", "wall_K"]
                    ]
                    ef = np.interp(yr, ins.year, ins.return_K) - fr
                    base.append(
                        dict(
                            L=L,
                            pe=p,
                            mesh=lev,
                            year=yr,
                            R=m,
                            wall=w,
                            D=e,
                            FE_R=fr,
                            FE_wall=fw,
                            FE_D=ef,
                            dR=m - fr,
                            dwall=w - fw,
                            dD=e - ef,
                        )
                    )
                for i in list(Ivals) + (
                    [0.20]
                    if lev == "c" and L == 100 and p in (0, 0.002, 0.005, 0.02)
                    else []
                ):
                    u = np.array([1, i])
                    rS = q @ u
                    dS = dg @ u
                    rF = r @ u
                    dF = dr @ u
                    if lev == "c" and (
                        i == 0.2 or (L == 100 and i == 0.6 and p in (0, 0.02))
                    ):
                        examples.append(
                            pd.DataFrame(
                                dict(
                                    L=L,
                                    pe=p,
                                    I=i,
                                    t=f0,
                                    tm_return=12 + rS[:, 0],
                                    fe_return=12 + rF[:, 0],
                                    tm_difference=dS[:, 0],
                                    fe_difference=dF[:, 0],
                                )
                            ).iloc[::16]
                        )
                    if i == 0.2:
                        continue
                    peak = v.loc[(L, p, i), "peak_K"]
                    uerr = abs(rS - rF)
                    amp = 7 * np.pi * np.sin(2 * np.pi * f0)
                    supply = 12 + rS[:, 0] + L * (-amp + i * abs(amp)) / 1254.0
                    rows.append(
                        dict(
                            L=L,
                            pe=p,
                            I=i,
                            mesh=lev,
                            dR=max(uerr[:, 0]),
                            dwall=max(uerr[:, 1]),
                            dD=max(abs((dS - dF)[:, 0])),
                            dE=peak - max(abs(dF[:, 0])),
                            maxT=12 + rS[:, 0].max(),
                            FEmaxT=12 + rF[:, 0].max(),
                            time=f0[uerr[:, 0].argmax()],
                            minS=supply.min(),
                        )
                    )
                    if i == 0.6 and lev == "c":
                        ctrl.append(
                            dict(
                                L=L,
                                pe=p,
                                line=a1.loc[(L, p), "line_60"],
                                wall=max(abs(dS[:, 1])),
                                FEwall=max(abs(dF[:, 1])),
                                series=peak,
                                FE=max(abs(dF[:, 0])),
                            )
                        )
    a, b, d = pd.DataFrame(rows), pd.DataFrame(base), pd.DataFrame(ctrl)
    for lev in "abc*":
        key = "c" if lev == "*" else lev
        select = lambda u: u[
            (u.mesh == key)
            & (True if lev == "*" else ((u.L == 100) & u.pe.isin([0, 0.02, 1.0])))
        ]
        print(
            lev,
            1000 * select(b)[["dR", "dwall", "dD"]].abs().max().values,
            1000 * select(a)[["dR", "dwall", "dD", "dE"]].abs().max().values,
        )
    main = a[a.mesh == "c"]
    print("min<0", (main.minS < 0).sum(), main.loc[main.dR.idxmax()].to_dict())
    print(main.query("L==100 and pe in (0,.02) and I==.6").to_string(index=False))
    print(d[(d.line > 0.1) != (d.series > 0.1)])
    save(d, "MFLS")
    save(b, "mesh_steps")
    save(a, "metrics")
    save(pd.concat(examples), "examples")
    t = pd.read_csv(dst / "annual.csv")
    for col, l in [("tm_peak_K", "peak_K"), ("fe_peak_K", "FE_peak_K")]:
        t[col] = t.groupby(["L", "pe", "I"])[l].cummax()
    save(t, "annual_peaks")
