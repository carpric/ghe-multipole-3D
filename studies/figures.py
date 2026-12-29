"""Numerical figures from computed histories and the laboratory measurements."""

import numpy as np
import pandas as pd

import os
from locations import PLOTS as out, SEASON as F, DEPTH as D, LAB
from multipole3d.setups import SPEEDS

usetex = os.getenv("GHE_TEX") == "1"


def read(folder, name):
    return pd.read_csv(folder / (name + ".csv"))


import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D as Line
from matplotlib.patches import Rectangle
from matplotlib.colors import LinearSegmentedColormap, Normalize


ink = "#162e40"
teal, fire, blue, gold, gray = "#006D68", "#AB411B", "#325D9B", "#A17300", "#627383"
pal = [fire, teal, blue, gold]
plt.rcParams.update(
    {
        "text.usetex": usetex,
        "mathtext.fontset": "cm",
        "font.family": "serif",
        "font.size": 10.5,
        "axes.labelcolor": ink,
        "text.color": ink,
        "axes.edgecolor": ink,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.65,
        "axes.grid": True,
        "axes.grid.axis": "y",
        "grid.color": "#dbe3e7",
        "grid.linewidth": 0.5,
        "axes.axisbelow": True,
        "legend.frameon": False,
        "legend.fontsize": 9.7,
        "legend.handlelength": 1.9,
        "axes.titlesize": 11,
        "xtick.labelsize": 9.6,
        "ytick.labelsize": 9.6,
        "lines.linewidth": 1.4,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "text.latex.preamble": r"\usepackage{lmodern,amsmath}",
    }
)


def panels(titles, h=3.05):
    rows = len(titles) // 2
    f, xx = plt.subplots(rows, 2, figsize=(7.45, h * rows), layout="constrained")
    for i, (a, t) in enumerate(zip(xx.flat, titles)):
        a.set_title(r"(" + chr(97 + i) + ") " + t, loc="left", pad=7)
    return f, *xx.flat


def save(f, name):
    f.savefig(
        out / (name + ".pdf"),
        bbox_inches="tight",
        pad_inches=0.045,
        metadata={"CreationDate": None},
    )
    plt.close(f)


def match(a, x, y, z, c, i=5, marker="o", start=0, ms=4.1):
    a.plot(x, y, c=c)
    a.plot(
        np.asarray(x)[start::i],
        np.asarray(z)[start::i],
        marker,
        ms=ms,
        mfc="white",
        mec=c,
        mew=0.88,
    )


def leg(f, labels, colors, ref="FE", n=0):
    keys = [Line([], [], c=c, label=s) for s, c in zip(labels, colors)]
    if ref:
        keys.append(
            Line([], [], c=ink, ls="", marker="o", ms=4.5, mfc="white", label=ref)
        )
    f.legend(
        handles=keys,
        loc="upper center",
        bbox_to_anchor=(0.5, 0),
        ncol=n or len(keys),
        columnspacing=1.4,
    )


def fmt(a, x, y):
    a.set_xlabel(x)
    a.set_ylabel(y)


def experiment():
    d = read(LAB, "lab_history")
    t = d.minute.to_numpy()
    m = d.rename(columns=lambda k: k.replace("_path", ""))
    obs = d[["supply_measured", "return_measured"]].to_numpy()
    sleeve = d.sleeve_measured.to_numpy()
    f, a, b, c, e = panels(
        [
            "Start of heat injection",
            "Fluid temperatures",
            "Fluid temperature differences",
            "Aluminum sleeve",
        ],
        2.78,
    )
    for j, (col, field) in enumerate(zip(pal, ["supply", "return"])):
        match(a, t[:60], m[field].iloc[:60], obs[:60, j], col, 4)
        match(b, t / 60, m[field], obs[:, j], col, 150)
        c.plot(t / 60, m[field] - obs[:, j], c=col, lw=0.65)
    c.axhline(0, color=ink, lw=0.55)
    match(e, t / 60, m.sleeve, sleeve, blue, 150)
    for ax in [a, b, c, e]:
        fmt(
            ax,
            "Time (min)" if ax == a else "Time (h)",
            r"Calculated $-$ measured (K)" if ax == c else r"Temperature ($^\circ$C)",
        )
    leg(f, ["Inlet", "Outlet", "Sleeve"], pal, "Measurements")
    save(f, "beier")
    f, a, b = panels(["Sand temperature", "Difference from measurements"])
    for i, r in enumerate([305, 505, 715, 915]):
        temp = d[str(r) + "_path"]
        vals = d[str(r) + "_measured"]
        err = temp - vals
        match(a, t / 60, temp, vals, pal[i], 170, start=18 * i)
        b.plot(t / 60, err, c=pal[i], lw=0.72)
    fmt(a, "Time (h)", r"Temperature ($^\circ$C)")
    fmt(b, "Time (h)", r"Calculated $-$ measured (K)")
    b.axhline(0, color=ink, lw=0.55)
    leg(f, [str(r) + " mm" for r in [305, 505, 715, 915]], pal, "Measurements")
    save(f, "sand")


def continuous():
    """Single U-tube, 40 W/m, using the finest FE mesh for each velocity."""
    rows = read(F, "mesh_steps").query("L == 100 and year == 25 and mesh == 'c'")
    # Match the precision of the tabulated temperatures and end effects in the plot only.
    d = rows.sort_values("pe").round(
        {"R": 3, "wall": 3, "D": 5, "FE_R": 3, "FE_wall": 3, "FE_D": 5}
    )
    np.testing.assert_allclose(d.pe, SPEEDS)
    x = np.arange(len(d))
    style = {
        "xtick.labelsize": 10 if usetex else 8.3,
        "ytick.labelsize": 10,
        "xtick.color": ink,
        "ytick.color": ink,
        "text.latex.preamble": r"\usepackage[T1]{fontenc}\usepackage{lmodern,amsmath}",
    }
    with mpl.rc_context(style):
        f, (a, b) = plt.subplots(1, 2, figsize=(7.45, 3.3))
        a.set_title("(a) Temperature rise", loc="left")
        b.set_title("(b) Influence of the ends", loc="left")
        for ax, key, color in [(a, "R", fire), (a, "wall", teal), (b, "D", blue)]:
            match(ax, x, d[key], d["FE_" + key], color, 1, ms=4)
        a.set_ylim(0, 21)
        b.set_yscale("log")
        b.set_ylim(0.004, 2)
        for ax in (a, b):
            ax.set_xticks(x, [f"{v:g}" for v in d.pe])
            ax.set_xlabel(r"Péclet number, $\mathrm{Pe}_b$")
        a.set_ylabel("Temperature rise (K)")
        b.set_ylabel(r"$D_R$ (K)")
        labels = [
            r"Return, $R_{\rm fin}$",
            r"Mean wall, $\overline{T}_{b,\rm fin}$",
            r"Influence of the ends, $D_R$",
        ]
        keys = [Line([], [], c=c, label=s) for s, c in zip(labels, (fire, teal, blue))]
        keys.append(
            Line([], [], c=ink, ls="", marker="o", ms=4, mfc="white", label="FE")
        )
        f.legend(handles=keys, loc="lower center", ncol=4, handlelength=2)
        f.subplots_adjust(
            left=0.09353, right=0.97987, bottom=0.23842, top=0.8947, wspace=0.29893
        )
        f.savefig(out / "constant.pdf", metadata={"CreationDate": None})
        plt.close(f)


def profile():
    f, a, b = panels(
        ["Fluid temperature along each pipe", "Heat transfer near the bend"], 3.3
    )
    data = np.load(D / "fine_100_0_3.npz")
    s = pd.DataFrame(
        dict(
            z0=data["z"],
            z1=data["z"],
            down=data["temperatures"][:, 0],
            up=data["temperatures"][:, 1],
        )
    )
    v = read(D, "profile_0_base")
    for j, y in enumerate(["down", "up"]):
        a.plot((s.z0 + s.z1) / 2, s[y], color=pal[j])
        z = (v.z0 + v.z1) / 2
        ix = np.unique([np.argmin(abs(z - h)) for h in np.linspace(0.1, 99.9, 11)])
        a.plot(z.iloc[ix], v[y].iloc[ix], "o", ms=4, mec=pal[j], mfc="white")
    a.set_xlim(0, 100)
    fmt(a, "Distance from the head (m)", "Temperature rise (K)")
    for pe, col in zip([0, 0.02], [blue, gold]):
        data = np.load(D / f"fine_100_{pe:g}_3.npz")
        p = pd.DataFrame(dict(span_m=data["spans"], down_Wm=data["local"][:, 0])).iloc[
            [0, 1, 2, 3, 7]
        ]
        fe = read(D, f"windows_{pe:g}_base").iloc[-1]
        np.testing.assert_allclose(
            p.span_m, [0.007287751536050324, 0.016, 0.032, 0.064, 1.0]
        )
        vals = [
            fe["down_" + name + "_Wm"] for name in ("7mm", "16mm", "32mm", "64mm", "1m")
        ]
        match(
            b, p.span_m.to_numpy() * 1000, p.down_Wm.to_numpy(), np.array(vals), col, 1
        )
    b.set_xscale("log")
    b.set_xticks(
        [7.28775, 16, 32, 64, 250, 1000], ["7.29", "16", "32", "64", "250", "1000"]
    )
    fmt(b, "Length of averaging interval (mm)", "Downflow heat rate (W/m)")
    leg(f, ["Downflow", "Upflow", r"$\mathrm{Pe}_b=0$", r"$\mathrm{Pe}_b=0.02$"], pal)
    save(f, "depth")


def season():
    d = read(F, "examples").query("L==100")
    f, a, b = panels(["Return fluid temperature", "Influence of the ends"])
    for pe, c in zip([0.0, 0.02], pal):
        x = d[(d.I == 0.6) & (d.pe == pe) & (d.t >= 23)]
        match(a, x.t, x.tm_return, x.fe_return, c, 15)
        match(b, x.t, x.tm_difference, x.fe_difference, c, 15)
    for ax in [a, b]:
        ax.set_xlim(23, 25)
        ax.set_xticks([23, 23.5, 24, 24.5, 25])
    fmt(a, "Time (years)", r"Temperature ($^\circ$C)")
    fmt(b, "Time (years)", r"$D_R$ (K)")
    leg(f, [r"$\mathrm{Pe}_b=" + str(p) + "$" for p in [0, 0.02]], pal)
    save(f, "season")
    f, a, b = panels(
        ["Maximum difference since startup", "Difference during years 18 to 20"]
    )
    y = read(F, "annual_peaks").query("L==100")
    for ax in [a, b]:
        ax.axhline(0.1, ls="--", c=gray, lw=0.95)
    for pe, c in zip([0.0, 0.005, 0.02], pal):
        x = y[(y.I == 0.20) & (y.pe == pe)]
        match(a, x.year, x.tm_peak_K, x.fe_peak_K, c, 3)
        x = d[(d.I == 0.2) & (d.pe == pe) & (d.t >= 17) & (d.t <= 20)]
        match(b, x.t, x.tm_difference, x.fe_difference, c, 21)
    b.set_xticks([17, 18, 19, 20])
    fmt(a, "Design period (years)", r"$E_R$ (K)")
    fmt(b, "Time (years)", r"$D_R$ (K)")
    leg(f, [r"$\mathrm{Pe}_b=" + str(p) + "$" for p in [0, 0.005, 0.02]], pal)
    save(f, "years")


def maps():
    v = read(F, "intervals").rename(
        columns={"analytical_lo": "lo_tm", "analytical_hi": "hi_tm"}
    )
    f, xx = plt.subplots(2, 1, figsize=(7.25, 6.85), layout="constrained")
    norm = Normalize(vmin=0, vmax=100)
    cm = LinearSegmentedColormap.from_list("end", ["#fff4d9", "#98d4c9", "#075a66"])
    for j, year in enumerate([10, 25]):
        a = xx[j]
        data = v[v.year == year]
        lo, hi = [
            100 * data.pivot(index="L", columns="pe", values=k)
            for k in ["lo_tm", "hi_tm"]
        ]
        assert (lo <= 0).all().all() and (hi >= 0).all().all()
        a.imshow((hi - lo) / 2, cmap=cm, norm=norm, aspect="auto")
        for i, k in np.ndindex(lo.shape):
            left, right = lo.iloc[i, k], hi.iloc[i, k]
            msg = (
                r"$-100,\!+100$"
                if right == 100 and left == -100
                else r"$%d,\!+%d$" % (round(left), round(right))
            )
            if np.isclose(right, -left) and right == 100:
                msg = r"$\pm100$"
            a.text(
                k,
                i,
                msg,
                ha="center",
                va="center",
                color="white" if right - left > 141 else ink,
                fontsize=10.5,
            )
        a.grid(False)
        for x in np.arange(0.5, 7.5):
            a.axvline(x, c="white", lw=1.2)
        for y in np.arange(0.5, 5.5):
            a.axhline(y, c="white", lw=1.2)
        # The 20% net-injection example compares the two periods at zero flow
        # and the 25-year limit at a Darcy flux of 3.45 mm/day.
        for pe in [0] if year == 10 else [0, 0.005]:
            row, col = lo.index.get_loc(100), lo.columns.get_loc(pe)
            a.add_patch(
                Rectangle(
                    (col - 0.4835, row - 0.47),
                    0.967,
                    0.94,
                    fill=False,
                    edgecolor=fire,
                    lw=2,
                    zorder=4,
                )
            )
        a.set_xticks(
            range(8), [str(x) if x != int(x) else str(int(x)) for x in lo.columns]
        )
        a.set_yticks(range(6), lo.index)
        a.set_title(
            "(" + ("a" if j == 0 else "b") + ") " + str(year) + " years", loc="left"
        )
        for sp in a.spines.values():
            sp.set_visible(False)
        a.tick_params(length=0)
        fmt(a, r"Groundwater Péclet number, $\mathrm{Pe}_b$", "Active length (m)")
    save(f, "validity")
