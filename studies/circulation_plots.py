"""Return temperatures during the first circulation and continuous injection."""

import numpy as np
import pandas as pd
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import os
from locations import CIRC, PLOTS as dest
from .arrival import setup, trace, jumps, read, cases, yr

usetex = os.getenv("GHE_TEX") == "1"

navy, teal, orange, blue, gray = "#162e40", "#006D68", "#AB411B", "#325D9B", "#728894"
mpl.rcParams.update(
    {
        "text.usetex": usetex,
        "mathtext.fontset": "cm",
        "text.latex.preamble": r"\usepackage{lmodern,amsmath}",
        "font.family": "serif",
        "font.size": 10.5,
        "axes.labelcolor": navy,
        "text.color": navy,
        "axes.edgecolor": navy,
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
        "axes.titlesize": 11,
        "xtick.labelsize": 9.6,
        "ytick.labelsize": 9.6,
    }
)


def save(fig, name):
    fig.savefig(
        dest / (name + ".pdf"),
        bbox_inches="tight",
        pad_inches=0.055,
        metadata={"CreationDate": None, "ModDate": None},
    )
    plt.close(fig)


def label_percent(s):
    return s.replace("%", r"\%") if usetex else s


def arrival():
    fig = plt.figure(figsize=(7.48, 5.45))
    top = fig.add_gridspec(
        1, 2, left=0.085, right=0.986, top=0.93, bottom=0.566, wspace=0.225
    )
    bot = fig.add_gridspec(
        1, 3, left=0.085, right=0.986, top=0.365, bottom=0.11, wspace=0.345
    )
    for i, (c, cut, name) in enumerate(
        [
            ("single", 600, "(a) Single U-tube"),
            ("parallel", 1200, "(b) Parallel U-tubes"),
        ]
    ):
        ax = fig.add_subplot(top[0, i])
        ax.set_title(name, loc="left")
        p = read("path", c, "fine")
        ref = read("fe", c, "extra")
        ax.set_xlim(0, cut)
        ax.set_xticks(np.arange(0, cut + 1, cut / 4))
        ax.set_xlabel("Time (s)")
        if i == 0:
            ax.set_ylabel("Temperature rise (K)")
        for delay in setup(c)[1]:
            ax.axvline(delay, color=gray, lw=0.6, ls=":")
        series = [("mixed", navy, "Return" if not i else "Mixed")]
        if i:
            series += [("return1", teal, "65%"), ("return0", orange, "35%")]
        for col, color, label in series:
            prev = None
            t0 = 0
            for t1 in sorted(jumps(c, col, cut)) + [cut]:
                u = np.linspace(t0, t1, 500)
                y = trace(p, c, col, u, True)
                y[-1] = trace(p, c, col, t1, True, -1)
                if t0:
                    ax.plot([t0] * 2, [prev, y[0]], lw=1.3, color=color)
                ax.plot(
                    u,
                    y,
                    lw=1.4,
                    color=color,
                    label=label_percent(label) if t0 == 0 else None,
                )
                prev = y[-1]
                t0 = t1
            ix = np.arange(0, len(ref), int(cut / 0.25 / 18))
            ax.plot(
                ref.s.iloc[ix],
                ref[col].iloc[ix],
                ls="none",
                marker="o",
                ms=3.3,
                mec=color,
                mew=0.75,
                mfc="white",
            )
        if i:
            ax.legend(
                loc="upper left",
                borderaxespad=0.16,
                handlelength=1.55,
                labelspacing=0.22,
            )
        else:
            ax.legend(
                handles=[
                    Line2D([], [], color=navy, lw=1.45, label="Multipoles"),
                    Line2D(
                        [],
                        [],
                        color=navy,
                        marker="o",
                        ls="none",
                        ms=3.8,
                        mfc="white",
                        label="FE",
                    ),
                ],
                loc="upper left",
                borderaxespad=0.16,
                handlelength=1.6,
            )
        ax.set_ylim(-0.04, 1.46 if i else 1.29)
    for n, (c, i, title) in enumerate(
        [
            ("single", 0, "(c) Single U-tube"),
            ("parallel", 1, r"(d) 65% branch"),
            ("parallel", 0, r"(e) 35% branch"),
        ]
    ):
        ax = fig.add_subplot(bot[0, n])
        col = f"return{i}"
        D = setup(c)[1][i]
        ax.set_title(label_percent(title), loc="left", size=10.5)
        p = read("path", c, "fine")
        a = np.linspace(-16, 0, 320)
        b = -a[::-1]
        vals = np.r_[trace(p, c, col, D + a, True, -1), trace(p, c, col, D + b, True)]
        ax.axvline(0, color=gray, lw=0.6, ls=":")
        for label, color, ls, dt in [
            ("coarse", gray, (0, (1.5, 1.15)), "2"),
            ("fine", orange, (0, (4, 1.6)), "0.5"),
            ("extra", teal, "-", "0.25"),
        ]:
            q = read("fe", c, label)
            k = abs(q.s - D) < 20
            ax.plot(
                q.s[k] - D, q[col][k], color=color, ls=ls, lw=1.1, label=f"FE, {dt} s"
            )
        ax.plot(np.r_[a, b], vals, color=navy, lw=1.4, label="Multipoles")
        ax.set_xticks([-15, -5, 5, 15])
        ax.set_xlim(-15, 15)
        ax.yaxis.set_major_locator(MaxNLocator(5))
        if n == 0:
            ax.set_ylabel("Temperature rise (K)")
    fig.text(
        0.54, 0.025, r"Time relative to the first arrival, $t-d_b$ (s)", ha="center"
    )
    lines, labels = ax.get_legend_handles_labels()
    fig.legend(
        lines[::-1],
        labels[::-1],
        ncol=4,
        loc="center",
        bbox_to_anchor=(0.53, 0.454),
        columnspacing=1.65,
    )
    save(fig, "circulation")


def longterm():
    fig, axes = plt.subplots(1, 2, figsize=(7.45, 3.25))
    fig.subplots_adjust(left=0.073, right=0.983, bottom=0.172, top=0.73, wspace=0.258)
    a, b = axes
    hist = pd.read_csv(CIRC / "history.csv")
    for ax, sz in zip(axes, ["(a)  Return temperature", "(b)  Multipoles minus FE"]):
        ax.set_title(sz, loc="left", size=11, color=navy)
        ax.grid(axis="y", color="#d0dce1", lw=0.4)
        ax.set_axisbelow(True)
        ax.set_xscale("log")
        ax.set_xlim(0.00245, 28)
        ax.set_xticks(
            [1 / 365, 30 / 365, 1, 5, 25], ["1 d", "30 d", "1 y", "5 y", "25 y"]
        )
        ax.set_xlabel("Time after the start of heat injection")
        ax.minorticks_off()
    b.axhline(0, lw=0.55, color=gray)
    a.set_ylabel("Temperature rise (K)")
    b.set_ylabel("Difference (mK)")
    laws = []
    for n, c in enumerate(cases):
        y = hist[(hist.case == c) & (hist.col == "mixed")]
        if y.empty:
            continue
        color = [navy, blue, orange, teal][n]
        ls = "-" if n % 2 == 0 else (0, (4, 1.7))
        a.plot(y.s / yr, y.path, color=color, lw=1.32, ls=ls)
        sel = np.unique(
            np.searchsorted(y.s.to_numpy() / yr, np.geomspace(1 / 365, 25, 15)).clip(
                0, len(y) - 1
            )
        )
        k = y.iloc[sel]
        a.plot(
            k.s / yr,
            k.fe,
            ls="none",
            marker="o",
            ms=3.1,
            mec=color,
            mew=0.77,
            mfc="white",
        )
        b.plot(y.s / yr, 1000 * y.error, ls=ls, lw=1.1, color=color)
    for n, c in enumerate(cases):
        txt = (
            ("Single" if n < 2 else "Parallel")
            + r", $\mathrm{Pe}_b=$"
            + ("0.02" if n % 2 == 1 else "0")
        )
        laws.append(
            Line2D(
                [],
                [],
                lw=1.45,
                ls="-" if n % 2 == 0 else (0, (4, 1.7)),
                color=[navy, blue, orange, teal][n],
                label=txt,
            )
        )
    fig.legend(
        handles=laws,
        ncol=4,
        loc="upper center",
        frameon=False,
        bbox_to_anchor=(0.51, 0.997),
        columnspacing=1.05,
        handlelength=1.6,
        handletextpad=0.36,
        fontsize=9.6,
    )
    save(fig, "duration")
    plt.close(fig)


if __name__ == "__main__":
    arrival()
    longterm()
