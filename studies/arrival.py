"""Compare temperatures on physical time intervals, keeping both sides of every step."""

import numpy as np
import pandas as pd

from locations import CIRC as out

yr = 365 * 86400.0
H = 1254.0
C = 4.18e6 * np.pi * 0.0131**2
R = np.log(0.016 / 0.0131) / (0.8 * np.pi) + 1 / (
    np.pi
    * 0.6
    * 0.023
    * (0.6 / (np.pi * 0.0131 * 0.001)) ** 0.8
    * (4180 * 0.001 / 0.6) ** 0.35
)
cases = ("single", "flow", "parallel", "both")


def read(tag, case, lvl):
    f = out / f"{tag}_{case}_{lvl}.csv"
    if f.exists():
        return pd.read_csv(f)
    return None


def setup(case):
    w = np.array([0.35, 0.65]) if case in ("parallel", "both") else np.ones(1)
    d = 200 * C / (H * w)
    return w, d, np.exp(-d / (C * R))


def jumps(case, col, end):
    w, d, a = setup(case)
    # Short times only. Generate all ordered paths from the head to the chosen exit.
    weights = w if col == "mixed" else np.eye(len(d))[int(col[-1])]
    z = {}
    stack = [(0.0, 4000 / H)]
    while stack:
        t, value = stack.pop()
        for ti, ai, wi, xi in zip(d, a, w, weights):
            if t + ti > end + 1.0e-7 or value * ai < 1.0e-14:
                continue
            y = round(t + ti, 9)
            if xi:
                z[y] = z.get(y, 0.0) + value * ai * xi
            stack.append((y, value * ai * wi))
    return z


def trace(data, case, col, t, exact, side=1):
    X = np.r_[0.0, data.s]
    Y = np.r_[0.0, data[col]]
    t = np.asarray(t)
    if not exact:
        return np.interp(t, X, Y)
    end = max(3200.0, min(13000.0, np.max(t) + 2500))
    j = jumps(case, col, end)
    step = np.zeros_like(t, dtype=float)
    for ti, amp in j.items():
        Y[X >= ti - 1.0e-6] -= amp
        step += amp * (t >= ti - side * 1.0e-6)
    return np.interp(t, X, Y) + step


def measures(path, other, case, col, other_is_path=False, stop=None):
    t0 = 1200 if case in ("parallel", "both") else 600
    stop = t0 if stop is None else stop
    assert min(path.s.max(), other.s.max()) >= stop
    j = jumps(case, col, stop)
    grid = np.unique(
        np.round(
            np.r_[0.0, path.s[path.s < stop], other.s[other.s < stop], list(j), stop], 7
        )
    )
    lo = grid[:-1]
    hi = grid[1:]

    def diff(t, side):
        return trace(path, case, col, t, True, side) - trace(
            other, case, col, t, other_is_path, side
        )

    x = diff(lo, 1)
    y = diff(hi, -1)
    rms = np.sqrt(np.sum((hi - lo) * (x * x + x * y + y * y) / 3) / stop)
    t = np.arange(0, stop + 0.01, 0.25)
    outside = np.ones(len(t), bool)
    for ti in j:
        outside &= abs(t - ti) > 30.0
    e = diff(t, 1)
    return dict(
        rms=rms,
        peak=max(abs(x).max(), abs(y).max()),
        outside30=max(abs(e[outside])),
        mean=np.sum((hi - lo) * (x + y) * 0.5) / stop,
        atstop=e[-1],
        minimum=trace(path, case, col, t, True).min(),
    )


def compare():
    front = []
    summary = []
    points = []
    profile = []
    ext = []
    for case in cases:
        w, d, a = setup(case)
        cols = ["mixed", "return0", "return1"] if len(w) > 1 else ["mixed"]
        p = read("path", case, "fine")
        if p is None:
            continue
        for label in ("coarse", "fine", "extra"):
            fe = read("fe", case, label)
            if fe is None:
                continue
            for col in cols:
                front.append(
                    dict(
                        case=case,
                        fe=label,
                        observable=col,
                        **measures(p, fe, case, col),
                    )
                )
            for b, (D, amp) in enumerate(zip(d, a * 4000 / H)):
                col = f"return{b}"
                left = trace(p, case, col, D, True, -1)
                right = trace(p, case, col, D, True)
                assert abs(right - left - amp) < 1e-7
                xy = fe[col].values
                ix = np.where((xy[:-1] < left + amp / 2) & (xy[1:] >= left + amp / 2))[
                    0
                ]
                ix = ix[np.argmin(abs(fe.s.values[ix] - D))]
                tm = np.interp(
                    left + amp / 2, xy[ix : ix + 2], fe.s.values[ix : ix + 2]
                )
                points.append(
                    dict(
                        case=case,
                        fe=label,
                        branch=b,
                        delay=D,
                        jump=amp,
                        left=left,
                        right=right,
                        mid=tm,
                        offset=tm - D,
                    )
                )
        dates = np.r_[
            86400 * np.array([1, 7, 30, 120]), yr * np.array([1, 5, 10, 15, 20, 25])
        ]
        f = read("fe", case, "fine")
        if f is None:
            continue
        assert abs(f.s.iloc[-1] - yr * 25) < 1.0e-4
        assert abs(p.s.iloc[-1] - yr * 25) < 1.0e-4
        dates2 = np.r_[1200, 2400, 3600, 21600, dates]
        for col in cols:
            for t in dates2:
                x = (
                    trace(p, case, col, t, True)
                    if t < 3000
                    else np.interp(t, p.s, p[col])
                )
                v = np.interp(t, f.s, f[col])
                summary.append(
                    dict(
                        case=case,
                        col=col,
                        s=t,
                        path=x,
                        fe=v,
                        error=x - v,
                        relative=100 * (x - v) / v,
                    )
                )
            for t in f.s[f.s >= 86400 - 1.0e-5]:
                x = np.interp(t, p.s, p[col])
                v = np.interp(t, f.s, f[col])
                profile.append(
                    dict(
                        case=case,
                        col=col,
                        s=t,
                        path=x,
                        fe=v,
                        error=x - v,
                        relative=100 * (x - v) / v,
                    )
                )
        # Independent physical checks, based on additional DOLFINx output at long times.
        saved = pd.read_csv(out / "reference_endpoints.csv")
        if case != "both":
            z = saved[saved.case == case]
            refs = dict(zip(z.col, z.fe))
        else:
            refs = {f"Q{i}": f.iloc[-1][f"Q{i}"] for i in range(4)}
        for j, v in refs.items():
            ext.append(
                dict(
                    case=case, col=j, path=p.iloc[-1][j], fe=v, error=p.iloc[-1][j] - v
                )
            )
    for tag, rows in zip(
        ("front", "arrivals", "selected", "history", "solid"),
        (front, points, summary, profile, ext),
    ):
        if rows:
            pd.DataFrame(rows).to_csv(out / f"{tag}.csv", index=False)
