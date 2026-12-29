"""All matched sign-changing histories. Read the independent FE records after calculating the step responses."""

import numpy as np
import pandas as pd
from locations import STEPS as cache, SEASON as out, FE
from multipole3d.setups import case, LENGTHS, SPEEDS, YEAR
from .season import Season
from verification.seasonal import temperatures


def stem(L, pe, ins, ref=1):
    return f"{L}_{pe:g}_{int(ins)}_{ref}"


def read_fe(L, pe, ins, mesh="c"):
    return pd.read_csv(FE / f"{L}_{pe:g}_{mesh}_1_{int(ins)}_1.csv")


freq = 2048
times = np.arange(25 * freq + 1) * YEAR / freq
Ivals = (-1.0, -0.6, -0.3, 0.0, 0.3, 0.6, 1.0)
ends = (10, 15, 20, 25)
target = 0.10


def unit(L, pe, ins, ref=1):
    d = pd.read_csv(cache / (stem(L, pe, ins, ref) + ".csv"))
    x = np.r_[0.0, d.s]
    x[-1] = 25 * YEAR
    assert np.diff(x).min() > 0
    g = np.vstack([np.zeros(2), d[["return_K", "wall_K"]].values / 40])
    return x, g


def pathbasis(x, g, L):
    # Remove the transported steps from the temperature before linear interpolation.
    # Every power of the delay has the same geometric attenuation for one U-tube.
    p = case()
    H = 0.30 * p.cp
    d = 2 * L * p.C / H
    a = np.exp(-2 * L / (p.R * H))
    indices = np.arange(1, 1 + int(np.ceil(np.log(1.0e-15) / np.log(a))))
    j = d * indices
    values = L / H * a**indices
    v = g.copy()
    v[:, 0] -= np.r_[0, np.cumsum(values)][np.searchsorted(j, x + 1.0e-6)]
    w = 2 * np.pi / YEAR
    slope = np.diff(v, axis=0) / np.diff(x)[:, None]

    def part(delta):
        return -np.expm1(-1j * w * delta) / (1j * w)

    c = np.exp(-1j * w * x[:-1, None]) * slope
    M = np.vstack([np.zeros(2), np.cumsum(c * part(np.diff(x)[:, None]), axis=0)])
    u = times[1:]
    ix = np.searchsorted(x, u) - 1
    A = M[ix] + c[ix] * part((u - x[ix])[:, None])
    A[:, 0] += np.r_[0, np.cumsum(np.exp(-1j * w * j) * values)][
        np.searchsorted(j, u, side="right")
    ]
    z = A.reshape(50, -1, 2)
    sign = (-1.0) ** np.arange(50)[:, None, None]
    phase = np.exp(1j * w * times[1 : freq // 2 + 1])[None, :, None]
    zabs = (sign * np.diff(z, axis=0, prepend=np.zeros_like(z[:1]))).cumsum(0)
    result = (
        7 * np.pi * np.stack([-(phase * sign * z).imag, (phase * zabs).imag], axis=-1)
    )
    return np.concatenate([np.zeros((1, 2, 2)), result.reshape(-1, 2, 2)])


def fe_basis(L, pe, ins):
    d = read_fe(L, pe, ins)
    assert len(d) == 280 and abs(d.year.iloc[-1] - 25) < 1e-9
    check = []
    for name in ["return_K", "wall_K"]:
        a = d.assign(return_K=d[name])
        centre = temperatures(a, 0, freq)
        check.append(np.stack([centre, temperatures(a, 1, freq) - centre], axis=1))
    return np.stack(check, axis=1)


def interval(w):
    a, b = w.T
    valid = abs(b) > 1e-12
    assert (abs(a[~valid]) <= target).all()
    p = (-target - a[valid]) / b[valid]
    q = (target - a[valid]) / b[valid]
    return max(-1.0, np.minimum(p, q).max()), min(1.0, np.maximum(p, q).min())


def compare(ref=1):
    # Continuous extrema of the linearly interpolated end effect. The delayed
    # temperature steps cancel identically between the two end conditions.
    yearly = {
        (50, 0.05): [0.6],
        (100, 0.0): [0.2, 0.6],
        (100, 0.002): [0.2],
        (100, 0.005): [0.2],
        (100, 0.02): [0.2, 0.6],
        (150, 0.002): [-0.3, 0.3],
        (200, 0.005): [0.6],
    }
    seasons = []
    bands = []
    annual = []
    steady = []
    for L in LENGTHS:
        for pe in SPEEDS:
            if ref > 1 and not (cache / (stem(L, pe, 0, ref) + ".csv")).exists():
                continue
            basis = []
            fe = []
            steps = []
            x0 = None
            for ins in (False, True):
                x, g = unit(L, pe, ins, ref)
                if ins:
                    np.testing.assert_allclose(x, x0)
                x0 = x
                basis.append(pathbasis(x, g, L))
                fe.append(fe_basis(L, pe, ins))
                steps.append(g)
                if not ins:
                    fd = read_fe(L, pe, 0)
                    for end in ends:
                        idx = abs(fd.year - end).argmin()
                        for i, tag in enumerate(["return_K", "wall_K"]):
                            value = np.interp(end * YEAR, x, g[:, i]) * 40
                            steady.append(
                                dict(
                                    L=L,
                                    pe=pe,
                                    year=end,
                                    observable=tag,
                                    series=value,
                                    FE=fd[tag][idx],
                                    difference=value - fd[tag][idx],
                                )
                            )
            diff = basis[1] - basis[0]
            diffFE = fe[1] - fe[0]
            seasonal = Season(x, steps[1][:, 0] - steps[0][:, 0])
            np.testing.assert_allclose(
                seasonal.at(times), diff[:, 0], atol=1.0e-8, rtol=1e-8
            )
            for end in ends:
                w = slice(0, 1 + freq * end)
                env = seasonal.window(0, end)
                a, b = env.interval(target)
                f, h = interval(diffFE[w, 0, :])
                al, ah = interval(diff[w, 0, :])
                bands.append(
                    dict(
                        L=L,
                        pe=pe,
                        year=end,
                        analytical_lo=a,
                        analytical_hi=b,
                        sampled_lo=al,
                        sampled_hi=ah,
                        FE_lo=f,
                        FE_hi=h,
                        lower_pp=100 * (a - f),
                        upper_pp=100 * (b - h),
                    )
                )
                for I in Ivals:
                    vec = np.array([1.0, I])
                    effect = diff[w] @ vec
                    fd = diffFE[w] @ vec
                    peak, t = env.maximum(I)
                    pfe = abs(fd[:, 0]).max()
                    record = dict(
                        L=L,
                        pe=pe,
                        I=I,
                        year=end,
                        peak_K=abs(peak),
                        peak_time_yr=t / YEAR,
                        peak_sample_K=abs(effect[:, 0]).max(),
                        FE_peak_K=pfe,
                        peak_error_K=abs(peak) - pfe,
                        within=abs(peak) <= target,
                        FE_within=pfe <= target,
                    )
                    for label, A, B in [
                        ("finite", basis[0], fe[0]),
                        ("insulated", basis[1], fe[1]),
                        ("ends", diff, diffFE),
                    ]:
                        err = (A[w] - B[w]) @ vec
                        for i, typ in enumerate(["return", "wall"]):
                            record[label + "_" + typ + "_rms_K"] = np.sqrt(
                                np.mean(err[:, i] ** 2)
                            )
                            record[label + "_" + typ + "_max_K"] = abs(err[:, i]).max()
                    seasons.append(record)
            if ref == 1:
                for I in yearly.get((L, pe), []):
                    vals = diffFE[:, 0] @ np.array([1.0, I])
                    for y in range(1, 26):
                        k = slice((y - 1) * freq, y * freq + 1)
                        peak, t = seasonal.window(y - 1, y).maximum(I)
                        annual.append(
                            dict(
                                L=L,
                                pe=pe,
                                I=I,
                                year=y,
                                peak_K=abs(peak),
                                FE_peak_K=max(abs(vals[k])),
                            )
                        )
                if L == 100 and pe == 0:
                    np.savez(
                        cache / "direct_comparison.npz",
                        series=basis,
                        FE=fe,
                        t=times / YEAR,
                    )
            print(L, pe, round(float(peak), 6), flush=True)
    prefix = "" if ref == 1 else "refined_"
    for tag, rows in [
        ("seasonal", seasons),
        ("intervals", bands),
        ("step", steady),
        ("annual", annual),
    ]:
        if not rows:
            continue
        a = pd.DataFrame(rows)
        assert not a.isna().any().any()
        a.to_csv(out / (prefix + tag + ".csv"), index=False, float_format="%.12g")
    z = pd.DataFrame(seasons)
    print("total and discordant", len(z), (z.within != z.FE_within).sum())
    print(z.filter(regex="max_K|rms_K").max())
    if ref == 1:
        assert len(z) == 1344 and len(annual) == 250
