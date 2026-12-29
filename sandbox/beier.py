"""Variable-circulation U-tube with measured flow, electrical power and heater capacity."""

import numpy as np
import pandas as pd
from types import SimpleNamespace
from scipy.linalg import block_diag
from functools import lru_cache
from .data import record
from multipole3d.setups import Rig
from .circuit import moments
from .prepare import CACHE, compute
from locations import LAB
from .circuit import step_parts
from .memory import Response, Memory
import time


def parity(f):
    a = f.reshape(-1, 2)
    return np.column_stack(
        ((a[:, 1] + a[:, 0]) * 0.5, (a[:, 1] - a[:, 0]) * 0.5)
    ).ravel()


def legs(v):
    return np.column_stack((v[::2] - v[1::2], v[::2] + v[1::2])).ravel()


def run(label, settings, stop=3106, mean=False, audit=True):
    tic = time.perf_counter()
    key, h, m, rank = settings
    file = CACHE / (key + ".npz")
    if not file.exists():
        compute(key)
    data = np.load(file)
    t, values = data["t"], data["x"]
    n = values.shape[1]
    p = Rig()
    w = np.sqrt(2 / p.L) * np.ones(n)
    w[0] = 1 / np.sqrt(p.L)

    def sample(z):
        return w * np.cos(np.pi * np.outer(z, np.arange(n)) / p.L)

    c = SimpleNamespace(
        n=n, p=p, sample=sample, average=np.r_[np.sqrt(p.L), np.zeros(n - 1)]
    )
    stride = round(60 / h)
    assert np.isclose(h * stride, 60)
    x = np.linspace(0, 2 * p.L, 2 * m + 1)
    P = moments(c, m)
    branch = 22.211 - p.T0 + (21.978 - 22.211) * x / (2 * p.L)
    F = P @ branch
    y = parity(F)
    G = np.zeros_like(F)
    temp0 = p.tank * branch[0] + p.C * (c.average @ F.reshape(n, 2)).sum()
    sensors = np.repeat(sample([0.91, 6.41, 11.91, 17.41]).mean(0), 2)
    kernel = Response(t, values.reshape(len(t), 2 * n, 6), h)
    op = Memory(kernel, y, sensors, stride, stop * stride, rank=rank)
    j0 = op.near[0, :, 0]
    J = block_diag(
        *[
            np.array([[a + b, a - b], [a - b, a + b]]) * 0.5
            for a, b in j0.reshape(-1, 2)
        ]
    )

    @lru_cache(50)
    def stage(rate):
        return step_parts(c, h, x, P, rate * 1.0e-3 * p.water / p.C, J)

    _, _, inputs = record()
    if mean:
        inputs[0, :] = inputs[0].mean()
    rows = []
    errs = []
    heat = loss = 0.0
    last = (c.average @ F.reshape(n, 2)).sum() / p.R
    for minute, (rate, Q) in enumerate(inputs.T[:stop], 1):
        obj = stage(rate)
        for it in range(stride):
            i = (minute - 1) * stride + it
            past = op.prior(i, y)
            known = obj.left @ G
            known[obj.i :] += obj.shift @ branch
            known[: obj.i] += (
                obj.a * branch[0]
                + obj.b * (Q / obj.H + branch[-1])
                + obj.c * (known[-1] - branch[-1])
            )
            F = obj.S @ (P @ known + obj.Z @ legs(past))
            new = parity(F)
            g = past + j0 * new
            G = legs(g)
            op.update(i, new - y)
            y = new
            branch = known + obj.right @ G
            current = (c.average @ (F - G).reshape(n, 2)).sum() / p.R
            loss += h * 0.5 * (current + last)
            last = current
        heat += 60 * Q
        E = p.tank * branch[0] + p.C * (c.average @ F.reshape(n, 2)).sum()
        rows.append(
            [
                minute,
                rate,
                Q,
                branch[0] + p.T0,
                branch[-1] + p.T0,
                *(op.probes[minute - 1] + p.T0),
                (E - temp0 + loss - heat) / heat,
            ]
        )
        if minute in [1, 10, 60, 600, 1440, stop]:
            if audit:
                errs.append(
                    [
                        minute,
                        *op.audit(i, g, op.probes[minute - 1]),
                        np.max(abs(F - P @ branch)),
                    ]
                )
            print(
                label,
                minute,
                np.round(rows[-1][3:6], 6),
                "energy",
                rows[-1][-1],
                "elapsed",
                round(time.perf_counter() - tic, 2),
                flush=True,
            )
    assert np.isfinite(rows).all()
    columns = (
        "minute flow power supply return sleeve 305 505 715 915 relative_energy".split()
    )
    pd.DataFrame(rows, columns=columns).to_csv(LAB / f"{label}.csv", index=False)
    if audit:
        pd.DataFrame(
            errs, columns=["minute", "pipe_K_sqrt_m", "sensor_K", "fluid_K_sqrt_m"]
        ).to_csv(LAB / f"audit_{label}.csv", index=False)
        print("audit", np.max(np.array(errs)[:, 1:], 0))


def simulate():
    LAB.mkdir(parents=True, exist_ok=True)
    for key in ("fine", "mean", "finer"):
        settings = ("finer", 0.5, 810, 14) if key == "finer" else ("fine", 1.0, 440, 12)
        run(key, settings, mean=key == "mean")


if __name__ == "__main__":
    simulate()
