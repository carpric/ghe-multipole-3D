"""Spatial means over intervals adjacent to the ideal bend."""

import numpy as np
import pandas as pd
from scipy.special import roots_legendre
from multipole3d.solver import Model
from locations import DEPTH, CACHE


class Depth(Model):
    def observe(self, t, src, T):
        g = T[: self.na].reshape(self.n, self.J)[:, :2]
        q = src[: self.na].reshape(self.n, self.J)[:, :2] - g / self.p.R
        if not hasattr(self, "last"):
            self.last = []
        self.last = (self.last + [(t, q)])[-2:]


def depth(p, tag, **kw):
    c = Depth(p, 100, cache=CACHE, **kw)
    d = c.run()
    d.to_csv(DEPTH / f"{tag}.csv", index=False, float_format="%.13g")
    q = (3 * c.last[-1][1] - c.last[-2][1]) / 2
    x, w = roots_legendre(100)

    def avg(a, b):
        return 0.5 * w @ c.sample((b + a + (b - a) * x) * 0.5) @ q

    windows = [0.007287751536050324, 0.016, 0.032, 0.064, 0.128, 0.256, 0.512, 1.0]
    loc = np.stack([avg(100 - h, 100) for h in windows])

    # The path end state is A+B exp(-b s) on each segment.
    u = c.net.current
    m = len(u) // 2
    v = np.arange(m + 1) * 100 / m
    j = u[:, 0] + u[:, 1]
    F = np.c_[np.r_[j[:m], j[m]], np.r_[u[-1, 0] + c.net.a * u[-1, 1], j[m:][::-1]]]
    np.savez(DEPTH / f"{tag}.npz", z=v, temperatures=F, local=loc, spans=windows)
    return dict(
        pe=p,
        case=tag,
        down_7mm_Wm=loc[0, 0],
        down_64mm_Wm=loc[3, 0],
        down_m_Wm=loc[-1, 0],
        upper_Wm=avg(0, 1).sum(),
        lower_Wm=loc[-1].sum(),
        middle_Wm=(c.sample(50) @ q).sum(),
    )


def profiles():
    rows = []
    for pe in (0, 0.02):
        rows.append(depth(pe, f"fine_100_{pe:g}_3", key="face30", path=2))
    for eta in (1, 0):
        rows.append(depth(0, f"rate{eta}", key="higher", eta=eta))
    pd.DataFrame(rows).to_csv(DEPTH / "local_rates.csv", index=False)
