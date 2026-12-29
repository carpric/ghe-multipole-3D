"""Check the radial spectral measure after separation of the axial coordinate."""

import numpy as np
import pandas as pd
from scipy.special import kve
from scipy.integrate import quad
from locations import SEASON as out
from multipole3d.radial import data, angles, OpenMode
from multipole3d.setups import SPEEDS as velocities


def shifted():
    results = []
    for p in velocities:
        _, _, aa = angles([(j, 0) for j in range(10)], p, extra=8)
        for j in (0, 1, 3, 7):
            a = aa[j]
            mode = OpenMode(p / 2, a, order=28, matching=56)
            Z, eta, w = data(p, a, 17)
            for delta in (0.0, 1e-7, 1.0e-4, 0.1, 1.0, 100.0):
                d = eta + delta
                change = np.divide(delta, d, out=np.zeros_like(d), where=d != 0)
                new = Z + w @ change
                if not delta:
                    exact = Z
                elif p:
                    u, v = mode.wall(np.sqrt(p * p / 4 + delta), False)
                    exact = -(v / u).real
                else:
                    h = delta**0.5
                    exact = h * kve(j + 1, h) / kve(j, h) - j
                # Verify the transient increment independently by time integration.
                vals = []
                for tau in [0.001, 1.0, 1.0e5]:
                    g = new + (w * (1 - change)) @ np.exp(-d * tau)
                    g0 = Z + w @ np.exp(-eta * tau)
                    assert g >= g0 - 1.0e-10
                    if delta and delta in (0.1, 1e-4):
                        # Integral of (1-exp(-delta u)) times the positive measure.
                        def f(s):
                            u = np.exp(s)
                            return (
                                -np.expm1(-delta * u)
                                * u
                                * ((eta * w) @ np.exp(-eta * u))
                            )

                        diff = quad(
                            f, -65, np.log(tau), epsabs=1.0e-10, epsrel=1.0e-10
                        )[0]
                        vals.append(abs(g - g0 - diff))
                results.append(
                    dict(
                        pe=p,
                        index=j,
                        delta=delta,
                        static=new,
                        reference=exact,
                        abs_error=abs(exact - new),
                        time_check=max(vals, default=0.0),
                    )
                )
    t = pd.DataFrame(results)
    t.to_csv(out / "shift.csv", index=False)
    print("shift", len(t), t.abs_error.max(), t.time_check.max())
    assert t.abs_error.max() < 2e-7 and t.time_check.max() < 2e-8
