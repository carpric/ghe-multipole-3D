"""Fresh FEniCSx controls in a dedicated cache. Never imports the analytical model."""

import sys
import numpy as np
import pandas as pd

from locations import FE

if __name__ == "__main__":
    from . import experiment as fe

    # A prescribed seasonal forcing is applied at both Runge--Kutta stages.
    N, ins = map(int, sys.argv[1].split("_"))
    M, A, b, O, info = fe.assemble(100, 0.0, "c", 1.0, bool(ins))
    step = fe.Stepper(M, A, b, fe.YR / N)
    t = np.arange(N * 25 + 1) / N
    x = np.zeros(len(b))
    rows = [[0.0, 0.0, 0.0]]

    def load(u):
        s = np.sin(2 * np.pi * u)
        return 7 * np.pi * (-s + 0.2 * abs(s))

    for i, u in enumerate(t[1:]):
        x = step.advance(x, load((i + step.alpha) / N), load(u))
        rows.append([u, O["return_K"] @ x, O["wall_K"] @ x])
        if (i + 1) % N == 0:
            print(rows[-1], flush=True)
    step.close()
    pd.DataFrame(rows, columns=["year", "return_K", "wall_K"]).to_csv(
        FE / f"direct_{N}_{ins}.csv", index=False
    )
