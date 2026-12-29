"""Fast consistency checks independent of the archive and the measured workbook."""

import json
import unittest
import numpy as np
from locations import ROOT
from multipole3d.axial import ax
from multipole3d.radial import angles
from multipole3d.setups import case
from studies.histories import nodes
from studies.arrival import setup, jumps
from studies.panel import tasks
from run_case import parameters
import pandas as pd


class HeatPotentials(unittest.TestCase):
    def test_example_properties(self):
        for key, parallel in [("single-u", False), ("parallel-u", True)]:
            cfg = json.loads((ROOT / "examples" / (key + ".json")).read_text())
            p = parameters(cfg)
            self.assertEqual(p.centres, case(parallel).centres)
            self.assertAlmostEqual(p.R, case(parallel).R)
            cfg["pipe_centers_m"][1] = cfg["pipe_centers_m"][0]
            with self.assertRaises(ValueError):
                parameters(cfg)

    def test_exterior_continuity(self):
        lam, _, C, U, gamma = ax(case(), 12, 6, 8, 0.065, False)
        np.testing.assert_allclose(C @ U, 0, atol=2e-13)
        np.testing.assert_allclose(U.T @ U, np.eye(U.shape[1]), atol=1e-12)
        np.testing.assert_allclose(U.T @ (lam[:, None] * U), np.diag(gamma), atol=1e-10)

    def test_no_flow(self):
        left, right, rates = angles([(0, 0), (1, 0), (1, 1), (2, 0)], 0)
        np.testing.assert_allclose(left @ right, np.eye(4))
        np.testing.assert_array_equal(rates, [0, 1, 1, 4])

    def test_parallel_arrivals(self):
        w, d, a = setup("parallel")
        for i in (0, 1):
            first = jumps("parallel", f"return{i}", d[i] + 1)
            self.assertAlmostEqual(min(first), d[i])
            self.assertAlmostEqual(first[min(first)], 4000 * a[i] / 1254)
        self.assertAlmostEqual(w.sum(), 1)
        self.assertLess(d[1], d[0])

    def test_step_reconstruction(self):
        data = pd.DataFrame(dict(s=[1, 2, 3], water=[0, 1.5, 2]))
        x, y = nodes(data, "water", {1.25: 2})
        np.testing.assert_allclose(y, np.where(x >= 1.25, 2.0, 0.0))

    def test_panel(self):
        jobs = list(tasks())
        self.assertEqual(len(jobs), 227)
        self.assertEqual(len({j[:4] for j in jobs}), len(jobs))


if __name__ == "__main__":
    unittest.main()
