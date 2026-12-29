"""Geometry and properties in SI units for the sandbox and buried exchangers."""

import numpy as np
from dataclasses import dataclass


@dataclass(frozen=True)
class Rig:
    L: float = 18.32
    rb: float = 0.063
    centres: tuple = (-0.0265, 0.0265)
    ro: float = 0.01670
    ri: float = 0.013665
    kg: float = 0.863
    cg: float = 4.6e6
    ks: float = 3.22
    cs: float = 3.0667e6
    sleeve: float = 0.002
    km: float = 177.0
    cm: float = 2770.0 * 875.0
    water: float = 33293 / 0.008
    cp: float = 4179.8
    R: float = np.log(0.0167 / 0.013665) / (2 * np.pi * 0.36346)
    tank: float = 33293.0
    T0: float = 22.068

    @property
    def C(self):
        return np.pi * self.ri**2 * self.water


def case(four=False):
    ri = 0.0131
    R = np.log(0.016 / ri) / (0.8 * np.pi) + 1 / (
        np.pi
        * 0.6
        * 0.023
        * (0.6 / (np.pi * ri * 0.001)) ** 0.8
        * (4180 * 0.001 / 0.6) ** 0.35
    )
    return Rig(
        L=100,
        rb=0.075,
        centres=(-0.032, 0.032, -0.032j, 0.032j) if four else (-0.03, 0.03),
        ro=0.016,
        ri=ri,
        R=R,
        kg=1.5,
        cg=2.4e6,
        ks=2.5,
        cs=2.5e6,
        sleeve=0.0,
        water=4.18e6,
        cp=4180.0,
        tank=0.0,
        T0=12.0,
    )


LENGTHS = (50, 75, 100, 150, 200, 300)
SPEEDS = (0.0, 0.002, 0.005, 0.01, 0.02, 0.05, 0.2, 1.0)
YEAR = 365.0 * 86400.0
