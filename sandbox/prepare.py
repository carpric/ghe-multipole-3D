"""Compute and cache the sandbox step responses for the two spatial resolutions."""

from locations import LAB
import numpy as np
from .heat import solid
from multipole3d.setups import Rig
from time import perf_counter

CACHE = LAB / "kernels"

grids = {
    "fine": (10, 32, 0.045, 8, 84),
    "finer": (12, 40, 0.032, 10, 100),
}


def compute(label):
    setting = grids[label]
    print("computing", label, setting, flush=True)
    start = perf_counter()
    t, x, check = solid(Rig(), *setting, detailed=True)
    print("elapsed", perf_counter() - start, flush=True)
    if check[:, 2].max() > 1.05 or check[:, 1].max() > 100:
        raise ValueError("Step kernel out of range")
    CACHE.mkdir(parents=True, exist_ok=True)
    np.savez(CACHE / (label + ".npz"), t=t, x=x, check=check, settings=setting)
