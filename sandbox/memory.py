"""Real-time Duhamel integration of the step responses. No frequency samples."""

import numpy as np
from scipy.interpolate import CubicSpline, PPoly


class Response:
    def __init__(self, t, A, h):
        # The step data are cubic in sqrt(age) within each interpolation interval.
        # Segment areas are integrated exactly as polynomials in this variable.
        self.sol = S = CubicSpline(np.sqrt(t), A)
        coeff = S.c
        w = np.zeros((5, *coeff.shape[1:]))
        w[:-1] += 2 * coeff
        w[1:] += 2 * S.x[:-1].reshape(1, -1, 1, 1) * coeff
        self.intg = PPoly(w, S.x).antiderivative()
        self.h = h

    def avg(self, u):
        r = self.h * u
        return (self.intg(np.sqrt(r + self.h)) - self.intg(np.sqrt(r))) / self.h


def interp(b, k):
    u = np.cos(np.pi * np.arange(k) / (k - 1))
    nodes = 0.5 * (1 + u) * (b - 1)
    A = np.polynomial.chebyshev.chebvander(2 * np.arange(b) / (b - 1) - 1, k - 1)
    C = np.polynomial.chebyshev.chebvander(u, k - 1)
    return nodes, A @ np.linalg.inv(C)


class Memory:
    def __init__(self, kernel, initial, sensors, stride, total, b0=24, rank=12):
        self.op = kernel
        self.b0, self.stride, self.total = b0, stride, total
        self.sensors = sensors
        self.initial = initial
        d = len(initial)
        self.hist = np.zeros((total, d))
        self.far = np.zeros_like(self.hist)
        self.probes = np.zeros((total // stride, 5))
        self.near = kernel.avg(np.arange(2 * b0))
        self.ages = {}
        self.steps = (
            kernel.sol(np.sqrt(kernel.h * np.arange(1, total + 1)))[:, :, 0] * initial
        )
        b = b0
        while 2 * b < total:
            nodes, U = interp(b, rank)
            op = {}
            for dist in (2, 3):
                # This block can extend beyond the last output. Extra targets
                # are unused, but their interpolation stencil still needs a kernel.
                lag = dist * b + nodes[:, None] - nodes
                if lag.min() >= total:
                    continue
                op[dist] = kernel.avg(lag)
            self.ages[b] = (U, op)
            b *= 2

    def record_far(self, i):
        b = self.b0
        if i == 0:
            return
        while b in self.ages and i % b == 0:
            U, op = self.ages[b]
            k = i // b
            if k < 2:
                break
            end = min(b, self.total - i)
            idx = np.arange(self.stride - 1 - i % self.stride, end, self.stride)
            readout = np.zeros((len(U.T), 5))
            for shift in (2, 3) if k % 2 else (2,):
                segment = i - shift * b
                src = U.T @ self.hist[segment : segment + b]
                A = op[shift]
                self.far[i : i + end] += U[:end] @ np.einsum(
                    "ijk,jk->ik", A[:, :, :, 0], src
                )
                if len(idx):
                    readout += np.einsum(
                        "ijkp,jk->ip", A[:, :, :, 1:], src * self.sensors
                    )
            if len(idx):
                self.probes[(i + idx) // self.stride] += U[idx] @ readout
            b *= 2

    def prior(self, i, prev):
        if i % self.b0 == 0:
            self.record_far(i)
        low = max(0, (i // self.b0 - 1) * self.b0)
        return (
            self.steps[i]
            + self.far[i]
            + np.einsum(
                "ik,ik->k", self.near[1 : i - low + 1, :, 0], self.hist[low:i][::-1]
            )
            - self.near[0, :, 0] * prev
        )

    def update(self, i, increment):
        self.hist[i] = increment
        if (i + 1) % self.stride:
            return
        low = max(0, (i // self.b0 - 1) * self.b0)
        self.probes[i // self.stride] += (
            np.einsum(
                "ikp,ik->p",
                self.near[: i - low + 1, :, 1:],
                self.hist[low : i + 1][::-1] * self.sensors,
            )
            + (self.initial * self.sensors)
            @ self.op.sol(np.sqrt((i + 1) * self.op.h))[:, 1:]
        )

    def audit(self, i, pipe, probes):
        # Evaluate the complete uncompressed sum at selected minute endpoints.
        x = self.initial[:, None] * self.op.sol(np.sqrt((i + 1) * self.op.h))
        for start in range(0, i + 1, 1024):
            stop = min(i + 1, start + 1024)
            A = self.op.avg(np.arange(start, stop))
            x += np.einsum(
                "ikp,ik->kp", A, self.hist[i - stop + 1 : i - start + 1][::-1]
            )
        return np.max(abs(pipe - x[:, 0])), np.max(
            abs(probes - self.sensors @ x[:, 1:])
        )
