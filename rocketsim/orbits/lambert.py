# SPDX-License-Identifier: BSD-3-Clause
"""Lambert's problem (zero-revolution), vectorised.

Universal-variable formulation (Bate, Mueller & White; Curtis Alg. 5.2) solved
by bisection on z, which is monotone and therefore robust for every geometry
except the exact 180-degree transfer (the plane is undefined there; such
inputs are nudged off by 1e-6 rad by the caller's geometry, or flagged).
"""
from __future__ import annotations

import numpy as np

from .kepler import stumpff_c, stumpff_s

FOUR_PI2 = 4.0 * np.pi ** 2


def half_transfer_angle(r1: np.ndarray, r2: np.ndarray, prograde: bool) -> np.ndarray:
    """Half of the transfer angle in [0, pi]. arctan2 keeps its precision where arccos loses it, near 0 and 180 degrees."""
    cross = np.cross(r1, r2)
    angle = np.arctan2(np.linalg.norm(cross, axis=1), np.einsum("ij,ij->i", r1, r2))
    flip = cross[:, 2] < 0.0 if prograde else cross[:, 2] >= 0.0
    return np.where(flip, np.pi - 0.5 * angle, 0.5 * angle)


def c_and_ratio(z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """C(z) and (z S(z) - 1) / sqrt(C(z)). With s = sqrt(z) the half-angle forms stay accurate for z > 0, where
    1 - cos(s) loses all its digits as an arc approaches a whole revolution."""
    z = np.asarray(z, dtype=float)
    pos = z > 1e-6
    C = stumpff_c(z)
    ratio = (z * stumpff_s(z) - 1.0) / np.sqrt(C)
    if pos.any():
        s = np.sqrt(z[pos])
        half_sin = np.sin(0.5 * s)
        C[pos] = 2.0 * half_sin ** 2 / z[pos]
        ratio[pos] = -np.sqrt(2.0) * np.cos(0.5 * s) * np.sign(half_sin)
    return C, ratio


def lambert(r1: np.ndarray, r2: np.ndarray, tof, mu: float, prograde: bool = True,
            iters: int = 100) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Velocities (v1, v2) on the transfer from r1 to r2 in time tof.

    Returns (v1, v2, ok) where ``ok`` flags solutions that converged; failed
    entries hold NaN. Broadcasts over leading dimensions.
    """
    r1 = np.asarray(r1, dtype=float)
    r2 = np.asarray(r2, dtype=float)
    tof = np.asarray(tof, dtype=float)
    lead = np.broadcast_shapes(r1.shape[:-1], r2.shape[:-1], tof.shape)
    r1 = np.broadcast_to(r1, lead + (3,)).reshape(-1, 3)
    r2 = np.broadcast_to(r2, lead + (3,)).reshape(-1, 3)
    tof = np.broadcast_to(tof, lead).reshape(-1)

    r1n = np.linalg.norm(r1, axis=1)
    r2n = np.linalg.norm(r2, axis=1)
    half = half_transfer_angle(r1, r2, prograde)
    A = np.sqrt(2.0 * r1n * r2n) * np.cos(half)
    sqmu = np.sqrt(mu)

    def y_of(z):
        C, ratio = c_and_ratio(z)
        return r1n + r2n + A * ratio, C, stumpff_s(z)

    def F_of(z):
        y, C, S = y_of(z)
        yp = np.maximum(y, 0.0)
        val = (yp / C) ** 1.5 * S + A * np.sqrt(yp) - sqmu * tof
        # y < 0 means z is too small on the short way. On the long way y only falls below 0 by
        # rounding, at z near 4 pi^2 where the arc is close to a whole revolution: z is too large.
        return np.where(y < 0.0, np.where(A < 0.0, np.inf, -np.inf), val)

    lo = np.full_like(tof, -FOUR_PI2 * 4.0)
    hi = np.full_like(tof, FOUR_PI2 * (1.0 - 1e-7))
    F_hi = F_of(hi)
    F_lo = F_of(lo)
    # Extend the lower bound for very fast hyperbolic transfers.
    for _ in range(10):
        need = F_lo > 0.0
        if not np.any(need):
            break
        lo = np.where(need, lo * 2.0, lo)
        F_lo = F_of(lo)
    ok = (F_hi > 0.0) & (F_lo < 0.0) & (np.abs(A) > 1e-12) & (tof > 0)
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        Fm = F_of(mid)
        pos = Fm > 0.0
        hi = np.where(pos, mid, hi)
        lo = np.where(pos, lo, mid)
    z = 0.5 * (lo + hi)
    y, C, S = y_of(z)
    y = np.maximum(y, 1e-30)
    f = 1.0 - y / r1n
    g = A * np.sqrt(y / mu)
    gdot = 1.0 - y / r2n
    with np.errstate(divide="ignore", invalid="ignore"):
        v1 = (r2 - f[:, None] * r1) / g[:, None]
        v2 = (gdot[:, None] * r2 - r1) / g[:, None]
    v1[~ok] = np.nan
    v2[~ok] = np.nan
    return v1.reshape(lead + (3,)), v2.reshape(lead + (3,)), ok.reshape(lead)
