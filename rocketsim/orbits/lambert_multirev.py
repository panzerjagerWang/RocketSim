# SPDX-License-Identifier: BSD-3-Clause
"""Lambert's problem with whole revolutions, vectorised.

``orbits.lambert`` solves the zero-revolution arc. With N >= 1 whole
revolutions the same universal-variable time of flight applies on
z in ((2 pi N)^2, (2 pi (N+1))^2), where it goes to infinity at both ends and
has one minimum: no solution below that minimum time, two above it. ``side`` 0
is the arc left of the minimum (the low-energy-side root in z), 1 the arc right
of it. Golden-section search finds the minimum, bisection each root.
"""
from __future__ import annotations

import numpy as np

from .kepler import stumpff_s
from .lambert import c_and_ratio, half_transfer_angle

_GOLD = 0.5 * (np.sqrt(5.0) - 1.0)


def lambert_multirev(r1: np.ndarray, r2: np.ndarray, tof, mu: float, revs: int, side: int,
                     prograde: bool = True, iters: int = 60) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Velocities (v1, v2) on the arc from r1 to r2 in time tof with ``revs`` >= 1
    whole revolutions. Returns (v1, v2, ok); failed entries hold NaN."""
    r1 = np.asarray(r1, dtype=float)
    r2 = np.asarray(r2, dtype=float)
    tof = np.asarray(tof, dtype=float)
    lead = np.broadcast_shapes(r1.shape[:-1], r2.shape[:-1], tof.shape)
    r1 = np.broadcast_to(r1, lead + (3,)).reshape(-1, 3)
    r2 = np.broadcast_to(r2, lead + (3,)).reshape(-1, 3)
    tof = np.broadcast_to(tof, lead).reshape(-1)
    v1 = np.full(r1.shape, np.nan)
    v2 = np.full(r1.shape, np.nan)
    ok = np.zeros(len(tof), dtype=bool)

    r1n = np.linalg.norm(r1, axis=1)
    r2n = np.linalg.norm(r2, axis=1)
    # An arc with N revolutions takes longer than N periods of the minimum-energy ellipse.
    a_min = 0.25 * (r1n + r2n + np.linalg.norm(r2 - r1, axis=1))
    idx = np.nonzero(tof > revs * 2.0 * np.pi * np.sqrt(a_min ** 3 / mu))[0]
    if len(idx) == 0:
        return v1.reshape(lead + (3,)), v2.reshape(lead + (3,)), ok.reshape(lead)

    p1, p2, t = r1[idx], r2[idx], tof[idx]
    n1, n2 = r1n[idx], r2n[idx]
    A = np.sqrt(2.0 * n1 * n2) * np.cos(half_transfer_angle(p1, p2, prograde))
    sqmu = np.sqrt(mu)

    def y_of(z):
        C, ratio = c_and_ratio(z)
        return n1 + n2 + A * ratio, C, stumpff_s(z)

    def time_of(z):
        y, C, S = y_of(z)
        y = np.maximum(y, 0.0)
        return ((y / C) ** 1.5 * S + A * np.sqrt(y)) / sqmu

    span = (2.0 * np.pi * (revs + 1)) ** 2 - (2.0 * np.pi * revs) ** 2
    z_lo = np.full_like(t, (2.0 * np.pi * revs) ** 2 + 1e-7 * span)
    z_hi = np.full_like(t, (2.0 * np.pi * (revs + 1)) ** 2 - 1e-7 * span)

    # Minimum-time z by golden section.
    a, b = z_lo.copy(), z_hi.copy()
    c = b - _GOLD * (b - a)
    d = a + _GOLD * (b - a)
    tc, td = time_of(c), time_of(d)
    for _ in range(36):
        left = tc < td
        b = np.where(left, d, b)
        a = np.where(left, a, c)
        c_new = b - _GOLD * (b - a)
        d_new = a + _GOLD * (b - a)
        tc_new = time_of(c_new)
        td_new = time_of(d_new)
        c, d, tc, td = c_new, d_new, tc_new, td_new
    z_min = 0.5 * (a + b)
    good = (time_of(z_min) < t) & (np.abs(A) > 1e-12)

    # Time falls with z left of the minimum and rises right of it.
    lo, hi = (z_lo, z_min.copy()) if side == 0 else (z_min.copy(), z_hi)
    good &= time_of(z_lo if side == 0 else z_hi) > t
    falling = side == 0
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        above = time_of(mid) > t
        move_lo = above if falling else ~above
        lo = np.where(move_lo, mid, lo)
        hi = np.where(move_lo, hi, mid)
    z = 0.5 * (lo + hi)
    y, _, _ = y_of(z)
    y = np.maximum(y, 1e-30)
    f = 1.0 - y / n1
    g = A * np.sqrt(y / mu)
    gdot = 1.0 - y / n2
    with np.errstate(divide="ignore", invalid="ignore"):
        w1 = (p2 - f[:, None] * p1) / g[:, None]
        w2 = (gdot[:, None] * p2 - p1) / g[:, None]
    good &= np.isfinite(w1).all(axis=1) & np.isfinite(w2).all(axis=1)
    v1[idx[good]] = w1[good]
    v2[idx[good]] = w2[good]
    ok[idx[good]] = True
    return v1.reshape(lead + (3,)), v2.reshape(lead + (3,)), ok.reshape(lead)
