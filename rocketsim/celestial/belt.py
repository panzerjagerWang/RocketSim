# SPDX-License-Identifier: BSD-3-Clause
"""Procedural rock fields for the asteroid-belt mission.

The field lives in a local Hill (Clohessy-Wiltshire) frame co-orbiting at
radius ``a`` around a central body: x radial (outward), y along-track, z
normal. Rocks move on free CW trajectories (closed form, never integrated);
with n -> 0 (the main belt, n ~ 2e-7 rad/s) they drift in straight lines, in a
planetary ring the Keplerian shear (-1.5 n x along-track) is visible within
minutes.

The traverse runs along a chosen axis (default +x: crossing the belt
radially) through a slab of thickness ``length`` and a square corridor of
half-width ``corridor``. Rock sizes follow a truncated power law
N(>r) ~ r^-slope; positions are uniform; random velocities have dispersion
``v_sigma``. Every environment has its own field (seeded).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class BeltParams:
    length: float = 15000.0          # slab thickness along the traverse axis [m]
    corridor: float = 1500.0         # half-width of the simulated corridor [m]
    entry_gap: float = 1000.0        # rock-free distance before the slab [m]
    density_per_km3: float = 25.0
    r_min: float = 3.0
    r_max: float = 120.0
    slope: float = 2.5
    v_sigma: float = 2.0             # random rock velocity, per axis [m/s]
    n: float = 0.0                   # Hill-frame mean motion [rad/s]
    max_rocks: int = 6000


def cw_propagate(p0: np.ndarray, v0: np.ndarray, t: np.ndarray, n: float):
    """Clohessy-Wiltshire free motion (x radial, y along-track, z normal)."""
    t = np.asarray(t, dtype=float)
    if n == 0.0:
        return p0 + v0 * t[..., None], np.broadcast_to(v0, np.broadcast(p0, t[..., None]).shape).copy()
    nt = n * t[..., None]
    s, c = np.sin(nt), np.cos(nt)
    x0, y0, z0 = p0[..., 0:1], p0[..., 1:2], p0[..., 2:3]
    u0, v0_, w0 = v0[..., 0:1], v0[..., 1:2], v0[..., 2:3]
    x = (4 - 3 * c) * x0 + s / n * u0 + 2 / n * (1 - c) * v0_
    y = 6 * (s - nt) * x0 + y0 - 2 / n * (1 - c) * u0 + (4 * s - 3 * nt) / n * v0_
    z = c * z0 + s / n * w0
    u = 3 * n * s * x0 + c * u0 + 2 * s * v0_
    v = 6 * n * (c - 1) * x0 - 2 * s * u0 + (4 * c - 3) * v0_
    w = -n * s * z0 + c * w0
    return np.concatenate([x, y, z], -1), np.concatenate([u, v, w], -1)


def cw_accel(n: float):
    """Hill-frame acceleration for World.extra_accel."""
    def f(r, v, t):
        a = np.zeros_like(r)
        if n == 0.0 or v is None:
            return a
        a[..., 0] = 3 * n * n * r[..., 0] + 2 * n * v[..., 1]
        a[..., 1] = -2 * n * v[..., 0]
        a[..., 2] = -n * n * r[..., 2]
        return a
    return f


class RockField:
    """Rocks of N environments, padded to the same count M (radius 0 = unused)."""

    def __init__(self, params: BeltParams, num_envs: int):
        self.p = params
        self.N = num_envs
        vol = (params.length / 1e3) * (2 * params.corridor / 1e3) ** 2
        self.M = int(min(params.max_rocks, max(8, np.ceil(params.density_per_km3 * vol * 1.4))))
        self.p0 = np.zeros((num_envs, self.M, 3))
        self.v0 = np.zeros((num_envs, self.M, 3))
        self.r = np.zeros((num_envs, self.M))
        self.t0 = np.zeros(num_envs)
        self.spin = np.zeros((num_envs, self.M, 3))

    def generate(self, mask: np.ndarray, rng: np.random.Generator, density_scale: np.ndarray | None = None,
                 t0: float | np.ndarray = 0.0):
        p = self.p
        vol = (p.length / 1e3) * (2 * p.corridor / 1e3) ** 2
        for k, i in enumerate(np.nonzero(mask)[0]):
            dens = p.density_per_km3 * (density_scale[k] if density_scale is not None else 1.0)
            n = min(rng.poisson(dens * vol), self.M)
            u = rng.uniform(size=n)
            s = p.slope
            rad = (p.r_min ** -s - u * (p.r_min ** -s - p.r_max ** -s)) ** (-1.0 / s)
            pos = np.c_[rng.uniform(p.entry_gap, p.entry_gap + p.length, n),
                        rng.uniform(-p.corridor, p.corridor, n), rng.uniform(-p.corridor, p.corridor, n)]
            vel = rng.normal(0.0, p.v_sigma, (n, 3))
            if p.n > 0:
                # Keplerian shear of the ring/belt (relative to the frame origin) along y.
                vel[:, 1] += -1.5 * p.n * pos[:, 0]
            self.p0[i] = 0.0
            self.v0[i] = 0.0
            self.r[i] = 0.0
            self.p0[i, :n] = pos
            self.v0[i, :n] = vel
            self.r[i, :n] = rad
            self.spin[i, :n] = rng.normal(0.0, 0.05, (n, 3))
        self.t0[mask] = t0

    def state(self, t: np.ndarray):
        return cw_propagate(self.p0, self.v0, (np.asarray(t) - self.t0)[:, None], self.p.n)


def segment_segment_distance(p1, q1, p2, q2):
    """Closest distance between segments [p1,q1] and [p2,q2] (broadcast, (...,3))."""
    d1 = q1 - p1
    d2 = q2 - p2
    r = p1 - p2
    a = np.einsum("...i,...i->...", d1, d1)
    e = np.einsum("...i,...i->...", d2, d2)
    f = np.einsum("...i,...i->...", d2, r)
    c = np.einsum("...i,...i->...", d1, r)
    b = np.einsum("...i,...i->...", d1, d2)
    denom = a * e - b * b
    eps = 1e-12
    s = np.where(denom > eps, np.clip((b * f - c * e) / np.maximum(denom, eps), 0.0, 1.0), 0.0)
    t = (b * s + f) / np.maximum(e, eps)
    t_clamped = np.clip(t, 0.0, 1.0)
    s = np.where(t < 0.0, np.clip(-c / np.maximum(a, eps), 0.0, 1.0),
                 np.where(t > 1.0, np.clip((b - c) / np.maximum(a, eps), 0.0, 1.0), s))
    t = t_clamped
    c1 = p1 + d1 * s[..., None]
    c2 = p2 + d2 * t[..., None]
    return np.linalg.norm(c1 - c2, axis=-1)
