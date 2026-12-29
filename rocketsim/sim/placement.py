# SPDX-License-Identifier: BSD-3-Clause
"""Helpers that place a vehicle in the world: on a pad, at a local ENU state,
or on an orbit."""
from __future__ import annotations

import numpy as np

from ..mathx import cross, quat_from_matrix, unit
from ..orbits import kepler


def attitude_from_axes(x_axis: np.ndarray, y_hint: np.ndarray) -> np.ndarray:
    """Quaternion whose body +x is x_axis and body +y is as close as possible to y_hint."""
    x = unit(np.asarray(x_axis, dtype=float))
    y = np.asarray(y_hint, dtype=float)
    y = y - np.einsum("...i,...i->...", y, x)[..., None] * x
    bad = np.linalg.norm(y, axis=-1) < 1e-6
    if np.any(bad):
        alt = cross(x, np.broadcast_to([0.0, 0.0, 1.0], x.shape))
        alt2 = cross(x, np.broadcast_to([0.0, 1.0, 0.0], x.shape))
        alt = np.where((np.linalg.norm(alt, axis=-1) < 1e-6)[..., None], alt2, alt)
        y = np.where(bad[..., None], alt, y)
    y = unit(y)
    z = cross(x, y)
    R = np.stack([x, y, z], axis=-1)
    return quat_from_matrix(R)


def on_pad(sim, mask=None, clearance: float = 0.3, t: float = 0.0, **reset_kw):
    """Stand the vehicle (configuration 0) vertically at the world's site, held
    down by the launch clamps."""
    w = sim.world
    vm = sim.vm
    N = sim.N if mask is None else int(np.sum(mask))
    prop = reset_kw.pop("prop", vm.el_prop0)
    M, cm, _ = vm.mass_properties(np.zeros(1, int), np.atleast_2d(prop), vm.el_rcs_cap[None])
    low = float(min(vm.hard[0][vm.hard_mask[0]][:, 0].min(),
                    vm.legs.foot_deployed[:, 0].min() if vm.legs is not None else np.inf))
    h = cm[0, 0] - low + clearance
    pos = np.tile([0.0, 0.0, h], (N, 1))
    r, v = w.enu_to_inertial(pos, np.zeros((N, 3)), np.full(N, t))
    up = w.enu_matrix_inertial(np.full(N, t))[:, 2]
    east = w.enu_matrix_inertial(np.full(N, t))[:, 0]
    q = attitude_from_axes(up, east)
    sim.reset(mask, r=r, v=v, q=q, cfg=0, t=t, clamped=True, prop=prop, **reset_kw)


def at_local(sim, pos_enu, vel_enu, x_axis_enu, mask=None, t=0.0, y_hint_enu=None, **reset_kw):
    """Place the vehicle at site-relative ENU position/velocity with body +x
    along ``x_axis_enu`` (ENU)."""
    w = sim.world
    N = sim.N if mask is None else int(np.sum(mask))
    tt = np.full(N, t) if np.isscalar(t) else np.asarray(t)
    pos = np.broadcast_to(np.asarray(pos_enu, float), (N, 3))
    vel = np.broadcast_to(np.asarray(vel_enu, float), (N, 3))
    r, v = w.enu_to_inertial(pos, vel, tt)
    Menu = w.enu_matrix_inertial(tt)                      # rows E, N, U in inertial
    xa = np.einsum("ni,nij->nj", np.broadcast_to(np.asarray(x_axis_enu, float), (N, 3)), Menu)
    yh = np.broadcast_to([1.0, 0.0, 0.0] if y_hint_enu is None else np.asarray(y_hint_enu, float), (N, 3))
    ya = np.einsum("ni,nij->nj", yh, Menu)
    q = attitude_from_axes(xa, ya)
    sim.reset(mask, r=r, v=v, q=q, t=tt, **reset_kw)


def on_orbit(sim, a, e, i, raan, argp, nu, mask=None, attitude="prograde", **reset_kw):
    mu = sim.world.body.mu
    r, v = kepler.elements_to_state(a, e, i, raan, argp, nu, mu)
    N = sim.N if mask is None else int(np.sum(mask))
    r = np.broadcast_to(r, (N, 3))
    v = np.broadcast_to(v, (N, 3))
    if attitude == "prograde":
        q = attitude_from_axes(v, -r)
    else:
        q = attitude_from_axes(-v, -r)
    sim.reset(mask, r=r, v=v, q=q, **reset_kw)
