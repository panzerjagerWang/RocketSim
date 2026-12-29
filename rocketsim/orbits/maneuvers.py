# SPDX-License-Identifier: BSD-3-Clause
"""Impulsive manoeuvre formulas and patched-conic helpers."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..constants import G0


def hohmann(mu: float, r1: float, r2: float) -> tuple[float, float, float]:
    """Delta-v of both burns and transfer time between circular orbits."""
    at = 0.5 * (r1 + r2)
    v1 = np.sqrt(mu / r1)
    v2 = np.sqrt(mu / r2)
    vp = np.sqrt(mu * (2.0 / r1 - 1.0 / at))
    va = np.sqrt(mu * (2.0 / r2 - 1.0 / at))
    return float(abs(vp - v1)), float(abs(v2 - va)), float(np.pi * np.sqrt(at ** 3 / mu))


def plane_change(v: float, di: float) -> float:
    return float(2.0 * v * np.sin(0.5 * abs(di)))


def vis_viva(mu: float, r: float, a: float) -> float:
    return float(np.sqrt(mu * (2.0 / r - 1.0 / a)))


def phasing_orbit(mu: float, r: float, dphase: float, revs: int) -> tuple[float, float]:
    """Phasing orbit tangent to the circular orbit of radius r.

    A spacecraft that must move ``dphase`` radians AHEAD of a reference point on
    the same circular orbit flies ``revs`` revolutions on an orbit with period
    T (1 - dphase / (2 pi revs)). Returns (semi-major axis, total delta-v of the
    entry and exit burns).
    """
    T = 2.0 * np.pi * np.sqrt(r ** 3 / mu)
    Tp = T * (1.0 - dphase / (2.0 * np.pi * revs))
    ap = (mu * (Tp / (2.0 * np.pi)) ** 2) ** (1.0 / 3.0)
    vc = np.sqrt(mu / r)
    vp = vis_viva(mu, r, ap)
    return float(ap), float(2.0 * abs(vc - vp))


def departure_dv(mu: float, r_park: float, v_inf) -> np.ndarray:
    """Burn from a circular parking orbit onto a hyperbola with excess v_inf."""
    v_inf = np.asarray(v_inf, dtype=float)
    return np.sqrt(v_inf ** 2 + 2.0 * mu / r_park) - np.sqrt(mu / r_park)


def capture_dv(mu: float, r_p: float, v_inf, r_a: float | None = None) -> np.ndarray:
    """Periapsis burn from a hyperbola into an orbit (r_p, r_a); r_a=None: circular."""
    v_inf = np.asarray(v_inf, dtype=float)
    r_a = r_p if r_a is None else r_a
    v_hyp = np.sqrt(v_inf ** 2 + 2.0 * mu / r_p)
    v_orb = np.sqrt(mu * (2.0 / r_p - 2.0 / (r_p + r_a)))
    return v_hyp - v_orb


def flyby_dv(mu: float, v_in: np.ndarray, v_out: np.ndarray, r_min: float,
             iters: int = 60) -> tuple[np.ndarray, np.ndarray]:
    """Powered gravity assist (planet-relative v_inf vectors in and out).

    The turn between v_in and v_out is achieved by a hyperbola whose periapsis
    radius r_p solves  asin(1/e_in) + asin(1/e_out) = delta  with
    e = 1 + r_p v^2 / mu. A periapsis burn matches the speeds. If the turn needs
    r_p < r_min the flyby is flown at r_min and the leftover turn is paid with a
    finite angle burn (a conservative estimate). Returns (delta-v, r_p).
    """
    v_in = np.asarray(v_in, dtype=float)
    v_out = np.asarray(v_out, dtype=float)
    a = np.linalg.norm(v_in, axis=-1)
    b = np.linalg.norm(v_out, axis=-1)
    delta = np.arccos(np.clip(np.einsum("...i,...i->...", v_in, v_out) / (a * b), -1.0, 1.0))

    def turn(rp):
        return np.arcsin(1.0 / (1.0 + rp * a * a / mu)) + np.arcsin(1.0 / (1.0 + rp * b * b / mu))

    # Bisection on log r_p between r_min and a very large radius.
    lo = np.log(np.full_like(a, r_min))
    hi = np.log(np.full_like(a, r_min * 1e6))
    feasible = turn(np.exp(lo)) >= delta
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        big = turn(np.exp(mid)) > delta
        lo = np.where(big, mid, lo)
        hi = np.where(big, hi, mid)
    rp = np.where(feasible, np.exp(0.5 * (lo + hi)), r_min)
    vp_in = np.sqrt(a * a + 2.0 * mu / rp)
    vp_out = np.sqrt(b * b + 2.0 * mu / rp)
    dv = np.abs(vp_out - vp_in)
    # Leftover turning when even r_min is not enough.
    missing = np.maximum(delta - turn(np.full_like(a, r_min)), 0.0)
    dv = dv + np.where(feasible, 0.0, 2.0 * b * np.sin(0.5 * missing))
    return dv, rp


@dataclass
class BurnEstimate:
    dv: float
    propellant: float
    burn_time: float
    final_mass: float


def rocket_equation(m0: float, dv: float, isp: float, thrust: float | None = None) -> BurnEstimate:
    mf = m0 * np.exp(-dv / (isp * G0))
    prop = m0 - mf
    bt = prop / (thrust / (isp * G0)) if thrust else float("nan")
    return BurnEstimate(dv, float(prop), float(bt), float(mf))


def soi_radius(a: float, m_ratio: float) -> float:
    """Laplace sphere of influence a (m/M)^(2/5); m_ratio = mu_body / mu_parent."""
    return float(a * m_ratio ** 0.4)
