# SPDX-License-Identifier: BSD-3-Clause
"""Orientation of the bodies: IAU rotation elements (Archinal et al. 2011, Report
of the IAU Working Group on Cartographic Coordinates and Rotational Elements:
2009, Celest. Mech. Dyn. Astron. 109:101-135), without the small periodic terms.

A body's pole points at right ascension alpha0 and declination delta0 (ICRF, the
J2000 equator); its prime meridian lies W degrees east of the ascending node of
the body's equator on the ICRF equator, W = W0 + Wdot d (d: days past J2000 TDB).

Frames: a body's inertial frame has +z on the pole and +x on that node, so the
body-fixed frame of ``World`` (rot_z(theta0 + omega t)) is the IAU one when
theta0 = W0 and t counts seconds past J2000. The ephemerides (``ephemeris``) are
in the J2000 ecliptic frame: ``to_ecliptic(name)`` is the rotation taking a
body-inertial vector into it.
"""
from __future__ import annotations

import numpy as np

OBLIQUITY_J2000 = np.radians(23.43928)     # IAU 2006 mean obliquity at J2000

# alpha0, delta0 [deg, J2000 ICRF], W0 [deg], Wdot [deg/day]
IAU = {
    "sun": (286.13, 63.87, 84.176, 14.1844000),
    "mercury": (281.0097, 61.4143, 329.5469, 6.1385025),
    "venus": (272.76, 67.16, 160.20, -1.4813688),
    "earth": (0.00, 90.00, 190.147, 360.9856235),
    "moon": (269.9949, 66.5392, 38.3213, 13.17635815),
    "mars": (317.68143, 52.88650, 176.630, 350.89198226),
    "ceres": (291.418, 66.764, 170.650, 952.1532),
    "titan": (39.4827, 83.4279, 186.5855, 22.5769768),
}


def _eq_to_ecl() -> np.ndarray:
    """ICRF (J2000 equator) -> J2000 ecliptic."""
    c, s = np.cos(OBLIQUITY_J2000), np.sin(OBLIQUITY_J2000)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, s], [0.0, -s, c]])


def to_icrf(name: str) -> np.ndarray:
    """Columns: the body-inertial axes (x on the node, z on the pole) in ICRF."""
    a0, d0, _, _ = IAU[name]
    a, d = np.radians(a0), np.radians(d0)
    z = np.array([np.cos(d) * np.cos(a), np.cos(d) * np.sin(a), np.sin(d)])
    x = np.cross([0.0, 0.0, 1.0], z)
    n = np.linalg.norm(x)
    x = np.array([1.0, 0.0, 0.0]) if n < 1e-12 else x / n
    y = np.cross(z, x)
    return np.stack([x, y, z], 1)


def to_ecliptic(name: str) -> np.ndarray:
    """Rotation taking body-inertial vectors into the J2000 ecliptic frame."""
    return _eq_to_ecl() @ to_icrf(name)


def prime_meridian(name: str) -> tuple[float, float]:
    """(theta0 [rad] at J2000, rotation rate [rad/s]) for ``World``."""
    _, _, w0, wd = IAU[name]
    return np.radians(w0), np.radians(wd) / 86400.0
