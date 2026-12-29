# SPDX-License-Identifier: BSD-3-Clause
"""The world a rocket flies in: a rotating central body (gravity with J2,
co-rotating atmosphere, winds and gusts), an optional site with terrain or a
moving deck, or free space with an optional local-frame acceleration (e.g.
Hill/Clohessy-Wiltshire dynamics for the asteroid-belt task).

Frames: inertial I is body-centred and non-rotating with +z on the spin axis;
the body-fixed frame F rotates about +z by theta(t) = theta0 + omega t.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

from ..celestial.bodies import CelestialBody
from ..celestial.terrain import Site
from ..mathx import cross, enu_basis, rot_z, unit


def _crater(e, n, hz, dzde, dzdn, centre, radii, depth):
    """Lower terrain (N,K) by an axisymmetric bowl: depth (N,B) at bin radii
    (B,) about centre (N,2), linear between bins, zero beyond the last."""
    de, dn = e - centre[:, 0:1], n - centre[:, 1:2]
    rho = np.sqrt(de * de + dn * dn)
    B = radii.size
    i = np.clip(np.searchsorted(radii, rho), 1, B - 1)
    r0, r1 = radii[i - 1], radii[i]
    d0, d1 = np.take_along_axis(depth, i - 1, 1), np.take_along_axis(depth, i, 1)
    w = np.clip((rho - r0) / (r1 - r0), 0.0, 1.0)
    dep = d0 + (d1 - d0) * w
    slope = np.where((rho > r0) & (rho < r1), (d1 - d0) / (r1 - r0), 0.0)     # d depth / d rho
    dep = np.where(rho < radii[0], depth[:, :1], np.where(rho > radii[-1], 0.0, dep))
    ur = 1.0 / np.maximum(rho, 1e-6)
    return hz - dep, dzde - slope * de * ur, dzdn - slope * dn * ur


@dataclass
class WindModel:
    """Steady wind profile in local ENU plus Ornstein-Uhlenbeck gusts.

    The profile is a jet: speed(h) = surface + (peak - surface) * exp(-((h - h_jet)/width)^2)
    blowing toward ``direction_deg`` (0 = north, 90 = east), veering by
    ``veer_deg_per_km`` with altitude (directional shear: a rising exhaust trail is
    twisted by it).
    """
    surface_speed: float = 0.0
    peak_speed: float = 0.0
    jet_altitude: float = 12000.0
    jet_width: float = 6000.0
    direction_deg: float = 90.0
    gust_sigma: float = 0.0       # RMS gust per axis near the ground [m/s]
    gust_tau: float = 3.0         # gust correlation time [s]
    gust_top: float = 20000.0     # gusts fade above this altitude
    veer_deg_per_km: float = 0.0  # change of the wind direction with altitude

    @property
    def active(self) -> bool:
        return self.peak_speed > 0 or self.surface_speed > 0 or self.gust_sigma > 0

    def steady(self, h: np.ndarray, direction: np.ndarray | None = None,
               scale: np.ndarray | None = None) -> np.ndarray:
        """East/North wind (N,2) at altitude h."""
        sp = self.surface_speed + (self.peak_speed - self.surface_speed) * np.exp(
            -((h - self.jet_altitude) / self.jet_width) ** 2)
        sp = np.where(h < 0, self.surface_speed, sp)
        if scale is not None:
            sp = sp * scale
        d = np.radians(self.direction_deg) if direction is None else direction
        d = d + np.radians(self.veer_deg_per_km) * np.maximum(h, 0.0) / 1000.0
        return np.stack([sp * np.sin(d), sp * np.cos(d)], axis=-1)


class World:
    def __init__(self, body: CelestialBody | None, site: Site | None = None, theta0: float = 0.0,
                 wind: WindModel | None = None, use_j2: bool = True,
                 extra_accel: Callable[[np.ndarray, np.ndarray, np.ndarray], np.ndarray] | None = None):
        self.body = body
        self.site = site
        self.theta0 = theta0
        self.wind = wind or WindModel()
        self.use_j2 = use_j2
        self.extra_accel = extra_accel
        self.omega = body.rotation_rate if body is not None else 0.0
        self.R = body.radius if body is not None else 0.0
        if site is not None and body is not None:
            self.site_F = site.position_fixed(body.radius)
            self.enu = site.enu()
        else:
            self.site_F = np.zeros(3)
            self.enu = np.eye(3)

    # ------------------------------------------------------------- frames
    def R_IF(self, t) -> np.ndarray:
        return rot_z(self.theta0 + self.omega * np.asarray(t, dtype=float))

    def to_fixed(self, x: np.ndarray, t: np.ndarray) -> np.ndarray:
        """Rotate inertial vectors into the body-fixed frame."""
        R = self.R_IF(t)
        return np.einsum("...ji,...j->...i", R, x)

    def to_inertial(self, x: np.ndarray, t: np.ndarray) -> np.ndarray:
        R = self.R_IF(t)
        return np.einsum("...ij,...j->...i", R, x)

    def corotation(self, r: np.ndarray) -> np.ndarray:
        return cross(np.array([0.0, 0.0, self.omega]), r)

    def site_state(self, t) -> tuple[np.ndarray, np.ndarray]:
        r = self.to_inertial(np.broadcast_to(self.site_F, np.shape(t) + (3,)), t)
        return r, self.corotation(r)

    def enu_to_inertial(self, pos_enu: np.ndarray, vel_enu: np.ndarray, t) -> tuple[np.ndarray, np.ndarray]:
        """Site-relative ENU position/velocity (velocity relative to the ground)."""
        rF = self.site_F + pos_enu @ self.enu
        vF = vel_enu @ self.enu
        r = self.to_inertial(rF, t)
        v = self.to_inertial(vF, t) + self.corotation(r)
        return r, v

    def inertial_to_enu(self, r: np.ndarray, v: np.ndarray, t) -> tuple[np.ndarray, np.ndarray]:
        rF = self.to_fixed(r, t)
        vF = self.to_fixed(v - self.corotation(r), t)
        return (rF - self.site_F) @ self.enu.T, vF @ self.enu.T

    def enu_matrix_inertial(self, t) -> np.ndarray:
        """Rows E, N, U of the site expressed in the inertial frame, (N,3,3)."""
        R = self.R_IF(t)
        return np.einsum("ij,...kj->...ik", self.enu, R)

    # ----------------------------------------------------------- physics
    def altitude(self, r: np.ndarray) -> np.ndarray:
        if self.body is None:
            return np.full(r.shape[:-1], 1e9)
        return np.linalg.norm(r, axis=-1) - self.R

    def atmosphere(self, r: np.ndarray):
        h = self.altitude(r)
        if self.body is None:
            z = np.zeros_like(h)
            return h, z, z, z + 3.0, z + 1.0
        rho, p, T, a = self.body.atmosphere(h)
        return h, rho, p, T, a

    def gravity(self, r: np.ndarray, v: np.ndarray | None = None, t=None) -> np.ndarray:
        g = np.zeros_like(r) if self.body is None else self.body.gravity(r, self.use_j2)
        if self.extra_accel is not None:
            g = g + self.extra_accel(r, v, t)
        return g

    def air_velocity(self, r: np.ndarray, t: np.ndarray, h: np.ndarray, gust: np.ndarray,
                     wind_dir: np.ndarray | None = None, wind_scale: np.ndarray | None = None) -> np.ndarray:
        """Inertial velocity of the air at r: co-rotation plus wind and gusts."""
        if self.body is None or not self.body.has_atmosphere:
            return np.zeros_like(r)
        va = self.corotation(r)
        if self.wind.active:
            up = unit(r)
            zax = np.array([0.0, 0.0, 1.0])
            east = cross(zax, up)
            east = unit(np.where((np.linalg.norm(east, axis=-1) < 1e-9)[..., None], np.array([0.0, 1.0, 0.0]), east))
            north = cross(up, east)
            en = self.wind.steady(h, wind_dir, wind_scale)
            fade = np.clip(1.0 - h / self.wind.gust_top, 0.0, 1.0)[..., None]
            va = va + en[..., :1] * east + en[..., 1:] * north + fade * gust
        return va

    # ----------------------------------------------------------- surface
    def surface(self, pts: np.ndarray, t: np.ndarray, tile: np.ndarray, deck_phase: np.ndarray, crater=None):
        """Ground under points (N,K,3) inertial.

        Returns gap (N,K) [m, >0 above ground], normal (N,K,3) inertial, surface
        velocity (N,K,3) inertial, and flags (N,K): 1 = solid ground, 2 = deck,
        3 = water (outside a deck, which a rocket does not survive). crater:
        (centre (N,2) east/north, bin radii (B,), depth (N,B)) of a plume-eroded
        bowl lowering the ground.
        """
        N, K = pts.shape[:2]
        flags = np.ones((N, K), dtype=int)
        if self.body is None:
            big = np.full((N, K), 1e12)
            return big, np.zeros((N, K, 3)), np.zeros((N, K, 3)), flags
        tt = np.broadcast_to(t[:, None], (N, K))
        rF = self.to_fixed(pts, tt)
        rn = np.linalg.norm(rF, axis=-1)
        up_F = rF / rn[..., None]
        if self.site is None:
            gap = rn - self.R
            nF = up_F
            vF = np.zeros_like(rF)
        else:
            d = rF - self.site_F
            e = d @ self.enu[0]
            n = d @ self.enu[1]
            base = self.R + self.site.altitude
            if self.site.terrain is not None:
                hz, dzde, dzdn = self.site.terrain.height(e, n, tile[:, None])
            else:
                hz = dzde = dzdn = np.zeros_like(e)
            if crater is not None:
                hz, dzde, dzdn = _crater(e, n, hz, dzde, dzdn, *crater)
            gap = rn - (base + hz)
            nF = unit(up_F - dzde[..., None] * self.enu[0] - dzdn[..., None] * self.enu[1])
            vF = np.zeros_like(rF)
            pl = self.site.platform
            if pl is not None:
                heave, roll, pitch, dh, dr, dp = pl.deck(tt, deck_phase[:, None])
                on = (np.abs(e) <= 0.5 * pl.width) & (np.abs(n) <= 0.5 * pl.length)
                # Deck plane: z = heave + roll*e... (roll about north, pitch about east).
                zd = heave - np.tan(roll) * e + np.tan(pitch) * n
                dzd = dh - dr * e + dp * n
                gap_deck = rn - (base + zd)
                n_deck = unit(up_F + np.tan(roll)[..., None] * self.enu[0] - np.tan(pitch)[..., None] * self.enu[1])
                gap = np.where(on, gap_deck, rn - base)  # sea level elsewhere
                nF = np.where(on[..., None], n_deck, up_F)
                vF = np.where(on[..., None], dzd[..., None] * up_F, 0.0)
                flags = np.where(on, 2, 3 if self.site.water_outside_platform else 1)
        normal = self.to_inertial(nF, tt)
        r_in = pts
        vs = self.to_inertial(vF, tt) + self.corotation(r_in)
        return gap, normal, vs, flags
