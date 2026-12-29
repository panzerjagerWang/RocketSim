# SPDX-License-Identifier: BSD-3-Clause
"""Launch/landing sites, procedural terrain and moving landing platforms.

A ``Site`` fixes a point on a rotating body (latitude, longitude, altitude
above the reference sphere) and carries an optional terrain heightfield in the
site's local East-North-Up (ENU) tangent plane and an optional moving deck
(``Platform``, e.g. an autonomous drone ship).

Terrain is a stack of K tiles (one per random seed) so that a batch of
environments can land on different ground: each environment holds a tile
index. Heights are bilinearly interpolated; outside a tile the ground is the
tile's edge value.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..mathx import enu_basis


@dataclass
class TerrainParams:
    size: float = 4000.0          # tile side [m], centred on the site
    resolution: float = 5.0       # grid spacing [m]
    crater_density: float = 0.0   # craters with D > d_min per km^2
    crater_d_min: float = 10.0
    crater_d_max: float = 400.0
    crater_slope: float = 2.0     # cumulative SFD N(>D) ~ D^-slope
    boulder_density: float = 0.0  # boulders per km^2 (radius 0.5-3 m)
    roughness: float = 0.0        # RMS of fractal relief [m]
    roughness_beta: float = 3.0   # spectral exponent of the relief
    regional_slope_deg: float = 0.0
    clear_radius: float = 0.0     # keep a smooth disk of this radius at the site (a pad)


class Terrain:
    """K heightfield tiles, shape (K, n, n), heights in metres above the site."""

    def __init__(self, params: TerrainParams | None = None, tiles: int = 1, seed: int = 0):
        self.params = params or TerrainParams()
        p = self.params
        self.n = int(round(p.size / p.resolution)) + 1
        self.half = 0.5 * p.size
        self.res = p.resolution
        self.flat = (p.crater_density == 0 and p.boulder_density == 0 and p.roughness == 0
                     and p.regional_slope_deg == 0)
        if self.flat:
            self.h = np.zeros((1, 2, 2))
            self.n = 2
            self.res = p.size
        else:
            self.h = np.stack([self._generate(np.random.default_rng(seed + 7919 * k))
                               for k in range(tiles)])
        self.tiles = self.h.shape[0]

    # ----------------------------------------------------------- generation
    def _generate(self, rng: np.random.Generator) -> np.ndarray:
        p = self.params
        n = self.n
        ax = np.linspace(-self.half, self.half, n)
        E, N = np.meshgrid(ax, ax, indexing="xy")  # h[row=north, col=east]
        h = np.zeros((n, n))
        if p.roughness > 0:
            kx = np.fft.fftfreq(n, d=self.res)
            K = np.sqrt(kx[None, :] ** 2 + kx[:, None] ** 2)
            K[0, 0] = np.inf
            spec = (rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))) * K ** (-p.roughness_beta / 2)
            relief = np.real(np.fft.ifft2(spec))
            relief *= p.roughness / max(relief.std(), 1e-12)
            h += relief
        if p.crater_density > 0:
            area_km2 = (p.size / 1000.0) ** 2
            count = rng.poisson(p.crater_density * area_km2)
            u = rng.uniform(size=count)
            dmin, dmax, s = p.crater_d_min, p.crater_d_max, p.crater_slope
            # Inverse CDF of a truncated power law N(>D) ~ D^-s.
            D = (dmin ** -s - u * (dmin ** -s - dmax ** -s)) ** (-1.0 / s)
            ce = rng.uniform(-self.half, self.half, count)
            cn = rng.uniform(-self.half, self.half, count)
            for d, x0, y0 in zip(D, ce, cn):
                R = 0.5 * d
                win = int(np.ceil(2.0 * R / self.res)) + 1
                i0 = int(round((y0 + self.half) / self.res))
                j0 = int(round((x0 + self.half) / self.res))
                rs = slice(max(i0 - win, 0), min(i0 + win + 1, n))
                cs = slice(max(j0 - win, 0), min(j0 + win + 1, n))
                rr = np.hypot(E[rs, cs] - x0, N[rs, cs] - y0) / R
                depth, rim = 0.2 * d, 0.036 * d
                bowl = np.where(rr < 1.0, (rr ** 2 - 1.0) * depth + rim, 0.0)
                outer = np.where(rr >= 1.0, rim * rr ** -3.0, 0.0)
                h[rs, cs] += bowl + np.where(rr < 2.0, outer, 0.0)
        if p.boulder_density > 0:
            area_km2 = (p.size / 1000.0) ** 2
            count = rng.poisson(p.boulder_density * area_km2)
            rad = rng.uniform(0.5, 3.0, count)
            be = rng.uniform(-self.half, self.half, count)
            bn = rng.uniform(-self.half, self.half, count)
            for rb, x0, y0 in zip(rad, be, bn):
                win = int(np.ceil(2.0 * rb / self.res)) + 1
                i0 = int(round((y0 + self.half) / self.res))
                j0 = int(round((x0 + self.half) / self.res))
                rs = slice(max(i0 - win, 0), min(i0 + win + 1, n))
                cs = slice(max(j0 - win, 0), min(j0 + win + 1, n))
                d2 = (E[rs, cs] - x0) ** 2 + (N[rs, cs] - y0) ** 2
                h[rs, cs] += 0.8 * rb * np.exp(-d2 / (rb * rb))
        if p.regional_slope_deg:
            ang = rng.uniform(0, 2 * np.pi)
            g = np.tan(np.radians(p.regional_slope_deg))
            h += g * (np.cos(ang) * E + np.sin(ang) * N)
        if p.clear_radius > 0:
            rr = np.hypot(E, N)
            w = np.clip((rr - p.clear_radius) / max(p.clear_radius, 1.0), 0.0, 1.0)
            w = w * w * (3 - 2 * w)
            h = h * w
        h -= h[n // 2, n // 2]  # the site itself sits at height 0
        return h

    # -------------------------------------------------------------- queries
    def height(self, e: np.ndarray, n: np.ndarray, tile: np.ndarray | int = 0
               ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Height and gradient (dh/de, dh/dn) at ENU coordinates; broadcasts."""
        e = np.asarray(e, dtype=float)
        n = np.asarray(n, dtype=float)
        if self.flat:
            z = np.zeros(np.broadcast(e, n).shape)
            return z, z.copy(), z.copy()
        tile = np.broadcast_to(np.asarray(tile, dtype=int), np.broadcast(e, n).shape)
        x = np.clip((e + self.half) / self.res, 0.0, self.n - 1.000001)
        y = np.clip((n + self.half) / self.res, 0.0, self.n - 1.000001)
        j = np.floor(x).astype(int)
        i = np.floor(y).astype(int)
        fx = x - j
        fy = y - i
        h = self.h
        h00 = h[tile, i, j]
        h01 = h[tile, i, j + 1]
        h10 = h[tile, i + 1, j]
        h11 = h[tile, i + 1, j + 1]
        z = (h00 * (1 - fx) * (1 - fy) + h01 * fx * (1 - fy) + h10 * (1 - fx) * fy + h11 * fx * fy)
        dzdx = ((h01 - h00) * (1 - fy) + (h11 - h10) * fy) / self.res
        dzdy = ((h10 - h00) * (1 - fx) + (h11 - h01) * fx) / self.res
        return z, dzdx, dzdy

    def hazard_map(self, tile: int = 0, footprint: float = 10.0, max_slope_deg: float = 10.0,
                   max_roughness: float = 0.5) -> dict[str, np.ndarray]:
        """Slope [deg], roughness [m] and a safe mask over the tile grid.

        Slope is the tilt of a plane fitted over the lander footprint; roughness
        the largest deviation from that plane (rocks, crater rims).
        """
        if self.flat:
            z = np.zeros((2, 2))
            return {"slope_deg": z, "roughness": z, "safe": z == 0, "res": self.res, "half": self.half}
        h = self.h[tile]
        k = max(int(round(0.5 * footprint / self.res)), 1)
        from numpy.lib.stride_tricks import sliding_window_view as swv
        pad = np.pad(h, k, mode="edge")
        win = swv(pad, (2 * k + 1, 2 * k + 1))
        mean = win.mean(axis=(-1, -2))
        gy, gx = np.gradient(h, self.res)
        slope = np.degrees(np.arctan(np.hypot(gx, gy)))
        # Plane through the window centre with the local gradient.
        off = np.arange(-k, k + 1) * self.res
        OE, ON = np.meshgrid(off, off, indexing="xy")
        plane = mean[..., None, None] + gx[..., None, None] * OE + gy[..., None, None] * ON
        rough = np.abs(win - plane).max(axis=(-1, -2))
        safe = (slope < max_slope_deg) & (rough < max_roughness)
        return {"slope_deg": slope, "roughness": rough, "safe": safe, "res": self.res, "half": self.half}


@dataclass
class Platform:
    """Floating deck (drone ship) moving on the sea surface around the site."""
    length: float = 91.0           # along north [m]
    width: float = 52.0            # along east [m]
    deck_height: float = 2.0       # above sea level [m]
    heave_amp: float = 0.6
    heave_period: float = 9.0
    roll_amp_deg: float = 1.5
    roll_period: float = 11.0
    pitch_amp_deg: float = 0.8
    pitch_period: float = 8.0
    drift_speed: float = 0.0       # station-keeping drift [m/s]

    def deck(self, t: np.ndarray, phase: np.ndarray) -> tuple[np.ndarray, ...]:
        """Heave [m], roll, pitch [rad] and their rates at time t (per env)."""
        w_h = 2 * np.pi / self.heave_period
        w_r = 2 * np.pi / self.roll_period
        w_p = 2 * np.pi / self.pitch_period
        heave = self.deck_height + self.heave_amp * np.sin(w_h * t + phase)
        dheave = self.heave_amp * w_h * np.cos(w_h * t + phase)
        roll = np.radians(self.roll_amp_deg) * np.sin(w_r * t + 1.3 * phase)
        droll = np.radians(self.roll_amp_deg) * w_r * np.cos(w_r * t + 1.3 * phase)
        pitch = np.radians(self.pitch_amp_deg) * np.sin(w_p * t + 0.7 * phase)
        dpitch = np.radians(self.pitch_amp_deg) * w_p * np.cos(w_p * t + 0.7 * phase)
        return heave, roll, pitch, dheave, droll, dpitch


@dataclass
class Site:
    name: str = "site"
    lat_deg: float = 0.0
    lon_deg: float = 0.0
    altitude: float = 0.0          # above the body's reference radius [m]
    pad_radius: float = 20.0       # success radius around the target [m]
    terrain: Terrain | None = None
    platform: Platform | None = None
    water_outside_platform: bool = True
    _cache: dict = field(default_factory=dict, repr=False)

    @property
    def lat(self) -> float:
        return np.radians(self.lat_deg)

    @property
    def lon(self) -> float:
        return np.radians(self.lon_deg)

    def enu(self) -> np.ndarray:
        """Rows E, N, U in the body-fixed frame."""
        if "enu" not in self._cache:
            self._cache["enu"] = enu_basis(self.lat, self.lon)
        return self._cache["enu"]

    def position_fixed(self, radius: float) -> np.ndarray:
        """Site position in the body-fixed frame [m]."""
        return (radius + self.altitude) * self.enu()[2]

    def describe(self) -> dict:
        out = {"name": self.name, "lat_deg": self.lat_deg, "lon_deg": self.lon_deg,
               "altitude": self.altitude, "pad_radius": self.pad_radius}
        if self.platform is not None:
            out["platform"] = {"length": self.platform.length, "width": self.platform.width}
        if self.terrain is not None and not self.terrain.flat:
            out["terrain"] = {"size": self.terrain.params.size, "tiles": self.terrain.tiles}
        return out


# ------------------------------------------------------------------ presets
def terrain_preset(name: str) -> TerrainParams:
    presets = {
        "flat": TerrainParams(),
        "lunar_mare": TerrainParams(crater_density=60.0, crater_d_min=8.0, crater_d_max=300.0,
                                    boulder_density=150.0, roughness=0.4, regional_slope_deg=1.0),
        "lunar_highland": TerrainParams(crater_density=150.0, crater_d_min=8.0, crater_d_max=600.0,
                                        boulder_density=400.0, roughness=1.5, regional_slope_deg=3.0),
        "mars_plain": TerrainParams(crater_density=20.0, crater_d_min=10.0, crater_d_max=300.0,
                                    boulder_density=300.0, roughness=0.6, regional_slope_deg=1.0),
        "titan_dunes": TerrainParams(roughness=3.0, roughness_beta=4.0, regional_slope_deg=0.5),
        # Venera 13/14 sites: rolling volcanic plains, flat slabs of rock and soil between.
        "venus_plains": TerrainParams(crater_density=0.0, boulder_density=200.0, roughness=0.4,
                                      roughness_beta=3.5, regional_slope_deg=1.5),
        "asteroid_rubble": TerrainParams(crater_density=80.0, crater_d_min=6.0, crater_d_max=200.0,
                                         boulder_density=1500.0, roughness=1.0, regional_slope_deg=4.0),
    }
    if name not in presets:
        raise ValueError(f"unknown terrain preset '{name}' (choose from {sorted(presets)})")
    return presets[name]
