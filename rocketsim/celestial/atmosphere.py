# SPDX-License-Identifier: BSD-3-Clause
"""Atmosphere models: density, pressure, temperature and speed of sound.

Every model maps geometric altitude h [m] (array) to a tuple
``(rho [kg/m^3], p [Pa], T [K], a [m/s])`` of arrays with h's shape.

* ``US1976``      — U.S. Standard Atmosphere 1976: the seven geopotential
  layers to 86 km in closed form, tabulated density/temperature above (log-linear
  interpolation to 1000 km). The mean molecular mass is held at its sea-level
  value above 86 km, so p and a there are approximate (q is negligible).
* ``MarsGlenn``   — NASA Glenn Research Center engineering model of the Mars
  atmosphere (T and p fits from Mars Global Surveyor data), T clamped at 140 K.
* ``Tabulated``   — altitude table of T and p (Venus: VIRA, Seiff et al. 1985).
* ``Exponential`` — isothermal-scale-height model for Titan or custom
  bodies.
* ``Vacuum``      — airless bodies (Moon, Ceres, asteroids).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

_US76_R = 287.0531  # R*/M0 [J/(kg K)]
_US76_G0 = 9.80665
_US76_RE = 6356766.0  # radius used for geopotential altitude [m]
# Base geopotential altitude [m], base temperature [K], lapse rate [K/m], base pressure [Pa].
_US76_LAYERS = np.array([
    [0.0, 288.15, -0.0065, 101325.0],
    [11000.0, 216.65, 0.0, 22632.06],
    [20000.0, 216.65, 0.001, 5474.889],
    [32000.0, 228.65, 0.0028, 868.0187],
    [47000.0, 270.65, 0.0, 110.9063],
    [51000.0, 270.65, -0.0028, 66.93887],
    [71000.0, 214.65, -0.002, 3.956420],
])
_US76_TOP_H = 84852.0  # geopotential top of the closed-form layers (86 km geometric)
# Geometric altitude [km], density [kg/m^3], kinetic temperature [K] above 86 km.
_US76_UPPER = np.array([
    [86.0, 6.958e-6, 186.87],
    [90.0, 3.416e-6, 186.87],
    [100.0, 5.604e-7, 195.08],
    [110.0, 9.708e-8, 240.0],
    [120.0, 2.222e-8, 360.0],
    [130.0, 8.152e-9, 469.27],
    [140.0, 3.831e-9, 559.63],
    [150.0, 2.076e-9, 634.39],
    [160.0, 1.233e-9, 696.29],
    [180.0, 5.194e-10, 790.07],
    [200.0, 2.541e-10, 854.56],
    [250.0, 6.073e-11, 941.33],
    [300.0, 1.916e-11, 976.01],
    [350.0, 7.014e-12, 990.06],
    [400.0, 2.803e-12, 995.83],
    [450.0, 1.184e-12, 998.22],
    [500.0, 5.215e-13, 999.24],
    [600.0, 1.137e-13, 999.85],
    [700.0, 3.070e-14, 999.99],
    [800.0, 1.136e-14, 1000.0],
    [900.0, 5.759e-15, 1000.0],
    [1000.0, 3.561e-15, 1000.0],
])


class Atmosphere:
    """Base class. ``name`` identifies the model in configs and reports."""

    name = "atmosphere"
    top = 0.0  # altitude above which density is treated as zero [m]

    def __call__(self, h: np.ndarray):
        raise NotImplementedError

    def density(self, h: np.ndarray) -> np.ndarray:
        return self(h)[0]

    def describe(self) -> dict:
        return {"model": self.name}


class Vacuum(Atmosphere):
    name = "vacuum"

    def __call__(self, h):
        h = np.asarray(h, dtype=float)
        z = np.zeros_like(h)
        return z, z, z + 3.0, z + 1.0  # a = 1 m/s keeps Mach finite


class US1976(Atmosphere):
    name = "us1976"
    top = 1.0e6
    gamma = 1.4

    def __call__(self, h):
        h = np.asarray(h, dtype=float)
        hc = np.clip(h, -5000.0, self.top)
        H = _US76_RE * hc / (_US76_RE + hc)  # geopotential altitude
        low = H <= _US76_TOP_H
        idx = np.clip(np.searchsorted(_US76_LAYERS[:, 0], H, side="right") - 1, 0, 6)
        Hb, Tb, L, pb = (_US76_LAYERS[idx, k] for k in range(4))
        dH = H - Hb
        T_low = Tb + L * dH
        with np.errstate(divide="ignore", invalid="ignore"):
            p_grad = pb * (Tb / np.maximum(T_low, 1.0)) ** (_US76_G0 / (_US76_R * np.where(L == 0, 1.0, L)))
        p_iso = pb * np.exp(-_US76_G0 * dH / (_US76_R * Tb))
        p_low = np.where(L == 0.0, p_iso, p_grad)
        rho_low = p_low / (_US76_R * T_low)

        hk = hc / 1000.0
        logr = np.interp(hk, _US76_UPPER[:, 0], np.log(_US76_UPPER[:, 1]))
        T_up = np.interp(hk, _US76_UPPER[:, 0], _US76_UPPER[:, 2])
        rho_up = np.exp(logr)
        p_up = rho_up * _US76_R * T_up

        rho = np.where(low, rho_low, rho_up)
        p = np.where(low, p_low, p_up)
        T = np.where(low, T_low, T_up)
        rho = np.where(h > self.top, 0.0, rho)
        p = np.where(h > self.top, 0.0, p)
        a = np.sqrt(self.gamma * _US76_R * T)
        return rho, p, T, a


class MarsGlenn(Atmosphere):
    name = "mars_glenn"
    top = 2.0e5
    gamma = 1.29
    R = 192.1

    def __call__(self, h):
        h = np.asarray(h, dtype=float)
        hc = np.clip(h, -8000.0, self.top)
        T_c = np.where(hc > 7000.0, -23.4 - 0.00222 * hc, -31.0 - 0.000998 * hc)
        T = np.maximum(T_c + 273.15, 140.0)
        p = 699.0 * np.exp(-0.00009 * hc)
        rho = p / (self.R * T)
        rho = np.where(h > self.top, 0.0, rho)
        p = np.where(h > self.top, 0.0, p)
        return rho, p, T, np.sqrt(self.gamma * self.R * T)


@dataclass
class Exponential(Atmosphere):
    """rho = rho0 exp(-h/H); T falls linearly to T_min (troposphere-like)."""

    rho0: float = 1.225
    scale_height: float = 8500.0
    T0: float = 288.0
    lapse: float = 0.0       # [K/m]
    T_min: float = 150.0
    gas_constant: float = 287.0
    gamma_gas: float = 1.4
    top_altitude: float = 3.0e5
    label: str = "exponential"

    def __post_init__(self):
        self.name = self.label
        self.top = self.top_altitude

    def __call__(self, h):
        h = np.asarray(h, dtype=float)
        hc = np.clip(h, -5000.0, self.top)
        rho = self.rho0 * np.exp(-hc / self.scale_height)
        T = np.maximum(self.T0 - self.lapse * hc, self.T_min)
        p = rho * self.gas_constant * T
        rho = np.where(h > self.top, 0.0, rho)
        p = np.where(h > self.top, 0.0, p)
        return rho, p, T, np.sqrt(self.gamma_gas * self.gas_constant * T)

    def describe(self) -> dict:
        return {"model": self.name, "rho0": self.rho0, "scale_height": self.scale_height}


# Venus International Reference Atmosphere, low latitudes (Seiff et al. 1985, Adv.
# Space Res. 5(11):3-58), 0-100 km: altitude [km], temperature [degC], pressure [bar]
# as tabulated in the Wikipedia article "Atmosphere of Venus".
_VIRA = np.array([
    [0.0, 462.0, 92.10], [5.0, 424.0, 66.65], [10.0, 385.0, 47.39], [15.0, 348.0, 33.04],
    [20.0, 306.0, 22.52], [25.0, 264.0, 14.93], [30.0, 222.0, 9.851], [35.0, 180.0, 5.917],
    [40.0, 143.0, 3.501], [45.0, 110.0, 1.979], [50.0, 75.0, 1.066], [55.0, 27.0, 0.5314],
    [60.0, -10.0, 0.2357], [65.0, -30.0, 0.09765], [70.0, -43.0, 0.03690], [80.0, -76.0, 0.004760],
    [90.0, -104.0, 3.736e-4], [100.0, -112.0, 2.660e-5],
])
# Isobaric heat capacity of CO2 [J/(mol K)] against temperature [K] (NIST-JANAF):
# gamma falls from ~1.35 at the cloud tops to ~1.2 at the hot surface.
_CO2_CP = np.array([[200.0, 32.36], [298.15, 37.12], [500.0, 44.63], [700.0, 49.56], [800.0, 51.43]])


@dataclass
class Tabulated(Atmosphere):
    """Rows of altitude [m], temperature [K] and pressure [Pa]: pressure log-linear
    and temperature linear between rows, density from the ideal gas, gamma from a
    table of the isobaric heat capacity against temperature; isothermal above the
    last row (scale height R T / g_top), nothing above top_altitude."""

    z: np.ndarray
    T_tab: np.ndarray
    p_tab: np.ndarray
    gas_constant: float
    molar_mass: float              # [kg/mol], for gamma from the molar heat capacity
    cp_table: np.ndarray           # (T [K], cp [J/(mol K)]) rows
    g_top: float                   # gravity at the last row [m/s^2]
    top_altitude: float = 2.5e5
    label: str = "tabulated"

    def __post_init__(self):
        self.name = self.label
        self.top = self.top_altitude
        self.H_top = self.gas_constant * self.T_tab[-1] / self.g_top

    def __call__(self, h):
        h = np.asarray(h, dtype=float)
        hc = np.clip(h, self.z[0], self.top)
        flat = hc.ravel()
        T = np.interp(flat, self.z, self.T_tab)
        lnp = np.interp(flat, self.z, np.log(self.p_tab))
        above = flat > self.z[-1]
        lnp = np.where(above, np.log(self.p_tab[-1]) - (flat - self.z[-1]) / self.H_top, lnp)
        p = np.exp(lnp).reshape(h.shape)
        T = T.reshape(h.shape)
        rho = p / (self.gas_constant * T)
        cp = np.interp(T, self.cp_table[:, 0], self.cp_table[:, 1]) / self.molar_mass
        gamma = cp / (cp - self.gas_constant)
        rho = np.where(h > self.top, 0.0, rho)
        p = np.where(h > self.top, 0.0, p)
        return rho, p, T, np.sqrt(gamma * self.gas_constant * T)

    def describe(self) -> dict:
        return {"model": self.name, "z_top": float(self.z[-1]), "H_top": float(self.H_top)}


def venus() -> Tabulated:
    # 96.5 % CO2, 3.5 % N2: 43.45 g/mol. Surface 735 K, 92.1 bar, ~65 kg/m^3.
    M = 0.04345
    return Tabulated(z=_VIRA[:, 0] * 1e3, T_tab=_VIRA[:, 1] + 273.15, p_tab=_VIRA[:, 2] * 1e5,
                     gas_constant=8.314462 / M, molar_mass=M, cp_table=_CO2_CP, g_top=8.58,
                     top_altitude=2.5e5, label="venus_vira")


def venus_exp() -> Exponential:
    # Surface 65 kg/m^3, 737 K, CO2; scale height 15.9 km (NASA Venus fact sheet).
    return Exponential(rho0=65.0, scale_height=15900.0, T0=737.0, lapse=0.0078, T_min=170.0,
                       gas_constant=188.9, gamma_gas=1.29, top_altitude=2.5e5, label="venus_exp")


def titan() -> Exponential:
    # Surface ~5.4 kg/m^3, 94 K, N2; engineering scale height 20 km near the surface.
    return Exponential(rho0=5.4, scale_height=20000.0, T0=94.0, lapse=0.0006, T_min=70.0,
                       gas_constant=296.8, gamma_gas=1.4, top_altitude=6.0e5, label="titan_exp")


def make(name: str | dict | None) -> Atmosphere:
    """Atmosphere from a config value (name or dict for ``Exponential``)."""
    if name is None or name in ("none", "vacuum"):
        return Vacuum()
    if isinstance(name, Atmosphere):
        return name
    if isinstance(name, dict):
        return Exponential(**name)
    table = {"us1976": US1976, "earth": US1976, "mars_glenn": MarsGlenn, "mars": MarsGlenn,
             "venus": venus, "venus_vira": venus, "venus_exp": venus_exp, "titan": titan, "titan_exp": titan}
    if name not in table:
        raise ValueError(f"unknown atmosphere model '{name}' (choose from {sorted(table)})")
    return table[name]()
