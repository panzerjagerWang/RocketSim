# SPDX-License-Identifier: BSD-3-Clause
"""Celestial bodies: gravity, rotation, atmosphere, surface conditions.

Values are IAU/JPL nominal figures (GM, mean or equatorial radius, J2,
sidereal rotation rate). Body-centred frames have +z on the spin axis; the
planet-fixed frame rotates about +z at ``rotation_rate`` (negative = retrograde).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from . import atmosphere as atm


@dataclass
class Regolith:
    """Loose surface material a rocket plume erodes (plume-surface interaction).

    tau_c: wall shear stress at which erosion starts [Pa]; v_bulk: speed the
    eroded mass leaves with (sets the erosion rate, Roberts 1963) [m/s];
    rho_bulk: bulk density (crater volume) [kg/m^3]; fines: mass fraction of
    fine dust, ejected at v_fines [m/s], with extinction cross-section kappa
    per kg [m^2/kg] (3 Q / (2 rho_grain d), Q ~ 2); settle: time the fines stay
    aloft around the vehicle [s] (0 where there is no air to hold them);
    cohesion [Pa] and friction_deg: soil strength, for the bearing capacity a
    jet core can exceed (deep cratering); permeability [m^2] and porosity: how
    fast the plume gas soaks into the soil and erupts when the jet lets go;
    hard_depth [m]: depth of a layer the jet can neither scour, push down nor
    charge with gas (ice-cemented ground, bedrock; inf: none within reach)."""
    tau_c: float
    v_bulk: float
    rho_bulk: float
    fines: float
    v_fines: float
    kappa: float
    settle: float = 0.0
    cohesion: float = 500.0
    friction_deg: float = 40.0
    permeability: float = 5e-12
    porosity: float = 0.5
    hard_depth: float = float("inf")
    # Grading above the hard layer: the loose soil compacts with depth. Properties
    # go from the surface values (cohesion, friction_deg, rho_bulk; tau_c scaled
    # with the cohesion) above grade[0] to (cohesion, friction_deg, rho) grade[2:]
    # below grade[1] [m]. None: uniform.
    grade: tuple | None = None
    # Layers instead: ((depth [m], cohesion [Pa], friction_deg, rho), ...) at
    # increasing depths; properties are interpolated linearly between them and
    # held beyond the first and last (tau_c scaled with the cohesion).
    layers: tuple | None = None
    # Coarse fraction as sieved: ((D_lo, D_hi [m], mass fraction), ...); the rest is
    # finer. A fragment moves where the wall shear exceeds Shields' threshold
    # (Simulator._plume_surface); the coarser ones stay behind as a lag that armours
    # the surface. rho_grain: density of the fragments [kg/m^3].
    coarse: tuple | None = None
    rho_grain: float = 3000.0
    # Rocks on the surface (Golombek & Rapp 1997): the cumulative fractional area
    # covered by rocks of diameter D or larger is F(D) = rock_k exp(-q D), with
    # q = rock_q[0] + rock_q[1] / rock_k [1/m] (Mars: 1.79, 0.152; the Moon, Li & Wu
    # 2018: 0.5648, 0.01285). Rocks are counted from rock_dmin [m]. None: no rocks.
    rock_k: float | None = None
    rock_q: tuple = (1.79, 0.152)
    rock_dmin: float = 0.03

    def rock_q_of_k(self):
        """The exponent q(k) of the rock model [1/m]."""
        return self.rock_q[0] + self.rock_q[1] / self.rock_k

    def rock_area(self, D):
        """Fraction of the ground covered by rocks of diameter D [m] or larger."""
        if not self.rock_k:
            return np.zeros_like(np.asarray(D, float))
        return self.rock_k * np.exp(-self.rock_q_of_k() * np.asarray(D, float))

    def rocks_between(self, D1, D2, n=48):
        """Number and mass of rocks per m^2 with diameters between D1 and D2 [m]
        (arrays): each rock of D covers pi D^2 / 4 and weighs rho_grain pi D^3 / 6."""
        D1, D2 = np.broadcast_arrays(np.asarray(D1, float), np.asarray(D2, float))
        if not self.rock_k:
            return np.zeros_like(D1), np.zeros_like(D1)
        q = self.rock_q_of_k()
        hi = np.maximum(D2, D1)
        u = np.linspace(0.0, 1.0, n)
        D = D1[..., None] * (hi / np.maximum(D1, 1e-9))[..., None] ** u        # log-spaced
        f = self.rock_k * q * np.exp(-q * D) / (0.25 * np.pi * D * D)           # number per m^2 per m
        num = np.trapezoid(f, D, axis=-1)
        g = lambda x: (1.0 + q * x) * np.exp(-q * x)
        mass = 2.0 / 3.0 * self.rho_grain * self.rock_k / q * (g(D1) - g(hi))
        return num, mass

    def coarse_classes(self, sub=4):
        """Representative diameters [m] and mass fractions of the coarse fraction,
        each sieve class split into `sub` log-uniform sub-classes."""
        if not self.coarse:
            return np.zeros(0), np.zeros(0)
        u = (np.arange(sub) + 0.5) / sub
        D = np.concatenate([lo * (hi / lo) ** u for lo, hi, _ in self.coarse])
        f = np.concatenate([np.full(sub, w / sub) for _, _, w in self.coarse])
        return D, f

    def at(self, z):
        """Cohesion [Pa], friction angle [deg], bulk density [kg/m^3] and erosion
        threshold [Pa] at depth z [m] (arrays)."""
        z = np.asarray(z, float)
        if self.layers is not None:
            zl, cl, fl, rl = (np.array(col, float) for col in zip(*self.layers))
            c = np.interp(z, zl, cl)
            return c, np.interp(z, zl, fl), np.interp(z, zl, rl), self.tau_c * c / max(self.cohesion, 1e-9)
        if self.grade is None:
            o = np.ones_like(z)
            return self.cohesion * o, self.friction_deg * o, self.rho_bulk * o, self.tau_c * o
        z1, z2, c2, f2, r2 = self.grade
        u = np.clip((z - z1) / (z2 - z1), 0.0, 1.0)
        s = u * u * (3.0 - 2.0 * u)
        c = self.cohesion + (c2 - self.cohesion) * s
        return c, self.friction_deg + (f2 - self.friction_deg) * s, self.rho_bulk + (r2 - self.rho_bulk) * s, \
            self.tau_c * c / max(self.cohesion, 1e-9)


# Lunar regolith: Apollo descents raised dust from ~30-40 m (eroded mass of
# order a tonne); Mars: fine (1-3 um) dust suspended by the thin air; Ceres:
# icy, slightly cohesive; Titan: organic sand in a dense atmosphere. Strength:
# lunar regolith 0.1-1 kPa cohesion, 40-45 deg (Apollo soil mechanics); Martian
# soils ~1 kPa, 30-35 deg (Viking, Phoenix). Permeability: lunar regolith
# ~1e-12-1e-11 m^2, Martian soils ~1e-11 m^2 (fine sand). Layers: the lunar
# maria regolith is 4-5 m deep over fractured bedrock; ice-cemented ground lies
# within ~1 m at the Martian mid-latitude sites proposed for crewed landings
# (SWIM ice maps; Phoenix's thrusters bared its ice table at ~5 cm, 68 N) and
# ~1 m down on Ceres (Dawn GRaND); Titan's organic sands have none.
# Grading: lunar regolith from ~0.5 kPa, 42 deg, 1.50 g/cm^3 in the top 10-15 cm
# to ~3 kPa, 52 deg, 1.74 g/cm^3 at 30-60 cm (Carrier, Olhoeft & Mendell 1991,
# Lunar Sourcebook).
# Mars, layered as measured at the InSight site by the HP3 mole's penetration
# attempts, the arm's scoop and its thermal sensors (Spohn et al. 2022,
# arXiv:2112.04438): ~1 cm of loose sand and dust (marginally stable scrape walls
# need >= 0.4 kPa); a ~20 cm duricrust, 0.5-1.2 MPa to penetrate, cohesion 5.8 kPa
# from a scoop-cut wall (4-25 kPa from the penetration), ~1100 kg/m^3; ~10 cm of
# unconsolidated sand, ~1300 kg/m^3; below ~31 cm a gravelly layer with ~15 % rock
# (5.3 MPa to penetrate), ~1600 kg/m^3. Friction 30-40 deg (30 deg from the scoop
# forces). The sand's and the gravel's cohesion were not measured: 0.4 and 1 kPa
# are taken. Then the ice table of a mid-latitude crewed site at 1 m.
# Titan, as met by Huygens (Zarnecki et al. 2005; Atkinson et al. 2010; Lorenz
# et al. 2009 via Schroeder, Karkoschka & Lorenz 2012): a ~7 mm fluffy coating
# like light snow over damp, cohesive sand of ~2 mm grains; the probe's 18 g stop
# on ~1 m^2 means ~50 kPa of bearing strength, which this bearing-capacity model
# gives with ~1.0 kPa of cohesion at 30 deg and ~900 kg/m^3 (organic grains with
# liquid methane in the pores).
# Lunar coarse fraction: the mean of the 14 sieved Apollo 11-17 soils (McKay,
# Fruland & Heiken 1974, via Fernandes & Wurz 2011, Table 1; the rake-like
# samples 15400 and 70180, 74-83 % > 10 mm, left out): 1-2 mm 3.9 %, 2-4 mm 2.8 %,
# 4-10 mm 2.8 %, > 10 mm 2.6 % (taken as 10-40 mm, what a scoop holds); fragments
# of 3.1 g/cm^3 (Lunar Sourcebook specific gravity).
REGOLITH = {
    "moon": Regolith(1.0, 30.0, 1500.0, 0.2, 300.0, 190.0, cohesion=520.0, friction_deg=42.0, hard_depth=4.5,
                     # Lunar Sourcebook layer values (0-15, 15-30, 30-60 cm) at their mid-depths.
                     layers=((0.075, 520.0, 42.0, 1500.0), (0.225, 1000.0, 48.0, 1660.0),
                             (0.45, 3100.0, 53.5, 1740.0)),
                     coarse=((1e-3, 2e-3, 0.0386), (2e-3, 4e-3, 0.0281), (4e-3, 1e-2, 0.0281),
                             (1e-2, 4e-2, 0.0263)), rho_grain=3100.0,
                     # Rocks above the sieve: k = 1.15 % along the Yutu traverse at the
                     # Chang'E-3 mare site (Li & Wu 2018, JGR Planets 123, 1061).
                     rock_k=0.0115, rock_q=(0.5648, 0.01285), rock_dmin=0.04),
    # (Rocks: 3 % of the ground covered, InSight's near field; Phoenix 2 %, Spirit 5 %:
    # Golombek et al. 2021, Earth Space Sci. 8, e2021EA001959.)
    "mars": Regolith(0.5, 20.0, 1200.0, 0.3, 50.0, 400.0, settle=20.0, cohesion=400.0, friction_deg=30.0,
                     permeability=1e-11, hard_depth=1.0, rock_k=0.03,
                     # InSight: drift, duricrust 1-21 cm, sand to 31 cm, gravel (sharp contacts).
                     layers=((0.0, 400.0, 30.0, 1200.0), (0.010, 400.0, 30.0, 1200.0),
                             (0.012, 5800.0, 35.0, 1100.0), (0.210, 5800.0, 35.0, 1100.0),
                             (0.215, 400.0, 30.0, 1300.0), (0.310, 400.0, 30.0, 1300.0),
                             (0.315, 1000.0, 40.0, 1600.0))),
    "ceres": Regolith(2.0, 30.0, 1300.0, 0.1, 200.0, 190.0, cohesion=1500.0, friction_deg=35.0, permeability=1e-12,
                      hard_depth=1.0),
    "vesta": Regolith(1.0, 30.0, 1500.0, 0.2, 300.0, 190.0, cohesion=500.0, friction_deg=42.0, hard_depth=4.5,
                     grade=(0.1, 0.45, 3000.0, 52.0, 1740.0)),
    "titan": Regolith(0.2, 5.0, 450.0, 0.05, 5.0, 100.0, settle=60.0, cohesion=100.0, friction_deg=25.0,
                      permeability=1e-11, porosity=0.4,
                      # Huygens: fluffy coating to 7 mm, damp cohesive sand below.
                      layers=((0.0, 100.0, 25.0, 450.0), (0.007, 100.0, 25.0, 450.0),
                              (0.009, 1000.0, 30.0, 900.0)),
                      # Rounded cobbles of water ice, 4-15 cm in the DISR surface image
                      # (PIA07232; the two by the probe 15 and 4 cm at 85 cm): ~15 % of
                      # the near field covered from 4 cm up, a few % above 10 cm (an
                      # estimate from the image; no count was published).
                      rock_k=0.33, rock_q=(20.0, 0.0), rock_dmin=0.04, rho_grain=950.0),
}


@dataclass
class CelestialBody:
    name: str
    mu: float                    # GM [m^3/s^2]
    radius: float                # reference radius [m]
    j2: float = 0.0
    rotation_rate: float = 0.0   # sidereal [rad/s], about +z of the body frame
    atmosphere: atm.Atmosphere = field(default_factory=atm.Vacuum)
    sutton_graves_k: float = 1.7415e-4  # stagnation heating constant [kg^0.5/m]
    surface_pressure: float = 0.0
    parent: str | None = None    # body it orbits ("sun" for planets)
    color: str = "#888888"       # visualisation only
    min_flyby_altitude: float = 200e3
    landing_dv_estimate: float | None = None  # orbit-to-surface delta-v for route planning [m/s]
    regolith: Regolith | None = None          # erodible surface (None: rock, ice, ocean or no surface)

    # ------------------------------------------------------------------ gravity
    def gravity(self, r: np.ndarray, use_j2: bool = True) -> np.ndarray:
        """Gravitational acceleration at body-centred position(s) r, (...,3)."""
        r = np.asarray(r, dtype=float)
        rn2 = np.einsum("...i,...i->...", r, r)
        rn = np.sqrt(rn2)
        g = -self.mu * r / (rn2 * rn)[..., None]
        if use_j2 and self.j2 != 0.0:
            z2 = (r[..., 2] / rn) ** 2
            k = 1.5 * self.j2 * self.mu * self.radius ** 2 / rn2 ** 2.5
            gx = k * r[..., 0] * (5.0 * z2 - 1.0)
            gy = k * r[..., 1] * (5.0 * z2 - 1.0)
            gz = k * r[..., 2] * (5.0 * z2 - 3.0)
            g = g + np.stack([gx, gy, gz], axis=-1)
        return g

    def surface_gravity(self) -> float:
        return self.mu / self.radius ** 2

    def circular_speed(self, altitude: float) -> float:
        return float(np.sqrt(self.mu / (self.radius + altitude)))

    def escape_speed(self, altitude: float = 0.0) -> float:
        return float(np.sqrt(2.0 * self.mu / (self.radius + altitude)))

    @property
    def has_atmosphere(self) -> bool:
        return not isinstance(self.atmosphere, atm.Vacuum)

    def rotation_vector(self) -> np.ndarray:
        return np.array([0.0, 0.0, self.rotation_rate])

    def describe(self) -> dict[str, Any]:
        return {"name": self.name, "mu": self.mu, "radius": self.radius, "j2": self.j2,
                "rotation_rate": self.rotation_rate, "atmosphere": self.atmosphere.describe(),
                "surface_gravity": self.surface_gravity()}


def _bodies() -> dict[str, CelestialBody]:
    out = {
        "sun": CelestialBody("sun", 1.32712440018e20, 6.957e8, color="#ffcc33",
                             min_flyby_altitude=5e9),
        "mercury": CelestialBody("mercury", 2.2031868e13, 2.4397e6, 6.0e-5, 1.2400e-6,
                                 parent="sun", color="#9e9e9e", landing_dv_estimate=3300.0),
        "venus": CelestialBody("venus", 3.24858592e14, 6.0518e6, 4.458e-6, -2.9924e-7,
                               atm.venus(), 1.896e-4, 9.2e6, parent="sun", color="#e6c27a",
                               min_flyby_altitude=300e3),
        "earth": CelestialBody("earth", 3.986004418e14, 6.378137e6, 1.08262668e-3,
                               7.2921159e-5, atm.US1976(), 1.7415e-4, 101325.0, parent="sun",
                               color="#3b7dd8", min_flyby_altitude=300e3),
        "moon": CelestialBody("moon", 4.9048695e12, 1.7374e6, 2.0330e-4, 2.6616995e-6,
                              parent="earth", color="#bdbdbd", min_flyby_altitude=50e3,
                              landing_dv_estimate=1900.0),
        "mars": CelestialBody("mars", 4.282837e13, 3.3962e6, 1.96045e-3, 7.0882181e-5,
                              atm.MarsGlenn(), 1.9027e-4, 699.0, parent="sun", color="#c1440e",
                              min_flyby_altitude=200e3, landing_dv_estimate=900.0),
        "ceres": CelestialBody("ceres", 6.26325e10, 4.697e5, 0.0, 1.9234e-4, parent="sun",
                               color="#8d8d8d", min_flyby_altitude=20e3, landing_dv_estimate=520.0),
        "vesta": CelestialBody("vesta", 1.7288e10, 2.627e5, 0.0, 3.2687e-4, parent="sun",
                               color="#a1887f", min_flyby_altitude=20e3, landing_dv_estimate=300.0),
        "jupiter": CelestialBody("jupiter", 1.26686534e17, 7.1492e7, 1.4736e-2, 1.7585e-4,
                                 parent="sun", color="#d8ca9d", min_flyby_altitude=6.0e6),
        "saturn": CelestialBody("saturn", 3.7931187e16, 6.0268e7, 1.6298e-2, 1.6378e-4,
                                parent="sun", color="#e3d9a6", min_flyby_altitude=6.0e6),
        "uranus": CelestialBody("uranus", 5.793939e15, 2.5559e7, 3.343e-3, -1.0124e-4,
                                parent="sun", color="#9fd8e3", min_flyby_altitude=2.0e6),
        "neptune": CelestialBody("neptune", 6.836529e15, 2.4764e7, 3.411e-3, 1.0834e-4,
                                 parent="sun", color="#4b70dd", min_flyby_altitude=2.0e6),
        "pluto": CelestialBody("pluto", 8.696e11, 1.1883e6, 0.0, -1.1386e-5, parent="sun",
                               color="#cdb79e", min_flyby_altitude=50e3, landing_dv_estimate=1400.0),
        "titan": CelestialBody("titan", 8.9781e12, 2.57473e6, 3.15e-5, 4.5608e-6, atm.titan(),
                               1.75e-4, 1.467e5, parent="saturn", color="#d9a441",
                               landing_dv_estimate=400.0),
        "europa": CelestialBody("europa", 3.2027e12, 1.5608e6, 4.355e-4, 2.0477e-5,
                                parent="jupiter", color="#cfc0a3", landing_dv_estimate=1700.0),
    }
    for name, reg in REGOLITH.items():
        out[name].regolith = reg
    return out


BODIES: dict[str, CelestialBody] = _bodies()


def get(name: str | CelestialBody) -> CelestialBody:
    if isinstance(name, CelestialBody):
        return name
    key = name.lower()
    if key not in BODIES:
        raise ValueError(f"unknown body '{name}' (choose from {sorted(BODIES)})")
    # Fresh instance so a task may edit it without touching the registry.
    return _bodies()[key]


def custom(name: str, mu: float, radius: float, **kw: Any) -> CelestialBody:
    """A user-defined body; ``atmosphere`` may be a model name or Exponential kwargs."""
    if "atmosphere" in kw and not isinstance(kw["atmosphere"], atm.Atmosphere):
        kw["atmosphere"] = atm.make(kw["atmosphere"])
    return CelestialBody(name, mu, radius, **kw)
