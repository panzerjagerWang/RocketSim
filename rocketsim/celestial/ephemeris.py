# SPDX-License-Identifier: BSD-3-Clause
"""Planetary systems with analytic (Keplerian) ephemerides.

``solar_system()`` uses the JPL "Keplerian Elements for Approximate Positions
of the Major Planets" (E. M. Standish, Table 1, valid 1800-2050 AD): mean
elements and their rates in the J2000 ecliptic frame, accurate to roughly
arc-minutes for the inner planets. Asteroid elements are approximate
osculating values and the Moon uses mean elements with nodal/apsidal
precession — good enough for mission design studies, not for navigation.

``trappist1()`` is an exoplanet system (star mass and planet periods from
Agol et al. 2021, circular coplanar orbits assumed) for route-planning
studies among "other stars' planets".

Time ``t`` is seconds past J2000 (TDB ~ TT). Positions are relative to the
system's central body, in metres, in the system's reference frame.
"""
from __future__ import annotations

import datetime as _dt
from dataclasses import dataclass, field
from typing import Iterable

import numpy as np

from ..constants import AU, DAY, DEG, J2000_JD, JULIAN_CENTURY
from ..orbits import kepler
from . import bodies as _bodies


def t_from_date(date: str | _dt.datetime) -> float:
    """Seconds past J2000 for an ISO date/time (UTC treated as TT)."""
    if isinstance(date, str):
        date = _dt.datetime.fromisoformat(date)
    if date.tzinfo is not None:
        date = date.astimezone(_dt.timezone.utc).replace(tzinfo=None)
    j2000 = _dt.datetime(2000, 1, 1, 12, 0, 0)
    return (date - j2000).total_seconds()


def date_from_t(t: float) -> str:
    j2000 = _dt.datetime(2000, 1, 1, 12, 0, 0)
    return (j2000 + _dt.timedelta(seconds=float(t))).strftime("%Y-%m-%d %H:%M")


def jd_from_t(t):
    return J2000_JD + np.asarray(t, dtype=float) / DAY


@dataclass
class KeplerOrbit:
    """Mean elements at J2000 plus linear rates per Julian century.

    Angles in degrees as in the JPL table: a [m], e, i, L (mean longitude),
    varpi (longitude of perihelion), Omega (longitude of the ascending node).
    """
    a: float
    e: float
    i: float
    L: float
    varpi: float
    node: float
    da: float = 0.0
    de: float = 0.0
    di: float = 0.0
    dL: float = 0.0
    dvarpi: float = 0.0
    dnode: float = 0.0

    def elements(self, t) -> tuple[np.ndarray, ...]:
        T = np.asarray(t, dtype=float) / JULIAN_CENTURY
        a = self.a + self.da * T
        e = self.e + self.de * T
        i = (self.i + self.di * T) * DEG
        L = (self.L + self.dL * T) * DEG
        varpi = (self.varpi + self.dvarpi * T) * DEG
        node = (self.node + self.dnode * T) * DEG
        argp = varpi - node
        M = (L - varpi) % (2 * np.pi)
        return a, e, i, node % (2 * np.pi), argp % (2 * np.pi), M

    def state(self, t, mu: float) -> tuple[np.ndarray, np.ndarray]:
        a, e, i, node, argp, M = self.elements(t)
        nu = kepler.mean_to_true(M, e)
        return kepler.elements_to_state(a, e, i, node, argp, nu, mu)


@dataclass
class SystemBody:
    body: _bodies.CelestialBody
    orbit: KeplerOrbit | None    # None for the central body
    parent: str | None = None    # None -> orbits the central body


@dataclass
class PlanetarySystem:
    name: str
    central: _bodies.CelestialBody
    members: dict[str, SystemBody] = field(default_factory=dict)
    frame: str = "ecliptic J2000"

    def __contains__(self, name: str) -> bool:
        return name in self.members or name == self.central.name

    @property
    def names(self) -> list[str]:
        return list(self.members)

    def body(self, name: str) -> _bodies.CelestialBody:
        if name == self.central.name:
            return self.central
        return self.members[name].body

    def state(self, name: str, t) -> tuple[np.ndarray, np.ndarray]:
        """State of a body relative to the central body at time(s) t."""
        if name == self.central.name:
            z = np.zeros(np.shape(t) + (3,))
            return z, z.copy()
        m = self.members[name]
        if m.parent is None:
            return m.orbit.state(t, self.central.mu)
        pr, pv = self.state(m.parent, t)
        r, v = m.orbit.state(t, self.members[m.parent].body.mu)
        return pr + r, pv + v

    def position(self, name: str, t) -> np.ndarray:
        return self.state(name, t)[0]

    def soi(self, name: str, t: float = 0.0) -> float:
        m = self.members[name]
        mu_parent = self.central.mu if m.parent is None else self.members[m.parent].body.mu
        a = float(m.orbit.elements(t)[0])
        return float(a * (m.body.mu / mu_parent) ** 0.4)

    def period(self, name: str) -> float:
        m = self.members[name]
        mu_parent = self.central.mu if m.parent is None else self.members[m.parent].body.mu
        return float(kepler.period(m.orbit.a, mu_parent))

    def primaries(self) -> list[str]:
        """Bodies orbiting the central body directly."""
        return [k for k, m in self.members.items() if m.parent is None]

    def gravity(self, r: np.ndarray, t: float, bodies: Iterable[str] | None = None) -> np.ndarray:
        """N-body acceleration at central-body-relative position(s) r.

        Includes the indirect term (acceleration of the central body by each
        perturber) so the frame stays centred on the central body.
        """
        acc = self.central.gravity(r, use_j2=False)
        for name in (bodies if bodies is not None else self.primaries()):
            mu = self.members[name].body.mu
            rb = self.position(name, t)
            d = rb - r
            dn = np.linalg.norm(d, axis=-1, keepdims=True)
            acc = acc + mu * (d / dn ** 3 - rb / np.linalg.norm(rb) ** 3)
        return acc

    def describe(self) -> dict:
        out = {"name": self.name, "central": self.central.name, "frame": self.frame, "bodies": {}}
        for k, m in self.members.items():
            out["bodies"][k] = {"mu": m.body.mu, "radius": m.body.radius,
                                "a_au": (m.orbit.a / AU) if m.orbit else 0.0,
                                "parent": m.parent or self.central.name, "color": m.body.color}
        return out


# Standish Table 1 (1800-2050): a [AU], e, I, L, long.peri, long.node [deg]; rates per century.
_STANDISH = {
    "mercury": ((0.38709927, 0.20563593, 7.00497902, 252.25032350, 77.45779628, 48.33076593),
                (0.00000037, 0.00001906, -0.00594749, 149472.67411175, 0.16047689, -0.12534081)),
    "venus": ((0.72333566, 0.00677672, 3.39467605, 181.97909950, 131.60246718, 76.67984255),
              (0.00000390, -0.00004107, -0.00078890, 58517.81538729, 0.00268329, -0.27769418)),
    "earth": ((1.00000261, 0.01671123, -0.00001531, 100.46457166, 102.93768193, 0.0),
              (0.00000562, -0.00004392, -0.01294668, 35999.37244981, 0.32327364, 0.0)),
    "mars": ((1.52371034, 0.09339410, 1.84969142, -4.55343205, -23.94362959, 49.55953891),
             (0.00001847, 0.00007882, -0.00813131, 19140.30268499, 0.44441088, -0.29257343)),
    "jupiter": ((5.20288700, 0.04838624, 1.30439695, 34.39644051, 14.72847983, 100.47390909),
                (-0.00011607, -0.00013253, -0.00183714, 3034.74612775, 0.21252668, 0.20469106)),
    "saturn": ((9.53667594, 0.05386179, 2.48599187, 49.95424423, 92.59887831, 113.66242448),
               (-0.00125060, -0.00050991, 0.00193609, 1222.49362201, -0.41897216, -0.28867794)),
    "uranus": ((19.18916464, 0.04725744, 0.77263783, 313.23810451, 170.95427630, 74.01692503),
               (-0.00196176, -0.00004397, -0.00242939, 428.48202785, 0.40805281, 0.04240589)),
    "neptune": ((30.06992276, 0.00859048, 1.77004347, -55.12002969, 44.96476227, 131.78422574),
                (0.00026291, 0.00005105, 0.00035372, 218.45945325, -0.32241464, -0.00508664)),
    "pluto": ((39.48211675, 0.24882730, 17.14001206, 238.92903833, 224.06891629, 110.30393684),
              (-0.00031596, 0.00005170, 0.00004818, 145.20780515, -0.04062942, -0.01183482)),
}

# Approximate osculating elements of large main-belt asteroids, epoch J2000:
# a [AU], e, i, Omega, omega, M [deg]; mean motion follows from Kepler's law.
_ASTEROIDS = {
    "ceres": (2.7675, 0.0758, 10.593, 80.305, 73.597, 6.07),
    "vesta": (2.3615, 0.0887, 7.134, 103.851, 151.198, 340.20),
}


def _orbit_from_elements(a_au, e, i, node, argp, M0, mu_central) -> KeplerOrbit:
    a = a_au * AU
    n = np.sqrt(mu_central / a ** 3)  # rad/s
    varpi = node + argp
    L = varpi + M0
    dL = np.degrees(n) * JULIAN_CENTURY
    return KeplerOrbit(a, e, i, L, varpi, node, dL=dL)


def solar_system(include: Iterable[str] | None = None) -> PlanetarySystem:
    """Sun-centred system with Standish planets, the Moon and two asteroids."""
    sun = _bodies.get("sun")
    sys = PlanetarySystem("solar_system", sun)
    for name, (el, rate) in _STANDISH.items():
        a, e, i, L, varpi, node = el
        da, de, di, dL, dvarpi, dnode = rate
        orb = KeplerOrbit(a * AU, e, i, L, varpi, node, da * AU, de, di, dL, dvarpi, dnode)
        sys.members[name] = SystemBody(_bodies.get(name), orb)
    for name, el in _ASTEROIDS.items():
        sys.members[name] = SystemBody(_bodies.get(name), _orbit_from_elements(*el, sun.mu))
    # Moon about Earth: mean elements (ecliptic), nodal period 18.6 yr, apsidal 8.85 yr.
    moon = KeplerOrbit(384400e3, 0.0549, 5.145, 218.316, 83.353, 125.045,
                       dL=481267.881, dvarpi=4069.014, dnode=-1934.136)
    sys.members["moon"] = SystemBody(_bodies.get("moon"), moon, parent="earth")
    if include is not None:
        keep = set(include)
        sys.members = {k: v for k, v in sys.members.items() if k in keep}
    return sys


# TRAPPIST-1 (Agol et al. 2021): orbital periods [d], planet mass [Earth], radius [Earth].
_TRAPPIST = {
    "trappist1b": (1.510826, 1.374, 1.116),
    "trappist1c": (2.421937, 1.308, 1.097),
    "trappist1d": (4.049219, 0.388, 0.788),
    "trappist1e": (6.101013, 0.692, 0.920),
    "trappist1f": (9.207540, 1.039, 1.045),
    "trappist1g": (12.352446, 1.321, 1.129),
    "trappist1h": (18.772866, 0.326, 0.755),
}


def trappist1() -> PlanetarySystem:
    """Seven Earth-sized planets of the M8 dwarf TRAPPIST-1 (circular, coplanar)."""
    mu_sun = _bodies.get("sun").mu
    mu_earth = _bodies.get("earth").mu
    r_earth = 6.371e6
    star = _bodies.custom("trappist1", 0.0898 * mu_sun, 0.1192 * 6.957e8, color="#ff7043",
                          min_flyby_altitude=2e7)
    sys = PlanetarySystem("trappist1", star, frame="TRAPPIST-1 orbital plane")
    rng = np.random.default_rng(1)  # fixed, documented phases
    colors = ["#b0bec5", "#90a4ae", "#a1887f", "#4fc3f7", "#81c784", "#4db6ac", "#9575cd"]
    for (name, (P, m, R)), col in zip(_TRAPPIST.items(), colors):
        mu = m * mu_earth
        a = (star.mu * (P * DAY / (2 * np.pi)) ** 2) ** (1 / 3)
        L0 = float(rng.uniform(0, 360))
        orb = KeplerOrbit(a, 0.0, 0.0, L0, 0.0, 0.0, dL=360.0 * JULIAN_CENTURY / (P * DAY))
        body = _bodies.custom(name, mu, R * r_earth, parent="trappist1", color=col,
                              min_flyby_altitude=150e3, landing_dv_estimate=0.95 * np.sqrt(mu / (R * r_earth)))
        sys.members[name] = SystemBody(body, orb)
    return sys


def from_dict(cfg: dict) -> PlanetarySystem:
    """User-defined system. Example::

        name: my_system
        central: {name: star, mu: 1.3e20, radius: 7e8}
        bodies:
          - {name: p1, mu: 4e14, radius: 6.4e6, a_au: 1.0, e: 0.01, i: 0, node: 0, argp: 0, M0: 0}
    """
    c = cfg["central"]
    central = _bodies.custom(c["name"], float(c["mu"]), float(c["radius"]))
    sys = PlanetarySystem(cfg.get("name", "custom"), central, frame=cfg.get("frame", "custom"))
    for b in cfg.get("bodies", []):
        body = _bodies.custom(b["name"], float(b["mu"]), float(b["radius"]),
                              atmosphere=b.get("atmosphere"), color=b.get("color", "#888888"),
                              min_flyby_altitude=float(b.get("min_flyby_altitude", 200e3)),
                              landing_dv_estimate=b.get("landing_dv_estimate"))
        orb = _orbit_from_elements(float(b["a_au"]), float(b.get("e", 0.0)), float(b.get("i", 0.0)),
                                   float(b.get("node", 0.0)), float(b.get("argp", 0.0)),
                                   float(b.get("M0", 0.0)), central.mu)
        sys.members[b["name"]] = SystemBody(body, orb)
    return sys


def get(name: str | dict | PlanetarySystem) -> PlanetarySystem:
    if isinstance(name, PlanetarySystem):
        return name
    if isinstance(name, dict):
        return from_dict(name)
    table = {"solar_system": solar_system, "solar": solar_system, "trappist1": trappist1,
             "trappist-1": trappist1}
    if name not in table:
        raise ValueError(f"unknown system '{name}' (choose from {sorted(table)})")
    return table[name]()
