# SPDX-License-Identifier: BSD-3-Clause
"""Parts catalogue: propellants, engines, reaction control and aerosurfaces.

The engines are *class* models: their thrust, specific impulse, mass and
throttle range are rounded public figures of well-known engines (named in the
``analog`` field) so that vehicles built from them have realistic
performance; they are not manufacturer data. Any field can be overridden in a
rocket description file, and new parts can be registered at run time with
``register_engine`` or passed inline as a dict.
"""
from __future__ import annotations

import copy
from dataclasses import asdict, dataclass, field
from typing import Any

from ..constants import G0, P0


@dataclass
class Propellant:
    name: str
    oxidizer: str
    fuel: str
    rho_ox: float          # [kg/m^3]
    rho_fuel: float
    mixture_ratio: float   # oxidizer / fuel by mass; 0 = monopropellant (single tank)

    @property
    def bulk_density(self) -> float:
        if self.mixture_ratio <= 0:
            return self.rho_fuel
        mr = self.mixture_ratio
        return (1 + mr) / (mr / self.rho_ox + 1 / self.rho_fuel)


PROPELLANTS: dict[str, Propellant] = {
    "kerolox": Propellant("kerolox", "LOX", "RP-1", 1141.0, 810.0, 2.36),
    # Subcooled LOX (~66 K) and chilled RP-1 (~-7 C), as flown by Falcon 9 Full Thrust:
    # about 8 % more propellant in the same tanks.
    "kerolox_densified": Propellant("kerolox_densified", "LOX", "RP-1", 1230.0, 835.0, 2.36),
    "methalox": Propellant("methalox", "LOX", "CH4", 1141.0, 422.6, 3.6),
    # Subcooled LOX (~66 K) and methane (~95 K), as loaded on Starship: about 7 %
    # more propellant in the same tanks.
    "methalox_densified": Propellant("methalox_densified", "LOX", "CH4", 1230.0, 446.0, 3.6),
    "hydrolox": Propellant("hydrolox", "LOX", "LH2", 1141.0, 70.85, 6.0),
    "hypergolic": Propellant("hypergolic", "NTO", "MMH", 1440.0, 880.0, 1.65),
    "hydrazine": Propellant("hydrazine", "-", "N2H4", 1004.0, 1004.0, 0.0),
}


@dataclass
class EngineType:
    key: str
    analog: str
    propellant: str
    thrust_vac: float            # at 100 % throttle [N]
    isp_vac: float               # [s]
    thrust_sl: float | None = None   # sea level; None: derived from exit_diameter
    exit_diameter: float = 1.0   # [m] (pressure thrust loss when thrust_sl is None; visuals)
    mass: float = 500.0          # [kg]
    length: float = 2.5          # gimbal point to nozzle exit [m]
    min_throttle: float = 0.4
    max_throttle: float = 1.0
    spool_tau: float = 0.25      # first-order throttle time constant [s]
    gimbal_deg: float = 5.0
    gimbal_rate_deg: float = 20.0
    restarts: int = 1            # ignitions available
    max_ambient_pressure: float = 1.2e5  # flow separation limit for vacuum nozzles [Pa]
    # Start transient: ignition command to the onset of thrust (turbopump
    # spin-up and ignition), before the spool-up. None: 0.35 s for pump-fed
    # engines (above 100 kN), 0.05 s for pressure-fed thrusters.
    start_delay: float | None = None

    @property
    def start_time(self) -> float:
        if self.start_delay is not None:
            return self.start_delay
        return 0.35 if self.thrust_vac > 1e5 else 0.05

    @property
    def exit_area(self) -> float:
        """Effective exit area so that F(p) = F_vac - p A_e."""
        if self.thrust_sl is not None:
            return (self.thrust_vac - self.thrust_sl) / P0
        import math
        return math.pi * (0.5 * self.exit_diameter) ** 2

    @property
    def mass_flow(self) -> float:
        return self.thrust_vac / (self.isp_vac * G0)

    def thrust_at(self, p_amb: float, throttle: float = 1.0) -> float:
        return max(throttle * self.thrust_vac - p_amb * self.exit_area, 0.0)

    def isp_at(self, p_amb: float) -> float:
        return self.thrust_at(p_amb) / (self.mass_flow * G0)


ENGINES: dict[str, EngineType] = {
    "nz-k1": EngineType("nz-k1", "Merlin 1D (sea level)", "kerolox", 914e3, 311.0, thrust_sl=845e3,
                        exit_diameter=0.92, mass=470.0, length=2.9, min_throttle=0.40,
                        gimbal_deg=5.0, gimbal_rate_deg=20.0, restarts=4),
    "nz-k1v": EngineType("nz-k1v", "Merlin 1D Vacuum", "kerolox", 981e3, 348.0, exit_diameter=3.3,
                         mass=490.0, length=4.1, min_throttle=0.39, gimbal_deg=5.0,
                         gimbal_rate_deg=10.0, restarts=4, max_ambient_pressure=2.0e4),
    "nz-m2": EngineType("nz-m2", "Raptor 2 (sea level)", "methalox", 2.40e6, 347.0, thrust_sl=2.26e6,
                        exit_diameter=1.3, mass=1630.0, length=3.1, min_throttle=0.40,
                        gimbal_deg=15.0, gimbal_rate_deg=30.0, restarts=5),
    "nz-m2v": EngineType("nz-m2v", "Raptor 2 Vacuum", "methalox", 2.53e6, 380.0, exit_diameter=2.3,
                         mass=1700.0, length=4.6, min_throttle=0.40, gimbal_deg=0.0,
                         restarts=5, max_ambient_pressure=3.0e4),
    # Raptor 3: 250 tf at sea level, 330 s / 350 s, 1525 kg; the vacuum engine 275 tf
    # (its 380 s is the design figure). The vacuum nozzle runs full at sea level.
    "nz-m3": EngineType("nz-m3", "Raptor 3 (sea level)", "methalox", 2.60e6, 350.0, thrust_sl=2.45e6,
                        exit_diameter=1.3, mass=1525.0, length=3.1, min_throttle=0.40,
                        gimbal_deg=15.0, gimbal_rate_deg=30.0, restarts=6),
    "nz-m3v": EngineType("nz-m3v", "Raptor 3 Vacuum", "methalox", 2.70e6, 380.0, exit_diameter=2.4,
                         mass=1650.0, length=4.6, min_throttle=0.40, gimbal_deg=0.0,
                         restarts=6),
    "nz-h1v": EngineType("nz-h1v", "RL10B-2", "hydrolox", 110e3, 465.5, exit_diameter=2.15,
                         mass=300.0, length=4.2, min_throttle=0.30, gimbal_deg=4.0,
                         gimbal_rate_deg=10.0, restarts=15, max_ambient_pressure=1.0e4),
    "nz-h2": EngineType("nz-h2", "RS-25", "hydrolox", 2.279e6, 452.3, thrust_sl=1.860e6,
                        exit_diameter=2.4, mass=3527.0, length=4.3, min_throttle=0.67,
                        gimbal_deg=10.5, gimbal_rate_deg=20.0, restarts=1),
    "nz-e1": EngineType("nz-e1", "Rutherford (sea level)", "kerolox", 26.1e3, 327.0, thrust_sl=24.9e3,
                        exit_diameter=0.35, mass=35.0, length=0.9, min_throttle=0.5,
                        gimbal_deg=6.0, gimbal_rate_deg=30.0, restarts=1),
    "nz-e1v": EngineType("nz-e1v", "Rutherford Vacuum", "kerolox", 25.8e3, 343.0, exit_diameter=0.7,
                         mass=40.0, length=1.2, min_throttle=0.5, gimbal_deg=6.0,
                         gimbal_rate_deg=30.0, restarts=3, max_ambient_pressure=1.0e4),
    "nz-d1": EngineType("nz-d1", "Apollo LM descent engine", "hypergolic", 45.04e3, 311.0,
                        exit_diameter=1.5, mass=180.0, length=2.0, min_throttle=0.10,
                        spool_tau=0.3, gimbal_deg=6.0, gimbal_rate_deg=6.0, restarts=4),
    "nz-a1": EngineType("nz-a1", "Aestus", "hypergolic", 29.6e3, 324.0, exit_diameter=1.3,
                        mass=111.0, length=2.2, min_throttle=0.6, gimbal_deg=6.0,
                        gimbal_rate_deg=10.0, restarts=8, max_ambient_pressure=1.0e4),
    "nz-r4": EngineType("nz-r4", "R-4D apogee thruster", "hypergolic", 490.0, 312.0,
                        exit_diameter=0.15, mass=3.6, length=0.5, min_throttle=1.0,
                        gimbal_deg=0.0, restarts=1000, max_ambient_pressure=1.0e3),
}


@dataclass
class RCSType:
    key: str
    propellant: str
    isp: float
    thrust: float          # per thruster [N]


RCS_TYPES: dict[str, RCSType] = {
    "cold_gas_n2": RCSType("cold_gas_n2", "N2", 70.0, 900.0),
    "hydrazine": RCSType("hydrazine", "N2H4", 220.0, 440.0),
    "hypergolic": RCSType("hypergolic", "NTO/MMH", 290.0, 445.0),
    "methalox_hot_gas": RCSType("methalox_hot_gas", "GOX/GCH4", 300.0, 1.0e5),
}


@dataclass
class FinType:
    key: str
    cn_alpha: float        # normal-force slope per radian, on the planform area
    cd0: float             # zero-lift drag coefficient on the planform area
    mach: list[float] = field(default_factory=lambda: [0.0, 0.8, 1.0, 1.2, 2.0, 3.0, 5.0])
    mach_factor: list[float] = field(default_factory=lambda: [1.0, 1.05, 1.1, 1.0, 0.7, 0.5, 0.35])


FIN_TYPES: dict[str, FinType] = {
    "planar": FinType("planar", 3.5, 0.02),
    # Lattice fins: high normal force per planform area, transonic choking.
    "grid": FinType("grid", 4.5, 0.9, mach_factor=[1.0, 1.0, 0.55, 0.75, 0.95, 0.9, 0.8]),
    # Drag flaps (Starship-like): mostly drag at high incidence.
    "flap": FinType("flap", 2.0, 0.05, mach_factor=[1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]),
}


def engine(key_or_dict: str | dict[str, Any]) -> EngineType:
    """Engine from a catalogue key, a dict with ``type`` + overrides, or a full dict."""
    if isinstance(key_or_dict, EngineType):
        return key_or_dict
    if isinstance(key_or_dict, str):
        if key_or_dict not in ENGINES:
            raise ValueError(f"unknown engine '{key_or_dict}' (catalogue: {sorted(ENGINES)})")
        return copy.deepcopy(ENGINES[key_or_dict])
    d = dict(key_or_dict)
    base = d.pop("type", None)
    # (YAML 1.1 reads 3.0e5, with no sign in the exponent, as a string: numbers are
    # taken as numbers whatever they were written as.)
    num = {"float": float, "float | None": float, "int": int}
    kinds = {f: num.get(t) for f, t in EngineType.__annotations__.items()}
    d = {k: (kinds[k](v) if kinds.get(k) and isinstance(v, str) else v) for k, v in d.items()}
    if base is not None:
        e = engine(base)
        for k, v in d.items():
            if not hasattr(e, k):
                raise ValueError(f"engine field '{k}' does not exist")
            setattr(e, k, v)
        return e
    d.setdefault("key", d.get("name", "custom"))
    d.setdefault("analog", "custom")
    d.pop("name", None)
    return EngineType(**d)


def propellant(key: str | dict) -> Propellant:
    if isinstance(key, Propellant):
        return key
    if isinstance(key, dict):
        d = dict(key)
        base = d.pop("type", None)
        p = copy.deepcopy(PROPELLANTS[base]) if base else Propellant(**d)
        for k, v in d.items():
            setattr(p, k, v)
        return p
    if key not in PROPELLANTS:
        raise ValueError(f"unknown propellant '{key}' (catalogue: {sorted(PROPELLANTS)})")
    return copy.deepcopy(PROPELLANTS[key])


def register_engine(e: EngineType) -> None:
    ENGINES[e.key] = e


def catalogue() -> dict[str, Any]:
    """JSON-friendly catalogue for the web builder and docs."""
    return {
        "engines": {k: {**asdict(v), "exit_area": v.exit_area,
                        "thrust_sl_effective": v.thrust_at(P0), "isp_sl_effective": v.isp_at(P0)}
                    for k, v in ENGINES.items()},
        "propellants": {k: {**asdict(v), "bulk_density": v.bulk_density} for k, v in PROPELLANTS.items()},
        "rcs": {k: asdict(v) for k, v in RCS_TYPES.items()},
        "fins": {k: asdict(v) for k, v in FIN_TYPES.items()},
    }
