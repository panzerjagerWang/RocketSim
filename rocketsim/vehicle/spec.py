# SPDX-License-Identifier: BSD-3-Clause
"""Rocket Description Format (RDF): the rocket's "URDF".

A rocket is a stack of stages (serial, bottom first) plus optional side
boosters and a payload section. Each stage is a rigid link that carries parts:
propellant tanks, engine mounts (gimbal joints), aerosurfaces (fin/grid-fin/
flap hinge joints), landing legs (deploy joints) and reaction control. Stage
separation, fairing jettison and payload release are the rocket's discrete
"joints". The format is plain YAML/JSON; see ``rockets/*.yaml`` and
``docs/rocket_description_format.md``.

Stations ``s`` are metres along the body axis measured from the aft plane of
the FIRST stage (s = 0), positive toward the nose. Within a stage the YAML uses
stage-relative stations (0 = that stage's aft plane); the parser converts them.
"""
from __future__ import annotations

import copy
import json
import math
import pathlib
from dataclasses import dataclass, field
from typing import Any

from . import catalog

ROCKET_DIR = pathlib.Path(__file__).resolve().parents[2] / "rockets"


class SpecError(ValueError):
    """Invalid rocket description (message names the offending field)."""


def _req(d: dict, key: str, where: str):
    if key not in d:
        raise SpecError(f"{where}: missing required field '{key}'")
    return d[key]


def _num(v, where: str, positive: bool = False, nonneg: bool = False) -> float:
    try:
        x = float(v)
    except (TypeError, ValueError):
        raise SpecError(f"{where}: expected a number, got {v!r}") from None
    if not math.isfinite(x):
        raise SpecError(f"{where}: must be finite")
    if positive and x <= 0:
        raise SpecError(f"{where}: must be > 0 (got {x})")
    if nonneg and x < 0:
        raise SpecError(f"{where}: must be >= 0 (got {x})")
    return x


@dataclass
class EngineMountSpec:
    engine: catalog.EngineType
    count: int = 1
    layout: str = "single"           # single | ring | center_ring | custom
    ring_radius: float = 0.0
    azimuth_deg: float = 0.0
    mount_station: float = 1.0       # gimbal point, stage-relative
    gimbal: str = "all"              # all | none | center
    positions: list[tuple[float, float]] = field(default_factory=list)  # (y, z) per engine

    def layout_positions(self) -> list[tuple[float, float]]:
        if self.layout == "custom":
            return [tuple(p) for p in self.positions]
        if self.layout == "single":
            if self.count != 1:
                raise SpecError(f"engine layout 'single' needs count 1 (got {self.count})")
            return [(0.0, 0.0)]
        if self.layout == "ring":
            return self._ring(self.count)
        if self.layout in ("center_ring", "octaweb"):
            return [(0.0, 0.0)] + self._ring(self.count - 1)
        raise SpecError(f"engine layout '{self.layout}' unknown (single|ring|center_ring|custom)")

    def _ring(self, n: int) -> list[tuple[float, float]]:
        a0 = math.radians(self.azimuth_deg)
        return [(self.ring_radius * math.cos(a0 + 2 * math.pi * k / n),
                 self.ring_radius * math.sin(a0 + 2 * math.pi * k / n)) for k in range(n)]

    def gimbaled(self) -> list[bool]:
        pos = self.layout_positions()
        if self.gimbal in ("all", True):
            return [True] * len(pos)
        if self.gimbal in ("none", False):
            return [False] * len(pos)
        if self.gimbal == "center":
            return [math.hypot(*p) < 1e-6 for p in pos]
        raise SpecError(f"gimbal '{self.gimbal}' unknown (all|none|center)")


@dataclass
class TankSpec:
    propellant: catalog.Propellant
    mass: float                     # loaded propellant per stage instance [kg]
    capacity: float                 # [kg]
    bottom: float = 0.5             # stage-relative station of the lower tank bottom
    order: str = "oxidizer_low"     # oxidizer_low | fuel_low
    ullage: float = 0.03
    # Damping ratio of the first lateral slosh mode (ring baffles 0.02-0.05,
    # smooth walls ~0.002).
    slosh_damping: float = 0.03
    # Propellant management device (surface-tension vanes, diaphragm, bladder):
    # the outlet stays wetted in weightlessness, so a start needs no settling.
    # None: storable spacecraft propellants (hypergolic, hydrazine) have one,
    # cryogenic and kerosene stages do not.
    propellant_management: bool | None = None

    @property
    def has_pmd(self) -> bool:
        if self.propellant_management is not None:
            return bool(self.propellant_management)
        return self.propellant.name in ("hypergolic", "hydrazine")

    def lengths(self, radius: float) -> tuple[float, float]:
        """(lower tank, upper tank) lengths at capacity incl. ullage [m]."""
        area = math.pi * radius ** 2
        p = self.propellant
        if p.mixture_ratio <= 0:
            return self.capacity / (p.rho_fuel * area) * (1 + self.ullage), 0.0
        ox = self.capacity * p.mixture_ratio / (1 + p.mixture_ratio)
        fu = self.capacity / (1 + p.mixture_ratio)
        l_ox = ox / (p.rho_ox * area) * (1 + self.ullage)
        l_fu = fu / (p.rho_fuel * area) * (1 + self.ullage)
        return (l_ox, l_fu) if self.order == "oxidizer_low" else (l_fu, l_ox)


@dataclass
class FinSpec:
    kind: str = "planar"            # planar | grid | flap
    count: int = 4
    station: float = 1.0            # stage-relative station of the fin's pressure centre
    span: float = 1.0
    chord: float = 1.0
    azimuth_deg: float = 45.0       # azimuth of the first fin about +x from +y
    movable: bool = True
    max_deflection_deg: float = 20.0
    rate_deg_s: float = 40.0
    mass: float = 100.0             # each
    cn_alpha: float = 0.0           # 0: catalogue value
    cd0: float = -1.0               # <0: catalogue value
    azimuths_deg: list[float] = field(default_factory=list)  # explicit list overrides count
    # Stowed (inside an aeroshell) until its stage is the bottom one: in the flow only
    # once the stages below have gone (a Venera lander's aerobraking disk).
    stowed: bool = False

    @property
    def area(self) -> float:
        return self.span * self.chord

    def angles(self) -> list[float]:
        if self.azimuths_deg:
            return [math.radians(a) for a in self.azimuths_deg]
        return [math.radians(self.azimuth_deg) + 2 * math.pi * k / self.count for k in range(self.count)]


@dataclass
class LegSpec:
    count: int = 4
    attach_station: float = 8.0     # stage-relative hinge station
    foot_station: float = -1.0      # stage-relative station of the deployed foot
    foot_radius: float = 6.0        # radial distance of the deployed foot
    azimuth_deg: float = 45.0
    mass: float = 500.0             # each
    deploy_time: float = 2.5
    stiffness: float | str = "auto"  # [N/m] per leg; auto: 0.15 m deflection under landed weight
    damping_ratio: float = 0.7
    stroke: float = 0.6             # crush stroke before bottoming out [m]
    max_load: float = 0.0           # [N] per leg; 0: 4 g of landed weight shared by all legs
    friction: float = 0.6
    drag_area: float = 1.0          # deployed, each [m^2]


@dataclass
class RCSSpec:
    type: str = "cold_gas_n2"
    thrust: float = 0.0             # per thruster; 0 = catalogue value
    isp: float = 0.0
    stations: list[float] = field(default_factory=list)  # stage-relative
    propellant_mass: float = 100.0
    mass: float = 50.0


@dataclass
class ParachuteSpec:
    cd_area: float = 100.0          # C_D * S fully inflated [m^2]
    station: float = -1.0           # stage-relative attachment; <0 = stage top
    mass: float = 50.0
    inflation_time: float = 2.0
    max_deploy_q: float = 3000.0    # [Pa] above which the canopy fails
    max_deploy_mach: float = 2.2


@dataclass
class HeatShieldSpec:
    """A blunt aeroshell at the stage's base, flown base first: its pressure force
    acts along the relative wind through the centre of curvature (a sphere's
    centre), not at the base edge as a slender body's would (and the stack behind
    it rides in its wake)."""
    cd: float = 1.0                 # hypersonic drag coefficient on the shield's frontal area (sphere ~0.92, 70 deg sphere-cone ~1.65)
    cp_station: float = -1.0        # stage-relative centre of pressure; <0: the stage's radius above its base


@dataclass
class NoseSpec:
    shape: str = "ogive"            # ogive | cone | blunt | none
    length: float = 0.0             # within the stage's/fairing's length


@dataclass
class StageSpec:
    name: str
    length: float
    diameter: float
    structure_mass: float
    mount: str = "serial"           # serial | side
    count: int = 1                  # side boosters: instances
    offset: float = 0.0             # side boosters: radial offset of their axis
    azimuth_deg: float = 90.0       # side boosters: azimuth of the first booster
    aft_station: float = 0.0        # side boosters: absolute station of their aft plane
    tanks: TankSpec | None = None
    engines: list[EngineMountSpec] = field(default_factory=list)
    fins: list[FinSpec] = field(default_factory=list)
    legs: LegSpec | None = None
    rcs: RCSSpec | None = None
    parachute: ParachuteSpec | None = None
    heat_shield: HeatShieldSpec | None = None
    nose: NoseSpec = field(default_factory=lambda: NoseSpec("none", 0.0))
    groups: dict[str, list[int]] = field(default_factory=dict)
    color: str = "#e0e0e0"
    bending_stiffness: float = 0.0  # EI [N m^2] of the stage as a beam; 0: from the structure mass
    # Centre of the structure's mass above the aft plane [m]; None: mid-length. The
    # mass is spread symmetrically about it, as far as the nearer end.
    structure_station: float | None = None
    s0: float = 0.0                 # absolute station of the aft plane (parser)

    def structure_span(self) -> tuple[float, float]:
        """Centre and half-length of the structure's mass, from the aft plane [m]."""
        c = 0.5 * self.length if self.structure_station is None else self.structure_station
        return c, min(c, self.length - c)

    @property
    def radius(self) -> float:
        return 0.5 * self.diameter

    @property
    def num_engines(self) -> int:
        return sum(len(m.layout_positions()) for m in self.engines)

    @property
    def propellant_mass(self) -> float:
        return (self.tanks.mass if self.tanks else 0.0) * self.count

    def dry_mass(self) -> float:
        m = self.structure_mass
        m += sum(len(e.layout_positions()) * e.engine.mass for e in self.engines)
        m += sum(f.mass * len(f.angles()) for f in self.fins)
        if self.legs:
            m += self.legs.mass * self.legs.count
        if self.rcs:
            m += self.rcs.mass
        if self.parachute:
            m += self.parachute.mass
        return m * self.count


@dataclass
class PayloadItemSpec:
    name: str
    mass: float
    length: float = 2.0
    diameter: float = 1.5
    station: float = 0.0            # absolute centre (parser)


@dataclass
class FairingSpec:
    length: float = 10.0
    diameter: float = 4.0
    mass: float = 1500.0
    nose_fraction: float = 0.4
    shape: str = "ogive"


@dataclass
class PayloadSpec:
    adapter_mass: float = 0.0
    fairing: FairingSpec | None = None
    items: list[PayloadItemSpec] = field(default_factory=list)
    # Payload bay inside the top stage: its floor above that stage's aft plane [m].
    # None: the items stand on top of the stack (under a fairing).
    bay_station: float | None = None
    # Release: speed [m/s] along a body axis ("x" forward out of the adapter, "y"/"z"
    # sideways through a bay door).
    eject_speed: float = 0.6
    eject_axis: str = "x"
    base: float = 0.0               # absolute station of the payload base (parser)

    @property
    def mass(self) -> float:
        return self.adapter_mass + sum(i.mass for i in self.items) + (self.fairing.mass if self.fairing else 0.0)


@dataclass
class RocketSpec:
    name: str
    description: str = ""
    stages: list[StageSpec] = field(default_factory=list)
    payload: PayloadSpec = field(default_factory=PayloadSpec)
    source: str = ""
    raw: dict = field(default_factory=dict, repr=False)

    @property
    def serial(self) -> list[StageSpec]:
        return [s for s in self.stages if s.mount == "serial"]

    @property
    def side(self) -> list[StageSpec]:
        return [s for s in self.stages if s.mount == "side"]

    @property
    def length(self) -> float:
        top = self.serial[-1].s0 + self.serial[-1].length
        if self.payload.fairing:
            top = max(top, self.payload.base + self.payload.fairing.length)
        return top

    def stage(self, name: str) -> StageSpec:
        for s in self.stages:
            if s.name == name:
                return s
        raise KeyError(name)

    def gross_mass(self) -> float:
        return sum(s.dry_mass() + s.propellant_mass + (s.rcs.propellant_mass * s.count if s.rcs else 0.0)
                   for s in self.stages) + self.payload.mass

    def to_dict(self) -> dict:
        return copy.deepcopy(self.raw)

    def subset(self, stage_names: list[str], keep_payload: bool | None = None,
               name: str | None = None) -> "RocketSpec":
        """A new spec made of some serial stages (e.g. the booster alone for
        recovery, or the upper stage plus payload for orbital tasks). Station
        origin moves to the lowest kept stage."""
        raw = copy.deepcopy(self.raw)
        names = set(stage_names)
        raw["stages"] = [s for s in raw["stages"] if s["name"] in names]
        if not raw["stages"]:
            raise SpecError("subset: no stage kept")
        top_kept = self.serial[-1].name in names
        if keep_payload is None:
            keep_payload = top_kept
        if not keep_payload:
            raw.pop("payload", None)
        raw["name"] = name or f"{self.name} [{'+'.join(stage_names)}]"
        return parse(raw, source=self.source)


# --------------------------------------------------------------------- parse
def _parse_engines(lst, where: str) -> list[EngineMountSpec]:
    out = []
    for k, e in enumerate(lst or []):
        w = f"{where}.engines[{k}]"
        if isinstance(e, str):
            e = {"type": e}
        e = dict(e)
        eng_fields = {}
        for f in ("thrust_vac", "isp_vac", "thrust_sl", "exit_diameter", "mass", "length",
                  "min_throttle", "max_throttle", "spool_tau", "gimbal_deg", "gimbal_rate_deg",
                  "restarts", "max_ambient_pressure", "propellant", "analog", "key", "start_delay"):
            if f in e:
                eng_fields[f] = e.pop(f)
        etype = e.pop("type", None)
        try:
            if etype is None:
                eng = catalog.engine(eng_fields)
            else:
                eng = catalog.engine({"type": etype, **eng_fields})
        except (ValueError, TypeError) as exc:
            raise SpecError(f"{w}: {exc}") from None
        count = int(e.pop("count", 1))
        layout = e.pop("layout", "single" if count == 1 else "ring")
        m = EngineMountSpec(eng, count, layout, float(e.pop("ring_radius", 0.0)),
                            float(e.pop("azimuth_deg", 0.0)), float(e.pop("mount_station", 1.0)),
                            e.pop("gimbal", "all"), [tuple(p) for p in e.pop("positions", [])])
        if e:
            raise SpecError(f"{w}: unknown field(s) {sorted(e)}")
        if layout == "custom" and len(m.positions) != count:
            raise SpecError(f"{w}: custom layout needs {count} positions")
        m.layout_positions()
        m.gimbaled()
        out.append(m)
    return out


def _parse_tanks(d, where: str) -> TankSpec | None:
    if not d:
        return None
    d = dict(d)
    w = f"{where}.tanks"
    prop = catalog.propellant(d.pop("type", d.pop("propellant", "kerolox")))
    if "mixture_ratio" in d:
        prop.mixture_ratio = _num(d.pop("mixture_ratio"), f"{w}.mixture_ratio", nonneg=True)
    mass = _num(_req(d, "mass", w), f"{w}.mass", nonneg=True)
    d.pop("mass")
    cap = _num(d.pop("capacity", mass), f"{w}.capacity", nonneg=True)
    if cap < mass:
        raise SpecError(f"{w}: capacity {cap} < loaded mass {mass}")
    t = TankSpec(prop, mass, cap, float(d.pop("bottom", 0.5)), d.pop("order", "oxidizer_low"),
                 float(d.pop("ullage", 0.03)), _num(d.pop("slosh_damping", 0.03), f"{w}.slosh_damping", nonneg=True),
                 d.pop("propellant_management", None))
    if t.order not in ("oxidizer_low", "fuel_low"):
        raise SpecError(f"{w}.order must be oxidizer_low or fuel_low")
    if d:
        raise SpecError(f"{w}: unknown field(s) {sorted(d)}")
    return t


def _parse_fins(lst, where: str, kind_default: str = "planar") -> list[FinSpec]:
    out = []
    for k, f in enumerate(lst or []):
        w = f"{where}.fins[{k}]"
        f = dict(f)
        f.setdefault("kind", kind_default)
        try:
            spec = FinSpec(**f)
        except TypeError as exc:
            raise SpecError(f"{w}: {exc}") from None
        if spec.kind not in catalog.FIN_TYPES:
            raise SpecError(f"{w}.kind must be one of {sorted(catalog.FIN_TYPES)}")
        ft = catalog.FIN_TYPES[spec.kind]
        if spec.cn_alpha <= 0:
            spec.cn_alpha = ft.cn_alpha
        if spec.cd0 < 0:
            spec.cd0 = ft.cd0
        _num(spec.span, f"{w}.span", positive=True)
        _num(spec.chord, f"{w}.chord", positive=True)
        out.append(spec)
    return out


def _parse_obj(cls, d, where: str):
    if d is None or d is False:
        return None
    try:
        return cls(**dict(d))
    except TypeError as exc:
        raise SpecError(f"{where}: {exc}") from None


def _parse_stage(d: dict, k: int) -> StageSpec:
    where = f"stages[{k}]"
    d = dict(d)
    name = str(d.pop("name", f"stage{k}"))
    where = f"stages[{k}] ({name})"
    st = StageSpec(
        name=name,
        length=_num(_req(d, "length", where), f"{where}.length", positive=True),
        diameter=_num(_req(d, "diameter", where), f"{where}.diameter", positive=True),
        structure_mass=_num(_req(d, "structure_mass", where), f"{where}.structure_mass", nonneg=True),
    )
    for key in ("length", "diameter", "structure_mass"):
        d.pop(key)
    st.mount = d.pop("mount", "serial")
    if st.mount not in ("serial", "side"):
        raise SpecError(f"{where}.mount must be serial or side")
    st.count = int(d.pop("count", 1))
    st.offset = float(d.pop("offset", 0.0))
    st.azimuth_deg = float(d.pop("azimuth_deg", 90.0))
    st.aft_station = float(d.pop("aft_station", 0.0))
    st.color = d.pop("color", st.color)
    st.bending_stiffness = _num(d.pop("bending_stiffness", 0.0), f"{where}.bending_stiffness", nonneg=True)
    if "structure_station" in d:
        st.structure_station = _num(d.pop("structure_station"), f"{where}.structure_station", nonneg=True)
        if st.structure_station > st.length:
            raise SpecError(f"{where}.structure_station must lie within the stage (0 to {st.length} m)")
    st.tanks = _parse_tanks(d.pop("tanks", None), where)
    st.engines = _parse_engines(d.pop("engines", []), where)
    st.fins = _parse_fins(d.pop("fins", []), where)
    if "grid_fins" in d:
        g = d.pop("grid_fins")
        st.fins += _parse_fins(g if isinstance(g, list) else [g], where, "grid")
    st.legs = _parse_obj(LegSpec, d.pop("legs", None), f"{where}.legs")
    rcs = d.pop("rcs", None)
    if rcs:
        st.rcs = _parse_obj(RCSSpec, rcs, f"{where}.rcs")
        if st.rcs.type not in catalog.RCS_TYPES:
            raise SpecError(f"{where}.rcs.type must be one of {sorted(catalog.RCS_TYPES)}")
        rt = catalog.RCS_TYPES[st.rcs.type]
        st.rcs.thrust = st.rcs.thrust or rt.thrust
        st.rcs.isp = st.rcs.isp or rt.isp
        if not st.rcs.stations:
            st.rcs.stations = [st.length - 1.0]
    st.parachute = _parse_obj(ParachuteSpec, d.pop("parachute", None), f"{where}.parachute")
    st.heat_shield = _parse_obj(HeatShieldSpec, d.pop("heat_shield", None), f"{where}.heat_shield")
    nose = d.pop("nose", None)
    if nose:
        st.nose = _parse_obj(NoseSpec, nose if isinstance(nose, dict) else {"shape": nose}, f"{where}.nose")
    n_eng = st.num_engines
    groups = d.pop("groups", None) or {"all": "all"}
    st.groups = {}
    for gname, idx in groups.items():
        if idx == "all":
            idx = list(range(n_eng))
        idx = [int(i) for i in idx]
        if any(i < 0 or i >= n_eng for i in idx):
            raise SpecError(f"{where}.groups.{gname}: engine index out of range 0..{n_eng - 1}")
        st.groups[gname] = idx
    if len(st.groups) > 4:
        raise SpecError(f"{where}.groups: at most 4 throttle groups")
    if d:
        raise SpecError(f"{where}: unknown field(s) {sorted(d)}")
    if st.tanks:
        lo, hi = st.tanks.lengths(st.radius - 0.02)
        if st.tanks.bottom + lo + hi > st.length + 1e-6:
            raise SpecError(f"{where}: tanks need {st.tanks.bottom + lo + hi:.1f} m but the stage "
                            f"is {st.length:.1f} m long (raise length or diameter, lower capacity)")
    return st


def parse(d: dict[str, Any], source: str = "") -> RocketSpec:
    if not isinstance(d, dict):
        raise SpecError("rocket description must be a mapping")
    raw = copy.deepcopy(d)
    d = copy.deepcopy(d)
    spec = RocketSpec(name=str(d.pop("name", "rocket")), description=str(d.pop("description", "")),
                      source=source, raw=raw)
    stages = d.pop("stages", None)
    if not stages:
        raise SpecError("rocket needs at least one stage")
    spec.stages = [_parse_stage(s, k) for k, s in enumerate(stages)]
    if not spec.serial:
        raise SpecError("rocket needs at least one serial stage")
    s = 0.0
    for st in spec.serial:
        st.s0 = s
        s += st.length
    for st in spec.side:
        st.s0 = st.aft_station
        if st.offset <= 0:
            st.offset = spec.serial[0].radius + st.radius + 0.1
    pay = d.pop("payload", None)
    if pay:
        pay = dict(pay)
        p = PayloadSpec(adapter_mass=float(pay.pop("adapter_mass", 0.0)))
        fair = pay.pop("fairing", None)
        if fair:
            p.fairing = _parse_obj(FairingSpec, fair, "payload.fairing")
        p.base = s
        z = s + 0.3
        if "bay_station" in pay:
            top = spec.serial[-1]
            p.bay_station = _num(pay.pop("bay_station"), "payload.bay_station", nonneg=True)
            if p.fairing:
                raise SpecError("payload: a bay inside the top stage carries no fairing")
            p.base = z = top.s0 + p.bay_station
        p.eject_speed = _num(pay.pop("eject_speed", p.eject_speed), "payload.eject_speed", nonneg=True)
        p.eject_axis = str(pay.pop("eject_axis", p.eject_axis))
        if p.eject_axis not in ("x", "y", "z"):
            raise SpecError("payload.eject_axis must be x, y or z")
        for k, it in enumerate(pay.pop("items", [])):
            it = dict(it)
            count = int(it.pop("count", 1))
            base_name = it.pop("name", f"item{k}")
            for c in range(count):
                item = PayloadItemSpec(name=base_name if count == 1 else f"{base_name}_{c + 1}", **it)
                item.station = z + 0.5 * item.length
                z += item.length
                p.items.append(item)
        if pay:
            raise SpecError(f"payload: unknown field(s) {sorted(pay)}")
        if p.fairing and z > p.base + p.fairing.length * (1 - 0.5 * p.fairing.nose_fraction):
            raise SpecError("payload: items do not fit in the fairing")
        if p.bay_station is not None and z > spec.serial[-1].s0 + spec.serial[-1].length:
            raise SpecError("payload: items do not fit in the bay of the top stage")
        spec.payload = p
    else:
        spec.payload = PayloadSpec(base=s)
    for key in ("metadata", "notes", "sources"):
        d.pop(key, None)
    if d:
        raise SpecError(f"unknown top-level field(s) {sorted(d)}")
    return spec


def load(path_or_name: str | pathlib.Path | dict) -> RocketSpec:
    """Load a rocket from a dict, a YAML/JSON path, or a name in ``rockets/``."""
    if isinstance(path_or_name, RocketSpec):
        return path_or_name
    if isinstance(path_or_name, dict):
        return parse(path_or_name, source="<dict>")
    p = pathlib.Path(path_or_name)
    if not p.exists():
        for ext in (".yaml", ".yml", ".json"):
            cand = ROCKET_DIR / f"{path_or_name}{ext}"
            if cand.exists():
                p = cand
                break
        else:
            raise SpecError(f"rocket '{path_or_name}' not found (looked in {ROCKET_DIR})")
    text = p.read_text(encoding="utf-8")
    if p.suffix == ".json":
        data = json.loads(text)
    else:
        import yaml
        data = yaml.safe_load(text)
    return parse(data, source=str(p))


def available() -> list[str]:
    return sorted(p.stem for p in ROCKET_DIR.glob("*.yaml"))
