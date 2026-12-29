# SPDX-License-Identifier: BSD-3-Clause
"""VehicleModel: a rocket description compiled into batched arrays.

Elements are the spec's stages (serial stages and side-booster sets).
Configurations are the stacks that exist during flight:

    side boosters present:  0 = all, 1 = core + uppers, 2 = uppers, ...
    otherwise:              k = serial stages k.. (k = 0 is the full stack)

and in every configuration the bottom serial element (plus attached side
boosters) is the ACTIVE element that may fire its engines and use its legs.

Mass properties follow the propellant state: liquids are settled columns at
the aft end of their tanks (oxidizer/fuel order per stage), RCS propellant is a
point mass, payload items can be released one by one and the fairing
jettisoned. Inertia is the full 3x3 tensor about the instantaneous CoM.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from ..constants import G0
from . import aero
from .spec import RocketSpec, load


def _cyl_shell(m, r, h):
    it = m * (r * r / 2.0 + h * h / 12.0)
    return np.array([m * r * r, it, it])


def _cyl_solid(m, r, h):
    it = m * (r * r / 4.0 + h * h / 12.0)
    return np.array([0.5 * m * r * r, it, it])


def _inertia_about_origin(m, p, Idiag):
    """Point-mass-plus-own-inertia tensor about the station origin."""
    p = np.asarray(p, dtype=float)
    return np.diag(Idiag) + m * (p @ p * np.eye(3) - np.outer(p, p))


@dataclass
class EngineArrays:
    element: np.ndarray
    pos: np.ndarray          # (E,3) gimbal point, station coords
    exit_pos: np.ndarray     # (E,3) nozzle exit
    gimbaled: np.ndarray
    thrust_vac: np.ndarray
    exit_area: np.ndarray
    mdot_max: np.ndarray
    isp_vac: np.ndarray
    min_throttle: np.ndarray
    max_throttle: np.ndarray
    tau: np.ndarray
    gimbal_max: np.ndarray   # [rad]
    gimbal_rate: np.ndarray  # [rad/s]
    restarts: np.ndarray
    start_delay: np.ndarray  # [s] ignition command to thrust onset
    p_max: np.ndarray
    groups: np.ndarray       # (E,4) membership
    roll_dir: np.ndarray     # (E,3) thrust tilt direction for a positive roll command
    names: list

    @property
    def count(self) -> int:
        return int(self.thrust_vac.shape[0])


@dataclass
class LegArrays:
    element: int
    count: int
    foot_deployed: np.ndarray   # (n,3) station coords
    foot_stowed: np.ndarray     # (n,3)
    stiffness: float
    damping: float
    stroke: float
    max_load: float
    friction: float
    deploy_time: float
    drag_area: float


class VehicleModel:
    """Batched physical model of one rocket design."""

    # First antisymmetric slosh root of a cylinder: J1'(xi) = 0.
    XI1 = 1.841184

    def __init__(self, spec: RocketSpec | str | dict, liquid_roll: float = 0.0):
        spec = load(spec)
        self.spec = spec
        self.liquid_roll = float(liquid_roll)
        self.name = spec.name
        el = spec.stages
        self.n_el = len(el)
        self.serial = sorted([i for i, s in enumerate(el) if s.mount == "serial"], key=lambda i: el[i].s0)
        self.side = [i for i, s in enumerate(el) if s.mount == "side"]

        # ---------------------------------------------------- configurations
        configs, active = [], []
        if self.side:
            configs.append(self.serial + self.side)
            active.append([self.serial[0]] + self.side)
        for k in range(len(self.serial)):
            configs.append(self.serial[k:])
            active.append([self.serial[k]])
        self.configs = configs
        self.n_cfg = len(configs)
        self.attached = np.zeros((self.n_cfg, self.n_el))
        self.active = np.zeros((self.n_cfg, self.n_el), dtype=bool)
        for c, (att, act) in enumerate(zip(configs, active)):
            self.attached[c, att] = 1.0
            self.active[c, act] = True
        self.bottom = np.array([act[0] for act in active])  # bottom serial element per config
        self.config_names = ["+".join(el[i].name for i in att) for att in configs]

        self._build_mass()
        self._build_engines()
        self.fins = aero.build_fins(spec)
        self.el_heat_shield = np.array([st.heat_shield is not None for st in spec.stages], dtype=bool)
        self.fin_attached = self.attached[:, self.fins.element].astype(bool) if self.fins.count else \
            np.zeros((self.n_cfg, 0), dtype=bool)
        if self.fins.count:
            # Stowed fins (in the order build_fins lays them out) count only in the
            # configurations where their stage is at the bottom.
            stowed = np.array([fs.stowed for st in spec.stages for fs in st.fins for _ in range(st.count)
                               for _ in fs.angles()], dtype=bool)
            self.fin_attached &= ~stowed[None, :] | (self.bottom[:, None] == self.fins.element[None, :])
        self._build_legs()
        self._build_rcs()
        self._build_parachute()
        # The payload fairing is in the outline only while the first or second serial
        # stage is attached: it is always gone before the second stage separates. (In
        # every configuration, a Mars lander falling from its backshell carried the
        # 4.2 x 5.5 m fairing's aerodynamics, the centre of pressure 20 m above it, and
        # tumbled the moment its engines lit.)
        wp = [self.serial.index(int(self.bottom[c])) <= 1 if int(self.bottom[c]) in self.serial else True
              for c in range(self.n_cfg)]
        self.aero = aero.build_geometry(spec, configs, wp)
        self._build_fin_mixing()
        self._build_hardpoints()

    # ------------------------------------------------------------------ mass
    def _build_mass(self):
        spec = self.spec
        L = self.n_el
        self.el_m = np.zeros(L)
        self.el_m1 = np.zeros((L, 3))
        self.el_I0 = np.zeros((L, 3, 3))
        self.el_prop_cap = np.zeros(L)
        self.el_prop0 = np.zeros(L)
        self.el_rcs_cap = np.zeros(L)
        tanks = []
        self.el_parts = [[] for _ in spec.stages]
        for i, st in enumerate(spec.stages):
            comps = []
            for k in range(st.count):
                if st.mount == "side":
                    a = math.radians(st.azimuth_deg) + 2 * math.pi * k / st.count
                    yc, zc = st.offset * math.cos(a), st.offset * math.sin(a)
                else:
                    yc = zc = 0.0
                s0 = st.s0
                sc, hl = st.structure_span()
                comps.append((st.structure_mass, (s0 + sc, yc, zc),
                              _cyl_shell(st.structure_mass, st.radius, 2.0 * hl)))
                for mnt in st.engines:
                    for (y, z) in mnt.layout_positions():
                        comps.append((mnt.engine.mass, (s0 + mnt.mount_station - 0.4 * mnt.engine.length,
                                                        yc + y, zc + z), np.zeros(3)))
                for fs in st.fins:
                    rho = st.radius + 0.5 * fs.span
                    for phi in fs.angles():
                        comps.append((fs.mass, (s0 + fs.station, yc + rho * math.cos(phi),
                                                zc + rho * math.sin(phi)), np.zeros(3)))
                if st.legs:
                    lg = st.legs
                    s_leg = s0 + 0.5 * (lg.attach_station + max(lg.attach_station - 0.6 * abs(lg.attach_station - lg.foot_station), 0.0))
                    for j in range(lg.count):
                        phi = math.radians(lg.azimuth_deg) + 2 * math.pi * j / lg.count
                        comps.append((lg.mass, (s_leg, yc + st.radius * math.cos(phi),
                                                zc + st.radius * math.sin(phi)), np.zeros(3)))
                if st.rcs:
                    comps.append((st.rcs.mass, (s0 + float(np.mean(st.rcs.stations)), yc, zc), np.zeros(3)))
                if st.parachute:
                    s_ch = st.parachute.station if st.parachute.station >= 0 else st.length - 0.5
                    comps.append((st.parachute.mass, (s0 + s_ch, yc, zc), np.zeros(3)))
                if st.tanks:
                    t = st.tanks
                    R = st.radius - 0.02
                    lo_len, hi_len = t.lengths(R)
                    p = t.propellant
                    if p.mixture_ratio <= 0:
                        cols = [(1.0, p.rho_fuel, s0 + t.bottom)]
                    else:
                        f_ox = p.mixture_ratio / (1 + p.mixture_ratio)
                        f_fu = 1.0 / (1 + p.mixture_ratio)
                        low = (f_ox, p.rho_ox) if t.order == "oxidizer_low" else (f_fu, p.rho_fuel)
                        high = (f_fu, p.rho_fuel) if t.order == "oxidizer_low" else (f_ox, p.rho_ox)
                        cols = [(low[0], low[1], s0 + t.bottom), (high[0], high[1], s0 + t.bottom + lo_len)]
                    for frac, rho, bottom in cols:
                        tanks.append((i, frac / st.count, rho, bottom, math.pi * R * R, R, yc, zc,
                                      t.slosh_damping))
            if spec.payload is not None and i == self.serial[-1] and spec.payload.adapter_mass > 0:
                comps.append((spec.payload.adapter_mass, (spec.payload.base + 0.15, 0.0, 0.0), np.zeros(3)))
            for k_c, (m, p, Id) in enumerate(comps):
                # Flexible-body mass distribution: the structure spread over the
                # stage, everything else as point masses.
                sc, hl = st.structure_span()
                if Id is not None and np.any(Id) and m == st.structure_mass and abs(p[0] - (st.s0 + sc)) < 1e-9:
                    self.el_parts[i].append((m, st.s0 + sc - hl, st.s0 + sc + hl))
                else:
                    self.el_parts[i].append((m, p[0], p[0]))
                self.el_m[i] += m
                self.el_m1[i] += m * np.asarray(p)
                self.el_I0[i] += _inertia_about_origin(m, p, Id)
            self.el_prop_cap[i] = (st.tanks.capacity if st.tanks else 0.0) * st.count
            self.el_prop0[i] = st.propellant_mass
            self.el_rcs_cap[i] = (st.rcs.propellant_mass * st.count) if st.rcs else 0.0
        cols = list(zip(*tanks)) if tanks else [[]] * 9
        self.t_el = np.array(cols[0], dtype=int)
        self.t_frac = np.array(cols[1], float)
        self.t_rho = np.array(cols[2], float)
        self.t_bottom = np.array(cols[3], float)
        self.t_area = np.array(cols[4], float)
        self.t_R = np.array(cols[5], float)
        self.t_y = np.array(cols[6], float)
        self.t_z = np.array(cols[7], float)
        self.t_zeta = np.array(cols[8], float)
        # Propellant settling: stages without a propellant management device
        # need settled liquid to start an engine; tank length bounds the free
        # travel of the liquid.
        self.el_pmd = np.array([(st.tanks is None) or st.tanks.has_pmd for st in spec.stages], dtype=bool)
        self.el_tank_len = np.array([sum(st.tanks.lengths(st.radius - 0.02)) if st.tanks else 0.0
                                     for st in spec.stages])
        self.el_tank_R = np.array([st.radius - 0.02 if st.tanks else 1.0 for st in spec.stages])
        # Tanks with a propellant management device are taken as diaphragm /
        # bladder tanks: no free surface, hence no slosh mode.
        self.t_free = ~self.el_pmd[self.t_el] if self.t_el.size else np.zeros(0, dtype=bool)
        # RCS propellant point mass station per element.
        self.rcs_station = np.array([(st.s0 + float(np.mean(st.rcs.stations))) if st.rcs else st.s0
                                     for st in spec.stages])
        # Payload items and fairing.
        pay = spec.payload
        self.pay_names = [it.name for it in pay.items]
        self.pay_m = np.array([it.mass for it in pay.items], float)
        self.pay_s = np.array([it.station for it in pay.items], float)
        self.pay_I = np.array([_cyl_solid(it.mass, 0.5 * it.diameter, it.length) for it in pay.items]).reshape(-1, 3)
        if pay.fairing:
            f = pay.fairing
            self.fair_m = f.mass
            self.fair_s = pay.base + 0.45 * f.length
            self.fair_I = _cyl_shell(f.mass, 0.5 * f.diameter, f.length)
        else:
            self.fair_m, self.fair_s, self.fair_I = 0.0, 0.0, np.zeros(3)
        self.n_pay = len(self.pay_m)
        # Release push of an item (body axes): along the axis out of the adapter, or
        # sideways through a payload bay's door.
        self.pay_eject = pay.eject_speed * np.eye(3)["xyz".index(pay.eject_axis)]

    def mass_properties(self, cfg: np.ndarray, prop: np.ndarray, rcs_prop: np.ndarray,
                        pay_on: np.ndarray | None = None, fairing_on: np.ndarray | None = None,
                        chute_gone: np.ndarray | None = None):
        """Mass (N,), CoM in station coords (N,3), inertia about CoM (N,3,3)."""
        cfg = np.asarray(cfg, dtype=int)
        N = cfg.shape[0]
        att = self.attached[cfg]                       # (N,L)
        M = att @ self.el_m
        m1 = att @ self.el_m1
        I0 = np.einsum("nl,lij->nij", att, self.el_I0)
        # Liquid columns.
        if self.t_el.size:
            mt = np.clip(prop[:, self.t_el], 0.0, None) * self.t_frac * att[:, self.t_el]
            h = mt / (self.t_rho * self.t_area)
            sc = self.t_bottom + 0.5 * h
            R2 = self.t_R ** 2
            M = M + mt.sum(1)
            m1 = m1 + np.stack([(mt * sc).sum(1), (mt * self.t_y).sum(1), (mt * self.t_z).sum(1)], 1)
            # An inviscid liquid in an axisymmetric tank does not spin with the
            # tank (viscous spin-up takes hours), so its own roll inertia is
            # left out unless liquid_roll says otherwise.
            ixx = self.liquid_roll * 0.5 * mt * R2
            itt = mt * (R2 / 4.0 + h * h / 12.0)
            x, y, z = sc, self.t_y, self.t_z
            I0[:, 0, 0] += (ixx + mt * (y * y + z * z)).sum(1)
            I0[:, 1, 1] += (itt + mt * (x * x + z * z)).sum(1)
            I0[:, 2, 2] += (itt + mt * (x * x + y * y)).sum(1)
            I0[:, 0, 1] -= (mt * x * y).sum(1)
            I0[:, 0, 2] -= (mt * x * z).sum(1)
            I0[:, 1, 2] -= (mt * y * z).sum(1)
            I0[:, 1, 0] = I0[:, 0, 1]
            I0[:, 2, 0] = I0[:, 0, 2]
            I0[:, 2, 1] = I0[:, 1, 2]
        # RCS propellant (on axis).
        mr = np.clip(rcs_prop, 0.0, None) * att
        M = M + mr.sum(1)
        m1[:, 0] += (mr * self.rcs_station).sum(1)
        mr_s2 = (mr * self.rcs_station ** 2).sum(1)
        I0[:, 1, 1] += mr_s2
        I0[:, 2, 2] += mr_s2
        top_att = att[:, self.serial[-1]]
        if self.n_pay:
            pm = (pay_on if pay_on is not None else np.ones((N, self.n_pay))) * self.pay_m * top_att[:, None]
            M = M + pm.sum(1)
            m1[:, 0] += (pm * self.pay_s).sum(1)
            scale = pm / np.maximum(self.pay_m, 1e-9)
            I0[:, 0, 0] += (scale * self.pay_I[:, 0]).sum(1)
            I0[:, 1, 1] += (scale * self.pay_I[:, 1] + pm * self.pay_s ** 2).sum(1)
            I0[:, 2, 2] += (scale * self.pay_I[:, 2] + pm * self.pay_s ** 2).sum(1)
        if self.fair_m > 0:
            fo = (fairing_on if fairing_on is not None else np.ones(N)) * top_att
            fm = fo * self.fair_m
            M = M + fm
            m1[:, 0] += fm * self.fair_s
            I0[:, 0, 0] += fo * self.fair_I[0]
            I0[:, 1, 1] += fo * self.fair_I[1] + fm * self.fair_s ** 2
            I0[:, 2, 2] += fo * self.fair_I[2] + fm * self.fair_s ** 2
        if chute_gone is not None and chute_gone.any():
            # A released parachute (its canopy and riser) no longer flies with the vehicle.
            cg = chute_gone[:, None] * att * self.chute_m_el[None, :]
            M = M - cg.sum(1)
            m1[:, 0] -= (cg * self.chute_s_el).sum(1)
            s2 = (cg * self.chute_s_el ** 2).sum(1)
            I0[:, 1, 1] -= s2
            I0[:, 2, 2] -= s2
        cm = m1 / M[:, None]
        c2 = np.einsum("ni,ni->n", cm, cm)
        I = I0 - M[:, None, None] * (c2[:, None, None] * np.eye(3) - np.einsum("ni,nj->nij", cm, cm))
        return M, cm, I

    def slosh_modes(self, cfg: np.ndarray, prop: np.ndarray, a_axial: np.ndarray):
        """First lateral slosh mode of every tank column as a spring-mass
        (flat-bottom upright cylinder, Abramson NASA SP-106 / Ibrahim 2005):

            m1 = m_L 2 R tanh(xi h/R) / (xi (xi^2 - 1) h)
            w1^2 = a xi tanh(xi h/R) / R
            m1 sits h - (2R/xi) tanh(xi h/2R) above the tank bottom

        for liquid depth h, radius R and axial specific force a. Diaphragm
        tanks (stages with a propellant management device) have none. Returns
        the slosh mass (N,K), its neutral position in station coordinates
        (N,K,3) and w1^2 (N,K)."""
        att = self.attached[np.asarray(cfg, dtype=int)]
        mt = np.clip(prop[:, self.t_el], 0.0, None) * self.t_frac * att[:, self.t_el] * self.t_free
        h = mt / (self.t_rho * self.t_area)
        R, xi = self.t_R, self.XI1
        x = xi * h / R
        ratio = np.where(x > 1e-6, 2.0 * np.tanh(x) / np.maximum(x, 1e-6), 2.0) / (xi * xi - 1.0)
        m1 = mt * ratio
        Hs = h - (2.0 * R / xi) * np.tanh(0.5 * x)
        pos = np.stack([self.t_bottom + Hs, np.broadcast_to(self.t_y, Hs.shape),
                        np.broadcast_to(self.t_z, Hs.shape)], axis=-1)
        w2 = np.maximum(a_axial, 0.0)[:, None] * xi * np.tanh(x) / R
        return m1, pos, w2

    # --------------------------------------------------------------- engines
    def _build_engines(self):
        # Throttle groups are named per stage; command channel k drives the k-th
        # distinct group name (serial stages first), so stages may share a channel
        # ("all") or own one (e.g. "side" boosters throttled apart from the core).
        names: list[str] = []
        for i in self.serial + self.side:
            for gname in self.spec.stages[i].groups:
                if gname not in names:
                    names.append(gname)
        if len(names) > 4:
            raise ValueError(f"at most 4 distinct throttle-group names per rocket (got {names})")
        self.group_names_global = names
        rows = []
        for i, st in enumerate(self.spec.stages):
            idx_in_stage = 0
            for mnt in st.engines:
                gim = mnt.gimbaled()
                for (y, z), g in zip(mnt.layout_positions(), gim):
                    member = np.zeros(4, dtype=bool)
                    for gname, lst in st.groups.items():
                        member[names.index(gname)] = idx_in_stage in lst
                    for k in range(st.count):
                        if st.mount == "side":
                            a = math.radians(st.azimuth_deg) + 2 * math.pi * k / st.count
                            yc, zc = st.offset * math.cos(a), st.offset * math.sin(a)
                        else:
                            yc = zc = 0.0
                        e = mnt.engine
                        pos = np.array([st.s0 + mnt.mount_station, yc + y, zc + z])
                        rad = math.hypot(pos[1], pos[2])
                        roll = np.array([0.0, -pos[2] / rad, pos[1] / rad]) if rad > 1e-6 else np.zeros(3)
                        rows.append(dict(element=i, pos=pos, exit_pos=pos - np.array([e.length, 0, 0]),
                                         gimbaled=g and e.gimbal_deg > 0, thrust_vac=e.thrust_vac,
                                         exit_area=e.exit_area, mdot_max=e.mass_flow, isp_vac=e.isp_vac,
                                         min_throttle=e.min_throttle, max_throttle=e.max_throttle,
                                         tau=e.spool_tau, gimbal_max=math.radians(e.gimbal_deg),
                                         gimbal_rate=math.radians(e.gimbal_rate_deg), restarts=e.restarts, start_delay=e.start_time,
                                         p_max=e.max_ambient_pressure, groups=member, roll_dir=roll,
                                         name=f"{st.name}/{e.key}#{idx_in_stage}" + (f"@{k}" if st.count > 1 else "")))
                    idx_in_stage += 1
        # (A vehicle may have no engines at all: an entry probe that lands on its
        # aeroshell, parachute and drag plate.)
        n_e = len(rows)
        get = lambda k, dt=float, shape=(): np.array([r[k] for r in rows], dtype=dt).reshape((n_e,) + shape)
        self.engines = EngineArrays(get("element", int), get("pos", shape=(3,)), get("exit_pos", shape=(3,)),
                                    get("gimbaled", bool), get("thrust_vac"), get("exit_area"), get("mdot_max"),
                                    get("isp_vac"), get("min_throttle"), get("max_throttle"), get("tau"),
                                    get("gimbal_max"), get("gimbal_rate"), get("restarts", int), get("start_delay"),
                                    get("p_max"), get("groups", bool, (4,)), get("roll_dir", shape=(3,)),
                                    [r["name"] for r in rows])
        self.eng_active = self.active[:, self.engines.element]  # (C,E)
        # Engines of the stage that becomes active at the next separation (hot staging).
        nxt = np.vstack([self.eng_active[1:], np.zeros((1, n_e), dtype=bool)])
        self.eng_next = nxt & ~self.eng_active
        self.eng_onehot = np.eye(self.n_el)[self.engines.element]  # (E,L)
        self.group_names = [list(st.groups) for st in self.spec.stages]

    # ------------------------------------------------------------------ legs
    def _build_legs(self):
        self.legs = None
        for i, st in enumerate(self.spec.stages):
            if st.legs is None or st.mount != "serial":
                continue
            lg = st.legs
            dep, sto = [], []
            for j in range(lg.count):
                phi = math.radians(lg.azimuth_deg) + 2 * math.pi * j / lg.count
                c, s = math.cos(phi), math.sin(phi)
                dep.append([st.s0 + lg.foot_station, lg.foot_radius * c, lg.foot_radius * s])
                L_leg = math.hypot(lg.attach_station - lg.foot_station, lg.foot_radius - st.radius)
                sto.append([st.s0 + lg.attach_station - L_leg, (st.radius + 0.3) * c, (st.radius + 0.3) * s])
            # Landed configuration: this element at the bottom.
            c_land = int(np.nonzero(self.bottom == i)[0][-1])
            att = self.attached[c_land]
            m_land = float(att @ self.el_m) + 0.05 * float(att @ self.el_prop0) + float(self.pay_m.sum())
            k = lg.stiffness if lg.stiffness != "auto" else m_land * G0 / (lg.count * 0.15)
            damp = 2.0 * lg.damping_ratio * math.sqrt(k * m_land / lg.count)
            max_load = lg.max_load if lg.max_load > 0 else 1.5 * m_land * G0
            self.legs = LegArrays(i, lg.count, np.array(dep), np.array(sto), float(k), float(damp),
                                  lg.stroke, float(max_load), lg.friction, lg.deploy_time, lg.drag_area)
            self.legs_landing_mass = m_land
            break

    # ------------------------------------------------------------------- RCS
    def _build_rcs(self):
        L = self.n_el
        self.rcs_F = np.zeros(L)
        self.rcs_isp = np.ones(L)
        self.rcs_R = np.zeros(L)
        kmax = max([len(st.rcs.stations) for st in self.spec.stages if st.rcs] + [1])
        self.rcs_st = np.full((L, kmax), np.nan)
        for i, st in enumerate(self.spec.stages):
            if st.rcs:
                self.rcs_F[i] = st.rcs.thrust
                self.rcs_isp[i] = st.rcs.isp
                self.rcs_R[i] = st.radius
                for j, s in enumerate(st.rcs.stations):
                    self.rcs_st[i, j] = st.s0 + s
        # RCS used in a configuration: the lowest attached element that has one.
        self.rcs_el = np.full(self.n_cfg, -1)
        for c, att in enumerate(self.configs):
            for i in sorted(att, key=lambda i: self.spec.stages[i].s0):
                if self.spec.stages[i].rcs and self.spec.stages[i].mount == "serial":
                    self.rcs_el[c] = i
                    break

    def _build_parachute(self):
        # The packed canopy's mass and station per element (it leaves with a release).
        self.chute_m_el = np.zeros(self.n_el)
        self.chute_s_el = np.zeros(self.n_el)
        self.chute_el = np.full(self.n_cfg, -1)
        self.chute = {}
        for i, st in enumerate(self.spec.stages):
            if st.parachute:
                p = st.parachute
                s = st.s0 + (p.station if p.station >= 0 else st.length)
                self.chute_m_el[i] = p.mass
                self.chute_s_el[i] = st.s0 + (p.station if p.station >= 0 else st.length - 0.5)
                self.chute[i] = dict(cd_area=p.cd_area, pos=np.array([s + 2.0, 0.0, 0.0]),
                                     inflation=p.inflation_time, max_q=p.max_deploy_q,
                                     max_mach=p.max_deploy_mach)
        for c, att in enumerate(self.configs):
            for i in att:
                if i in self.chute:
                    self.chute_el[c] = i

    # ---------------------------------------------------------- fin mixing
    def _build_fin_mixing(self):
        """Virtual (roll, pitch, yaw) command -> per-fin deflection, defined for
        NOSE-FIRST flow (a positive deflection pushes the fin along -e_norm).
        Flaps open asymmetrically: pitch by fore/aft, roll by left/right."""
        F = self.fins.count
        self.fin_mix = np.zeros((self.n_cfg, F, 3))
        if F == 0:
            return
        for c in range(self.n_cfg):
            prop_half = 0.5 * self.el_prop0
            M, cm, _ = self.mass_properties(np.array([c]), prop_half[None], self.el_rcs_cap[None])
            r = self.fins.pos - cm[0]
            t = -np.cross(r, self.fins.e_norm)          # torque per unit deflection force
            for ax in range(3):
                col = t[:, ax] * self.fin_attached[c]
                mx = np.abs(col).max()
                if mx > 1e-9:
                    self.fin_mix[c, :, ax] = col / mx
            flap = self.fins.kind == aero.FIN_KIND["flap"]
            if flap.any():
                sx = np.sign(r[:, 0])
                sy = np.sign(np.where(np.abs(self.fins.e_span[:, 1]) > 0.1, self.fins.e_span[:, 1],
                                      self.fins.e_span[:, 2]))
                self.fin_mix[c, flap, 0] = sy[flap]
                self.fin_mix[c, flap, 1] = sx[flap]
                self.fin_mix[c, flap, 2] = (sx * sy)[flap]

    def _build_hardpoints(self):
        """Lowest structural points per configuration (nozzle exits + aft ring)."""
        pts = []
        for c in range(self.n_cfg):
            b = self.bottom[c]
            st = self.spec.stages[b]
            ring = [[st.s0, st.radius * math.cos(a), st.radius * math.sin(a)]
                    for a in np.linspace(0, 2 * np.pi, 8, endpoint=False)]
            ex = self.engines.exit_pos[self.engines.element == b].tolist()
            # Mid and top rings of the stack so a toppled vehicle lies on the ground.
            top = float(self.aero.s_top[c])
            R_top = 0.5 * float(self.aero.D_ref[c])
            body = [[s, R_top * math.cos(a), R_top * math.sin(a)]
                    for s in (0.5 * (st.s0 + top), top) for a in np.linspace(0, 2 * np.pi, 6, endpoint=False)]
            pts.append(ring + ex + body)
        H = max(len(p) for p in pts)
        self.hard = np.zeros((self.n_cfg, H, 3))
        self.hard_mask = np.zeros((self.n_cfg, H), dtype=bool)
        for c, p in enumerate(pts):
            self.hard[c, : len(p)] = p
            self.hard_mask[c, : len(p)] = True

    # --------------------------------------------------------------- queries
    def initial_propellant(self, fill: float | np.ndarray = 1.0) -> np.ndarray:
        return self.el_prop0 * fill

    def wet_mass(self, cfg: int = 0) -> float:
        M, _, _ = self.mass_properties(np.array([cfg]), self.el_prop0[None], self.el_rcs_cap[None])
        return float(M[0])

    def max_thrust(self, cfg: int, p_amb: float = 0.0) -> float:
        a = self.eng_active[cfg]
        e = self.engines
        return float(np.maximum(e.thrust_vac[a] * e.max_throttle[a] - p_amb * e.exit_area[a], 0.0).sum())

    def describe(self) -> dict:
        from .report import performance_report
        return performance_report(self)


def build(spec) -> VehicleModel:
    return VehicleModel(spec)
