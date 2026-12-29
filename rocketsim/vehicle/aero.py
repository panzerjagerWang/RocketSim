# SPDX-License-Identifier: BSD-3-Clause
"""Aerodynamics of a rocket stack at any angle of attack, nose- or tail-first.

Body (per configuration of attached stages):
  * axial force from Mach tables (slender ogive nose, blunt top, or engines-
    first flight), with base drag when the engines are off and the drag
    collapse of supersonic retro-propulsion when they fire into the flow;
  * slender-body potential normal force at every area change met by the flow
    (Barrowman: 2 dA/A_ref at the frustum's centre of pressure), walked from
    whichever end currently leads;
  * viscous crossflow on axial strips (Allen & Perkins; Jorgensen 1977) using
    each strip's local velocity, so pitch damping and the belly-flop regime
    follow without extra coefficients.
Aerosurfaces (fins, grid fins, flaps) are flat plates with their own local
flow, normal-force slope, Mach factor, stall-free C_N(alpha) and drag.

All forces are in the BODY frame, moments about the instantaneous CoM.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from ..mathx import cross
from .catalog import FIN_TYPES

# Axial-force coefficient on A_ref vs Mach.
_CA_MACH = np.array([0.0, 0.5, 0.8, 0.9, 1.0, 1.1, 1.2, 1.5, 2.0, 3.0, 4.0, 6.0, 10.0])
_CA_OGIVE = np.array([0.28, 0.28, 0.30, 0.38, 0.55, 0.65, 0.66, 0.60, 0.52, 0.42, 0.36, 0.30, 0.27])
_CA_BLUNT = np.array([0.80, 0.80, 0.85, 0.95, 1.10, 1.25, 1.35, 1.45, 1.50, 1.52, 1.53, 1.54, 1.55])
_CA_TAIL = np.array([0.75, 0.75, 0.80, 0.90, 1.05, 1.20, 1.30, 1.40, 1.45, 1.48, 1.50, 1.50, 1.50])
_CA_BASE = np.array([0.12, 0.12, 0.13, 0.15, 0.20, 0.22, 0.21, 0.18, 0.14, 0.09, 0.06, 0.04, 0.02])
# Crossflow drag coefficient of a circular cylinder vs crossflow Mach.
_CDC_MACH = np.array([0.0, 0.4, 0.8, 1.0, 1.5, 2.0, 3.0, 5.0])
_CDC = np.array([1.2, 1.2, 1.5, 1.75, 1.7, 1.55, 1.4, 1.3])
# Crossflow efficiency eta vs fineness L/D (finite-length correction).
_ETA_LD = np.array([2.0, 4.0, 8.0, 12.0, 20.0, 40.0])
_ETA = np.array([0.58, 0.62, 0.66, 0.69, 0.74, 0.82])
FIN_KIND = {"planar": 0, "grid": 1, "flap": 2}


@dataclass
class Segment:
    s0: float          # aft station
    s1: float          # forward station
    r0: float          # radius at s0
    r1: float          # radius at s1
    y: float = 0.0
    z: float = 0.0
    kind: str = "body"  # body | nose | transition | fairing | side
    shape: str = "cone"
    element: int = -1


def ogive_radius(u: np.ndarray, R: float, L: float) -> np.ndarray:
    """Tangent-ogive radius at distance u from the tip."""
    rho = (R * R + L * L) / (2 * R)
    x = L - u
    return np.sqrt(np.maximum(rho * rho - x * x, 0.0)) + R - rho


def stack_outline(spec, attached: list[int], with_payload: bool) -> list[Segment]:
    """Axisymmetric outline of the attached elements (indices into spec.stages)."""
    segs: list[Segment] = []
    serial = [i for i in attached if spec.stages[i].mount == "serial"]
    serial.sort(key=lambda i: spec.stages[i].s0)
    prev_r = None
    for i in serial:
        st = spec.stages[i]
        s, top, R = st.s0, st.s0 + st.length, st.radius
        if prev_r is not None and abs(prev_r - R) > 1e-3:
            tl = min(max(abs(prev_r - R) * 1.5, 0.5), 0.3 * st.length)
            segs.append(Segment(s, s + tl, prev_r, R, kind="transition", element=i))
            s += tl
        nl = st.nose.length if st.nose.shape not in ("none", "blunt") else 0.0
        segs.append(Segment(s, top - nl, R, R, kind="body", element=i))
        if nl > 0:
            segs.append(Segment(top - nl, top, R, 0.0, kind="nose", shape=st.nose.shape, element=i))
        prev_r = R
    top_el = max(serial, key=lambda i: spec.stages[i].s0)
    is_top = top_el == max((i for i, s in enumerate(spec.stages) if s.mount == "serial"),
                           key=lambda i: spec.stages[i].s0)
    pay = spec.payload
    if with_payload and is_top and pay.fairing is not None:
        f = pay.fairing
        Rf = 0.5 * f.diameter
        s = pay.base
        if abs(Rf - prev_r) > 1e-3:
            tl = min(max(abs(Rf - prev_r) * 1.2, 0.5), 0.2 * f.length)
            segs.append(Segment(s, s + tl, prev_r, Rf, kind="transition", element=-2))
            s += tl
        nl = f.length * f.nose_fraction
        segs.append(Segment(s, pay.base + f.length - nl, Rf, Rf, kind="fairing", element=-2))
        segs.append(Segment(pay.base + f.length - nl, pay.base + f.length, Rf, 0.0, kind="nose",
                            shape=f.shape, element=-2))
    for i in attached:
        st = spec.stages[i]
        if st.mount != "side":
            continue
        nl = st.nose.length if st.nose.shape not in ("none", "blunt") else 0.0
        for k in range(st.count):
            a = math.radians(st.azimuth_deg) + 2 * math.pi * k / st.count
            y, z = st.offset * math.cos(a), st.offset * math.sin(a)
            segs.append(Segment(st.s0, st.s0 + st.length - nl, st.radius, st.radius, y, z, "side", element=i))
            if nl > 0:
                segs.append(Segment(st.s0 + st.length - nl, st.s0 + st.length, st.radius, 0.0, y, z,
                                    "side_nose", shape=st.nose.shape, element=i))
    return segs


def _barrowman_cp(L: float, r_front: float, r_back: float, shape: str) -> float:
    """Distance of a frustum's CP from its upstream end."""
    if r_front < 1e-9 and shape == "ogive":
        return 0.466 * L
    if abs(r_back) < 1e-9:
        return L / 3.0 if r_front > 0 else 2.0 * L / 3.0
    k = r_front / r_back
    if abs(1.0 - k) < 1e-9:
        return 0.5 * L
    return L / 3.0 * (1.0 + (1.0 - k) / (1.0 - k * k))


@dataclass
class AeroGeometry:
    """Per-configuration aerodynamic data (arrays indexed by configuration)."""
    A_ref: np.ndarray
    D_ref: np.ndarray
    length: np.ndarray
    s_top: np.ndarray
    s_bot: np.ndarray
    strip_s: np.ndarray        # (C, K)
    strip_y: np.ndarray
    strip_z: np.ndarray
    strip_d: np.ndarray
    strip_ds: np.ndarray
    cna_nf: np.ndarray         # sum of potential C_N_alpha terms, nose-first
    mom_nf: np.ndarray         # sum of C_N_alpha * s_cp, nose-first
    cna_tf: np.ndarray
    mom_tf: np.ndarray
    blunt_top: np.ndarray      # (C,) bool: nose-first axial table is the blunt one
    frontal_ratio: np.ndarray  # (frontal area incl. side boosters) / A_ref
    base_ratio: np.ndarray     # base area / A_ref
    eta: np.ndarray
    nose_radius_nf: np.ndarray
    nose_radius_tf: np.ndarray
    outlines: list = field(default_factory=list)
    nose_theta: np.ndarray | None = None   # (C,) semi-apex angle of the equivalent nose cone [rad] (pi/2: blunt)
    nose_len: np.ndarray | None = None     # (C,) nose length [m]
    ca_tf_scale: np.ndarray | None = None  # (C,) base-first axial coefficient scale (a heat shield: its C_D)

    def static_margin(self, c: int, s_cm: float, mach: float = 0.5, alpha: float = math.radians(4.0),
                      fins: "FinArrays | None" = None, fin_mask: np.ndarray | None = None) -> dict:
        """Centre of pressure and static margin (calibres) at small alpha, nose-first."""
        sa, ca = math.sin(alpha), math.cos(alpha)
        n_pot = self.cna_nf[c] * sa * ca
        m_pot = self.mom_nf[c] * sa * ca
        cdc = float(np.interp(mach * sa, _CDC_MACH, _CDC))
        A = self.A_ref[c]
        w = self.eta[c] * cdc * self.strip_d[c] * self.strip_ds[c] * sa * sa / A
        n_x = w.sum()
        m_x = (w * self.strip_s[c]).sum()
        n_f = m_f = 0.0
        if fins is not None and fin_mask is not None:
            for j in np.nonzero(fin_mask)[0]:
                if fins.kind[j] == FIN_KIND["flap"]:
                    continue
                # Fin normal force component in the pitch plane averaged over azimuth.
                eff = fins.cna[j] * float(np.interp(mach, fins.mach_tab, fins.mach_fac[j]))
                proj = 0.5  # mean of sin^2 of the fin azimuth relative to the pitch plane
                cn = eff * sa * proj * fins.area[j] / A
                n_f += cn
                m_f += cn * fins.pos[j, 0]
        N = n_pot + n_x + n_f
        M = m_pot + m_x + m_f
        s_cp = M / N if abs(N) > 1e-12 else float("nan")
        return {"s_cp": float(s_cp), "s_cm": float(s_cm), "margin_cal": float((s_cm - s_cp) / self.D_ref[c]),
                "cn_alpha": float(N / sa)}


@dataclass
class FinArrays:
    element: np.ndarray        # (F,)
    pos: np.ndarray            # (F, 3) station coords of the pressure centre
    e_span: np.ndarray         # (F, 3)
    e_norm: np.ndarray         # (F, 3) normal at zero deflection
    area: np.ndarray
    cna: np.ndarray
    cd0: np.ndarray
    kind: np.ndarray
    movable: np.ndarray
    dmax: np.ndarray           # [rad]
    rate: np.ndarray           # [rad/s]
    mach_tab: np.ndarray       # (7,)
    mach_fac: np.ndarray       # (F, 7)
    chord: np.ndarray | None = None   # (F,) chord along the flow (grid fins: lattice depth)

    @property
    def count(self) -> int:
        return int(self.area.shape[0])


# Wagner indicial lift of a lifting surface after a step in incidence, R. T.
# Jones's approximation in semichords travelled s = 2 V t / c:
#     W(s) = 1 - 0.165 e^(-0.0455 s) - 0.335 e^(-0.3 s)
# (half the lift at once, the rest built over tens of chords).
WAGNER_A = np.array([0.165, 0.335])
WAGNER_B = np.array([0.0455, 0.3])
GRID_DEPTH = 0.3            # grid fins: the flow crosses the lattice, about 0.3 m deep


def wagner_update(x, cn_qs, V, chord, dt):
    """Advance the two lag states x (..., 2) of the circulatory lift over dt
    with the quasi-steady coefficient cn_qs held; the effective coefficient is
    (1 - sum A) cn_qs + sum x."""
    k = WAGNER_B * (2.0 * np.maximum(V, 0.0) / np.maximum(chord, 1e-3))[..., None]
    target = WAGNER_A * cn_qs[..., None]
    return target + (x - target) * np.exp(-k * dt)


# Separated crossflow of the body: after an impulsive start the vortex pair
# behind a cylinder, and with it the crossflow drag, builds up over a few
# diameters of sideways travel (Sarpkaya 1966; Schwabe 1935). An effective
# crossflow c (body y, z) lags the actual one u_n over VORTEX_LENGTH
# diameters of travel; the separated force is scaled by the part of c along
# u_n (0 after a reversal, until the vortices have re-formed).
VORTEX_LENGTH = 2.5


def vortex_lag_update(c, u_n, D, dt):
    """Advance the effective crossflow c (N, 2) toward u_n (N, 2) over dt."""
    rate = np.linalg.norm(u_n, axis=1) / (VORTEX_LENGTH * np.maximum(D, 1e-3))
    return u_n + (c - u_n) * np.exp(-rate * dt)[:, None]


def vortex_lag_factor(c, u_n):
    """Share (0..1) of the steady separated crossflow force developed."""
    un2 = (u_n * u_n).sum(1)
    f = (c * u_n).sum(1) / np.maximum(un2, 1e-12)
    return np.where(un2 > 1.0, np.clip(f, 0.0, 1.0), 1.0)


# Asymmetric vortex shedding of a pointed forebody at high incidence (Keener &
# Chapman 1974; Ericsson & Reding 1981; Lamont 1982). Beyond about twice the
# semi-apex angle of the nose the vortex pair over the forebody turns
# asymmetric: a side force normal to the crossflow plane, on the nose and the
# next couple of diameters, of the order of the crossflow drag there. Its sign
# is set by microscopic asymmetries of the nose tip (bistable, turning over as
# the body rolls relative to the crossflow). It fades as the flow nears
# broadside (alternate shedding, no mean side force) and once the crossflow
# Mach number passes ~0.5; a blunt nose does not develop it.
ASYM_CY = 0.8              # peak sectional side-force coefficient (on q_n d ds)
ASYM_FOREBODY = 2.0        # loaded length behind the nose, diameters


# Alternating (Karman) vortex shedding of a body near broadside: the vortices
# leave each side in turn at the Strouhal frequency f = St u_n / D and the side
# force on a section oscillates with an rms coefficient C_L' (normal to the
# crossflow, zero mean). At flight Reynolds numbers (~1e7, transcritical) St ~
# 0.27 and C_L' ~ 0.12 (Schewe 1983; ESDU 96030); the shedding is coherent over
# ~KARMAN_LC diameters, so over a body of length L the net force is the
# coherent one times sqrt(min(1, 2 Lc / L)). It takes over from the asymmetric
# forebody vortices as the flow nears broadside (60-80 deg incidence, either
# end first) and fades as the crossflow turns transonic (M_n 0.6-0.9).
KARMAN_ST, KARMAN_CL, KARMAN_LC = 0.27, 0.12, 2.0


def karman_strength(alpha, mach_c):
    """Share (0..1) of the alternating side force at incidence alpha [rad]
    (0..pi) and crossflow Mach number mach_c."""
    s = np.sin(alpha)
    return _smoothstep(math.sin(math.radians(60.0)), math.sin(math.radians(80.0)), s) * (1.0 - _smoothstep(0.6, 0.9, mach_c))


def _smoothstep(a, b, x):
    t = np.clip((x - a) / (b - a), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def asym_vortex_strength(theta, alpha, mach_c):
    """Share (0..1) of the peak asymmetric side force at incidence alpha [rad]
    for a nose of semi-apex angle theta and crossflow Mach number mach_c."""
    on = 2.0 * theta
    f = _smoothstep(on, on + math.radians(10.0), alpha) * (1.0 - _smoothstep(math.radians(60.0), math.radians(80.0), alpha))
    return f * (1.0 - _smoothstep(0.4, 0.7, mach_c)) * (theta < 0.45 * math.pi)


def build_fins(spec) -> FinArrays:
    rows = []
    for i, st in enumerate(spec.stages):
        for fs in st.fins:
            for k in range(st.count):
                if st.mount == "side":
                    a = math.radians(st.azimuth_deg) + 2 * math.pi * k / st.count
                    yc, zc = st.offset * math.cos(a), st.offset * math.sin(a)
                else:
                    yc = zc = 0.0
                for phi in fs.angles():
                    es = np.array([0.0, math.cos(phi), math.sin(phi)])
                    en = np.array([0.0, -math.sin(phi), math.cos(phi)])
                    rho = st.radius + 0.5 * fs.span
                    pos = np.array([st.s0 + fs.station, yc + rho * es[1], zc + rho * es[2]])
                    ft = FIN_TYPES[fs.kind]
                    rows.append((i, pos, es, en, fs.area, fs.cn_alpha, fs.cd0, FIN_KIND[fs.kind],
                                 fs.movable, math.radians(fs.max_deflection_deg),
                                 math.radians(fs.rate_deg_s), ft.mach_factor,
                                 GRID_DEPTH if fs.kind == "grid" else fs.chord))
    tab = np.array(FIN_TYPES["planar"].mach)
    if not rows:
        z = np.zeros(0)
        return FinArrays(z.astype(int), np.zeros((0, 3)), np.zeros((0, 3)), np.zeros((0, 3)), z, z, z,
                         z.astype(int), z.astype(bool), z, z, tab, np.zeros((0, len(tab))), z)
    cols = list(zip(*rows))
    return FinArrays(np.array(cols[0]), np.array(cols[1]), np.array(cols[2]), np.array(cols[3]),
                     np.array(cols[4], float), np.array(cols[5], float), np.array(cols[6], float),
                     np.array(cols[7]), np.array(cols[8], bool), np.array(cols[9], float),
                     np.array(cols[10], float), tab, np.array(cols[11], float), np.array(cols[12], float))


def build_geometry(spec, configs: list[list[int]], with_payload: list[bool]) -> AeroGeometry:
    C = len(configs)
    per = []
    for attached, wp in zip(configs, with_payload):
        segs = stack_outline(spec, attached, wp)
        core = [s for s in segs if s.kind not in ("side", "side_nose")]
        R_ref = max(max(s.r0, s.r1) for s in core)
        A_ref = math.pi * R_ref ** 2
        s_bot = min(s.s0 for s in segs)
        s_top = max(s.s1 for s in core)
        L = max(s.s1 for s in segs) - s_bot
        # Strips.
        n_target = 60
        dsmax = L / n_target
        strips = []
        for sg in segs:
            n = max(1, int(math.ceil((sg.s1 - sg.s0) / dsmax)))
            edges = np.linspace(sg.s0, sg.s1, n + 1)
            mids = 0.5 * (edges[1:] + edges[:-1])
            if sg.kind in ("nose", "side_nose") and sg.shape == "ogive":
                u = sg.s1 - mids
                r = ogive_radius(u, sg.r0, sg.s1 - sg.s0)
            else:
                t = (mids - sg.s0) / max(sg.s1 - sg.s0, 1e-9)
                r = sg.r0 + (sg.r1 - sg.r0) * t
            for m, rr in zip(mids, r):
                strips.append((m, sg.y, sg.z, 2 * rr, (sg.s1 - sg.s0) / n))
        # Potential terms.
        cna_nf = mom_nf = cna_tf = mom_tf = 0.0
        groups = [core] + [[s for s in segs if s.kind in ("side", "side_nose") and (s.y, s.z) == yz]
                           for yz in sorted({(s.y, s.z) for s in segs if s.kind in ("side", "side_nose")})]
        for g in groups:
            g = sorted(g, key=lambda s: s.s0)
            top_r = g[-1].r1
            bot_r = g[0].r0
            for sg in g:
                Lg = sg.s1 - sg.s0
                if abs(sg.r0 - sg.r1) > 1e-6 and Lg > 0:
                    # nose-first: flow meets r1 (fwd) then r0 (aft).
                    dc = 2.0 * (sg.r0 ** 2 - sg.r1 ** 2) / R_ref ** 2
                    xcp = _barrowman_cp(Lg, sg.r1, sg.r0, sg.shape)
                    cna_nf += dc
                    mom_nf += dc * (sg.s1 - xcp)
                    # tail-first: flow meets r0 then r1.
                    dc_t = 2.0 * (sg.r1 ** 2 - sg.r0 ** 2) / R_ref ** 2
                    xcp_t = _barrowman_cp(Lg, sg.r0, sg.r1, "cone")
                    cna_tf += dc_t
                    mom_tf += dc_t * (sg.s0 + xcp_t)
            if top_r > 1e-6:  # blunt top meets nose-first flow
                dc = 2.0 * top_r ** 2 / R_ref ** 2
                cna_nf += dc
                mom_nf += dc * g[-1].s1
            if bot_r > 1e-6:  # flat base meets tail-first flow
                dc = 2.0 * bot_r ** 2 / R_ref ** 2
                cna_tf += dc
                mom_tf += dc * g[0].s0
        # A blunt heat shield at the bottom, flown base first: its pressure force runs
        # along the relative wind through its centre of pressure (N = D sin alpha), in
        # place of the slender-body base-first terms (the rest rides in its wake).
        serial_att = [i for i in attached if spec.stages[i].mount == "serial"]
        bot_el = min(serial_att, key=lambda i: spec.stages[i].s0) if serial_att else None
        ca_tf_scale = 1.0
        if bot_el is not None and spec.stages[bot_el].heat_shield is not None:
            hs, st_b = spec.stages[bot_el].heat_shield, spec.stages[bot_el]
            cp = st_b.s0 + (hs.cp_station if hs.cp_station >= 0 else st_b.radius)
            cna_tf = hs.cd * st_b.radius ** 2 / R_ref ** 2
            mom_tf = cna_tf * cp
            ca_tf_scale = hs.cd / float(_CA_TAIL[-1])
        sorted_core = sorted(core, key=lambda s: s.s0)
        blunt = sorted_core[-1].r1 > 0.3 * R_ref
        side = [s for s in segs if s.kind == "side"]
        frontal = (A_ref + sum(math.pi * s.r0 ** 2 for s in side)) / A_ref
        base_area = math.pi * sorted_core[0].r0 ** 2 + sum(math.pi * s.r0 ** 2 for s in side)
        eta = float(np.interp(L / (2 * R_ref), _ETA_LD, _ETA))
        rn_nf = 0.5 * 2 * R_ref if blunt else 0.15 * 2 * R_ref
        top = sorted_core[-1]
        pointed = top.kind == "nose" and top.shape != "blunt" and not blunt
        n_len = top.s1 - top.s0 if top.kind == "nose" else 0.0
        theta = math.atan2(top.r0, n_len) if pointed and n_len > 0 else 0.5 * math.pi
        per.append(dict(A_ref=A_ref, D_ref=2 * R_ref, L=L, s_top=s_top, s_bot=s_bot, strips=strips,
                        cna_nf=cna_nf, mom_nf=mom_nf, cna_tf=cna_tf, mom_tf=mom_tf, blunt=blunt,
                        frontal=frontal, base=base_area / A_ref, eta=eta, rn_nf=rn_nf,
                        rn_tf=sorted_core[0].r0, segs=segs, theta=theta, n_len=n_len, ca_tf_scale=ca_tf_scale))
    K = max(len(p["strips"]) for p in per)
    S = np.zeros((C, K, 5))
    for c, p in enumerate(per):
        arr = np.array(p["strips"])
        S[c, : len(arr)] = arr
    f = lambda k: np.array([p[k] for p in per], dtype=float)
    return AeroGeometry(f("A_ref"), f("D_ref"), f("L"), f("s_top"), f("s_bot"), S[..., 0], S[..., 1],
                        S[..., 2], S[..., 3], S[..., 4], f("cna_nf"), f("mom_nf"), f("cna_tf"),
                        f("mom_tf"), np.array([p["blunt"] for p in per]), f("frontal"), f("base"),
                        f("eta"), f("rn_nf"), f("rn_tf"), [p["segs"] for p in per], f("theta"), f("n_len"),
                        f("ca_tf_scale"))


# ----------------------------------------------------------- apparent mass
def spheroid_added_mass(fineness):
    """Lamb's added-mass coefficients of a prolate spheroid of length/diameter
    `fineness`: axial k1, lateral k2 and rotational k' (fractions of the
    displaced fluid's mass and moment of inertia). Sphere: 0.5, 0.5, 0;
    slender body: 0, 1, 1 (the strip result rho pi r^2 per unit length)."""
    f = np.maximum(np.asarray(fineness, float), 1.0)
    e = np.sqrt(np.maximum(1.0 - 1.0 / (f * f), 0.0))
    small = e < 1e-3
    e = np.where(small, 1e-3, e)
    lg = np.log((1.0 + e) / (1.0 - e))
    a0 = 2.0 * (1.0 - e * e) / e ** 3 * (0.5 * lg - e)
    b0 = 1.0 / (e * e) - (1.0 - e * e) / (2.0 * e ** 3) * lg
    k1 = a0 / (2.0 - a0)
    k2 = b0 / (2.0 - b0)
    kr = e ** 4 * (b0 - a0) / ((2.0 - e * e) * (2.0 * e * e - (2.0 - e * e) * (b0 - a0)))
    return (np.where(small, 0.5, k1), np.where(small, 0.5, k2), np.where(small, 0.0, kr))


def body_volume_moments(geom: AeroGeometry):
    """Displaced volume V and its first and second moments along the body
    axis (int S dx, int S x dx, int S x^2 dx over the strips; station
    coordinates), with the added-mass coefficients of the body's fineness,
    per configuration."""
    S = np.pi * (0.5 * geom.strip_d) ** 2 * geom.strip_ds
    V = S.sum(1)
    F1 = (S * geom.strip_s).sum(1)
    F2 = (S * geom.strip_s ** 2).sum(1)
    k1, k2, kr = spheroid_added_mass(geom.length / np.maximum(geom.D_ref, 1e-6))
    return V, F1, F2, k1, k2, kr


# ------------------------------------------------------------------ forces
@dataclass
class AeroResult:
    force: np.ndarray        # (N,3) body
    torque: np.ndarray       # (N,3) body, about CoM
    force_body: np.ndarray   # body-only part (no fins)
    force_fins: np.ndarray
    q: np.ndarray
    mach: np.ndarray
    alpha: np.ndarray        # total angle between +x and the airspeed vector [rad]
    heat_flux: np.ndarray    # stagnation-point heat flux [W/m^2]
    gen_force: np.ndarray | None = None   # (N,modes,2) generalised forces on the bending modes
    gen_torque: np.ndarray | None = None  # (N, modes) generalised torques on the torsion modes
    fin_cn: np.ndarray | None = None      # (N,F) quasi-steady lift coefficient of each fin
    fin_speed: np.ndarray | None = None   # (N,F) local airspeed of each fin


def aero_forces(geom: AeroGeometry, fins: FinArrays, cfg: np.ndarray, u: np.ndarray, w: np.ndarray,
                cm: np.ndarray, rho: np.ndarray, a: np.ndarray, engines_firing: np.ndarray,
                thrust: np.ndarray, fin_defl: np.ndarray, fin_active: np.ndarray,
                sutton_graves_k: float = 1.7415e-4, extra_drag_area: np.ndarray | None = None,
                extra_drag_pos: np.ndarray | None = None, flex=None, fin_lag=None, body_lag=None,
                asym_phase=None, karman_phase=None, karman_gain=None) -> AeroResult:
    """Aerodynamic wrench.

    u: airspeed of the CoM in body axes (vehicle velocity minus air velocity);
    w: body rates; cm: CoM in station coordinates; fin_defl: (N, F) deflection
    [rad] (flaps: opening -dmax..dmax); fin_active: (N, F) attached mask;
    extra_drag_area / pos: (N, J) C_D*S and (N, J, 3) station positions of
    other drag devices (legs, parachute). flex: (FlexState, eta, eta_d) of the
    first bending mode: every station sees the crossflow of its elastic
    velocity and of its bent axis (u_n += eta_d phi - u_x phi' eta), and the
    lateral forces load the mode (gen_force). asym_phase: (N,) body azimuth of
    each vehicle's nose asymmetry (enables the asymmetric forebody vortices).
    karman_phase: (N,) phase of the alternating vortex shedding near broadside
    (enables its side force; advanced at the Strouhal frequency by the caller);
    karman_gain: (N,) growth of its lift under lock-in with a bending mode.
    """
    def flex_du(x):            # (N,n) stations -> (N,n,2) extra crossflow, summed over the bending modes
        fs, eta, eta_d = flex[:3]
        p, dp = fs.phi(x), fs.dphi(x)                                  # (N,n,M)
        return (np.einsum("nkm,nmp->nkp", p, eta_d)
                - u[:, 0:1, None] * np.einsum("nkm,nmp->nkp", dp, eta))
    n_modes = flex[1].shape[1] if flex is not None else 1
    Q = np.zeros((u.shape[0], n_modes, 2))      # generalised forces (mode, plane)
    n_tors = flex[0].omega_t.shape[1] if flex is not None else 1
    Qt = np.zeros((u.shape[0], n_tors))         # generalised torques on the torsion modes
    N = u.shape[0]
    V = np.linalg.norm(u, axis=1)
    Vs = np.maximum(V, 1e-6)
    q = 0.5 * rho * V * V
    mach = V / np.maximum(a, 1e-6)
    A = geom.A_ref[cfg]
    ca = u[:, 0] / Vs
    u_perp = u.copy()
    u_perp[:, 0] = 0.0
    up_n = np.linalg.norm(u_perp, axis=1)
    sa = up_n / Vs
    up_hat = u_perp / np.maximum(up_n, 1e-9)[:, None]
    nose_first = ca >= 0.0

    # ---- axial
    cA_nf = np.where(geom.blunt_top[cfg], np.interp(mach, _CA_MACH, _CA_BLUNT),
                     np.interp(mach, _CA_MACH, _CA_OGIVE))
    cA_nf = cA_nf + np.where(engines_firing, 0.0, np.interp(mach, _CA_MACH, _CA_BASE) * geom.base_ratio[cfg])
    c_t = thrust / np.maximum(q * A, 1e-3)
    srp = np.where(engines_firing, np.maximum(1.0 / (1.0 + 3.0 * c_t), 0.1), 1.0)
    cA_tf = np.interp(mach, _CA_MACH, _CA_TAIL) * srp
    if geom.ca_tf_scale is not None:
        cA_tf = cA_tf * geom.ca_tf_scale[cfg]
    cA = np.where(nose_first, cA_nf, cA_tf) * geom.frontal_ratio[cfg]
    Fx = -q * A * cA * ca * np.abs(ca)
    F = np.zeros((N, 3))
    F[:, 0] = Fx
    T = np.zeros((N, 3))

    # ---- potential normal force (Munk/Barrowman), opposes the crossflow
    cna = np.where(nose_first, geom.cna_nf[cfg], geom.cna_tf[cfg])
    mom = np.where(nose_first, geom.mom_nf[cfg], geom.mom_tf[cfg])
    # Centre of pressure of the potential lift, inside the body (cna ~ 0 when
    # the flow is broadside or the shape has no lifting area change).
    x_cp = np.where(np.abs(cna) > 1e-6, mom / np.where(np.abs(cna) > 1e-6, cna, 1.0), 0.5 * (geom.s_bot[cfg] + geom.s_top[cfg]))
    x_cp = np.clip(x_cp, geom.s_bot[cfg], geom.s_top[cfg])
    up_p, up_hat_p, sa_p = u_perp, up_hat, sa
    if flex is not None:      # incidence of the bent body at the potential centre of pressure
        up_p = u_perp.copy()
        up_p[:, 1:] += flex_du(x_cp[:, None])[:, 0, :]
        up_np = np.linalg.norm(up_p, axis=1)
        sa_p = up_np / Vs
        up_hat_p = up_p / np.maximum(up_np, 1e-9)[:, None]
    k_pot = q * A * sa_p * np.abs(ca)
    Fpot = -(k_pot * cna)[:, None] * up_hat_p
    F += Fpot
    arm = mom - cna * cm[:, 0]  # sum C_k (s_k - s_cm)
    # torque of sum_k x_k xhat x F_k
    xhat_cross = np.stack([np.zeros(N), -up_hat_p[:, 2], up_hat_p[:, 1]], axis=1)  # xhat x up_hat
    T += -(k_pot * arm)[:, None] * xhat_cross
    if flex is not None:
        Q += np.einsum("np,nm->nmp", Fpot[:, 1:], flex[0].phi(x_cp[:, None])[:, 0, :])

    # ---- viscous crossflow strips
    rx = geom.strip_s[cfg] - cm[:, 0:1]
    ry = geom.strip_y[cfg] - cm[:, 1:2]
    rz = geom.strip_z[cfg] - cm[:, 2:3]
    # local velocity u + w x r (only the perpendicular components)
    uy = u[:, 1:2] + w[:, 2:3] * rx - w[:, 0:1] * rz
    uz = u[:, 2:3] + w[:, 0:1] * ry - w[:, 1:2] * rx
    if flex is not None:
        du = flex_du(geom.strip_s[cfg])
        uy = uy + du[..., 0]
        uz = uz + du[..., 1]
    un = np.sqrt(uy * uy + uz * uz)
    cdc = np.interp((un / np.maximum(a[:, None], 1e-6)).ravel(), _CDC_MACH, _CDC).reshape(un.shape)
    k = 0.5 * rho[:, None] * geom.eta[cfg][:, None] * cdc * geom.strip_d[cfg] * geom.strip_ds[cfg] * un
    if body_lag is not None:      # separated (vortex) crossflow force still building up (vortex_lag_update)
        k = k * body_lag[:, None]
    fy = -k * uy
    fz = -k * uz
    F[:, 1] += fy.sum(1)
    F[:, 2] += fz.sum(1)
    T[:, 0] += (ry * fz - rz * fy).sum(1)
    T[:, 1] += (-rx * fz).sum(1)
    T[:, 2] += (rx * fy).sum(1)
    if flex is not None:
        ps = flex[0].phi(geom.strip_s[cfg])                                # (N,K,M)
        Q[:, :, 0] += np.einsum("nk,nkm->nm", fy, ps)
        Q[:, :, 1] += np.einsum("nk,nkm->nm", fz, ps)

    # ---- asymmetric forebody vortices (nose-first flow at high incidence)
    if asym_phase is not None and geom.nose_theta is not None:
        f_as = asym_vortex_strength(geom.nose_theta[cfg], np.arctan2(up_n, u[:, 0]), mach * sa)
        if body_lag is not None:
            f_as = f_as * body_lag
        if np.any(f_as > 0.0):
            # Bistable sign, fixed to the body: it turns over as the crossflow
            # comes round past the asymmetry's azimuth.
            sgn = np.tanh(4.0 * np.cos(np.arctan2(up_hat[:, 2], up_hat[:, 1]) - asym_phase))
            fore = geom.strip_s[cfg] > (geom.s_top[cfg] - geom.nose_len[cfg] - ASYM_FOREBODY * geom.D_ref[cfg])[:, None]
            mag = (0.5 * rho[:, None] * un * un * geom.strip_d[cfg] * geom.strip_ds[cfg] * fore
                   * (ASYM_CY * f_as * sgn)[:, None])
            fy_a, fz_a = -mag * up_hat[:, 2:3], mag * up_hat[:, 1:2]       # along xhat x (crossflow)
            F[:, 1] += fy_a.sum(1)
            F[:, 2] += fz_a.sum(1)
            T[:, 0] += (ry * fz_a - rz * fy_a).sum(1)
            T[:, 1] += (-rx * fz_a).sum(1)
            T[:, 2] += (rx * fy_a).sum(1)
            if flex is not None:
                ps = flex[0].phi(geom.strip_s[cfg])
                Q[:, :, 0] += np.einsum("nk,nkm->nm", fy_a, ps)
                Q[:, :, 1] += np.einsum("nk,nkm->nm", fz_a, ps)

    # ---- alternating vortex shedding near broadside (zero mean)
    if karman_phase is not None:
        f_k = karman_strength(np.arctan2(up_n, u[:, 0]), mach * sa)
        if body_lag is not None:
            f_k = f_k * body_lag
        if np.any(f_k > 0.0):
            corr = np.sqrt(np.minimum(1.0, 2.0 * KARMAN_LC * geom.D_ref[cfg] / np.maximum(geom.length[cfg], 1e-3)))
            amp = math.sqrt(2.0) * KARMAN_CL * corr * f_k * np.sin(karman_phase)                    # (N,)
            if karman_gain is not None:                    # lock-in with a bending mode
                amp = amp * karman_gain
            mag = 0.5 * rho[:, None] * un * un * geom.strip_d[cfg] * geom.strip_ds[cfg] * amp[:, None]
            fy_k, fz_k = -mag * up_hat[:, 2:3], mag * up_hat[:, 1:2]
            F[:, 1] += fy_k.sum(1)
            F[:, 2] += fz_k.sum(1)
            T[:, 0] += (ry * fz_k - rz * fy_k).sum(1)
            T[:, 1] += (-rx * fz_k).sum(1)
            T[:, 2] += (rx * fy_k).sum(1)
            if flex is not None:
                ps = flex[0].phi(geom.strip_s[cfg])
                Q[:, :, 0] += np.einsum("nk,nkm->nm", fy_k, ps)
                Q[:, :, 1] += np.einsum("nk,nkm->nm", fz_k, ps)
    F_body = F.copy()

    # ---- aerosurfaces
    F_fin = np.zeros((N, 3))
    fin_cn = fin_speed = None
    if fins.count:
        r = fins.pos[None, :, :] - cm[:, None, :]
        uf = u[:, None, :] + cross(w[:, None, :], r)
        if flex is not None:
            uf = uf.copy()
            uf[..., 1:] += flex_du(np.broadcast_to(fins.pos[None, :, 0], (N, fins.count)))
        wf = -uf
        wn = np.linalg.norm(wf, axis=2)
        wn_s = np.maximum(wn, 1e-6)
        is_flap = fins.kind[None, :] == FIN_KIND["flap"]
        d = np.where(is_flap, 0.0, fin_defl)
        cd, sd = np.cos(d), np.sin(d)
        n_f = cd[..., None] * fins.e_norm[None] + sd[..., None] * np.array([1.0, 0.0, 0.0])
        s_af = np.einsum("nfi,nfi->nf", wf, n_f) / wn_s
        c_af = np.sqrt(np.maximum(1.0 - s_af * s_af, 0.0))
        mf = wn / np.maximum(a[:, None], 1e-6)
        mfac = np.stack([np.interp(mf[:, j], fins.mach_tab, fins.mach_fac[j]) for j in range(fins.count)], 1)
        cn_lin = fins.cna[None] * mfac * s_af * c_af
        fin_cn, fin_speed = cn_lin, wn
        if fin_lag is not None:      # circulatory lift lags (Wagner); crossflow drag does not
            cn_lin = (1.0 - WAGNER_A.sum()) * cn_lin + fin_lag
        cn = cn_lin + 1.2 * s_af * np.abs(s_af)
        open_frac = np.where(is_flap, 0.2 + 0.8 * (0.5 + 0.5 * fin_defl / np.maximum(fins.dmax[None], 1e-9)), 1.0)
        qf = 0.5 * rho[:, None] * wn * wn * fins.area[None] * open_frac * fin_active
        Ff = (qf * cn)[..., None] * n_f + (qf * fins.cd0[None])[..., None] * (wf / wn_s[..., None])
        F_fin = Ff.sum(1)
        F += F_fin
        T += cross(r, Ff).sum(1)
        if flex is not None:
            xf = np.broadcast_to(fins.pos[None, :, 0], (N, fins.count))
            Q += np.einsum("nfp,nfm->nmp", Ff[..., 1:], flex[0].phi(xf))
            Qt += np.einsum("nf,nfm->nm", cross(r, Ff)[..., 0], flex[0].psi(xf))

    # ---- other drag devices (legs, parachute): drag along the local flow
    if extra_drag_area is not None and extra_drag_area.size:
        r = extra_drag_pos - cm[:, None, :]
        ue = u[:, None, :] + cross(w[:, None, :], r)
        un_e = np.linalg.norm(ue, axis=2)
        Fe = -(0.5 * rho[:, None] * un_e * extra_drag_area)[..., None] * ue
        F += Fe.sum(1)
        T += cross(r, Fe).sum(1)

    rn = np.where(nose_first, geom.nose_radius_nf[cfg], geom.nose_radius_tf[cfg])
    heat = sutton_graves_k * np.sqrt(np.maximum(rho, 0.0) / np.maximum(rn, 0.05)) * V ** 3
    alpha = np.arctan2(up_n, u[:, 0])
    return AeroResult(F, T, F_body, F_fin, q, mach, alpha, heat, Q, Qt, fin_cn, fin_speed)
