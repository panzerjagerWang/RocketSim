# SPDX-License-Identifier: BSD-3-Clause
"""RocketSim: a batch of independent 6-DOF variable-mass rockets.

State per environment (all arrays have a leading batch axis N):

    r, v       position / velocity of the CoM in the inertial frame (the CoM
               with every slosh mass at rest in its neutral position)
    q          attitude quaternion body -> inertial (scalar first)
    w          body angular velocity (body axes)
    prop       main propellant per element [kg];  rcs_prop: RCS propellant
    slosh      lateral displacement / velocity of the first slosh mode of
               every tank column (body y, z)
    cfg        configuration index (which stages are still attached)
    actuators  per-engine throttle / lit flag / ignitions left, normalised
               gimbal (y, z, roll), per-fin deflection, leg deployment,
               parachute inflation
    unsettled  how far the ullage gas has travelled from the top of the
               liquid toward the outlet of each stage's tanks (0 settled,
               1 gas at the outlet; for engine starts)

Each ``step(cmd)`` processes discrete events (separation, jettison, payload
release, legs, parachute, hold-down release), advances actuator dynamics,
integrates the rigid body and the slosh modes with RK4 (actuators held over
the step), and evaluates diagnostics at the new state. Forces are itemised in
``diag`` (thrust, aerodynamic body and fins, RCS, gravity, contact, slosh):
the "mechanical transparency" applied to rockets.

The rotational equation is that of a variable-mass body: besides the external
torques it carries the gravity-gradient torque, the jet damping of the
exhaust leaving the nozzle exits and the d(I)/dt term of the draining tanks.
The structure is rigid and the RCS acts without lag (docs/physics.md).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..constants import G0
from ..mathx import (cross, unit, quat_deriv, quat_from_matrix, quat_normalize, quat_rotate, quat_rotate_inv,
                     quat_to_matrix, skew)
from ..vehicle import aero
from ..vehicle.model import VehicleModel
from .flex import N_BEND, N_MODES, N_TBASIS, N_TORS, FlexModel, advance
from .world import World

# Bumped whenever the dynamics change (keys cached trajectories).
PHYSICS_VERSION = 17
# Physical effects that can be switched off (e.g. to reproduce a simpler model
# or to measure what an effect costs a controller).
PHYSICS_DEFAULTS = {
    "slosh": True,             # first lateral slosh mode of every tank (spring-mass)
    "variable_mass": True,     # jet damping and d(I)/dt in the rotational equation
    "gravity_gradient": True,  # torque of the central body's gravity gradient
    "settling": True,          # engine starts need settled propellant (or a PMD)
    "liquid_roll": 0.0,        # share of the liquids' own roll inertia that spins with the tanks
    "flex": True,              # six bending and three torsion modes (flex.N_BEND, N_TORS; aeroelastic, follower thrust)
    "flex_sensing": True,      # the IMU (at the active stage's forward end) feels the bending slope rate
    "start_transient": True,   # engines reach thrust start_delay after the ignition command
    "ground_effect": True,     # jet-induced suck-down of the base near the ground (Wyatt)
    "unsteady_aero": True,     # fin lift (Wagner) and the body's separated crossflow (vortex build-up) lag the incidence
    "vortex_asymmetry": True,  # side force of asymmetric forebody vortices at high incidence (pointed noses)
    "vortex_shedding": True,   # alternating (Karman) side force of the body near broadside
    "added_mass": True,        # apparent mass of the air moved by the body, and buoyancy
    "plume_surface": True,     # the plume erodes regolith: a crater under the engines, dust over the ground
}
FLEX_ZETA = 0.01               # structural damping ratio of the bending mode
# Hot staging: the upper stage's engines light before the stages part. Their jets
# strike the dome of the stage below and leave sideways through the vented ring; a
# jet turned through 90 deg pushes on the dome with its whole thrust, and part of
# the flow leaves the vents still moving aft, so the dome takes HOT_STAGE_CAPTURE of
# the thrust and the stack gains the rest (assumed: no flight figure is published).
# Once released, the dome d metres behind still catches 1 / (1 + (d / D)^2) of the
# jets (D: stage diameter; the plumes spread as they leave).
HOT_STAGE_CAPTURE = 0.85
RCS_TAU = 0.02                 # RCS thruster response time constant [s] (valve + chamber, 10-50 ms)
# Propellant settling. When the axial specific force a_x turns negative the
# ullage gas migrates aft through the liquid as a Taylor bubble rising at
# U = C_TAYLOR sqrt(|a_x| D) (Davies & Taylor 1950) and reaches the outlet
# after crossing the liquid column h; a positive a_x sends it back. The state
# is phi = travelled distance / h: a start needs phi < PHI_START, a running
# engine ingests gas (flames out) at phi >= 1. In weightlessness
# (|a_x| < A_MICRO) the liquid wets the walls and floats; after MICRO_DISPERSE
# seconds it is taken as dispersed (phi = 1).
C_TAYLOR, PHI_START = 0.35, 0.5
A_MICRO, MICRO_DISPERSE = 2e-3, 120.0
# Lateral slosh: settling acceleration floor (low-g surface tension and
# baffles still give the mode some stiffness) and the largest w*dt kept for
# a stable RK4 step; displacement limit as a fraction of the tank radius.
SLOSH_A_FLOOR, SLOSH_WDT_MAX, SLOSH_MAX_DISP = 0.05, 1.6, 0.5
_E_LAT = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])   # body (y, z) -> body xyz
# Plume-surface interaction (Roberts 1963): the jet spreads over a footprint of
# radius r_e + h tan(beta) (beta ~25 deg in vacuum, narrower in dense air) and
# shears the surface at PSI_CF times its pressure; where that exceeds the
# regolith's threshold the surface erodes. Crater depth is kept at PSI_RADII
# about the erosion-weighted centre, its walls no steeper than the angle of
# repose.
PSI_CF, PSI_REPOSE = 0.05, np.tan(np.radians(35.0))
# Armouring: a fragment of diameter D moves where the wall shear exceeds Shields'
# threshold PSI_SHIELDS rho_grain g D (rough turbulent flow); the coarser ones stay
# as a lag whose mass per area L covers 1 - exp(-L / (2/3 rho_grain D)) of the
# ground (2/3 rho D: one closed layer of spheres).
PSI_SHIELDS = 0.045
PSI_RADII = np.geomspace(0.25, 400.0, 28)


EJECTA_ANGLE = np.radians(2.0)     # launch angle of the spray (1-3 deg: Apollo video photogrammetry)


def ejecta_flight(D, p, U, L, rho_r, g, rho_air=0.0, cd=1.0, n=60):
    """Speed [m/s] and range [m] of a fragment of diameter D [m] blown out by a jet
    pressing p [Pa] on the ground: the wall jet's gas runs at U (the exhaust speed)
    with density p / U^2 and drags the fragment, a = 3/4 cd rho_g (U - v)^2 / (rho_r D),
    over the length L [m]; it leaves at EJECTA_ANGLE and flies through air of density
    rho_air (none: the vacuum range v^2 sin 2a / g). Arrays broadcast."""
    D, p, U, L = np.broadcast_arrays(*(np.asarray(x, float) for x in (D, p, U, L)))
    k = 0.75 * cd * p / np.maximum(U * U, 1e-9) / (rho_r * D)
    v = np.zeros_like(D)
    dx = L / n
    for _ in range(n):                       # d(v^2/2)/dx = k (U - v)^2
        v = np.sqrt(np.maximum(v * v + 2.0 * k * np.maximum(U - v, 0.0) ** 2 * dx, 0.0))
        v = np.minimum(v, U)
    if np.all(np.asarray(rho_air) <= 0.0):
        return v, v * v * np.sin(2.0 * EJECTA_ANGLE) / g
    # Through air: drag 3/4 cd rho_air |u| u / (rho_r D), integrated to the ground.
    ka = 0.75 * cd * np.asarray(rho_air, float) / (rho_r * D)
    ux, uz = v * np.cos(EJECTA_ANGLE), v * np.sin(EJECTA_ANGLE)
    x, z = np.zeros_like(v), np.zeros_like(v)
    flying = v > 0
    dt = np.maximum(2.0 * uz / g, 1e-3) / 400.0
    for _ in range(4000):
        if not flying.any():
            break
        s = np.hypot(ux, uz)
        ux, uz = ux - ka * s * ux * dt, uz - (g + ka * s * uz) * dt
        x, z = x + np.where(flying, ux * dt, 0.0), z + np.where(flying, uz * dt, 0.0)
        flying &= z >= 0.0
    return v, x


def _segment(R, t):
    """Area of a disk of radius R beyond a chord at signed distance t from its centre."""
    t = np.clip(t, -R, R)
    return R * R * np.arccos(t / R) - t * np.sqrt(np.maximum(R * R - t * t, 0.0))


def kuhn_two_jet(R, pi, pj, d, h, npr):
    """Jet-induced lift in hover of two equal round jets under a disk-shaped base
    of radius R (Kuhn, Bellavia, Corsiglia & Wardwell 1991, NASA TM-102268),
    as a fraction of the jet dynamic pressure q_j = T_jet / A_j times area
    [m^2]: (fountain lift, suck-down), the second negative. pi, pj: (n, 2) jet
    centres on the base; d: jet diameter; h: height of the base; npr: nozzle
    pressure ratio (the data reach 6). The fountain between the jets rises onto
    the base over a strip 2 X0 wide along their bisector,

        X0 / e = 0.8 (S/A_j)^-0.21 (h/e)^0.5,
        Cp_max = 8 (e/d)^-2 (S/A_j)^-0.25 (e/(e+h))^3.3     (e/(e+h) > 0.4),
                 95 (e/d)^-2 (S/A_j)^-0.25 (e/(e+h))^6      (below),
        dL_f = 0.5 dS Cp_max q_j,   dS = 2 X0 2y,

    with e the half-spacing, S the base area and 2y the strip's length on the
    base; on each jet's side S' of the bisector the vortex-like flow between
    jet and fountain and the outboard wall jet pull it down,

        dL_s = Ks (Cp_min - Cp_inf) (S' - dS/2) q_j,
        Cp_min - Cp_inf = -0.71 (e/d)^-2 (S'/A_j)^0.25 (e/(e+h))^3.5,
        Ks = 0.01 (Sv/Ss)^0.55 (e/d)^2 NPR^-0.12 (h/d_e)^(1.3 (Sv/Ss)^-0.25 - 1),

    Ss the base beyond the jet, Sv = S' - Ss - dS/2 (its ratio held to the
    data's 0.3-4), d_e = sqrt(2) d. (Ks's 0.01 is that of the report's Fig. 18,
    whose data it fits, -0.3 T at most; its text prints 0.1.) Also returns the
    first moment of both about the base's centre [m^3, (..., 2)]: the fountain
    acts at the jets' midpoint, each suck-down at the centroid of its jet's side
    (Kuhn's report sums the increments times their arms in the same way)."""
    pi, pj = np.asarray(pi, float), np.asarray(pj, float)
    S, Aj = np.pi * R * R, 0.25 * np.pi * d * d
    e = 0.5 * np.linalg.norm(pi - pj, axis=-1)
    u = (pi - pj) / np.maximum(2.0 * e, 1e-9)[..., None]          # from jet j to jet i
    m = 0.5 * (pi + pj)
    s = np.einsum("...i,...i->...", m, u)                          # centre to the bisector, along u
    two_y = 2.0 * np.sqrt(np.maximum(R * R - s * s, 0.0))
    hh = np.maximum(h, 0.05 * e)
    k = e / (e + hh)
    X0 = 0.8 * e * (S / Aj) ** -0.21 * np.sqrt(hh / e)
    cp = np.where(k > 0.4, 8.0 * k ** 3.3, 95.0 * k ** 6) * (e / d) ** -2 * (S / Aj) ** -0.25
    dS = np.minimum(2.0 * X0 * two_y, S)
    lift = 0.5 * dS * cp
    suck = np.zeros_like(lift)
    mom = lift[..., None] * m
    npr = np.clip(npr, 1.0, 6.0)
    for sign, p in ((1.0, pi), (-1.0, pj)):
        Sp = _segment(R, sign * s)                                 # this jet's side of the bisector
        Ss = _segment(R, sign * np.einsum("...i,...i->...", p, u))  # beyond the jet
        Sv = np.maximum(Sp - Ss - 0.5 * dS, 0.0)
        r = np.clip(Sv / np.maximum(Ss, 1e-9), 0.3, 4.0)
        dcp = -0.71 * (e / d) ** -2 * (Sp / Aj) ** 0.25 * k ** 3.5
        Ks = 0.01 * r ** 0.55 * (e / d) ** 2 * npr ** -0.12 * (hh / (np.sqrt(2.0) * d)) ** (1.3 * r ** -0.25 - 1.0)
        ls = Ks * dcp * np.maximum(Sp - 0.5 * dS, 0.0)
        suck = suck + ls
        c = 2.0 / 3.0 * np.maximum(R * R - s * s, 0.0) ** 1.5 / np.maximum(Sp, 1e-12)   # side's centroid
        mom = mom + (ls * sign * c)[..., None] * u
    return lift, suck, mom


def cluster_ground_lift(R, pos, area, thrust, h, npr):
    """Fountain lift and suck-down of a lit engine cluster near the ground, as
    fractions of its thrust. Kuhn's method is for two jets; a cluster is taken
    as its pairs of nearest neighbours (within 1.2 times the closest spacing:
    the sides of a ring, centre to outer jets in a line), each on the whole
    base, weighted 2/n so that the base is counted once per jet (exact for two
    jets). pos: (n, 2) jet centres on the base; area: exit areas; thrust: per jet.
    Also returns the closest pair's e/d (the data cover 3.5-6) and the lateral
    first moment of the force over the base (2,) [m, per unit thrust]: zero for a
    symmetric cluster, not with an engine out."""
    pos, area, thrust = np.asarray(pos, float), np.asarray(area, float), np.asarray(thrust, float)
    n, T = len(pos), float(thrust.sum())
    if n < 2 or T <= 0.0:
        return 0.0, 0.0, 0.0, np.zeros(2)
    dist = np.linalg.norm(pos[:, None] - pos[None], axis=2)
    iu, ju = np.triu_indices(n, 1)
    near = dist[iu, ju] <= 1.2 * dist[iu, ju].min() + 1e-9
    i, j = iu[near], ju[near]
    A = 0.5 * (area[i] + area[j])
    d = 2.0 * np.sqrt(A / np.pi)
    lf, ls, mom = kuhn_two_jet(R, pos[i], pos[j], d, h, npr)
    q = 0.5 * (thrust[i] + thrust[j]) / A
    w = 2.0 / n
    return (float((w * lf * q).sum() / T), float((w * ls * q).sum() / T), float((0.5 * dist[i, j] / d).min()),
            ((w * q)[:, None] * mom).sum(0) / T)
_edges = np.concatenate([[0.0], 0.5 * (PSI_RADII[1:] + PSI_RADII[:-1]), [PSI_RADII[-1]]])
PSI_RING = np.pi * np.diff(_edges ** 2)        # ground area each radius bin stands for
# Deep cratering: centreline dynamic pressure of a round turbulent jet
# u_c / u_0 ~ 6 d / x, i.e. the core spreads at tan = 1/12; pits deepen at up to
# PSI_BCF_RATE. Bearing-capacity factors (Prandtl-Reissner, Vesic).
PSI_CORE, PSI_BCF_RATE = 1.0 / 12.0, 0.5
# Plume gas in the soil: viscosity of the (cooled) exhaust gas in the pores and
# the deepest charged layer kept.
PSI_GAS_MU, PSI_PORE_MAX = 2e-5, 5.0
# Engine-section (base) heating of the active stage, on a lumped heat shield,
# calibrated to the Saturn V S-IC base heat shield in flight (AS-501..503;
# Boeing D5-15796-1, NASA CR, Figs. 4-19, 4-24: radiation calorimeters between
# the outboard F-1 engines):
#   * plume radiation eps F sigma T_p^4: the soot of the afterburning kerosene
#     mantle at T_p ~ 1900 K seen with a view factor F ~ 0.25 (emissivity by
#     propellant: sooty kerosene 0.5; methane 0.1; the gas bands of hydrogen and
#     storable exhaust 0.05) gives 92 kW/m^2 near the ground (S-IC: ~9 W/cm^2),
#     falling to 0.45 of that above ~15 km as the mantle stops burning (S-IC:
#     ~5 W/cm^2 at 10 km, 4-5 W/cm^2 at 45-60 km);
#   * recirculation: once the plumes of a cluster swell into each other, gas
#     turns back into the base (S-IC TV cameras: first at 12-13 km, fully
#     established at 18-20 km), BASE_KREC (mdot / A_base) c_p (T_r - T_w) with
#     T_r ~ 1800 K, shaped in the plume expansion E = sqrt(p_e / p_a):
#     rising over E = 1.8-3.5, then falling as (3.6 / E)^1.1 and gone by E = 30;
#     the S-IC "hump" of 19-21 W/cm^2 at 20-21 km (mdot / A_base = 164 kg/(m^2 s))
#     sets BASE_KREC;
#   * entry, flying engines first: half the stagnation-point heating, cut by a
#     retro-plume as the drag is (1/(1 + 3 C_T)).
# Heat-shield heat capacity BASE_C [J/(m^2 K)], emissivity 0.85; above BASE_T_MAX
# the engine section is lost (outcome "overheat" in the launch and recovery tasks).
BASE_TP, BASE_F, BASE_KREC, BASE_TR, BASE_C, SIGMA_SB = 1900.0, 0.25, 3.06e-4, 1800.0, 3.0e4, 5.670e-8
BASE_T_MAX = 1600.0
# Shutting down part of a cluster (the S-IC's inboard engine, AS-501..503): the
# residual fuel-rich products of the stopped engine fill the base and its radiation
# jumps by ~4.5 W/cm^2 for a second or two (Fig. 4-24, at 41-56 km on all three
# flights). Scaled by the stopped engine's mass flow per base area against the
# S-IC's (one F-1, 2,600 kg/s over 79.5 m^2), decaying over BASE_SPIKE_TAU.
BASE_SPIKE, BASE_SPIKE_REF, BASE_SPIKE_TAU = 4.5e4, 32.7, 1.0
# Heat soak: the engine bay behind the shield (thrust structure, lines, avionics),
# a second node of heat capacity BASE_BAY_C [J/(m^2 K)] behind an insulating
# blanket of conductance BASE_BAY_H [W/(m^2 K)]. Checked against AS-506
# (MPR-SAT-FE-69-9, Fig. 18-2): the S-IC aft compartment stayed at 285-304 K
# through the burn with no sensor rising beyond ~5 K, while the shield reached
# ~700 K; flown along that burn the bay warms 0.9 K, and the data allow a
# blanket of up to ~29 W/(m^2 K) (scripts/base_heating_check.py).
BASE_BAY_C, BASE_BAY_H = 2.0e5, 5.0
BASE_PLUME_EPS = {"kerolox": 0.5, "kerolox_densified": 0.5, "methalox": 0.1, "methalox_densified": 0.1, "hydrolox": 0.05, "hypergolic": 0.05,
                  "hydrazine": 0.05}


def _smooth(a, b, x):
    u = np.clip((x - a) / (b - a), 0.0, 1.0)
    return u * u * (3.0 - 2.0 * u)


def karman_lock_in(ws, un, D, omega, eta, eta_d, phase, dt):
    """Lock-in of the body's vortex shedding with a bending mode (Blevins 1990;
    Williamson & Govardhan 2004). Within ~20 % of a bending frequency the
    shedding takes the structure's frequency and is pulled toward the phase that
    feeds its motion (side force with the modal velocity), and its lift grows
    with the vibration amplitude A, C_L' (1 + 3 A/D) up to A/D = 0.5.
    ws: (N,) Strouhal shedding rate [rad/s]; un: (N, 2) body crossflow; D: (N,)
    diameter; omega: (N, M) bending frequencies; eta, eta_d: (N, M, 2) modal
    coordinates (peak deflection) and rates. Returns the shedding rate, the
    phase pull over dt and the lift gain."""
    N = ws.shape[0]
    ar = np.arange(N)
    unn = np.linalg.norm(un, axis=1)
    es = np.stack([-un[:, 1], un[:, 0]], 1) / np.maximum(unn, 1e-9)[:, None]   # side direction (of the force)
    k = np.argmin(np.abs(omega - ws[:, None]) / omega, axis=1)
    wk = omega[ar, k]
    lock = (np.abs(wk - ws) < 0.2 * wk) & (unn > 1.0)
    x = np.einsum("np,np->n", eta[ar, k], es)
    v = np.einsum("np,np->n", eta_d[ar, k], es)
    theta = np.arctan2(-v / np.maximum(wk, 1e-6), x)                  # motion x = A cos(theta)
    err = np.angle(np.exp(1j * (theta + np.pi - phase)))               # force ~ sin(phase) ~ v
    A = np.hypot(x, v / np.maximum(wk, 1e-6))
    return (np.where(lock, wk, ws), np.where(lock, np.clip(wk * dt, 0.0, 1.0) * err, 0.0),
            np.where(lock, 1.0 + 3.0 * np.minimum(A / D, 0.5), 1.0))


def base_heat_flux(eps, p_amb, mdot_per_area, n_lit, T_w, p_exit=7.0e4):
    """Plume radiation and recirculation heat flux [W/m^2] into a stage's base
    (see BASE_TP); arrays broadcast. T_w: wall temperature [K] (300: a cold-wall
    calorimeter, as measured in flight)."""
    p = np.asarray(p_amb, float)
    q_rad = np.where(n_lit > 0, eps * BASE_F * SIGMA_SB * BASE_TP ** 4 * (0.45 + 0.55 * _smooth(1.5e4, 8.0e4, p)), 0.0)
    E = np.sqrt(p_exit / np.maximum(p, 1e-3))
    shape = _smooth(1.8, 3.5, E) * np.minimum(1.0, 3.6 / E) ** 1.1 * (1.0 - _smooth(15.0, 30.0, E))
    q_rec = np.where(n_lit >= 2, BASE_KREC * mdot_per_area * 2000.0 * np.maximum(BASE_TR - T_w, 0.0) * shape, 0.0)
    return q_rad + q_rec


def PSI_BEARING(phi_deg):
    t = np.tan(np.radians(phi_deg))
    Nq = np.exp(np.pi * t) * np.tan(np.radians(45.0 + 0.5 * phi_deg)) ** 2
    return Nq, (Nq - 1.0) / t, 2.0 * (Nq + 1.0) * t


@dataclass
class Command:
    """Normalised actuator commands for a batch (see ``zeros``)."""
    throttle: np.ndarray            # (N,4) per engine group in [0,1]; <=0 shuts the group down
    gimbal: np.ndarray              # (N,3) y-tilt, z-tilt, roll, each in [-1,1] of the gimbal range
    fins: np.ndarray                # (N,3) virtual roll, pitch, yaw in [-1,1] (nose-first convention)
    rcs: np.ndarray                 # (N,6) roll, pitch, yaw torque; y, z, x translation in [-1,1]
    separate: np.ndarray            # (N,) bool
    deploy_legs: np.ndarray         # (N,) bool
    jettison_fairing: np.ndarray    # (N,) bool
    release: np.ndarray             # (N,) int payload index to release, -1 none
    deploy_chute: np.ndarray        # (N,) bool
    release_clamp: np.ndarray       # (N,) bool
    cut_chute: np.ndarray | None = None  # (N,) bool: release a deployed parachute
    # (N,) throttle in [0,1] of every engine of the next stage while it is still
    # attached (hot staging); the channels above keep driving the stage below.
    hot_stage: np.ndarray | None = None

    @staticmethod
    def zeros(n: int) -> "Command":
        return Command(np.zeros((n, 4)), np.zeros((n, 3)), np.zeros((n, 3)), np.zeros((n, 6)),
                       np.zeros(n, bool), np.zeros(n, bool), np.zeros(n, bool), np.full(n, -1),
                       np.zeros(n, bool), np.zeros(n, bool))


@dataclass
class Release:
    """State of an object that left the vehicle (stage, payload, fairing)."""
    env: int
    kind: str
    index: int
    t: float
    r: np.ndarray
    v: np.ndarray
    q: np.ndarray
    w: np.ndarray
    mass: float
    extra: dict = field(default_factory=dict)


class RocketSim:
    def __init__(self, vehicle: VehicleModel, world: World, num_envs: int = 1, dt: float = 0.02,
                 seed: int | None = None, record_releases: bool = True, physics: dict | None = None):
        self.vm = vehicle
        self.world = world
        self.N = num_envs
        self.dt = dt
        unknown = set(physics or {}) - set(PHYSICS_DEFAULTS)
        if unknown:
            raise ValueError(f"unknown physics option(s) {sorted(unknown)}; known: {sorted(PHYSICS_DEFAULTS)}")
        self.physics = {**PHYSICS_DEFAULTS, **(physics or {})}
        vehicle.liquid_roll = float(self.physics["liquid_roll"])
        self.K = int(vehicle.t_el.size)
        self.flex_model = FlexModel(vehicle) if self.physics["flex"] else None
        self._vol = aero.body_volume_moments(vehicle.aero)   # displaced volume and its moments, per configuration
        st = vehicle.spec.stages
        self.imu_station = np.array([st[b].s0 + st[b].length - 0.5 for b in vehicle.bottom])
        self.rng = np.random.default_rng(seed)
        # (A stream of its own, so the other random draws stay as they were.)
        self.rng_asym = np.random.default_rng(None if seed is None else [int(seed), 7919])
        # Plume soot emissivity of each element (base heating).
        self._base_eps = np.array([BASE_PLUME_EPS.get(st.engines[0].engine.propellant if st.engines else "", 0.1)
                                   for st in vehicle.spec.stages])
        self.record_releases = record_releases
        e = vehicle.engines
        g = e.gimbaled & (e.gimbal_max > 0)
        self.gimbal_rate_norm = float(np.min(e.gimbal_rate[g] / e.gimbal_max[g])) if g.any() else 1.0
        self.releases: list[Release] = []
        self._alloc()

    # ------------------------------------------------------------- state
    def _alloc(self):
        N, vm = self.N, self.vm
        E, F, L = vm.engines.count, vm.fins.count, vm.n_el
        self.t = np.zeros(N)
        self.r = np.zeros((N, 3))
        self.v = np.zeros((N, 3))
        self.q = np.tile([1.0, 0.0, 0.0, 0.0], (N, 1))
        self.w = np.zeros((N, 3))
        self.cfg = np.zeros(N, dtype=int)
        self.prop = np.tile(vm.el_prop0, (N, 1))
        self.rcs_prop = np.tile(vm.el_rcs_cap, (N, 1))
        self.pay_on = np.ones((N, vm.n_pay))
        self.fairing_on = np.ones(N)
        self.throttle = np.zeros((N, E))
        self.lit = np.zeros((N, E), dtype=bool)
        self.ign_left = np.tile(vm.engines.restarts, (N, 1))
        self.start_t = np.zeros((N, E))      # remaining start transient per engine
        self.fail_t = np.full((N, E), np.inf)    # time each engine fails (shuts down for good)
        self.gimbal = np.zeros((N, 3))
        self.fin = np.zeros((N, F))
        self.legs = np.zeros(N)
        self.legs_cmd = np.zeros(N, dtype=bool)
        self.chute = np.zeros(N)
        self.chute_state = np.zeros(N, dtype=int)  # 0 stowed, 1 deployed, 2 failed, 3 released
        # Environments held where they are (a multi-phase mission waits for the rest of
        # the batch): step() leaves their state and clock untouched.
        self.hold = np.zeros(N, dtype=bool)
        self.clamped = np.zeros(N, dtype=bool)
        self.clamp_rF = np.zeros((N, 3))
        self.clamp_qF = np.tile([1.0, 0.0, 0.0, 0.0], (N, 1))
        self.gust = np.zeros((N, 3))
        self.wind_dir = np.full(N, np.radians(self.world.wind.direction_deg))
        self.wind_scale = np.ones(N)
        self.tile = np.zeros(N, dtype=int)
        self.deck_phase = np.zeros(N)
        self.heat_load = np.zeros(N)
        self.base_T = np.full(N, 290.0)            # base heat-shield temperature [K]
        self.bay_T = np.full(N, 290.0)             # engine bay behind the shield [K]
        self.base_spike = np.zeros(N)              # radiation of a part-cluster shutdown [W/m^2]
        self._base_on = np.zeros((N, self.vm.engines.count), dtype=bool)
        self._base_mdot = np.zeros((N, self.vm.engines.count))
        self._base_cfg = np.zeros(N, dtype=int)       # configuration the shield belongs to (staging: a new one)
        self.max_q = np.zeros(N)
        self.cmd_rcs = np.zeros((N, 6))
        self.invalid = np.zeros(N, dtype=bool)
        self.slosh_s = np.zeros((N, self.K, 2))
        self.slosh_v = np.zeros((N, self.K, 2))
        self.unsettled = np.zeros((N, L))
        self.micro_t = np.zeros(N)
        self.ullage = np.zeros(N, dtype=bool)
        self.Idot = np.zeros((N, 3, 3))
        self.eta = np.zeros((N, N_MODES, 2))     # bending modal coordinates (mode, plane); N_BEND dynamic
        self.eta_d = np.zeros((N, N_MODES, 2))
        self.twist = np.zeros((N, N_TBASIS))     # torsion modal coordinates [rad]; N_TORS dynamic
        self.twist_d = np.zeros((N, N_TBASIS))
        self.launch_mount = np.zeros(N, dtype=bool)
        self.fin_x = np.zeros((N, F, 2))         # Wagner lag states of the fin lift
        self.cf = np.zeros((N, 2))               # effective (vortex-lagged) crossflow of the body
        self._cf_new = np.ones(N, dtype=bool)
        self.asym_phase = self.rng_asym.uniform(0.0, 2.0 * np.pi, N)   # azimuth of each nose tip's asymmetry
        self.karman_phase = self.rng_asym.uniform(0.0, 2.0 * np.pi, N)  # phase of the alternating shedding
        self.karman_gain = np.ones(N)                 # lift growth of a locked-in shedding
        # Plume-surface interaction: eroded mass, the crater (centre east/north,
        # depth at PSI_RADII) and the optical depth of the fine dust raised.
        self.eroded = np.zeros(N)
        self.erosion_rate = np.zeros(N)
        self.crater_c = np.zeros((N, 2))
        self.crater_w = np.zeros(N)
        self.crater_d = np.zeros((N, PSI_RADII.size))
        self.dust_tau = np.zeros(N)
        self.bcf_depth = np.zeros(N)              # deepest bearing-capacity pit
        self.pore_p = np.zeros(N)                 # plume gas overpressure charged into the soil [Pa]
        self.pore_d = np.zeros(N)                 # depth it reached [m]
        self.pore_R = np.zeros(N)                 # radius of the charged patch [m]
        self.dge_depth = np.zeros(N)              # deepest diffused-gas eruption [m]
        self.lag = np.zeros((N, PSI_RADII.size, 0))   # coarse lag per radius bin and size class [kg/m^2]
        self.armour = np.zeros(N)                 # fraction of the footprint the lag covers
        self.rock_moved = np.zeros(N)             # largest fragment the jet has moved [m]
        self.dmov_bin = np.zeros((N, PSI_RADII.size))  # largest movable rock reached at each radius [m]
        self.ejecta_v = np.zeros(N)               # fastest launch of the smallest counted rock [m/s]
        self.ejecta_at = np.zeros((N, 4))         # ... and its conditions: pressure, gas speed, length, air density
        self._fs = None
        # Per-environment dispersions (domain randomisation): thrust, Isp and aerodynamic force scales.
        self.thrust_scale = np.ones(N)
        self.isp_scale = np.ones(N)
        self.aero_scale = np.ones(N)
        self.diag: dict[str, np.ndarray] = {}
        self._mass_dirty = True

    def reset(self, mask: np.ndarray | None = None, *, r=None, v=None, q=None, w=None, cfg=0,
              prop=None, rcs_prop=None, t=0.0, legs_deployed=False, clamped=False, pay_on=None,
              fairing_on=True, tile=None, deck_phase=None, ignitions=None, lit=None, throttle=None):
        """(Re)initialise the environments in ``mask`` (default: all)."""
        m = np.ones(self.N, dtype=bool) if mask is None else np.asarray(mask, dtype=bool)
        n = int(m.sum())
        if n == 0:
            return
        vm = self.vm

        def put(arr, val, shape_tail=()):
            if val is None:
                return
            arr[m] = np.broadcast_to(np.asarray(val, dtype=arr.dtype), (n,) + shape_tail)

        put(self.t, t)
        put(self.r, r, (3,))
        put(self.v, v, (3,))
        if q is not None:
            put(self.q, q, (4,))
        else:
            self.q[m] = [1.0, 0.0, 0.0, 0.0]
        put(self.w, w if w is not None else 0.0, (3,))
        put(self.cfg, cfg)
        self.prop[m] = vm.el_prop0 if prop is None else np.broadcast_to(prop, (n, vm.n_el))
        self.rcs_prop[m] = vm.el_rcs_cap if rcs_prop is None else np.broadcast_to(rcs_prop, (n, vm.n_el))
        self.pay_on[m] = 1.0 if pay_on is None else np.broadcast_to(pay_on, (n, vm.n_pay))
        self.fairing_on[m] = float(fairing_on) if np.isscalar(fairing_on) else np.asarray(fairing_on)[m]
        self.throttle[m] = 0.0 if throttle is None else throttle
        self.lit[m] = False if lit is None else lit
        self.ign_left[m] = vm.engines.restarts if ignitions is None else ignitions
        self.start_t[m] = 0.0
        self.fail_t[m] = np.inf
        self.gimbal[m] = 0.0
        self.fin[m] = 0.0
        self.legs[m] = 1.0 if legs_deployed else 0.0
        self.legs_cmd[m] = legs_deployed
        self.chute[m] = 0.0
        self.chute_state[m] = 0
        self.hold[m] = False
        self.gust[m] = 0.0
        self.heat_load[m] = 0.0
        self.base_T[m] = 290.0
        self.bay_T[m] = 290.0
        self.base_spike[m] = 0.0
        self._base_on[m] = False
        self._base_cfg[m] = self.cfg[m]
        self.max_q[m] = 0.0
        self.cmd_rcs[m] = 0.0
        self.invalid[m] = False
        self.slosh_s[m] = 0.0
        self.slosh_v[m] = 0.0
        self.unsettled[m] = 0.0
        self.micro_t[m] = 0.0
        self.ullage[m] = False
        self.Idot[m] = 0.0
        self.eta[m] = 0.0
        self.eta_d[m] = 0.0
        self.twist[m] = 0.0
        self.twist_d[m] = 0.0
        self.fin_x[m] = 0.0
        self.cf[m] = 0.0
        self._cf_new[m] = True               # starts from the crossflow it finds
        self.asym_phase[m] = self.rng_asym.uniform(0.0, 2.0 * np.pi, n)
        self.karman_phase[m] = self.rng_asym.uniform(0.0, 2.0 * np.pi, n)
        for a in (self.eroded, self.erosion_rate, self.crater_c, self.crater_w, self.crater_d, self.dust_tau, self.bcf_depth,
                  self.pore_p, self.pore_d, self.pore_R, self.dge_depth, self.lag, self.armour, self.rock_moved,
                  self.dmov_bin, self.ejecta_v, self.ejecta_at):
            a[m] = 0.0
        self._fs = None
        put(self.tile, tile if tile is not None else 0)
        put(self.deck_phase, deck_phase if deck_phase is not None else 0.0)
        self.clamped[m] = clamped
        # Launched from a hold-down mount: its flame trench ducts the jet away.
        self.launch_mount[m] = clamped
        if clamped:
            idx = np.nonzero(m)[0]
            self.clamp_rF[idx] = self.world.to_fixed(self.r[idx], self.t[idx])
            Rf = np.einsum("nji,njk->nik", self.world.R_IF(self.t[idx]), quat_to_matrix(self.q[idx]))
            self.clamp_qF[idx] = quat_from_matrix(Rf)
        self.releases = [rel for rel in self.releases if not m[rel.env]]
        self._diagnose()
        if self.physics["unsteady_aero"] and vm.fins.count and self.diag.get("fin_cn") is not None:
            # Start from the steady lift of the initial incidence.
            self.fin_x[m] = aero.WAGNER_A * self.diag["fin_cn"][m][..., None]
            self._diagnose()

    # -------------------------------------------------------- utilities
    def mass_properties(self, prop=None, rcs_prop=None):
        return self.vm.mass_properties(self.cfg, self.prop if prop is None else prop,
                                       self.rcs_prop if rcs_prop is None else rcs_prop,
                                       self.pay_on, self.fairing_on, self.chute_state == 3)

    def body_axis(self, k: int = 0) -> np.ndarray:
        e = np.zeros((self.N, 3))
        e[:, k] = 1.0
        return quat_rotate(self.q, e)

    # ------------------------------------------------------------ events
    def _events(self, cmd: Command):
        vm = self.vm
        N = self.N
        sep = cmd.separate & (self.cfg < vm.n_cfg - 1)
        self._mass_dirty = bool(sep.any() or (cmd.jettison_fairing & (self.fairing_on > 0)).any()
                                or (cmd.release >= 0).any())
        if not self._mass_dirty:
            self._events_continuous(cmd)
            return
        # The state is the CoM: a change of configuration moves it within the
        # body, so r and v are carried over to the new CoM (no jump of the
        # structure in space).
        M0, cm0, _ = self.mass_properties()
        if sep.any():
            idx = np.nonzero(sep)[0]
            self.cfg[idx] += 1
            self.slosh_s[idx] = 0.0
            self.slosh_v[idx] = 0.0
            self.eta[idx] = 0.0
            self.eta_d[idx] = 0.0
            self.twist[idx] = 0.0
            self.twist_d[idx] = 0.0
            M1, cm1, _ = self.mass_properties()
            for i in idx:
                old = self.cfg[i] - 1
                dropped = [el for el in vm.configs[old] if el not in vm.configs[old + 1]]
                m_drop = M0[i] - M1[i]
                # Separation pushers: 0.5 m/s on the upper stack, recoil on the stage.
                push = np.array([0.5, 0.0, 0.0])
                recoil = push * M1[i] / max(m_drop, 1e-9)
                e = vm.engines
                on_drop = np.isin(e.element, dropped)
                extra = {}
                hot = self._hot_thrust(i, old)
                if hot > 0.0:
                    # Hot staging: no pushers; the upper stage's jets drive the stages apart.
                    push = np.zeros(3)
                    recoil = np.array([self._plume_kick(i, hot, M1[i], m_drop, on_drop), 0.0, 0.0])
                    extra["plume_dv"] = float(recoil[0])
                if self.record_releases:
                    d = (M0[i] * cm0[i] - M1[i] * cm1[i]) / max(m_drop, 1e-9) - cm0[i]
                    self.releases.append(Release(
                        int(i), "stage", int(dropped[0]), float(self.t[i]), self.r[i] + quat_rotate(self.q[i], d),
                        self.v[i] + quat_rotate(self.q[i], cross(self.w[i], d) - recoil),
                        self.q[i].copy(), self.w[i].copy(), float(m_drop),
                        {"elements": dropped, "prop": self.prop[i, dropped].tolist(),
                         "rcs_prop": self.rcs_prop[i, dropped].tolist(), "cm_station": float(cm0[i, 0]),
                         "lit": self.lit[i, on_drop].tolist(), "throttle": self.throttle[i, on_drop].tolist(),
                         "ign_left": self.ign_left[i, on_drop].tolist(), **extra}))
                self.v[i] += quat_rotate(self.q[i], push)
            self._shift_com(idx, cm1[idx] - cm0[idx])
        jet = cmd.jettison_fairing & (self.fairing_on > 0)
        if jet.any():
            idx = np.nonzero(jet)[0]
            _, cma, _ = self.mass_properties()
            for i in idx:
                if self.record_releases:
                    d = np.array([vm.fair_s, 0.0, 0.0]) - cma[i]
                    self.releases.append(Release(int(i), "fairing", 0, float(self.t[i]),
                                                 self.r[i] + quat_rotate(self.q[i], d),
                                                 self.v[i] + quat_rotate(self.q[i], cross(self.w[i], d)),
                                                 self.q[i].copy(), self.w[i].copy(), vm.fair_m))
            self.fairing_on[jet] = 0.0
            _, cmb, _ = self.mass_properties()
            self._shift_com(idx, cmb[idx] - cma[idx])
        rel = (cmd.release >= 0) & (cmd.release < max(vm.n_pay, 1))
        for i in np.nonzero(rel)[0]:
            k = int(cmd.release[i])
            if vm.n_pay == 0 or self.pay_on[i, k] <= 0 or self.fairing_on[i] > 0 and vm.fair_m > 0:
                continue
            M, cm, _ = self.mass_properties()
            off = np.array([vm.pay_s[k] - cm[i, 0], 0.0, 0.0])
            r_item = self.r[i] + quat_rotate(self.q[i], off)
            v_item = self.v[i] + quat_rotate(self.q[i], cross(self.w[i], off) + vm.pay_eject)
            self.pay_on[i, k] = 0.0
            # Recoil on the remaining vehicle (momentum of the push).
            M2, cm2, _ = self.mass_properties()
            self.v[i] -= quat_rotate(self.q[i], vm.pay_eject * vm.pay_m[k] / M2[i])
            self._shift_com(np.array([i]), cm2[i:i + 1] - cm[i:i + 1])
            tipoff = self.rng.normal(0.0, 0.003, 3)
            self.releases.append(Release(int(i), "payload", k, float(self.t[i]), r_item, v_item, self.q[i].copy(),
                                         self.w[i].copy() + tipoff, float(vm.pay_m[k]),
                                         {"name": vm.pay_names[k]}))
        self._events_continuous(cmd)

    def _shift_com(self, idx: np.ndarray, d: np.ndarray):
        """Move the reference point of environments idx by d (body axes): the
        CoM after a change of the mass distribution."""
        if len(idx) == 0:
            return
        self.r[idx] += quat_rotate(self.q[idx], d)
        self.v[idx] += quat_rotate(self.q[idx], cross(self.w[idx], d))
        if self.clamped[idx].any():
            j = idx[self.clamped[idx]]
            self.clamp_rF[j] = self.world.to_fixed(self.r[j], self.t[j])

    def _engine_thrust(self, i: int, sel: np.ndarray) -> float:
        """Thrust [N] now of the engines sel (E,) of environment i."""
        e = self.vm.engines
        p = float(self.diag["p_amb"][i]) if "p_amb" in self.diag else 0.0
        thr = self.throttle[i] * sel
        return float((np.maximum(thr * e.thrust_vac * self.thrust_scale[i] - p * e.exit_area, 0.0) * (thr > 0)).sum())

    def _hot_thrust(self, i: int, cfg: int) -> float:
        """Thrust [N] of engines of environment i burning above the active stage of
        configuration cfg (hot staging)."""
        vm = self.vm
        return self._engine_thrust(i, vm.attached[cfg, vm.engines.element].astype(bool) & ~vm.eng_active[cfg])

    def _plume_kick(self, i: int, thrust: float, m_up: float, m_low: float, on_low: np.ndarray) -> float:
        """Speed [m/s] the released stage loses to the upper stage's jets after a hot
        staging: the two masses under the upper stage's thrust, the lower stage's own
        (the engines it keeps burning) and the jets' push on its dome, which fades as
        the gap d opens (see HOT_STAGE_CAPTURE), integrated until the push is spent."""
        D = float(self.vm.aero.D_ref[min(self.cfg[i], self.vm.n_cfg - 1)])
        a_low = self._engine_thrust(i, on_low) / max(m_low, 1e-9)
        d = dd = dv = 0.0
        h = 0.01
        for _ in range(600):
            push = HOT_STAGE_CAPTURE * thrust / (1.0 + (d / D) ** 2)
            dv += push / m_low * h
            dd += (thrust / m_up + push / m_low - a_low) * h
            d = max(d + dd * h, 0.0)
            if d > 12.0 * D:
                break
        return dv

    def _events_continuous(self, cmd: Command):
        vm, N = self.vm, self.N
        self.legs_cmd |= cmd.deploy_legs
        if vm.legs is not None:
            has = vm.bottom[self.cfg] == vm.legs.element
            self.legs = np.where(self.legs_cmd & has,
                                 np.minimum(self.legs + self.dt / vm.legs.deploy_time, 1.0), self.legs)
        if vm.chute:
            dep = cmd.deploy_chute & (self.chute_state == 0) & (vm.chute_el[self.cfg] >= 0)
            if dep.any():
                q, mach = self.diag.get("q", np.zeros(N)), self.diag.get("mach", np.zeros(N))
                lim = np.array([vm.chute[e]["max_q"] if e >= 0 else 0 for e in vm.chute_el[self.cfg]])
                limm = np.array([vm.chute[e]["max_mach"] if e >= 0 else 0 for e in vm.chute_el[self.cfg]])
                ok = (q <= lim) & (mach <= limm)
                self.chute_state = np.where(dep, np.where(ok, 1, 2), self.chute_state)
            infl = np.array([vm.chute[e]["inflation"] if e >= 0 else 1.0 for e in vm.chute_el[self.cfg]])
            if cmd.cut_chute is not None:
                cut = cmd.cut_chute & (self.chute_state == 1)
                self.chute_state = np.where(cut, 3, self.chute_state)
                if cut.any():
                    self._mass_dirty = True
            self.chute = np.where(self.chute_state == 1, np.minimum(self.chute + self.dt / infl, 1.0), 0.0)
        self.clamped &= ~cmd.release_clamp

    # --------------------------------------------------------- actuators
    def _actuators(self, cmd: Command, p_amb: np.ndarray):
        vm, e, dt = self.vm, self.vm.engines, self.dt
        act = vm.eng_active[self.cfg]                                   # (N,E)
        gc = np.clip(cmd.throttle, 0.0, 1.0)
        member = e.groups[None, :, :]                                   # (1,E,4)
        ecmd = np.max(np.where(member, gc[:, None, :], 0.0), axis=2)    # (N,E)
        if cmd.hot_stage is not None:
            # Hot staging: the next stage's engines burn while it is still attached.
            hs = np.clip(cmd.hot_stage, 0.0, 1.0)[:, None] * vm.eng_next[self.cfg]
            ecmd = np.where(hs > 0.0, hs, np.where(act, ecmd, 0.0))
            act = act | (hs > 0.0)
        has_prop = self.prop[:, e.element] > 0.0
        # A failed engine shuts down (its thrust tails off) and cannot be relit.
        want = (ecmd > 1e-3) & act & has_prop & (self.t[:, None] < self.fail_t)
        can_ign = (self.ign_left > 0) & (p_amb[:, None] <= e.p_max[None, :])
        ignite = want & ~self.lit & can_ign
        if self.physics["settling"]:
            # A start needs liquid at the tank outlet: settled propellant, a
            # propellant management device, or the vehicle held on the pad. The
            # start sequence fires the RCS aft-to-fore (ullage) until it is.
            settled = (self.unsettled[:, e.element] < PHI_START) | vm.el_pmd[e.element][None, :] | self.clamped[:, None]
            # ... and keeps firing through the start transient, until the engines push:
            # stopped as the start began, a negative axial force (a ship's belly-flop drag)
            # unsettled the liquid again before thrust came, the engines ingested gas and
            # each retry spent an ignition.
            starting = self.lit & (self.start_t > 0.0) & ~vm.el_pmd[e.element][None, :] & ~self.clamped[:, None]
            self.ullage = (ignite & ~settled).any(1) | starting.any(1)
            ignite &= settled
        self.ign_left = self.ign_left - ignite.astype(int)
        # Start transient: no thrust until the engine reaches ignition, then spool-up.
        delay = e.start_delay if self.physics["start_transient"] else np.zeros_like(e.start_delay)
        self.start_t = np.where(ignite, delay[None, :], np.maximum(self.start_t - dt, 0.0))
        self.lit = (self.lit | ignite) & want
        target = np.where(self.lit & (self.start_t <= 0.0), np.clip(ecmd, e.min_throttle, e.max_throttle), 0.0)
        alpha = 1.0 - np.exp(-dt / e.tau)
        self.throttle += (target - self.throttle) * alpha
        self.throttle = np.where(self.throttle < 1e-4, 0.0, self.throttle)
        self.throttle *= act & has_prop
        # Gimbal (normalised, rate limited).
        g_goal = np.clip(cmd.gimbal, -1.0, 1.0)
        step = self.gimbal_rate_norm * dt
        self.gimbal += np.clip(g_goal - self.gimbal, -step, step)
        # Fins.
        if vm.fins.count:
            mix = vm.fin_mix[self.cfg]                                  # (N,F,3)
            fc = np.clip(cmd.fins, -1.0, 1.0)
            goal = np.clip(np.einsum("nfk,nk->nf", mix, fc), -1.0, 1.0) * vm.fins.dmax * vm.fins.movable
            fstep = vm.fins.rate * dt
            self.fin += np.clip(goal - self.fin, -fstep, fstep)
        c_rcs = np.clip(cmd.rcs, -1.0, 1.0)
        c_rcs[:, 5] = np.where(self.ullage, 1.0, c_rcs[:, 5])
        goal = c_rcs * (self.rcs_prop[np.arange(self.N), np.maximum(vm.rcs_el[self.cfg], 0)] > 0)[:, None] \
            * (vm.rcs_el[self.cfg] >= 0)[:, None]
        # Thruster response: valve opening and chamber pressure rise (tens of
        # milliseconds), a first-order lag of RCS_TAU (with the engines' start transient).
        lag = 1.0 - np.exp(-dt / RCS_TAU) if self.physics["start_transient"] else 1.0
        self.cmd_rcs = self.cmd_rcs + (goal - self.cmd_rcs) * lag

    def _gusts(self):
        wm = self.world.wind
        if wm.gust_sigma <= 0:
            return
        a = np.exp(-self.dt / wm.gust_tau)
        self.gust = a * self.gust + wm.gust_sigma * np.sqrt(1 - a * a) * self.rng.normal(size=(self.N, 3))

    # -------------------------------------------------------- dynamics
    def _thrust(self, cm, p_amb, prop):
        """Engine forces/torques in body axes and mass flow per element."""
        vm, e = self.vm, self.vm.engines
        has_prop = prop[:, e.element] > 0.0
        thr = self.throttle * has_prop
        F = np.maximum(thr * e.thrust_vac * self.thrust_scale[:, None] - p_amb[:, None] * e.exit_area, 0.0) \
            * (thr > 0)                                                   # (N,E)
        # (Engines burning above the active stage push on its dome: hot staging.)
        F = F * np.where(vm.eng_active[self.cfg], 1.0, 1.0 - HOT_STAGE_CAPTURE)
        gm = np.where(e.gimbaled, e.gimbal_max, 0.0)
        ty = self.gimbal[:, 0:1] * gm
        tz = self.gimbal[:, 1:2] * gm
        tr = self.gimbal[:, 2:3] * gm
        tilt = np.zeros(F.shape + (3,))
        tilt[..., 1] = ty + tr * e.roll_dir[:, 1]
        tilt[..., 2] = tz + tr * e.roll_dir[:, 2]
        tn = np.linalg.norm(tilt, axis=-1)
        tn_c = np.minimum(tn, np.maximum(gm, 1e-12))
        scale = np.where(tn > 1e-12, np.sin(tn_c) / np.maximum(tn, 1e-12), 0.0)
        d = tilt * scale[..., None]
        d[..., 0] = np.cos(tn_c)
        fs = self._fs
        if fs is not None:
            # Follower thrust: each engine points along the bent axis at its mount.
            slope = np.einsum("nem,nmp->nep", fs.dphi(np.broadcast_to(e.pos[None, :, 0], F.shape)), self.eta)
            d[..., 1] += slope[..., 0] * d[..., 0]
            d[..., 2] += slope[..., 1] * d[..., 0]
            d /= np.linalg.norm(d, axis=-1, keepdims=True)
        f = F[..., None] * d                                          # (N,E,3)
        r = e.pos[None] - cm[:, None, :]
        force = f.sum(1)
        torque = cross(r, f).sum(1)
        mdot_e = thr * e.mdot_max * (self.thrust_scale / self.isp_scale)[:, None]          # (N,E)
        Q, Qt = np.zeros((self.N, N_MODES, 2)), np.zeros((self.N, N_TBASIS))
        if fs is not None:
            xe = np.broadcast_to(e.pos[None, :, 0], F.shape)
            Q = np.einsum("nep,nem->nmp", f[..., 1:], fs.phi(xe))
            Qt = np.einsum("ne,nem->nm", cross(r, f)[..., 0], fs.psi(xe))      # roll torques twist the stack
        return force, torque, mdot_e @ vm.eng_onehot, F.sum(1), mdot_e, (Q, Qt)

    def _rcs(self, cm):
        vm = self.vm
        el = vm.rcs_el[self.cfg]
        has = el >= 0
        elc = np.maximum(el, 0)
        Fth = vm.rcs_F[elc] * has
        R = vm.rcs_R[elc]
        st = vm.rcs_st[elc]                                             # (N,K)
        valid = ~np.isnan(st)
        x = np.where(valid, st - cm[:, 0:1], 0.0)
        sg = np.sign(x)
        c = self.cmd_rcs
        nst = valid.sum(1)
        fy = 2 * Fth[:, None] * np.clip(c[:, 3:4] / np.maximum(nst, 1)[:, None] + c[:, 2:3] * sg, -1, 1) * valid
        fz = 2 * Fth[:, None] * np.clip(c[:, 4:5] / np.maximum(nst, 1)[:, None] - c[:, 1:2] * sg, -1, 1) * valid
        # Axial translation: fore/aft-facing thrusters (2 per station).
        fx = 2 * Fth * np.clip(c[:, 5], -1, 1) * nst
        force = np.stack([fx, fy.sum(1), fz.sum(1)], 1)
        tx = c[:, 0] * 4 * Fth * R * nst
        torque = np.stack([tx, (-x * fz).sum(1), (x * fy).sum(1)], 1)
        isp = vm.rcs_isp[elc]
        mdot = (np.abs(fx) + np.abs(fy).sum(1) + np.abs(fz).sum(1) + np.abs(tx) / np.maximum(R, 0.1)) / (isp * G0) * has
        Q, Qt = np.zeros((self.N, N_MODES, 2)), np.zeros((self.N, N_TBASIS))
        if self._fs is not None:
            xs = np.where(valid, st, cm[:, 0:1])
            p = self._fs.phi(xs) * valid[..., None]
            Q = np.stack([np.einsum("nk,nkm->nm", fy, p), np.einsum("nk,nkm->nm", fz, p)], -1)
            # Roll couples, shared by the stations.
            Qt = np.einsum("nk,nkm->nm", tx[:, None] / np.maximum(nst, 1)[:, None] * valid, self._fs.psi(xs))
        return force, torque, mdot, el, (Q, Qt)

    def _contact_points(self):
        vm, N = self.vm, self.N
        pts_b, kinds = [], []
        if vm.legs is not None:
            lg = vm.legs
            has = (vm.bottom[self.cfg] == lg.element) & (self.legs > 0.9)
            pb = lg.foot_stowed[None] + (lg.foot_deployed - lg.foot_stowed)[None] * self.legs[:, None, None]
            pts_b.append(pb)
            kinds.append(np.broadcast_to(np.where(has, 1, 0)[:, None], (N, lg.count)))
        pts_b.append(vm.hard[self.cfg])
        kinds.append(np.where(vm.hard_mask[self.cfg], 2, 0))
        return np.concatenate(pts_b, axis=1), np.concatenate(kinds, axis=1)

    def _contact(self, r, v, q, w, cm, t, h):
        """Leg and hard-point ground contact (only for environments near the
        ground). Returns inertial force, body torque and per-point info."""
        vm, N = self.vm, self.N
        P, kind = self._contact_points()
        K = P.shape[1]
        force = np.zeros((N, 3))
        torque = np.zeros((N, 3))
        info = {"pen": np.zeros((N, K)), "Fn": np.zeros((N, K)), "kind": kind, "flags": np.ones((N, K), int),
                "vn": np.zeros((N, K)), "gap": np.full((N, K), 1e9), "vt": np.zeros((N, K)),
                "normal": np.zeros((N, K, 3)), "rel": np.zeros((N, K, 3)), "vs": np.zeros((N, K, 3)), "mu": 0.5}
        if self.world.body is None:
            return force, torque, info
        site_alt = self.world.site.altitude if self.world.site is not None else 0.0
        near = (h - site_alt) < (vm.aero.length[self.cfg] + 150.0)
        if not near.any():
            return force, torque, info
        idx = np.nonzero(near)[0]
        rel = P[idx] - cm[idx, None, :]
        kd = kind[idx]
        R = quat_to_matrix(q[idx])
        pw = r[idx, None, :] + np.einsum("nij,nkj->nki", R, rel)
        vb = cross(w[idx, None, :], rel)
        vw = v[idx, None, :] + np.einsum("nij,nkj->nki", R, vb)
        gap, normal, vs, flags = self.world.surface(pw, t[idx], self.tile[idx], self.deck_phase[idx],
                                                    crater=self._crater_arg(idx))
        pen = np.maximum(-gap, 0.0) * (kd > 0)
        vrel = vw - vs
        vn = np.einsum("nki,nki->nk", vrel, normal)
        vt = vrel - vn[..., None] * normal
        if vm.legs is not None:
            k_leg, c_leg = vm.legs.stiffness, vm.legs.damping
            stroke, mu = vm.legs.stroke, vm.legs.friction
        else:
            m_ref = float(vm.el_m.sum())
            k_leg = m_ref * G0 / (4 * 0.05)
            c_leg = 2 * 0.7 * np.sqrt(k_leg * m_ref / 4)
            stroke, mu = 0.05, 0.5
        # Structural hard points are as stiff as a leg: any such contact ends the
        # mission anyway, and stiffer far-from-CoM contacts make RK4 unstable.
        k = np.where(kd == 1, k_leg, k_leg)
        c = np.where(kd == 1, c_leg, 0.5 * c_leg)
        Fn = k * pen + 5.0 * k_leg * np.maximum(pen - stroke, 0.0) * (kd == 1) - c * vn * (pen > 0)
        Fn = np.maximum(Fn, 0.0) * (pen > 0)
        vtn = np.linalg.norm(vt, axis=-1)
        # Regularised Coulomb friction (0.5 m/s keeps the ODE non-stiff); the
        # post-step friction impulse (_friction_impulse) removes the remaining slip.
        Ft = -(mu * Fn / np.sqrt(vtn * vtn + 0.5 ** 2))[..., None] * vt
        Fc = Fn[..., None] * normal + Ft                                # inertial
        force[idx] = Fc.sum(1)
        Fb = np.einsum("nji,nkj->nki", R, Fc)
        torque[idx] = cross(rel, Fb).sum(1)
        for key, val in (("pen", pen), ("Fn", Fn), ("flags", flags), ("vn", vn), ("gap", gap), ("vt", vtn),
                         ("normal", normal), ("rel", rel), ("vs", vs)):
            info[key][idx] = val
        info["mu"] = mu
        return force, torque, info

    def _ground_effect(self, q, thrust, p_amb, cinfo):
        """Jet-induced suck-down near the ground (body axes). The jet spreading
        over the ground as a wall jet entrains the gas under the base and
        lowers its pressure; Wyatt's single-jet correlation, as reviewed by
        Kuhn et al. (NASA TM-102261, which found it a lower bound),

            dL / T = -0.012 (h / D)^-2.3

        with h the height of the base above the surface and D the base
        diameter (h/D >= 0.25), scaled by how squarely the jet meets the
        ground and by the ambient pressure (no gas to entrain in vacuum).

        A cluster of separate jets (two or more lit, half-spacing e over three
        exit diameters) instead raises a fountain between them onto the base and
        pulls it down around them: Kuhn et al.'s two-jet method (cluster_ground_lift,
        NPR taken at the data's 6). Closer jets merge into one before they reach
        the ground and keep the single-jet law; between e/d = 1.5 and 3 the two
        are blended. The cluster's force acts where Kuhn's increments act (the
        fountains at the jets' midpoints, the suck-down over each jet's side):
        no moment for a symmetric cluster, a pitching moment with an engine out.
        Returns force and torque, body axes."""
        N = self.N
        F = np.zeros((N, 3))
        Tq = np.zeros((N, 3))
        if not self.physics["ground_effect"] or self.world.body is None:
            return F, Tq
        kind, gap = cinfo["kind"], cinfo["gap"]
        g_aft = np.where(kind == 2, gap, np.inf).min(1)
        on = (thrust > 0) & (g_aft < 1e8) & ~self.launch_mount
        if not on.any():
            return F, Tq
        D = self.vm.aero.D_ref[self.cfg]
        ratio = np.maximum(np.maximum(g_aft, 0.0) / D, 0.25)
        n = np.where((kind == 2)[..., None], cinfo["normal"], 0.0).sum(1)
        n = n / np.maximum(np.linalg.norm(n, axis=1), 1e-9)[:, None]
        square = np.maximum(np.einsum("ni,ni->n", quat_rotate(q, np.broadcast_to([1.0, 0.0, 0.0], (N, 3))), n), 0.0)
        f_p = np.clip(p_amb / 2e4, 0.0, 1.0)
        F[:, 0] = np.where(on, -0.012 * thrust * ratio ** -2.3 * square * f_p, 0.0)
        e = self.vm.engines
        lit = self.lit & (self.throttle > 0.01)
        for i in np.nonzero(on & (lit.sum(1) >= 2) & (g_aft < 4.0 * D))[0]:
            k = lit[i]
            f, s, ed, mom = cluster_ground_lift(0.5 * D[i], e.pos[k, 1:], e.exit_area[k],
                                                e.thrust_vac[k] * self.throttle[i, k], max(g_aft[i], 0.0), 6.0)
            t = np.clip((ed - 1.5) / 1.5, 0.0, 1.0)
            w = t * t * (3.0 - 2.0 * t)
            if w > 0.0:
                scale = w * thrust[i] * square[i] * f_p[i]
                F[i, 0] = (1.0 - w) * F[i, 0] + (f + s) * scale
                # An axial force at lateral (y, z) on the base: torque (0, z F, -y F).
                Tq[i, 1], Tq[i, 2] = mom[1] * scale, -mom[0] * scale
        return F, Tq

    def _friction_impulse(self):
        """Stick/slip at the contacts as a velocity-level impulse bounded by the
        Coulomb cone over one step: removes tangential slip of the CoM and spin
        about the contact normal (both unconditionally stable)."""
        c = self.diag.get("contact")
        if c is None:
            return
        Fn = c["Fn"]
        on = Fn.sum(1) > 0
        if not on.any():
            return
        idx = np.nonzero(on)[0]
        dt = self.dt
        mu = c["mu"]
        w8 = Fn[idx] / Fn[idx].sum(1, keepdims=True)
        n = unit((c["normal"][idx] * w8[..., None]).sum(1))
        vs = (c["vs"][idx] * w8[..., None]).sum(1)
        M = self.diag["mass"][idx]
        vrel = self.v[idx] - vs
        vt = vrel - np.einsum("ni,ni->n", vrel, n)[:, None] * n
        vtn = np.linalg.norm(vt, axis=1)
        dv_max = mu * Fn[idx].sum(1) * dt / M
        self.v[idx] -= vt * np.minimum(1.0, dv_max / np.maximum(vtn, 1e-12))[:, None]
        # Spin about the normal (relative to the rotating ground).
        R = quat_to_matrix(self.q[idx])
        w_i = np.einsum("nij,nj->ni", R, self.w[idx])
        w_ground = np.array([0.0, 0.0, self.world.omega])
        wn = np.einsum("ni,ni->n", w_i - w_ground, n)
        I_i = np.einsum("nij,njk,nlk->nil", R, self.diag["inertia"][idx], R)
        In = np.einsum("ni,nij,nj->n", n, I_i, n)
        rel_i = np.einsum("nij,nkj->nki", R, c["rel"][idx])
        r_t = rel_i - np.einsum("nki,ni->nk", rel_i, n)[..., None] * n[:, None, :]
        tau_max = mu * (Fn[idx] * np.linalg.norm(r_t, axis=2)).sum(1)
        dw = -wn * np.minimum(1.0, tau_max * dt / np.maximum(In * np.abs(wn), 1e-12))
        self.w[idx] += np.einsum("nji,nj->ni", R, dw[:, None] * n)

    @staticmethod
    def _add_apparent_mass(A, am):
        """Apparent mass of the air in the rigid-body block of A: axial ka,
        lateral ml, first moment sa (couples lateral and angular acceleration:
        a section at x - x_cm moves with a_y + w'_z d, a_z - w'_y d) and
        transverse moment ia (symmetric, positive definite)."""
        ka, ml, sa, ia = am
        A[:, 0, 0] += ka
        A[:, 1, 1] += ml
        A[:, 2, 2] += ml
        A[:, 1, 5] += sa
        A[:, 5, 1] += sa
        A[:, 2, 4] -= sa
        A[:, 4, 2] -= sa
        A[:, 4, 4] += ia
        A[:, 5, 5] += ia

    def _solve_motion(self, w, M, I, F_b, tau, g_b, slosh, am=None):
        """Accelerations in body axes: of the reference point (the neutral CoM),
        the angular acceleration and the slosh accelerations.

        Without slosh this is Newton-Euler for the rigid body. With slosh masses
        m_k at neutral positions rho_k (relative to the CoM) displaced laterally
        by S_k, linear momentum, angular momentum about the CoM and each mass's
        lateral equation give one linear system (first order in S_k):

            M a + sum m_k S''_k - [sum m_k S_k]x w'          = F + M g - sum m_k (2 w x S'_k + w x (w x S_k))
            [sum m_k S_k]x a + I w' + sum m_k rho_k x S''_k  = tau - w x I w + (sum m_k S_k) x g
                                                              - sum m_k rho_k x (2 w x S'_k)
            m_k P (a + w' x rho_k + S''_k)                   = -k_k s_k - c_k s'_k
                                                              + m_k P (g - w x (w x rho_k) - 2 w x S'_k)

        (P: lateral components). The axial load on a displaced mass gives the
        overturning moment (sum m_k S_k) x (a - g) of a sloshing tank. The air's
        apparent mass (am) adds to the rigid-body block."""
        N = self.N
        Iw = np.einsum("nij,nj->ni", I, w)
        rot = tau - cross(w, Iw)
        if slosh is None:
            if am is None:
                return F_b / M[:, None] + g_b, np.linalg.solve(I, rot[..., None])[..., 0], None
            A = np.zeros((N, 6, 6))
            A[:, 0:3, 0:3] = M[:, None, None] * np.eye(3)
            A[:, 3:6, 3:6] = I
            self._add_apparent_mass(A, am)
            x = np.linalg.solve(A, np.concatenate([F_b + M[:, None] * g_b, rot], 1)[..., None])[..., 0]
            return x[:, 0:3], x[:, 3:6], None
        m1, rho, kk, cc, s, sd = slosh
        K = m1.shape[1]
        live = m1 > 1e-3
        mk = np.where(live, m1, 0.0)
        S = np.zeros((N, K, 3))
        S[..., 1:] = s
        Sd = np.zeros((N, K, 3))
        Sd[..., 1:] = sd
        mS = (mk[..., None] * S).sum(1)
        cor = 2.0 * cross(w[:, None, :], Sd)
        ww_rho = cross(w[:, None, :], cross(w[:, None, :], rho))
        D = 6 + 2 * K
        A = np.zeros((N, D, D))
        b = np.zeros((N, D))
        A[:, 0:3, 0:3] = M[:, None, None] * np.eye(3)
        A[:, 0:3, 3:6] = -skew(mS)
        A[:, 3:6, 0:3] = skew(mS)
        A[:, 3:6, 3:6] = I
        if am is not None:
            self._add_apparent_mass(A, am)
        wwS = cross(w[:, None, :], cross(w[:, None, :], S))
        b[:, 0:3] = F_b + M[:, None] * g_b - (mk[..., None] * (cor + wwS)).sum(1)
        b[:, 3:6] = rot + cross(mS, g_b) - (mk[..., None] * cross(rho, cor)).sum(1)
        for k in range(K):
            c = slice(6 + 2 * k, 8 + 2 * k)
            m = mk[:, k, None, None]
            Sk = skew(rho[:, k])
            A[:, 0:3, c] = m * _E_LAT
            A[:, 3:6, c] = m * (Sk @ _E_LAT)
            A[:, c, 0:3] = m * _E_LAT.T
            A[:, c, 3:6] = -m * (_E_LAT.T @ Sk)
            A[:, c, c] = np.where(live[:, k], m1[:, k], 1.0)[:, None, None] * np.eye(2)
            # An empty tank's mode is a decoupled, critically damped placeholder.
            b[:, c] = np.where(live[:, k, None],
                               -kk[:, k, None] * s[:, k] - cc[:, k, None] * sd[:, k]
                               + mk[:, k, None] * (g_b[:, 1:] - ww_rho[:, k, 1:] - cor[:, k, 1:]),
                               -s[:, k] - 2.0 * sd[:, k])
        x = np.linalg.solve(A, b[..., None])[..., 0]
        return x[:, 0:3], x[:, 3:6], x[:, 6:].reshape(N, K, 2)

    def _inertia_rate(self):
        """d(I)/dt about the moving CoM from the current propellant flow (body
        axes): the tanks drain from their free surfaces."""
        d, vm = self.diag, self.vm
        mdot = d.get("mdot")
        if mdot is None or not ((mdot > 0).any() or (d["mdot_rcs"] > 0).any()):
            return np.zeros((self.N, 3, 3))
        h = 1.0
        rcs_dot = np.zeros_like(self.rcs_prop)
        el = vm.rcs_el[self.cfg]
        ok = el >= 0
        rcs_dot[np.nonzero(ok)[0], el[ok]] = d["mdot_rcs"][ok]
        _, _, I0 = self.mass_properties()
        _, _, I1 = self.mass_properties(np.maximum(self.prop - mdot * h, 0.0),
                                        np.maximum(self.rcs_prop - rcs_dot * h, 0.0))
        return (I1 - I0) / h

    def _deriv(self, r, v, q, w, prop, rcs_prop, s, sd, t, record=False, mp=None):
        vm, world, N = self.vm, self.world, self.N
        if mp is None:
            M, cm, I = vm.mass_properties(self.cfg, prop, rcs_prop, self.pay_on, self.fairing_on, self.chute_state == 3)
        else:
            # Within an RK step the CoM and inertia of the step start are reused;
            # the mass itself stays exact (it is linear in the propellant).
            M0, cm, I, p0, rc0 = mp
            M = M0 + (((prop - p0) + (rcs_prop - rc0)) * vm.attached[self.cfg]).sum(1)
        h, rho, p_amb, T_air, a_snd = world.atmosphere(r)
        v_air = world.air_velocity(r, t, h, self.gust, self.wind_dir, self.wind_scale)
        u_b = quat_rotate_inv(q, v - v_air)
        F_th, T_th, mdot, thrust_mag, mdot_e, Q_th = self._thrust(cm, p_amb, prop)
        flex = (self._fs, self.eta, self.eta_d) if self._fs is not None else None
        firing = thrust_mag > 0
        # Drag devices: deployed legs and parachute.
        ex_area, ex_pos = None, None
        parts_a, parts_p = [], []
        if vm.legs is not None:
            lg = vm.legs
            on = (vm.bottom[self.cfg] == lg.element) * self.legs
            parts_a.append(np.broadcast_to((on * lg.drag_area)[:, None], (N, lg.count)))
            parts_p.append(np.broadcast_to(0.5 * (lg.foot_deployed + lg.foot_stowed)[None], (N, lg.count, 3)))
        if vm.chute:
            el = vm.chute_el[self.cfg]
            cda = np.array([vm.chute[e]["cd_area"] if e >= 0 else 0.0 for e in el]) * self.chute * (self.chute_state == 1)
            pos = np.array([vm.chute[e]["pos"] if e >= 0 else np.zeros(3) for e in el])
            parts_a.append(cda[:, None])
            parts_p.append(pos[:, None, :])
        if parts_a:
            ex_area = np.concatenate(parts_a, 1)
            ex_pos = np.concatenate(parts_p, 1)
        fin_active = vm.fin_attached[self.cfg] if vm.fins.count else np.zeros((N, 0))
        if world.body is not None and world.body.has_atmosphere:
            ar = aero.aero_forces(vm.aero, vm.fins, self.cfg, u_b, w, cm, rho, a_snd, firing, thrust_mag,
                                  self.fin, fin_active, world.body.sutton_graves_k, ex_area, ex_pos, flex=flex,
                                  fin_lag=self.fin_x.sum(-1) if (self.physics["unsteady_aero"] and vm.fins.count) else None,
                                  body_lag=aero.vortex_lag_factor(np.where(self._cf_new[:, None], u_b[:, 1:], self.cf), u_b[:, 1:])
                                  if self.physics["unsteady_aero"] else None,
                                  asym_phase=self.asym_phase if self.physics["vortex_asymmetry"] else None,
                                  karman_phase=self.karman_phase if self.physics["vortex_shedding"] else None,
                                  karman_gain=self.karman_gain)
            F_a, T_a = ar.force * self.aero_scale[:, None], ar.torque * self.aero_scale[:, None]
        else:
            ar = None
            F_a = np.zeros((N, 3))
            T_a = np.zeros((N, 3))
        F_r, T_r, mdot_rcs, rcs_el, Q_rcs = self._rcs(cm)
        F_c, T_c, cinfo = self._contact(r, v, q, w, cm, t, h)
        F_ge, T_ge = self._ground_effect(q, thrust_mag, p_amb, cinfo)
        F_cor = np.zeros((N, 3))
        if self.physics["variable_mass"] and vm.t_el.size:
            # Momentum balance of the vehicle and its contents (control volume), for
            # the motion of the CoM: besides the thrust, the steady flow inside turns
            # with the vehicle and the exhaust leaves with the exit's rotational
            # velocity, M a = F - w x (int v_rel dm) - mdot w x r_exit. Each tank's
            # column drains at mdot / (rho A) and the feed line carries mdot on, so
            # int v_rel dm = -mdot (x_surface - x_exit) along the body axis:
            #   F = [sum mdot_k (x_surface,k - x_exit) + mdot (x_cm - x_exit)] (w x x_body),
            # ~0.2 % of a first stage's thrust at 0.1 rad/s. (The angular-momentum
            # balance of the same volume is the jet damping and dI/dt above: the
            # internal flow's Coriolis torque is contained in them.)
            e = vm.engines
            md_el = mdot_e @ vm.eng_onehot                                              # (N,L)
            xe_el = (mdot_e * e.exit_pos[None, :, 0]) @ vm.eng_onehot / np.maximum(md_el, 1e-9)
            mt = np.clip(prop[:, vm.t_el], 0.0, None) * vm.t_frac * vm.attached[self.cfg][:, vm.t_el]
            x_s = vm.t_bottom + mt / (vm.t_rho * vm.t_area)
            mL = (md_el[:, vm.t_el] * vm.t_frac * (x_s - xe_el[:, vm.t_el])).sum(1) \
                + (mdot_e * (cm[:, 0:1] - e.exit_pos[None, :, 0])).sum(1)
            F_cor = mL[:, None] * np.stack([np.zeros(N), w[:, 2], -w[:, 1]], 1)
        F_body = F_th + F_a + F_r + F_ge + F_cor
        F_nc = F_body + quat_rotate_inv(q, F_c)          # every non-gravitational force, body axes
        g = world.gravity(r, v, t)
        g_b = quat_rotate_inv(q, g)
        tau = T_th + T_a + T_r + T_c + T_ge
        T_gg = np.zeros((N, 3))
        if self.physics["gravity_gradient"] and world.body is not None:
            # Gravity-gradient torque of the central body: 3 mu / r^5 (r x I r).
            r_b = quat_rotate_inv(q, r)
            rn = np.linalg.norm(r, axis=1)
            T_gg = (3.0 * world.body.mu / rn ** 5)[:, None] * cross(r_b, np.einsum("nij,nj->ni", I, r_b))
        T_vm = np.zeros((N, 3))
        if self.physics["variable_mass"]:
            # Exhaust leaving the nozzle exits takes the angular momentum of the
            # exit points with it (jet damping); the draining tanks change I.
            re = vm.engines.exit_pos[None] - cm[:, None, :]
            J = (np.einsum("ne,nek,nek->n", mdot_e, re, re)[:, None, None] * np.eye(3)
                 - np.einsum("ne,nei,nej->nij", mdot_e, re, re))
            T_vm = -np.einsum("nij,nj->ni", J + self.Idot, w)
        am, F_bu = None, np.zeros((N, 3))
        if self.physics["added_mass"] and world.body is not None and world.body.has_atmosphere:
            # Unsteady body aerodynamics: accelerating the vehicle also accelerates
            # the air it displaces (apparent mass, Lamb's coefficients for the
            # body's fineness: strip theory rho pi r^2 per length when slender),
            # and the undisturbed pressure gradient lifts it (buoyancy rho V g,
            # at the centre of volume). The steady potential lift is in aero.
            V, F1, F2, k1, k2, kr = (a[self.cfg] for a in self._vol)
            xc = cm[:, 0]
            am = (k1 * rho * V, k2 * rho * V, k2 * rho * (F1 - xc * V), kr * rho * (F2 - 2 * xc * F1 + xc * xc * V))
            F_bu = -(rho * V)[:, None] * g_b
            F_nc = F_nc + F_bu
            arm = np.zeros((N, 3))
            arm[:, 0] = F1 / np.maximum(V, 1e-9) - xc
            tau = tau + cross(arm, F_bu)
        slosh = None
        if self.physics["slosh"] and self.K:
            a_x = np.maximum(F_nc[:, 0] / M, SLOSH_A_FLOOR)
            m1, pos, w2 = vm.slosh_modes(self.cfg, prop, a_x)
            w2 = np.minimum(w2, (SLOSH_WDT_MAX / self.dt) ** 2)
            slosh = (m1, pos - cm[:, None, :], m1 * w2, 2.0 * vm.t_zeta * m1 * np.sqrt(w2), s, sd)
        a_b, wdot, sdd = self._solve_motion(w, M, I, F_nc, tau + T_gg + T_vm, g_b, slosh, am)
        acc = quat_rotate(q, a_b)
        dq = quat_deriv(q, w)
        dprop = -mdot
        drcs = np.zeros_like(rcs_prop)
        if (rcs_el >= 0).any():
            idx = np.nonzero(rcs_el >= 0)[0]
            drcs[idx, rcs_el[idx]] = -mdot_rcs[idx]
        out = (v, acc, dq, wdot, dprop, drcs, sd, sdd if sdd is not None else np.zeros_like(sd))
        if record:
            Q_flex = Q_th[0] + Q_rcs[0]
            Q_tors = Q_th[1] + Q_rcs[1]
            fs = self._fs
            if slosh is not None:
                F_k = slosh[2][..., None] * s + slosh[3][..., None] * sd          # on the tank walls
                F_sl = np.zeros((N, 3))
                F_sl[:, 1:] = F_k.sum(1)
                self._slosh_diag = {"slosh_mass": slosh[0], "F_slosh": F_sl}
                if fs is not None:
                    Q_flex = Q_flex + np.einsum("nkp,nkm->nmp", F_k, fs.phi(pos[..., 0]))
            else:
                self._slosh_diag = {"slosh_mass": np.zeros((N, self.K)), "F_slosh": np.zeros((N, 3))}
            imu_w = w
            if fs is not None:
                if ar is not None and ar.gen_force is not None:
                    Q_flex = Q_flex + ar.gen_force
                    Q_tors = Q_tors + ar.gen_torque
                if np.any(cinfo["Fn"] > 0):
                    Fc_b = quat_rotate_inv(q[:, None, :], cinfo["Fn"][..., None] * cinfo["normal"])
                    xs = cinfo["rel"][..., 0] + cm[:, 0:1]
                    Q_flex = Q_flex + np.einsum("nkp,nkm->nmp", Fc_b[..., 1:], fs.phi(xs))
                if self.physics["flex_sensing"]:
                    # Rate gyros at the forward end of the active stage turn with the bent
                    # and twisted airframe.
                    x_imu = self.imu_station[self.cfg][:, None]
                    sl = np.einsum("nm,nmp->np", fs.dphi(x_imu)[:, 0, :], self.eta_d)
                    roll = np.einsum("nm,nm->n", fs.psi(x_imu)[:, 0, :], self.twist_d)
                    imu_w = w + np.stack([roll, -sl[:, 1], sl[:, 0]], 1)
            self._flex_Q = Q_flex
            self.diag = {
                "mass": M, "cm": cm, "inertia": I, "altitude": h, "rho": rho, "p_amb": p_amb, "T_air": T_air,
                "sound": a_snd, "airspeed_body": u_b, "v_air": v_air,
                "q": ar.q if ar is not None else np.zeros(N), "mach": ar.mach if ar is not None else np.zeros(N),
                "alpha": ar.alpha if ar is not None else np.zeros(N),
                "heat_flux": ar.heat_flux if ar is not None else np.zeros(N),
                "thrust": thrust_mag, "F_thrust": F_th, "T_thrust": T_th, "F_aero": F_a, "T_aero": T_a,
                "F_aero_body": ar.force_body if ar is not None else np.zeros((N, 3)),
                "F_aero_fins": ar.force_fins if ar is not None else np.zeros((N, 3)),
                "F_rcs": F_r, "T_rcs": T_r, "F_contact": F_c, "T_contact": T_c, "gravity": g,
                "T_gravity_gradient": T_gg, "T_variable_mass": T_vm, "F_ground_effect": F_ge, "T_ground_effect": T_ge, "F_coriolis": F_cor,
                "F_buoyancy": F_bu, "added_mass": am[1] if am is not None else np.zeros(N),
                "accel": acc, "specific_force_body": a_b - g_b, "angular_accel": wdot,
                "contact": cinfo, "mdot": mdot, "mdot_rcs": mdot_rcs, "mdot_engines": mdot_e,
                "ullage": self.ullage.copy(), "unsettled": self.unsettled.copy(), **self._slosh_diag,
                "imu_w": imu_w, "flex_Q": Q_flex, "torsion_Q": Q_tors, "bending": self.eta.copy(),
                "bending_freq": fs.omega[:, 0] / (2 * np.pi) if fs is not None else np.zeros(N),
                "bending_freq2": fs.omega[:, 1] / (2 * np.pi) if fs is not None else np.zeros(N),
                "bending_freq3": fs.omega[:, 2] / (2 * np.pi) if fs is not None else np.zeros(N),
                "bending_freq4": fs.omega[:, 3] / (2 * np.pi) if fs is not None else np.zeros(N),
                "torsion_freq": fs.omega_t[:, 0] / (2 * np.pi) if fs is not None else np.zeros(N),
                "torsion_freq2": fs.omega_t[:, 1] / (2 * np.pi) if fs is not None else np.zeros(N),
                "twist": self.twist.copy(),
                "fin_cn": ar.fin_cn if ar is not None else None, "fin_speed": ar.fin_speed if ar is not None else None,
            }
        return out

    def _flex_state(self):
        if self.flex_model is not None:
            self._fs = self.flex_model.state(self.cfg, self.prop, self.rcs_prop, self.pay_on, self.fairing_on)

    def _diagnose(self):
        self._flex_state()
        self._deriv(self.r, self.v, self.q, self.w, self.prop, self.rcs_prop, self.slosh_s, self.slosh_v, self.t,
                    record=True)

    # ------------------------------------------------------------- step
    def step(self, cmd: Command | None = None) -> dict:
        held = self.hold.copy() if self.hold.any() else None
        if held is not None:
            snap = {k: v[held].copy() for k, v in vars(self).items()
                    if isinstance(v, np.ndarray) and v.ndim >= 1 and v.shape[0] == self.N and k != "hold"}
        diag = self._step(cmd)
        if held is not None:
            for k, v in snap.items():
                getattr(self, k)[held] = v
        return diag

    def _step(self, cmd: Command | None = None) -> dict:
        if cmd is None:
            cmd = Command.zeros(self.N)
        dt = self.dt
        self._events(cmd)
        if self._mass_dirty:
            self._flex_state()
        Q0 = self.diag.get("flex_Q")
        p_amb = self.diag.get("p_amb", np.zeros(self.N))
        self._actuators(cmd, p_amb)
        self._gusts()
        if self.physics["variable_mass"]:
            self.Idot = self._inertia_rate()
        y0 = (self.r, self.v, self.q, self.w, self.prop, self.rcs_prop, self.slosh_s, self.slosh_v)
        self._r_prev, self._q_prev = self.r.copy(), self.q.copy()
        t0 = self.t

        def add(y, k, s):
            return tuple(a + s * b for a, b in zip(y, k))

        d = self.diag
        mp = None if (self._mass_dirty or "mass" not in d) else (d["mass"], d["cm"], d["inertia"], self.prop,
                                                                  self.rcs_prop)
        k1 = self._deriv(*y0, t0, mp=mp)
        k2 = self._deriv(*add(y0, k1, 0.5 * dt), t0 + 0.5 * dt, mp=mp)
        k3 = self._deriv(*add(y0, k2, 0.5 * dt), t0 + 0.5 * dt, mp=mp)
        k4 = self._deriv(*add(y0, k3, dt), t0 + dt, mp=mp)
        y = tuple(a + dt / 6.0 * (b1 + 2 * b2 + 2 * b3 + b4) for a, b1, b2, b3, b4 in zip(y0, k1, k2, k3, k4))
        self.r, self.v, q, self.w, prop, rcs, s, sd = y
        self.q = quat_normalize(q)
        self.prop = np.maximum(prop, 0.0)
        self.rcs_prop = np.maximum(rcs, 0.0)
        self.slosh_s, self.slosh_v = self._limit_slosh(s, sd)
        if self._fs is not None and Q0 is not None:
            fs = self._fs
            self.eta, self.eta_d = advance(self.eta, self.eta_d, np.nan_to_num(Q0), fs.M_g[..., None],
                                           fs.omega[..., None], FLEX_ZETA, dt, n_dyn=N_BEND)
            self.twist, self.twist_d = advance(self.twist, self.twist_d, np.nan_to_num(self.diag["torsion_Q"]),
                                               fs.M_t, fs.omega_t, FLEX_ZETA, dt, n_dyn=N_TORS)
        if self.physics["unsteady_aero"] and "airspeed_body" in self.diag:
            un = self.diag["airspeed_body"][:, 1:]
            self.cf = np.where(self._cf_new[:, None], un, aero.vortex_lag_update(self.cf, un, self.vm.aero.D_ref[self.cfg], dt))
            self._cf_new[:] = False
        if self.physics["vortex_shedding"] and "airspeed_body" in self.diag:
            # Shedding at the Strouhal frequency, with the ~10 % spread in frequency of
            # real shedding (a random walk of the phase).
            un = self.diag["airspeed_body"][:, 1:]
            unn = np.linalg.norm(un, axis=1)
            D = np.maximum(self.vm.aero.D_ref[self.cfg], 1e-3)
            ws = 2.0 * np.pi * aero.KARMAN_ST * unn / D
            pull, gain = np.zeros(self.N), np.ones(self.N)
            if self._fs is not None:
                ws, pull, gain = karman_lock_in(ws, un, D, self._fs.omega[:, :N_BEND], self.eta[:, :N_BEND],
                                                self.eta_d[:, :N_BEND], self.karman_phase, dt)
            self.karman_gain = gain
            self.karman_phase = (self.karman_phase + ws * dt + pull
                                 + np.sqrt(2.0 * 0.1 * ws * dt) * self.rng_asym.normal(size=self.N)) % (2.0 * np.pi)
        if self.physics["unsteady_aero"] and self.vm.fins.count and self.diag.get("fin_cn") is not None:
            self.fin_x = aero.wagner_update(self.fin_x, self.diag["fin_cn"], self.diag["fin_speed"],
                                            self.vm.fins.chord[None, :], dt)
        self.t = t0 + dt
        self._friction_impulse()
        self._guard()
        if self.clamped.any():
            self._hold_clamped()
        # Engines of an element that ran dry flame out.
        dry = self.prop[:, self.vm.engines.element] <= 0.0
        self.lit &= ~dry
        self._diagnose()
        self._plume_surface(dt)
        self._base_heating(dt)
        self._settling()
        self.heat_load += self.diag["heat_flux"] * dt
        self.max_q = np.maximum(self.max_q, self.diag["q"])
        return self.diag

    def _base_heating(self, dt):
        """Heat flux into the active stage's base and its heat-shield temperature
        (see BASE_TP): plume radiation, recirculation of a cluster's plumes aloft,
        and entry heating when flying engines first."""
        d, vm = self.diag, self.vm
        e, cfg = vm.engines, self.cfg
        bot = vm.bottom[cfg]
        on = self.lit & (self.throttle > 0.01) & (e.element[None, :] == bot[:, None])
        n_on = on.sum(1)
        mdot = (d["mdot_engines"] * on).sum(1)
        A_b = vm.aero.A_ref[cfg] * np.maximum(vm.aero.base_ratio[cfg], 0.1)
        # After staging the base is the next stage's, its shield still cool.
        staged = cfg != self._base_cfg
        self.base_T = np.where(staged, 290.0, self.base_T)
        self.bay_T = np.where(staged, 290.0, self.bay_T)
        self._base_cfg = cfg.copy()
        # Part of a firing cluster shut down: the base fills with the stopped
        # engines' residual products (see BASE_SPIKE).
        stopped = self._base_on & ~on & ~staged[:, None]
        part = stopped.any(1) & (n_on > 0)
        jump = BASE_SPIKE * (self._base_eps[bot] / 0.5) * (self._base_mdot * stopped).sum(1) / A_b / BASE_SPIKE_REF
        self.base_spike = np.where(part, self.base_spike + jump, self.base_spike) * np.exp(-dt / BASE_SPIKE_TAU)
        self._base_on, self._base_mdot = on.copy(), d["mdot_engines"] * on
        T_w = self.base_T
        q = base_heat_flux(self._base_eps[bot], d["p_amb"], mdot / A_b, n_on, T_w) + self.base_spike
        c_t = d["thrust"] / np.maximum(d["q"] * vm.aero.A_ref[cfg], 1e-3)
        # (Flown base first, a booster's engine section takes the entry heating; an
        # ablative heat shield is made for it and is not this model.)
        q = q + np.where((d["alpha"] > 0.5 * np.pi) & ~vm.el_heat_shield[bot],
                         0.5 * d["heat_flux"] * np.where(n_on > 0, 1.0 / (1.0 + 3.0 * c_t), 1.0), 0.0)
        soak = BASE_BAY_H * (T_w - self.bay_T)                       # through the blanket into the bay
        self.base_T = T_w + dt * (q - soak - 0.85 * SIGMA_SB * (T_w ** 4 - 250.0 ** 4)) / BASE_C
        self.bay_T = self.bay_T + dt * soak / BASE_BAY_C
        d["base_heat"], d["base_temp"], d["bay_temp"] = q, self.base_T.copy(), self.bay_T.copy()

    def _crater_arg(self, idx):
        if not self.physics["plume_surface"] or not (self.crater_d[idx] > 0).any():
            return None
        return self.crater_c[idx], PSI_RADII, self.crater_d[idx]

    def _plume_surface(self, dt):
        """Plume-surface interaction over the step just taken.

        Viscous erosion (Roberts-type, see PSI_CF): with F_n the thrust meeting
        the ground squarely and A = pi (r_e + h tan beta)^2 the footprint at
        base height h,

            m_dot = max(0, PSI_CF F_n - tau_c A) / v_bulk,

        spread uniformly over the footprint (depth m_dot dt / (rho_bulk A)). The
        fine fraction streams out as a sheet whose optical depth over the
        footprint is kappa fines m_dot / (2 pi R v_fines); in air it stays
        aloft (settle).

        Armouring (Regolith.coarse): the shear tau = PSI_CF F_n / A moves fragments
        up to D = tau / (PSI_SHIELDS rho_grain g); of the soil dug out, the coarser
        fraction f stays behind, f / (1 - f) per kg carried away, as a lag per
        radius bin that covers 1 - exp(-L / (2/3 rho_grain D)) of it and shields
        that part from erosion until the shear rises enough to sweep it away.

        Bearing-capacity failure (deep cratering): the stagnation pressure of
        each engine's jet core on the ground, p = F_e / (pi (r_e + x PSI_CORE)^2)
        at standoff x (the centreline dynamic pressure of a round jet falls as
        (6 d / x)^2), pushes the soil down where it exceeds Terzaghi's ultimate
        bearing capacity of a circular footing of width B at depth d,

            q_ult = 1.3 c N_c + gamma d N_q + 0.3 gamma B N_gamma,

        so the pit deepens (at up to PSI_BCF_RATE) until p(h + d) = q_ult(d).
        Pits and bowls are slumped to the angle of repose."""
        world, d = self.world, self.diag
        reg = world.body.regolith if world.body is not None else None
        if not self.physics["plume_surface"] or reg is None or world.site is None:
            return
        self.dust_tau *= np.exp(-dt / reg.settle) if reg.settle > 0 else 0.0
        self.erosion_rate[:] = 0.0
        g_s = world.body.surface_gravity()
        # Graded soil: the properties at the bottom of the crater (Regolith.at).
        c_z, _, rho_z, tauc_z = reg.at(self.crater_d[:, 0])
        gam = rho_z * g_s
        p_surf, R_now = np.zeros(self.N), np.zeros(self.N)      # jet pressure on the footprint, its radius
        on = (d["thrust"] > 0) & ((d["altitude"] - world.site.altitude) < 3000.0)
        if on.any():
            vm, idx = self.vm, np.nonzero(on)[0]
            cfg = self.cfg[idx]
            Rm = quat_to_matrix(self.q[idx])
            ax = Rm[:, :, 0]                                              # nose direction, inertial
            pb = self.r[idx] + ax * (vm.aero.s_bot[cfg] - d["cm"][idx, 0])[:, None]
            gap, normal, _, flags = world.surface(pb[:, None, :], self.t[idx], self.tile[idx],
                                                  self.deck_phase[idx], crater=self._crater_arg(idx))
            h = np.maximum(gap[:, 0], 0.0)
            square = np.maximum(np.einsum("ni,ni->n", ax, normal[:, 0]), 0.0)
            Fn = d["thrust"][idx] * square * (flags[:, 0] == 1)
            tanb = 0.47 - 0.27 * np.clip(d["p_amb"][idx] / 2e4, 0.0, 1.0)
            Rf = 0.5 * vm.aero.D_ref[cfg] + h * tanb
            A = np.pi * Rf * Rf
            p_surf[idx], R_now[idx] = Fn / A, Rf
            q = np.maximum(PSI_CF * Fn - tauc_z[idx] * A, 0.0) / (reg.v_bulk * A)   # from bare soil [kg/(m^2 s)]
            inside = PSI_RADII[None] < Rf[:, None]
            bare = inside.astype(float)
            hard = reg.hard_depth
            if np.isfinite(hard):
                # Layered soil: only the part of the footprint not yet scoured down
                # to the hard layer (ice-cemented ground, bedrock) gives up mass.
                bare = bare * (self.crater_d[idx] < hard - 1e-4)
            # Armouring: the largest fragment the shear moves; coarser ones stay as a
            # lag (swept away again once the shear can move them) that covers the soil.
            d_mov = PSI_CF * Fn / A / (PSI_SHIELDS * reg.rho_grain * g_s)
            self.rock_moved[idx] = np.maximum(self.rock_moved[idx], np.where(q > 0, d_mov, 0.0))
            if reg.rock_k:
                # Rocks on the surface: those the shear can move are blown away (counted
                # in rocks_moved below); the larger ones cover rock_area(d) of the ground
                # and shield it from the erosion.
                self.dmov_bin[idx] = np.maximum(self.dmov_bin[idx], np.where(inside, d_mov[:, None], 0.0))
                bare = bare * (1.0 - reg.rock_area(d_mov))[:, None]
                # The smallest counted rocks fly fastest, from under the jet cores where
                # the gas presses hardest (the core's stagnation pressure, as for the
                # bearing capacity below): their launch (ejecta_flight).
                U = d["thrust"][idx] / np.maximum(d["mdot"][idx].sum(1), 1e-9)
                lit_e = self.lit[idx] & (self.throttle[idx] > 0.01)
                nl = np.maximum(lit_e.sum(1), 1)
                rc = np.sqrt((lit_e * vm.engines.exit_area[None]).sum(1) / nl / np.pi) + h * PSI_CORE
                p_core = np.maximum(Fn / nl / (np.pi * rc * rc), Fn / A)
                v, _ = ejecta_flight(reg.rock_dmin, p_core, U, Rf, reg.rho_grain, g_s)
                v = np.where(d_mov > reg.rock_dmin, v, 0.0)
                new = v > self.ejecta_v[idx]
                self.ejecta_v[idx] = np.where(new, v, self.ejecta_v[idx])
                at = np.stack([p_core, U, Rf, d["rho"][idx]], 1)
                self.ejecta_at[idx] = np.where(new[:, None], at, self.ejecta_at[idx])
            Dk, fk = reg.coarse_classes()
            f_imm = np.zeros(idx.size)
            if Dk.size:
                if self.lag.shape[2] != Dk.size:
                    self.lag = np.zeros((self.N, PSI_RADII.size, Dk.size))
                stay = Dk[None] > d_mov[:, None]
                f_imm = np.minimum((fk * stay).sum(1), 0.95)
                lag = np.where(inside[:, :, None] & ~stay[:, None, :], 0.0, self.lag[idx])
                cover = 1.0 - np.exp(-(lag / (2.0 / 3.0 * reg.rho_grain * Dk)).sum(2))
                self.armour[idx] = (inside * cover * PSI_RING).sum(1) / np.maximum((inside * PSI_RING).sum(1), 1e-12)
                bare = bare * (1.0 - cover)
                # What the jet digs out to carry q away leaves f_imm / (1 - f_imm) q behind.
                lag = lag + ((fk * stay) / (1.0 - f_imm)[:, None])[:, None, :] * (q * dt)[:, None, None] * bare[:, :, None]
                self.lag[idx] = lag
            mdot = q * A * (bare * PSI_RING).sum(1) / np.maximum((inside * PSI_RING).sum(1), 1e-12)
            self.erosion_rate[idx] = mdot
            dm = mdot * dt
            # Bearing capacity: lit engines, their thrust, exit radius and spread.
            e = vm.engines
            lit = self.lit[idx] & (self.throttle[idx] > 0.01)
            n_lit = np.maximum(lit.sum(1), 1)
            F_e = Fn / n_lit
            r0 = np.sqrt((lit * e.exit_area[None]).sum(1) / n_lit / np.pi)
            r_cl = (lit * np.linalg.norm(e.pos[None, :, 1:], axis=2)).max(1)
            def excess(dd):
                # Strength at the pit's depth; the overburden at the density halfway down.
                rc = r0 + (h + dd) * PSI_CORE
                c_d, f_d, rho_d, _ = reg.at(dd)
                Nq, Nc, Ng = PSI_BEARING(f_d)
                g_mid = reg.at(0.5 * dd)[2] * g_s
                return F_e / (np.pi * rc * rc) - (1.3 * c_d * Nc + g_mid * dd * Nq + 0.6 * rho_d * g_s * rc * Ng)

            lo, hi = np.zeros_like(h), np.full_like(h, 60.0)
            fail = excess(lo) > 0
            for _ in range(40):
                mid = 0.5 * (lo + hi)
                up = excess(mid) > 0
                lo, hi = np.where(up, mid, lo), np.where(up, hi, mid)
            d_req = np.minimum(np.where(fail & (Fn > 0), lo, 0.0), hard)   # the hard layer bears any jet
            if (dm > 0).any() or (d_req > 0).any():
                # The jet axis meets the ground at the impingement point.
                p_imp = pb - ax * (h / np.maximum(square, 0.3))[:, None]
                pe, _ = world.inertial_to_enu(p_imp, np.zeros_like(p_imp), self.t[idx])
                w0 = self.crater_w[idx]
                wgt = dm + 1e-6 * (d_req > 0)
                wt = w0 + wgt
                self.crater_c[idx] = (self.crater_c[idx] * w0[:, None] + pe[:, :2] * wgt[:, None]) / np.maximum(wt, 1e-12)[:, None]
                self.crater_w[idx] = wt
                self.eroded[idx] += dm
                dep = self.crater_d[idx] + (q * dt / rho_z[idx])[:, None] * bare
                dep = np.minimum(dep, np.maximum(self.crater_d[idx], hard))
                r_pit = r_cl + r0 + (h + d_req) * PSI_CORE
                deeper = np.minimum(d_req[:, None], dep + PSI_BCF_RATE * dt)
                dep = np.where(PSI_RADII[None] < r_pit[:, None], np.maximum(dep, deeper), dep)
                self.bcf_depth[idx] = np.maximum(self.bcf_depth[idx], np.where(fail, dep[:, 0], 0.0))
                # Walls no steeper than the angle of repose: the rim collapses outward
                # (widening the pit) and the bottom cannot outrun the walls. Diffusion-
                # driven flow: the plume gas leaving the soil around the jet drags the
                # rim upward and outward, lowering the stable slope to
                # tan(beta) (1 - i / gamma) with the seepage gradient i ~ p / (delta + R).
                i_seep = self.pore_p[idx] / (self.pore_d[idx] + Rf)
                rep = PSI_REPOSE * np.clip(1.0 - i_seep / gam[idx], 0.2, 1.0)
                dep = self._slump(dep, rep)
                self.crater_d[idx] = dep
                tau = reg.kappa * np.minimum(reg.fines / (1.0 - f_imm), 1.0) * mdot / (2 * np.pi * Rf * reg.v_fines)
                self.dust_tau[idx] = np.maximum(self.dust_tau[idx], tau)
        self._soil_gas(dt, reg, gam, p_surf, R_now, d["p_amb"])
        d.update({"erosion_rate": self.erosion_rate.copy(), "eroded_mass": self.eroded.copy(),
                  "crater_depth": self.crater_d[:, 0].copy(), "dust_tau": self.dust_tau.copy(),
                  "bcf_depth": self.bcf_depth.copy(), "pore_pressure": self.pore_p.copy(),
                  "dge_depth": self.dge_depth.copy(), "armour": self.armour.copy(),
                  "rock_moved": self.rock_moved.copy()})
        if reg.rock_k:
            dm = np.maximum(self.dmov_bin, reg.rock_dmin)
            _, per_m2 = reg.rocks_between(np.full_like(dm, reg.rock_dmin), dm, n=2)   # (the mass is in closed form)
            d["rock_mass_moved"] = (per_m2 * PSI_RING).sum(1)

    def rocks_moved(self):
        """Rocks of rock_dmin or larger the jets have blown away so far (number and
        mass per environment), from the largest movable rock reached at each radius."""
        reg = self.world.body.regolith if self.world.body is not None else None
        if reg is None or not reg.rock_k:
            return np.zeros(self.N), np.zeros(self.N)
        num, mass = reg.rocks_between(np.full_like(self.dmov_bin, reg.rock_dmin), np.maximum(self.dmov_bin, reg.rock_dmin))
        return (num * PSI_RING).sum(1), (mass * PSI_RING).sum(1)

    def ejecta_range(self):
        """Fastest launch [m/s] and farthest flight [m] of the smallest counted rocks
        the jets have blown out so far (ejecta_flight, through the local air)."""
        reg = self.world.body.regolith if self.world.body is not None else None
        if reg is None or not reg.rock_k:
            return np.zeros(self.N), np.zeros(self.N)
        p, U, L, rho = self.ejecta_at.T
        v, x = ejecta_flight(reg.rock_dmin, p, U, L, reg.rho_grain, self.world.body.surface_gravity(),
                             rho_air=rho if (rho > 0).any() else 0.0)
        return np.where(self.ejecta_v > 0, v, 0.0), np.where(self.ejecta_v > 0, x, 0.0)

    @staticmethod
    def _slump(dep, rep):
        """Crater profile (n, bins) with walls no steeper than rep (n,) (tangent)."""
        dr = np.diff(PSI_RADII)
        for k in range(PSI_RADII.size - 1):
            dep[:, k + 1] = np.maximum(dep[:, k + 1], dep[:, k] - rep * dr[k])
        for k in range(PSI_RADII.size - 2, -1, -1):
            dep[:, k] = np.minimum(dep[:, k], dep[:, k + 1] + rep * dr[k])
        return dep

    def _soil_gas(self, dt, reg, gam, p_surf, R_now, p_amb):
        """Plume gas in the porous soil (Scott & Ko 1968; Metzger et al. 2009).

        While the jet presses on the footprint with pressure p, gas soaks into
        the soil (Darcy flow of an ideal gas: diffusivity D = k p_mean / (phi mu); only
        where p exceeds the cohesion, over the footprint radius at those times)
        to the depth delta = 2 sqrt(D t). When the jet lets go (shutdown,
        throttle-down, lift-off) the gas left in the pores pushes up with the
        overpressure dp = p_pore - p: where dp exceeds the cohesion plus the
        weight of the soil above, that layer erupts (diffused gas eruption, the
        "explosive erosion" of pulsed engines), to the depth
        min(delta, (dp - c) / gamma), throwing its fines up as a dust burst.
        Otherwise the gas leaks out over delta^2 / D."""
        Dg = reg.permeability * (0.5 * (p_surf + self.pore_p) + p_amb + 1.0) / (reg.porosity * PSI_GAS_MU)
        gam = np.broadcast_to(np.asarray(gam, float), (self.N,))
        c_z, _, rho_z, _ = reg.at(self.crater_d[:, 0])  # the soil at the bottom of the crater
        jet = p_surf > c_z                         # only a jet that can stress the soil charges it
        charging = p_surf > self.pore_p
        # (The gas cannot enter the hard layer: the charged soil ends at it.)
        d_max = np.clip(reg.hard_depth - self.crater_d[:, 0], 0.0, PSI_PORE_MAX)
        self.pore_d = np.where(jet, np.minimum(np.sqrt(self.pore_d ** 2 + 4.0 * Dg * dt), d_max), self.pore_d)
        self.pore_R = np.where(jet, np.maximum(self.pore_R, R_now), self.pore_R)
        self.pore_p = np.where(charging, p_surf, self.pore_p)
        dp = self.pore_p - p_surf
        erupt = (dp > c_z) & (self.pore_d > 1e-4)
        if erupt.any():
            i = np.nonzero(erupt)[0]
            ze = np.minimum(np.minimum(self.pore_d[i], (dp[i] - c_z[i]) / gam[i]),
                            np.maximum(reg.hard_depth - self.crater_d[i, 0], 0.0))
            R = np.maximum(self.pore_R[i], 0.5)
            dep = self.crater_d[i] + np.where(PSI_RADII[None] < R[:, None], ze[:, None], 0.0)
            self.crater_d[i] = self._slump(dep, np.full(i.size, PSI_REPOSE))
            if self.lag.shape[2]:                               # the lag goes up with the layer
                self.lag[i] *= (PSI_RADII[None] >= R[:, None])[:, :, None]
            fresh = self.crater_w[i] <= 0                       # no crater yet: centre it under the vehicle
            if fresh.any():
                pe, _ = self.world.inertial_to_enu(self.r[i], self.v[i], self.t[i])
                self.crater_c[i] = np.where(fresh[:, None], pe[:, :2], self.crater_c[i])
                self.crater_w[i] = np.where(fresh, 1e-6, self.crater_w[i])
            m_e = rho_z[i] * np.pi * R * R * ze
            self.eroded[i] += m_e
            self.dge_depth[i] = np.maximum(self.dge_depth[i], ze)
            self.dust_tau[i] = np.maximum(self.dust_tau[i], reg.kappa * reg.fines * m_e / (np.pi * R * R))
            # The gas has vented: what is left is held by the cohesion.
            self.pore_d[i] = np.maximum(self.pore_d[i] - ze, 0.0)
            self.pore_p[i] = p_surf[i] + c_z[i]
        leak = ~charging & ~erupt & (self.pore_p > p_surf)
        tau = self.pore_d ** 2 / np.maximum(Dg, 1e-12)
        self.pore_p = np.where(leak, p_surf + (self.pore_p - p_surf) * np.exp(-dt / np.maximum(tau, 1e-6)), self.pore_p)
        self.pore_d = np.where(self.pore_p <= p_surf + 1.0, np.where(jet, self.pore_d, 0.0), self.pore_d)

    def _limit_slosh(self, s, sd):
        """The liquid cannot leave its tank: displacements beyond a fraction of
        the radius are held there (outward velocity removed)."""
        if not self.K:
            return s, sd
        lim = SLOSH_MAX_DISP * self.vm.t_R[None, :]
        n = np.linalg.norm(s, axis=-1)
        over = n > lim
        if over.any():
            u = s / np.maximum(n, 1e-12)[..., None]
            s = np.where(over[..., None], u * lim[..., None], s)
            vout = np.einsum("nki,nki->nk", sd, u)
            sd = np.where((over & (vout > 0))[..., None], sd - vout[..., None] * u, sd)
        return s, sd

    def settling_rate(self, a_x: np.ndarray) -> np.ndarray:
        """d(unsettled)/dt per stage (N,L) for axial specific force a_x: the
        ullage gas crosses the shortest liquid column h of the stage as a
        Taylor bubble, U = C_TAYLOR sqrt(|a_x| D) (aft for a_x < 0)."""
        vm, N = self.vm, self.N
        h_el = np.full((N, vm.n_el), np.inf)
        if vm.t_el.size:
            att = vm.attached[self.cfg]
            mt = np.clip(self.prop[:, vm.t_el], 0.0, None) * vm.t_frac * att[:, vm.t_el]
            hk = np.where(mt > 1e-6, mt / (vm.t_rho * vm.t_area), np.inf)
            for k, el in enumerate(vm.t_el):
                h_el[:, el] = np.minimum(h_el[:, el], hk[:, k])
        U = C_TAYLOR * np.sqrt(np.abs(a_x)[:, None] * 2.0 * vm.el_tank_R[None, :])
        return -np.sign(a_x)[:, None] * U / np.maximum(h_el, 1e-3)

    def _settling(self):
        """Propellant position for engine starts: the ullage gas travels toward
        the tank outlet when the axial specific force is negative (drag on a
        coasting stage, a forward push) and back when it is positive; after
        MICRO_DISPERSE seconds of weightlessness the liquid is dispersed. A
        running engine whose outlet uncovers ingests gas and flames out."""
        if not self.physics["settling"]:
            return
        vm, dt = self.vm, self.dt
        ax = self.diag["specific_force_body"][:, 0]
        self.unsettled = np.clip(self.unsettled + self.settling_rate(ax) * dt, 0.0, 1.0)
        self.micro_t = np.where(np.abs(ax) < A_MICRO, self.micro_t + dt, 0.0)
        self.unsettled[self.micro_t > MICRO_DISPERSE] = 1.0
        if self.clamped.any():
            self.unsettled[self.clamped] = 0.0
        e = vm.engines
        ingest = self.lit & (self.unsettled[:, e.element] >= 1.0) & ~vm.el_pmd[e.element][None, :]
        self.lit &= ~ingest
        self.diag["unsettled"] = self.unsettled.copy()

    def _guard(self):
        """Numerical safety: an environment whose state left the finite/physical
        range is frozen and flagged (tasks end its episode as a crash)."""
        bad = ~(np.isfinite(self.r).all(1) & np.isfinite(self.v).all(1) & np.isfinite(self.q).all(1)
                & np.isfinite(self.w).all(1)) | (np.abs(self.w).max(1) > 50.0)
        if bad.any():
            self.invalid |= bad
            self.r[bad] = np.where(np.isfinite(self._r_prev[bad]), self._r_prev[bad], 0.0)
            self.v[bad] = 0.0
            self.w[bad] = 0.0
            self.q[bad] = np.where(np.isfinite(self._q_prev[bad]), self._q_prev[bad], [1.0, 0, 0, 0])
            self.throttle[bad] = 0.0
            self.lit[bad] = False
            self.slosh_s[bad] = 0.0
            self.slosh_v[bad] = 0.0

    def _hold_clamped(self):
        idx = np.nonzero(self.clamped)[0]
        w = self.world
        tt = self.t[idx]
        self.r[idx] = w.to_inertial(self.clamp_rF[idx], tt)
        self.v[idx] = w.corotation(self.r[idx])
        RF = quat_to_matrix(self.clamp_qF[idx])
        self.q[idx] = quat_from_matrix(np.einsum("nij,njk->nik", w.R_IF(tt), RF))
        self.w[idx] = quat_rotate_inv(self.q[idx], np.broadcast_to([0.0, 0.0, w.omega], (len(idx), 3)))
        self.slosh_s[idx] = 0.0
        self.slosh_v[idx] = 0.0

    # --------------------------------------------------------- helpers
    def local_state(self):
        """Site-relative ENU position/velocity and body axes in ENU."""
        pe, ve = self.world.inertial_to_enu(self.r, self.v, self.t)
        Renu = np.einsum("nij,njk->nik", self.world.enu_matrix_inertial(self.t), quat_to_matrix(self.q))
        return pe, ve, Renu

    def snapshot(self, i: int = 0) -> dict:
        """JSON-friendly state of environment i (for recording)."""
        d = self.diag
        return {"t": float(self.t[i]), "r": self.r[i].tolist(), "v": self.v[i].tolist(), "q": self.q[i].tolist(),
                "w": self.w[i].tolist(), "cfg": int(self.cfg[i]), "prop": self.prop[i].tolist(),
                "throttle": self.throttle[i].tolist(), "gimbal": self.gimbal[i].tolist(),
                "fins": self.fin[i].tolist(), "legs": float(self.legs[i]), "chute": float(self.chute[i]),
                "altitude": float(d["altitude"][i]), "q_dyn": float(d["q"][i]), "mach": float(d["mach"][i]),
                "mass": float(d["mass"][i]), "thrust": float(d["thrust"][i]),
                "pay_on": self.pay_on[i].tolist(), "fairing_on": float(self.fairing_on[i])}
