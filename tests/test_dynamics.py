# SPDX-License-Identifier: BSD-3-Clause
"""Variable-mass, liquid and configuration-change dynamics checked against
closed-form results and conservation laws."""
import numpy as np

from rocketsim.celestial import bodies
from rocketsim.mathx import quat_from_axis_angle, quat_rotate
from rocketsim.sim.simulator import C_TAYLOR, PHI_START, Command, RocketSim
from rocketsim.sim.world import World
from rocketsim.vehicle.model import VehicleModel


def _deep_space_upper():
    vm = VehicleModel(VehicleModel("nezha_9r").spec.subset(["upper"]))
    return vm, World(None)


def _zero_crossings(t, x):
    i = np.nonzero(np.sign(x[1:]) != np.sign(x[:-1]))[0]
    return t[i] - x[i] * (t[i + 1] - t[i]) / (x[i + 1] - x[i])


def test_separation_keeps_structure_in_place_and_momentum():
    vm = VehicleModel("nezha_9r")
    sim = RocketSim(vm, World(None), 1, dt=0.02)
    sim.reset(r=[100.0, -50.0, 20.0], v=[10.0, 2000.0, -5.0], w=[0.0, 0.02, -0.01],
              prop=vm.el_prop0 * np.array([0.06, 1.0]))
    s_up = vm.engines.pos[vm.engines.element == 1][0]             # a point of the upper stage
    M0, cm0, _ = sim.mass_properties()
    p0 = sim.r[0] + quat_rotate(sim.q[0], s_up - cm0[0])
    v0 = sim.v[0].copy()
    cmd = Command.zeros(1)
    cmd.separate[:] = True
    sim._events(cmd)
    M1, cm1, _ = sim.mass_properties()
    p1 = sim.r[0] + quat_rotate(sim.q[0], s_up - cm1[0])
    np.testing.assert_allclose(p1, p0, atol=1e-9)
    rel = sim.releases[0]
    np.testing.assert_allclose(M1[0] * sim.v[0] + rel.mass * rel.v, M0[0] * v0, rtol=1e-12, atol=1e-6)
    assert abs(rel.mass + M1[0] - M0[0]) < 1e-6


def _slosh_rig(depth_over_radius=2.0):
    """A 3.66 m tank of hydrazine on a structure 5000 times heavier than the
    liquid, pushed at 10 m/s^2 by an engine that burns almost nothing: the
    slosh mode of an accelerating tank, practically unloaded by the vehicle."""
    R = 3.66 / 2 - 0.02
    m_liq = 1004.0 * np.pi * R * R * depth_over_radius * R
    spec = {"name": "rig", "stages": [{
        "name": "rig", "length": 20.0, "diameter": 3.66, "structure_mass": 2.0e8,
        "tanks": {"type": "hydrazine", "mass": float(m_liq), "bottom": 1.0, "propellant_management": False},
        "engines": [{"thrust_vac": 2.0e9, "isp_vac": 1.0e7, "exit_diameter": 1.0, "mass": 100.0, "length": 1.0,
                     "min_throttle": 0.5, "spool_tau": 0.05, "gimbal_deg": 0.0, "gimbal_rate_deg": 0.0,
                     "restarts": 1, "propellant": "hydrazine", "key": "rig", "analog": "test stand",
                     "mount_station": 1.0}]}]}
    return VehicleModel(spec), R


def test_slosh_frequency_and_damping_match_abramson():
    vm, R = _slosh_rig(2.0)
    sim = RocketSim(vm, World(None), 1, dt=0.01)
    sim.reset(r=[0, 0, 0], v=[0, 0, 0])
    sim.slosh_s[0, 0] = [0.05, 0.0]
    cmd = Command.zeros(1)
    cmd.throttle[:, 0] = 1.0
    t, y, ax = [], [], []
    for _ in range(3000):
        sim.step(cmd)
        t.append(sim.t[0])
        y.append(sim.slosh_s[0, 0, 0])
        ax.append(sim.diag["specific_force_body"][0, 0])
    t, y = np.array(t[200:]), np.array(y[200:])
    zc = _zero_crossings(t, y)
    period = 2.0 * np.mean(np.diff(zc))
    h = sim.prop[0, 0] / (1004.0 * vm.t_area[0])
    xi, zeta = vm.XI1, vm.t_zeta[0]
    w1 = np.sqrt(np.mean(ax[200:]) * xi * np.tanh(xi * h / R) / R)
    assert abs(period - 2 * np.pi / (w1 * np.sqrt(1 - zeta ** 2))) / period < 0.01
    # Amplitude ratio per period exp(-2 pi zeta / sqrt(1 - zeta^2)).
    pk = [np.abs(y[(t > a) & (t < b)]).max() for a, b in zip(zc[:-2:2], zc[2::2])]
    ratio = np.exp(np.mean(np.diff(np.log(pk))))
    assert abs(ratio - np.exp(-2 * np.pi * zeta / np.sqrt(1 - zeta ** 2))) < 0.02


def test_slosh_mass_and_location_limits():
    vm, R = _slosh_rig(2.0)
    one = np.ones(1)
    xi = vm.XI1
    for d_r, frac in ((10.0, 2.0 / ((xi * xi - 1) * xi * 10.0)), (0.01, 2.0 / (xi * xi - 1))):
        prop = np.array([[1004.0 * vm.t_area[0] * d_r * R]])
        m1, _, _ = vm.slosh_modes(np.zeros(1, int), prop, 9.81 * one)
        assert abs(m1[0, 0] / prop[0, 0] - frac) / frac < 0.01
    # In a deep tank the slosh mass sits 2R/xi below the free surface: the
    # sloshing pressure acts R/xi below it, the equivalent pendulum is R/xi long.
    h = 10.0 * R
    _, pos, _ = vm.slosh_modes(np.zeros(1, int), np.array([[1004.0 * vm.t_area[0] * h]]), 9.81 * one)
    assert abs((vm.t_bottom[0] + h - pos[0, 0, 0]) - 2 * R / xi) < 1e-3


def test_slosh_conserves_linear_momentum():
    vm, world = _deep_space_upper()
    sim = RocketSim(vm, world, 1, dt=0.01)
    sim.reset(r=[0, 0, 0], v=[0, 0, 0], w=[0.02, 0.03, -0.015], fairing_on=False)
    sim.slosh_s[0] = [[0.3, -0.1], [-0.2, 0.15]]
    sim._diagnose()

    def momentum():
        m1 = sim.diag["slosh_mass"][0]
        S = np.zeros((vm.t_el.size, 3))
        S[:, 1:] = sim.slosh_s[0]
        Sd = np.zeros_like(S)
        Sd[:, 1:] = sim.slosh_v[0]
        rel = (m1[:, None] * (Sd + np.cross(sim.w[0], S))).sum(0)
        return sim.diag["mass"][0] * sim.v[0] + quat_rotate(sim.q[0], rel)
    P0 = momentum()
    scale = sim.diag["slosh_mass"][0].sum() * 0.1
    for _ in range(3000):
        sim.step()
    assert np.abs(sim.slosh_v[0]).max() > 1e-3          # the liquid did move
    np.testing.assert_allclose(momentum(), P0, atol=1e-6 * scale)


def test_gravity_gradient_pitch_libration():
    moon = bodies.get("moon")
    world = World(moon, use_j2=False)
    vm, _ = _deep_space_upper()
    sim = RocketSim(vm, world, 1, dt=2.0, physics={"slosh": False})
    r0 = moon.radius + 100e3
    n = np.sqrt(moon.mu / r0 ** 3)
    sim.reset(r=[r0, 0, 0], v=[0, n * r0, 0], q=quat_from_axis_angle(np.array([0, 0, 1.0]), np.radians(3.0)),
              w=[0, 0, n], fairing_on=False)
    I = sim.diag["inertia"][0]
    w_lib = n * np.sqrt(3 * (I[2, 2] - I[0, 0]) / I[2, 2])
    t, th = [], []
    for _ in range(int(1.3 * 2 * np.pi / w_lib / sim.dt)):
        sim.step()
        x = quat_rotate(sim.q[0], np.array([1.0, 0, 0]))
        rh = sim.r[0] / np.linalg.norm(sim.r[0])
        t.append(sim.t[0])
        th.append(np.arctan2(np.cross(rh, x)[2], rh @ x))
    zc = _zero_crossings(np.array(t), np.array(th))
    assert len(zc) >= 2
    T_lib = 2 * np.pi / w_lib
    assert abs(2 * (zc[1] - zc[0]) - T_lib) / T_lib < 0.02


def test_jet_damping_angular_momentum_balance():
    # Burning in vacuum with a transverse spin: d(I w)/dt = -J w, J being the
    # flux of the nozzle exits' angular momentum (I includes the draining tanks).
    vm, world = _deep_space_upper()
    sim = RocketSim(vm, world, 1, dt=0.02, physics={"slosh": False})
    sim.reset(r=[0, 0, 0], v=[0, 0, 0], w=[0.0, 0.03, 0.0], fairing_on=False)
    cmd = Command.zeros(1)
    cmd.throttle[:, 0] = 1.0

    def H():
        return quat_rotate(sim.q[0], sim.diag["inertia"][0] @ sim.w[0])

    def jw():
        re = vm.engines.exit_pos - sim.diag["cm"][0]
        md = sim.diag["mdot_engines"][0]
        J = (md * (re * re).sum(1)).sum() * np.eye(3) - np.einsum("e,ei,ej->ij", md, re, re)
        return quat_rotate(sim.q[0], J @ sim.w[0])
    sim.step(cmd)
    H0, flux, f_prev = H(), np.zeros(3), jw()
    w0 = np.linalg.norm(sim.w[0])
    for _ in range(3000):
        sim.step(cmd)
        f = jw()
        flux += 0.5 * (f + f_prev) * sim.dt
        f_prev = f
    assert np.linalg.norm(flux) > 0.05 * np.linalg.norm(H0)        # a sizeable effect
    np.testing.assert_allclose(H() - H0, -flux, atol=0.02 * np.linalg.norm(flux))
    assert np.linalg.norm(sim.w[0]) < w0                              # net damping


def test_engine_start_waits_for_settled_propellant():
    vm, world = _deep_space_upper()
    sim = RocketSim(vm, world, 1, dt=0.1)
    sim.reset(r=[0, 0, 0], v=[0, 0, 0])
    # A full stage coasting under MECO-like drag (-0.026 m/s^2) keeps its outlet
    # covered for many seconds: the gas has to cross the whole liquid column.
    rate = sim.settling_rate(np.array([-0.026]))[0, 0]
    assert 0 < rate * 8.0 < 0.25
    for _ in range(1300):                      # 130 s weightless coast: the liquid disperses
        sim.step()
    assert sim.unsettled[0, 0] == 1.0
    cmd = Command.zeros(1)
    cmd.throttle[:, 0] = 1.0
    t0, a_rcs, t_ign = sim.t[0], None, None
    for _ in range(1500):
        sim.step(cmd)
        if a_rcs is None and sim.ullage[0]:
            a_rcs = sim.diag["specific_force_body"][0, 0]
        if sim.diag["thrust"][0] > 0:
            t_ign = sim.t[0] - t0
            break
    assert a_rcs is not None and a_rcs > 0                       # the start sequence fired the RCS aft
    # Gas back from the outlet to PHI_START of the shortest liquid column at
    # the Taylor-bubble speed of the ullage acceleration.
    h = (sim.prop[0, 0] * vm.t_frac / (vm.t_rho * vm.t_area)).min()
    t_settle = (1.0 - PHI_START) * h / (C_TAYLOR * np.sqrt(a_rcs * 2 * vm.el_tank_R[0]))
    assert t_ign is not None and abs(t_ign - t_settle) / t_settle < 0.1
    # A stage with a propellant management device starts at once.
    kick = VehicleModel("nezha_kick")
    sk = RocketSim(kick, World(None), 1, dt=0.1)
    sk.reset(r=[0, 0, 0], v=[0, 0, 0])
    for _ in range(1300):
        sk.step()
    cmd = Command.zeros(1)
    cmd.throttle[:, 0] = 1.0
    sk.step(cmd)
    assert sk.lit[0].any()


def test_engine_start_transient():
    vm, world = _deep_space_upper()
    sim = RocketSim(vm, world, 1, dt=0.01)
    sim.reset(r=[0, 0, 0], v=[0, 0, 0])
    cmd = Command.zeros(1)
    cmd.throttle[:, 0] = 1.0
    t_on = None
    for _ in range(200):
        sim.step(cmd)
        if t_on is None and sim.diag["thrust"][0] > 0:
            t_on = sim.t[0]
    assert abs(t_on - vm.engines.start_delay[0]) <= 0.02          # pump-fed: thrust after the start delay


def test_structure_station_moves_the_centre_of_mass():
    """structure_station centres the structure's mass where it is given (spread
    as far as the nearer end); without it, at mid-length as before. Numbers
    written as YAML 1.1 reads 3.0e5 (a string) are taken as numbers."""
    def rig(**extra):
        st = {"name": "body", "length": 2.0, "diameter": 1.0, "structure_mass": 100.0, **extra}
        return VehicleModel({"name": "rig", "stages": [st]})
    mid, low = rig(), rig(structure_station=0.4)
    assert abs(mid.el_m1[0, 0] / mid.el_m[0] - 1.0) < 1e-9
    assert abs(low.el_m1[0, 0] / low.el_m[0] - 0.4) < 1e-9
    assert low.el_parts[0][0][1:] == (0.0, 0.8)                     # spread over the lowest 0.8 m
    assert low.el_I0[0][1, 1] < mid.el_I0[0][1, 1]                 # nearer the aft plane
    eng = {"thrust_vac": 5500, "isp_vac": 230, "exit_diameter": 0.1, "mass": 15, "length": 0.5,
           "propellant": "hydrazine", "max_ambient_pressure": "3.0e5", "mount_station": 0.2}
    vm = rig(engines=[eng], tanks={"type": "hydrazine", "mass": 10.0, "bottom": 0.5})
    assert vm.engines.p_max[0] == 3.0e5
    assert isinstance(vm.spec.stages[0].engines[0].engine.max_ambient_pressure, float)
