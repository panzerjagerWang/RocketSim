# SPDX-License-Identifier: BSD-3-Clause
"""Physics checks of the core: atmosphere, orbits, ephemeris, vehicle, simulator."""
import numpy as np
import pytest

from rocketsim.celestial import atmosphere as atm
from rocketsim.celestial import bodies, ephemeris
from rocketsim.celestial.terrain import Site
from rocketsim.constants import AU, G0
from rocketsim.mathx import quat_from_axis_angle, quat_rotate
from rocketsim.orbits import kepler
from rocketsim.orbits.lambert import lambert
from rocketsim.sim.simulator import Command, RocketSim
from rocketsim.sim.world import World
from rocketsim.vehicle.model import VehicleModel

MU_E = 3.986004418e14


def test_us1976_table_values():
    h = np.array([0.0, 11000.0, 20000.0, 50000.0, 86000.0])
    rho, p, T, a = atm.US1976()(h)
    np.testing.assert_allclose(rho, [1.225, 0.3639, 0.08891, 1.027e-3, 6.958e-6], rtol=0.02)
    np.testing.assert_allclose(p[0], 101325.0, rtol=1e-6)
    np.testing.assert_allclose(a[0], 340.29, rtol=1e-3)
    assert np.all(np.diff(atm.US1976()(np.linspace(0, 9e5, 500))[0]) <= 0)


def test_mars_surface_density():
    rho, p, T, a = atm.MarsGlenn()(np.array([0.0]))
    assert 0.012 < rho[0] < 0.025 and abs(p[0] - 699.0) < 1


def test_kepler_roundtrip_and_conservation():
    el = (7.2e6, 0.05, 0.9, 1.0, 2.0, 0.3)
    r, v = kepler.elements_to_state(*el, MU_E)
    e2 = kepler.state_to_elements(r, v, MU_E)
    np.testing.assert_allclose([e2.a, e2.e, e2.i, e2.raan, e2.argp, e2.nu], el, rtol=1e-9, atol=1e-9)
    ts = np.linspace(-20000, 50000, 37)
    rr, vv = kepler.propagate(np.broadcast_to(r, (37, 3)), np.broadcast_to(v, (37, 3)), ts, MU_E)
    E = kepler.specific_energy(rr, vv, MU_E)
    H = np.linalg.norm(np.cross(rr, vv), axis=1)
    np.testing.assert_allclose(E, E[0], rtol=1e-10)
    np.testing.assert_allclose(H, H[0], rtol=1e-10)
    rb, vb = kepler.propagate(rr[-1], vv[-1], -ts[-1], MU_E)
    np.testing.assert_allclose(rb, r, atol=1e-3)


def test_hyperbolic_propagation():
    r = np.array([7.0e6, 0.0, 0.0])
    v = np.array([0.0, 12000.0, 1000.0])
    r2, v2 = kepler.propagate(r, v, 3600.0, MU_E)
    E0 = kepler.specific_energy(r, v, MU_E)
    np.testing.assert_allclose(kepler.specific_energy(r2, v2, MU_E), E0, rtol=1e-9)


def test_lambert_closes():
    r1 = np.array([1.0 * AU, 0.0, 0.0])
    r2 = np.array([0.0, 1.5 * AU, 0.05 * AU])
    mu = bodies.get("sun").mu
    for tof in (150 * 86400.0, 250 * 86400.0):
        v1, v2, ok = lambert(r1, r2, tof, mu)
        assert ok
        rr, vv = kepler.propagate(r1, v1, tof, mu)
        np.testing.assert_allclose(rr, r2, rtol=1e-6, atol=1.0)
        np.testing.assert_allclose(vv, v2, rtol=1e-6, atol=1e-6)


def test_earth_ephemeris_j2000():
    ss = ephemeris.solar_system()
    r, v = ss.state("earth", 0.0)
    np.testing.assert_allclose(r / AU, [-0.1771, 0.9672, 0.0], atol=0.01)
    assert abs(np.linalg.norm(v) - 30.29e3) < 600
    # Mars synodic period ~ 780 d: the Earth-Mars angle repeats.
    t = np.linspace(0, 780 * 86400, 2)
    a = [np.arctan2(*ss.position(n, t)[:, [1, 0]].T) for n in ("earth", "mars")]
    d = (a[0][1] - a[1][1]) - (a[0][0] - a[1][0])
    d = abs((d + np.pi) % (2 * np.pi) - np.pi)
    assert d < 0.15


def test_vehicle_mass_properties():
    vm = VehicleModel("nezha_9r")
    M, cm, I = vm.mass_properties(np.array([0, 1]), np.tile(vm.el_prop0, (2, 1)), np.tile(vm.el_rcs_cap, (2, 1)))
    assert abs(M[0] - vm.spec.gross_mass()) < 1.0
    assert 0 < cm[0, 0] < vm.spec.length
    for k in range(2):
        np.testing.assert_allclose(I[k], I[k].T, atol=1e-6)
        assert np.all(np.linalg.eigvalsh(I[k]) > 0)
    # Lateral CoM on the axis for an axisymmetric rocket.
    assert np.abs(cm[:, 1:]).max() < 1e-6


def _deep_space_upper():
    vm = VehicleModel(VehicleModel("nezha_9r").spec.subset(["upper"]))
    return vm, World(None)


def test_vacuum_burn_matches_rocket_equation():
    vm, world = _deep_space_upper()
    sim = RocketSim(vm, world, 1, dt=0.05)
    sim.reset(r=[0, 0, 0], v=[0, 0, 0], fairing_on=False)
    m0 = float(sim.diag["mass"][0])
    cmd = Command.zeros(1)
    cmd.throttle[:, 0] = 1.0
    for _ in range(2000):
        sim.step(cmd)
    m1 = float(sim.diag["mass"][0])
    isp = vm.engines.isp_vac[0]
    # Spool-up loses a little impulse; compare with the propellant actually burnt.
    dv_rocket = isp * G0 * np.log(m0 / m1)
    dv_sim = float(np.linalg.norm(sim.v[0]))
    assert abs(dv_sim - dv_rocket) / dv_rocket < 1e-3


def test_torque_free_rotation_conserves_angular_momentum():
    # Rigid body only: with slosh the liquid exchanges angular momentum with
    # the structure (test_slosh_conserves_linear_momentum covers that coupling).
    vm, world = _deep_space_upper()
    sim = RocketSim(vm, world, 1, dt=0.01, physics={"slosh": False})
    sim.reset(r=[0, 0, 0], v=[0, 0, 0], w=[0.3, 0.05, 0.02], fairing_on=False)
    def L():
        I = sim.diag["inertia"][0]
        return quat_rotate(sim.q[0], I @ sim.w[0])
    L0 = L()
    for _ in range(2000):
        sim.step()
    np.testing.assert_allclose(L(), L0, rtol=1e-6, atol=1e-6 * np.linalg.norm(L0))


def test_coast_matches_kepler():
    vm, _ = _deep_space_upper()
    earth = bodies.get("earth")
    world = World(earth, use_j2=False)
    r0, v0 = kepler.elements_to_state(earth.radius + 600e3, 0.001, 0.5, 0.2, 0.1, 0.0, earth.mu)
    sim = RocketSim(vm, world, 1, dt=0.5)
    sim.reset(r=r0, v=v0, fairing_on=False)
    for _ in range(1200):
        sim.step()
    rk, vk = kepler.propagate(r0, v0, 600.0, earth.mu)
    # Drag at 600 km is ~1e-5 m/s^2 on this stage: allow a few metres.
    assert np.linalg.norm(sim.r[0] - rk) < 25.0


def test_booster_rests_on_legs():
    vm = VehicleModel(VehicleModel("nezha_9r").spec.subset(["booster"]))
    earth = bodies.get("earth")
    site = Site("pad", 28.5, -80.5)
    world = World(earth, site)
    sim = RocketSim(vm, world, 1, dt=0.01)
    prop = vm.el_prop0 * 0.02
    M, cm, I = vm.mass_properties(np.array([0]), prop[None], vm.el_rcs_cap[None])
    h0 = cm[0, 0] - vm.legs.foot_deployed[0, 0] + 0.05
    up = site.enu()[2]
    q = quat_from_axis_angle(np.cross([1, 0, 0], up), np.arccos(up[0]))
    r, v = world.enu_to_inertial(np.array([[0, 0, h0]]), np.zeros((1, 3)), np.array([0.0]))
    from rocketsim.mathx import quat_from_matrix
    Rb = np.stack([up, site.enu()[0], site.enu()[1]], axis=1)  # body x = up
    sim.reset(r=r, v=v, q=quat_from_matrix(world.R_IF(0.0) @ Rb), prop=prop, legs_deployed=True)
    for _ in range(600):
        sim.step()
    pe, ve, _ = sim.local_state()
    assert np.linalg.norm(ve[0]) < 0.05
    Fn = sim.diag["contact"]["Fn"][0]
    assert abs(Fn[: vm.legs.count].sum() - sim.diag["mass"][0] * 9.79) / (sim.diag["mass"][0] * 9.8) < 0.02


def test_engine_failure_shuts_one_engine_down():
    # The booster in deep space, all nine engines lit; an outer one fails at 1 s:
    # it shuts down (its thrust tails off with the spool constant), stays off when
    # commanded, and its offset thrust no longer balances: a pitching torque.
    vm = VehicleModel(VehicleModel("nezha_9r").spec.subset(["booster"]))
    sim = RocketSim(vm, World(None), 1, dt=0.01)
    E = vm.engines.count
    sim.reset(r=[0, 0, 0], v=[0, 0, 0], lit=np.ones(E, bool), throttle=np.ones(E))
    out = int(np.argmax(np.linalg.norm(vm.engines.pos[:, 1:], axis=1)))
    sim.fail_t[0, out] = 1.0
    cmd = Command.zeros(1)
    cmd.throttle[:, 0] = 1.0
    T = []
    for _ in range(300):
        sim.step(cmd)
        T.append(float(sim.diag["thrust"][0]))
    assert not sim.lit[0, out] and sim.lit[0].sum() == E - 1 and sim.throttle[0, out] < 1e-3
    assert abs(T[-1] / T[90] - (E - 1) / E) < 0.01
    assert np.linalg.norm(sim.diag["T_thrust"][0][1:]) > 1e3


def test_coriolis_force_of_the_propellant_flow_and_rcs_lag():
    from rocketsim.sim.simulator import RCS_TAU
    vm = VehicleModel(VehicleModel("nezha_9r").spec.subset(["booster"]))
    sim = RocketSim(vm, World(None), 1, dt=0.01)
    E = vm.engines.count
    sim.reset(r=[0, 0, 0], v=[0, 0, 0], w=[0.0, 0.1, 0.0], lit=np.ones(E, bool), throttle=np.ones(E))
    d = sim.diag
    F, T = d["F_coriolis"][0], d["thrust"][0]
    # The control-volume momentum balance: [mdot_k (x_surface - x_exit) summed over the
    # tanks + mdot (x_cm - x_exit)] w along -z for a pitch rate about +y, ~0.1-0.3 %
    # of a full first stage's thrust at 0.1 rad/s.
    e = vm.engines
    mdot = float(d["mdot"][0].sum())
    mt = sim.prop[0, vm.t_el] * vm.t_frac
    x_s = vm.t_bottom + mt / (vm.t_rho * vm.t_area)
    x_ex = e.exit_pos[:, 0].mean()
    mL = mdot * float((vm.t_frac * (x_s - x_ex)).sum()) + mdot * (d["cm"][0, 0] - x_ex)
    assert abs(F[0]) < 1e-9 and abs(F[1]) < 1e-6 * abs(F[2])
    assert np.isclose(F[2], -mL * 0.1, rtol=0.02) and 5e-4 < abs(F[2]) / T < 5e-3
    # RCS: a step command is delivered through the thrusters' first-order lag.
    sim.reset(r=[0, 0, 0], v=[0, 0, 0])
    cmd = Command.zeros(1)
    cmd.rcs[:, 1] = 1.0
    n = int(round(RCS_TAU / sim.dt))
    for _ in range(n):
        sim.step(cmd)
    assert abs(sim.cmd_rcs[0, 1] - (1.0 - np.exp(-1.0))) < 0.05
