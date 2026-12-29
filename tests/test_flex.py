# SPDX-License-Identifier: BSD-3-Clause
"""Elastic modes: frequencies against beam and bar theory and a finite-element
solution, modal response to a tail force, jet-induced ground effect."""
import numpy as np

from rocketsim.celestial import bodies
from rocketsim.celestial.terrain import Site
from rocketsim.mathx import quat_from_matrix
from rocketsim.sim.flex import BETAS, G_AL, N_BEND, N_MODES, N_TORS, RHO_AL, FlexModel, advance
from rocketsim.sim.simulator import FLEX_ZETA, Command, RocketSim
from rocketsim.sim.world import World
from rocketsim.vehicle.model import VehicleModel


def _beam(EI=5e9, L=40.0, m_struct=40000.0):
    """A uniform beam: structure only, a negligible engine, 10 kg of propellant."""
    spec = {"name": "beam", "stages": [{
        "name": "beam", "length": L, "diameter": 3.0, "structure_mass": m_struct, "bending_stiffness": EI,
        "engines": [{"thrust_vac": 1.0e6, "isp_vac": 1.0e7, "exit_diameter": 0.5, "mass": 1e-3, "length": 0.5,
                     "min_throttle": 0.5, "spool_tau": 0.05, "gimbal_deg": 3.0, "gimbal_rate_deg": 30.0,
                     "restarts": 1, "propellant": "hydrazine", "key": "b", "analog": "-", "mount_station": 0.0}],
        "tanks": {"type": "hydrazine", "mass": 10.0, "capacity": 10.0, "bottom": 0.5}}]}
    return VehicleModel(spec)


def test_free_free_roots():
    # cosh b cos b = 1: 4.7300, 7.8532, 10.9956, 14.1372, 17.2788, 20.4204, 23.5619, 26.7035, 29.8451.
    for b, ref in zip(BETAS, (4.730040745, 7.853204624, 10.995607838, 14.137165491, 17.278759657,
                              20.420352246, 23.561944902, 26.703537556, 29.845130209)):
        assert abs(b - ref) < 1e-8


def test_uniform_beam_and_bar_frequencies():
    EI, L, m = 5e9, 40.0, 40000.0
    vm = _beam(EI, L, m)
    fs = FlexModel(vm).state(np.zeros(1, int), np.full((1, 1), 10.0), np.zeros((1, 1)), None, None)
    assert fs.omega.shape == (1, N_MODES) and N_BEND == 6
    for k in range(N_BEND):
        w_exact = BETAS[k] ** 2 * np.sqrt(EI / ((m / L) * L ** 4))
        assert abs(fs.omega[0, k] - w_exact) / w_exact < 0.01
    # Torsion of a uniform thin tube: w_n = (n pi / L) sqrt(GJ / j), j = m R^2 / L.
    R = 1.5
    t = 0.5 * m / (RHO_AL * 2 * np.pi * R * L)
    GJ = G_AL * 2 * np.pi * R ** 3 * t
    for n in range(N_TORS):
        w_t = (n + 1) * np.pi / L * np.sqrt(GJ / (m * R ** 2 / L))
        assert abs(fs.omega_t[0, n] - w_t) / w_t < 0.02


def _fe_frequencies(m_strip, EI_strip, dx, n=3):
    """Elastic frequencies of a free-free Euler-Bernoulli beam (Hermite
    elements, consistent mass), for comparison with the Rayleigh-Ritz modes."""
    ne = len(m_strip)
    K = np.zeros((2 * ne + 2, 2 * ne + 2))
    Mm = np.zeros_like(K)
    for e in range(ne):
        h, ei = dx[e], EI_strip[e]
        k = ei / h ** 3 * np.array([[12, 6 * h, -12, 6 * h], [6 * h, 4 * h * h, -6 * h, 2 * h * h],
                                    [-12, -6 * h, 12, -6 * h], [6 * h, 2 * h * h, -6 * h, 4 * h * h]])
        me = m_strip[e] / 420.0 * np.array([[156, 22 * h, 54, -13 * h], [22 * h, 4 * h * h, 13 * h, -3 * h * h],
                                            [54, 13 * h, 156, -22 * h], [-13 * h, -3 * h * h, -22 * h, 4 * h * h]])
        ix = [2 * e, 2 * e + 1, 2 * e + 2, 2 * e + 3]
        K[np.ix_(ix, ix)] += k
        Mm[np.ix_(ix, ix)] += me
    w2 = np.sort(np.real(np.linalg.eigvals(np.linalg.solve(Mm, K))))
    return np.sqrt(np.maximum(w2[2:2 + n], 0.0))              # skip the two rigid-body modes


def test_rayleigh_ritz_frequencies_of_the_loaded_stack():
    vm = VehicleModel("nezha_9r")
    fm = FlexModel(vm)
    for fill in (1.0, 0.3):
        prop = (vm.el_prop0 * fill)[None]
        fs = fm.state(np.zeros(1, int), prop, vm.el_rcs_cap[None], None, None)
        m = fm.mass_distribution(np.zeros(1, int), prop, vm.el_rcs_cap[None], None, None)[0]
        w_fe = _fe_frequencies(np.maximum(m, 1e-3 * m.mean()), fm.EI[0], fm.dx[0], n=6)   # empty strips: tiny mass
        # Rayleigh-Ritz on 14 uniform-beam shapes and the gimbal Ritz vector: upper bounds, close for the
        # six modes kept.
        for k, tol in enumerate((1.03, 1.06, 1.08, 1.08, 1.08, 1.08)):
            assert w_fe[k] * 0.99 < fs.omega[0, k] < w_fe[k] * tol, (fill, k, fs.omega[0, k], w_fe[k])
    assert 0.5 < fs.omega[0, 0] / (2 * np.pi) < 6.0           # a launch-vehicle-like first bending mode


def test_residual_modes_restore_the_static_flexibility():
    """The modes above the six integrated in time are kept quasi-statically, with
    a load-dependent Ritz vector for the gimbal force in the basis: the static
    slope at the rate gyro and the tip deflection under a side force at the
    gimbal then match the finite-element static flexibility (inertia relief:
    the sum over all its modes of phi(base) phi(x) / w^2), to < 0.3 %, where
    the six modes alone are ~1 % off and the modes above them carry ~2.5 %."""
    vm = VehicleModel("nezha_9r")
    fm = FlexModel(vm)
    cfg = np.zeros(1, int)
    for fill in (1.0, 0.3, 0.05):
        prop = (vm.el_prop0 * fill)[None]
        m = np.maximum(fm.mass_distribution(cfg, prop, vm.el_rcs_cap[None], None, None)[0], 0.0)
        m = np.maximum(m, 1e-3 * m.mean())
        ne, dx, EI = len(m), fm.dx[0], fm.EI[0]
        K = np.zeros((2 * ne + 2, 2 * ne + 2))
        Mm = np.zeros_like(K)
        for e in range(ne):
            h, ei = dx[e], EI[e]
            K[2 * e:2 * e + 4, 2 * e:2 * e + 4] += ei / h ** 3 * np.array(
                [[12, 6 * h, -12, 6 * h], [6 * h, 4 * h * h, -6 * h, 2 * h * h],
                 [-12, -6 * h, 12, -6 * h], [6 * h, 2 * h * h, -6 * h, 4 * h * h]])
            Mm[2 * e:2 * e + 4, 2 * e:2 * e + 4] += m[e] / 420.0 * np.array(
                [[156, 22 * h, 54, -13 * h], [22 * h, 4 * h * h, 13 * h, -3 * h * h],
                 [54, 13 * h, 156, -22 * h], [-13 * h, -3 * h * h, -22 * h, 4 * h * h]])
        Li = np.linalg.inv(np.linalg.cholesky(Mm))
        w2, v = np.linalg.eigh(Li @ K @ Li.T)
        phi, w2 = (Li.T @ v)[:, 2:], w2[2:]
        st = vm.spec.stages[vm.bottom[0]]
        edges = fm.edges[0]
        j = int(np.argmin(np.abs(edges - (st.s0 + st.length - 0.5))))
        slope_fe = (phi[0] * phi[2 * j + 1] / w2).sum()
        tip_fe = (phi[0] * phi[-2] / w2).sum()
        fs = fm.state(cfg, prop, vm.el_rcs_cap[None], None, None)
        assert fs.omega.shape == (1, N_MODES)
        c = fs.phi(np.array([[edges[0]]]))[0, 0] / (fs.M_g[0] * fs.omega[0] ** 2)
        slope = c * fs.dphi(np.array([[edges[j]]]))[0, 0]
        tip = c * fs.phi(np.array([[edges[-1]]]))[0, 0]
        assert abs(slope.sum() / slope_fe - 1) < 0.003 and abs(tip.sum() / tip_fe - 1) < 0.003, fill
        assert abs(slope[:N_BEND].sum() / slope_fe - 1) > abs(slope.sum() / slope_fe - 1)
    # A residual mode follows its load quasi-statically; a dynamic one oscillates.
    eta, eta_d = np.zeros((1, 2, 2)), np.zeros((1, 2, 2))
    Q, Mg, om = np.ones((1, 2, 2)), np.ones((1, 2, 1)), np.array([[[10.0], [500.0]]])
    e1, v1 = advance(eta, eta_d, Q, Mg, om, 0.01, 0.02, n_dyn=1)
    assert np.allclose(e1[0, 1], 1 / 500.0 ** 2) and np.allclose(v1[0, 1], e1[0, 1] / 0.02)
    assert e1[0, 0, 0] < 0.5 / 10.0 ** 2
    # A step that resolves the 500 rad/s mode (w dt < pi / 3) integrates it in time.
    e1, v1 = advance(eta, eta_d, Q, Mg, om, 0.01, 0.001, n_dyn=1)
    assert e1[0, 1, 0] < 0.2 / 500.0 ** 2 and v1[0, 1, 0] > 0


def test_bending_response_to_a_gimballed_engine():
    vm = _beam()
    sim = RocketSim(vm, World(None), 1, dt=0.01, physics={"settling": False})
    sim.reset(r=[0, 0, 0], v=[0, 0, 0])
    cmd = Command.zeros(1)
    cmd.throttle[:, 0] = 1.0
    cmd.gimbal[:, 0] = 1.0                      # lateral thrust at the tail
    eta = []
    for _ in range(1500):
        sim.step(cmd)
        eta.append(sim.eta[0, 0, 0])
    fs = sim._fs
    eta = np.array(eta)
    Q = sim.diag["flex_Q"][0, 0, 0]
    # The first mode settles at Q / (M_g w^2) (the follower term only shifts it slightly)
    assert abs(eta[-200:].mean() - Q / (fs.M_g[0, 0] * fs.omega[0, 0] ** 2)) < 0.05 * abs(eta[-200:].mean())
    assert abs(eta[-1]) > 1e-4
    # and oscillates at its frequency on the way.
    e = eta[:600] - eta[-200:].mean()
    zc = np.nonzero(np.sign(e[1:]) != np.sign(e[:-1]))[0]
    period = 2 * np.mean(np.diff(zc)) * sim.dt
    assert abs(period - 2 * np.pi / fs.omega[0, 0]) / period < 0.05
    assert FLEX_ZETA > 0


def _upright_booster(world, site, h_base):
    vm = VehicleModel(VehicleModel("nezha_9r").spec.subset(["booster"]))
    sim = RocketSim(vm, world, 1, dt=0.01)
    prop = vm.el_prop0 * 0.05
    _, cm, _ = vm.mass_properties(np.array([0]), prop[None], vm.el_rcs_cap[None])
    aft = vm.hard[0][vm.hard_mask[0]][:, 0].min()
    up = site.enu()[2]
    Rb = np.stack([up, site.enu()[0], site.enu()[1]], axis=1)          # body x = up
    r, v = world.enu_to_inertial(np.array([[0, 0, h_base + cm[0, 0] - aft]]), np.zeros((1, 3)), np.array([0.0]))
    E = vm.engines.count
    sim.reset(r=r, v=v, q=quat_from_matrix(world.R_IF(0.0) @ Rb), prop=prop, lit=np.arange(E) == 0,
              throttle=np.where(np.arange(E) == 0, 0.6, 0.0))
    return vm, sim


def test_jet_ground_effect_suckdown():
    site = Site("pad", 28.5, -80.5)
    world = World(bodies.get("earth"), site)
    for h_base in (2.0, 6.0):
        vm, sim = _upright_booster(world, site, h_base)
        d = sim.diag
        g_aft = np.where(d["contact"]["kind"] == 2, d["contact"]["gap"], np.inf).min()
        ratio = max(g_aft / float(vm.aero.D_ref[0]), 0.25)
        expect = -0.012 * d["thrust"][0] * ratio ** -2.3 * min(d["p_amb"][0] / 2e4, 1.0)
        assert abs(g_aft - h_base) < 0.3
        assert d["F_ground_effect"][0, 0] < 0
        assert abs(d["F_ground_effect"][0, 0] - expect) / abs(expect) < 0.02
    # No gas to entrain on the Moon.
    msite = Site("m", 0.0, 0.0)
    _, sm = _upright_booster(World(bodies.get("moon"), msite), msite, 2.0)
    assert sm.diag["F_ground_effect"][0, 0] == 0.0


def test_fountain_lift_of_separate_jets():
    from rocketsim.sim.simulator import cluster_ground_lift, kuhn_two_jet
    # Kuhn et al.'s circular disc (18 in, two 1.25 in jets, e/d = 3.5): fountain up,
    # suck-down down, the suck-down within the data's -0.3 T at h/d_e = 2, both
    # fading with height.
    ft = 0.3048
    R, d = 0.75 * ft, 0.104 * ft
    e, Aj = 3.5 * d, np.pi * d * d / 4
    out = [np.array(kuhn_two_jet(R, np.array([[e, 0.0]]), np.array([[-e, 0.0]]), d, np.array([k * 0.148 * ft]), 2.0)[:2])[:, 0]
           / (2 * Aj) for k in (1.0, 2.0, 4.0, 8.0)]
    f, s = np.array(out).T
    assert (f > 0).all() and (s < 0).all() and np.all(np.diff(f) < 0) and np.all(np.diff(s) > 0)
    assert -0.35 < s[1] < -0.1 and f[3] < 0.01 and s[3] > -0.03
    # Two jets: one pair, weight 1, fractions of the pair's thrust.
    lf, ls, mom = kuhn_two_jet(R, np.array([[e, 0.0]]), np.array([[-e, 0.0]]), d, np.array([0.3 * ft]), 6.0)
    cf, cs, ed, cm = cluster_ground_lift(R, [[e, 0.0], [-e, 0.0]], [Aj, Aj], [1.0, 1.0], 0.3 * ft, 6.0)
    assert np.isclose(cf, lf[0] / (2 * Aj)) and np.isclose(cs, ls[0] / (2 * Aj)) and np.isclose(ed, 3.5)
    assert np.allclose(cm, 0.0, atol=1e-12)                              # symmetric: no moment
    # A ring of three with one engine out: the two left fire off the axis, and the
    # fountain between them lifts their side of the base (their suck-downs, on either
    # side of their bisector, balance).
    ring = R * 0.5 * np.array([[np.cos(a), np.sin(a)] for a in 2.0 * np.pi / 3.0 * np.arange(3)])
    f3, s3, _, m3 = cluster_ground_lift(R, ring[1:], [Aj, Aj], [1.0, 1.0], 0.3 * ft, 6.0)
    _, _, _, m3all = cluster_ground_lift(R, ring, [Aj] * 3, [1.0] * 3, 0.3 * ft, 6.0)
    assert np.allclose(m3all, 0.0, atol=1e-9 * R) and np.linalg.norm(m3) > 1e-4 * R
    side = ring[1:].mean(0)
    assert np.dot(m3, side) > 0 and np.isclose(np.dot(m3, side) / np.linalg.norm(side), f3 * np.linalg.norm(side), rtol=1e-6)
    # In the simulator: the hopper's three separate jets (e/d ~ 3.2) take the two-jet
    # method; the booster's three close-set engines (e/d < 1) merge, single-jet law.
    site = Site("pad", 28.5, -80.5)
    world = World(bodies.get("earth"), site)
    for rocket, kuhn in (("nezha_hopper", True), ("nezha_9r", False)):
        vm = VehicleModel(rocket) if kuhn else VehicleModel(VehicleModel(rocket).spec.subset(["booster"]))
        sim = RocketSim(vm, world, 1, dt=0.01)
        prop = vm.el_prop0 * 0.3
        _, cm, _ = vm.mass_properties(np.array([0]), prop[None], vm.el_rcs_cap[None])
        aft = vm.hard[0][vm.hard_mask[0]][:, 0].min()
        Rb = np.stack([site.enu()[2], site.enu()[0], site.enu()[1]], axis=1)
        r, v = world.enu_to_inertial(np.array([[0, 0, 1.5 + cm[0, 0] - aft]]), np.zeros((1, 3)), np.array([0.0]))
        E = vm.engines.count
        lit = np.isin(np.arange(E), [0, 1, 2] if kuhn else [0, 1, 5])
        sim.reset(r=r, v=v, q=quat_from_matrix(world.R_IF(0.0) @ Rb), prop=prop, lit=lit, throttle=np.where(lit, 0.7, 0.0))
        dg = sim.diag
        g_aft = np.where(dg["contact"]["kind"] == 2, dg["contact"]["gap"], np.inf).min()
        D = float(vm.aero.D_ref[0])
        wyatt = -0.012 * dg["thrust"][0] * max(g_aft / D, 0.25) ** -2.3
        e_ = vm.engines
        cf, cs, ed, _ = cluster_ground_lift(0.5 * D, e_.pos[lit, 1:], e_.exit_area[lit], e_.thrust_vac[lit], g_aft, 6.0)
        assert (ed > 3.0) == kuhn
        expect = (cf + cs) * dg["thrust"][0] if kuhn else wyatt
        assert abs(dg["F_ground_effect"][0, 0] - expect) <= 0.02 * abs(expect) + 1e-6
    assert abs(expect) > 0


def test_wagner_lift_buildup():
    # Constant incidence from rest: the lag states reproduce Jones's W(s).
    from rocketsim.vehicle.aero import WAGNER_A, WAGNER_B, wagner_update
    V, c, dt = 100.0, 1.5, 0.01
    x = np.zeros(2)
    for k in range(1, 301):
        x = wagner_update(x, np.array(1.0), V, c, dt)
        s = 2 * V * k * dt / c
        w_jones = 1 - WAGNER_A[0] * np.exp(-WAGNER_B[0] * s) - WAGNER_A[1] * np.exp(-WAGNER_B[1] * s)
        assert abs((1 - WAGNER_A.sum()) + x.sum() - w_jones) < 1e-9


def test_apparent_mass_coefficients_lamb():
    from rocketsim.vehicle.aero import spheroid_added_mass
    # Lamb, Hydrodynamics (1932), sec. 373, prolate spheroids: a/b, k1, k2, k'.
    for f, r1, r2, rr in ((1.0, 0.5, 0.5, 0.0), (2.0, 0.209, 0.702, 0.240),
                          (4.99, 0.059, 0.895, 0.701), (9.97, 0.021, 0.960, 0.883)):
        k1, k2, kr = spheroid_added_mass(f)
        assert abs(k1 - r1) < 0.003 and abs(k2 - r2) < 0.003 and abs(kr - rr) < 0.005, (f, k1, k2, kr)


def test_apparent_mass_and_buoyancy_in_free_fall():
    # A light horizontal cylinder released at rest in sea-level air falls at
    # g (M - rho V) / (M + k2 rho V): buoyancy, and the air it must push aside.
    site = Site("pad", 28.5, -80.5)
    world = World(bodies.get("earth"), site)
    vm = _beam(m_struct=8000.0)
    E, Nn, U = site.enu()
    Rb = np.stack([E, Nn, U], axis=1)                  # body x east (horizontal), z up
    acc = {}
    for on in (False, True):
        sim = RocketSim(vm, world, 1, dt=0.01, physics={"added_mass": on, "slosh": False, "settling": False,
                                                        "flex": False})
        r, v = world.enu_to_inertial(np.array([[0.0, 0.0, 300.0]]), np.zeros((1, 3)), np.array([0.0]))
        sim.reset(r=r, v=v, q=quat_from_matrix(world.R_IF(0.0) @ Rb))
        sim.wind_scale[:] = 0.0
        sim.gust[:] = 0.0
        sim._diagnose()
        acc[on], d = sim.diag["accel"][0].copy(), sim.diag
    V, k2 = sim._vol[0][0], sim._vol[4][0]
    M, rho = d["mass"][0], d["rho"][0]
    expect = (M - rho * V) / (M + k2 * rho * V)
    assert 0.9 < expect < 0.99 and k2 > 0.95            # a slender body; a visible effect
    assert abs(np.linalg.norm(acc[True]) / np.linalg.norm(acc[False]) - expect) < 2e-3
    assert d["F_buoyancy"][0, 2] > 0                     # up (body z)


def test_mode_shapes_are_memoised_per_instant():
    """The integrator's stages ask a flex state for the same stations: the second call
    returns the first's (read-only) array, equal to a fresh evaluation."""
    from rocketsim.tasks import make
    t = make("recovery", num_envs=2, seed=0, preset="landing_burn")
    t.reset(seed=0)
    fs = t.sim._fs
    assert fs is not None
    x = np.tile(np.linspace(0.0, 20.0, 7), (2, 1))
    p1, d1 = fs.phi(x), fs.dphi(x)
    assert fs.phi(x.copy()) is p1 and fs.dphi(x) is d1
    assert not p1.flags.writeable
    fresh = np.einsum("nkj,nmj->nkm", fs._basis(x), fs.C)
    assert np.array_equal(p1, fresh)
    assert not np.array_equal(fs.phi(x + 1.0), p1)
