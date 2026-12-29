# SPDX-License-Identifier: BSD-3-Clause
"""Mission-level checks: every task runs, the parts of the missions behave."""
import numpy as np
import pytest

from rocketsim.celestial.belt import cw_accel, cw_propagate, segment_segment_distance
from rocketsim.tasks import evaluate, get_class, make, names
from rocketsim.vehicle.model import VehicleModel
from rocketsim.vehicle.report import performance_report
from rocketsim.vehicle.spec import SpecError, available, load, parse

FAST_PRESETS = {"launch": "leo", "deploy": "constellation", "recovery": "terminal", "landing": "moon_terminal",
                "route": "mars_orbit", "belt": "sparse", "mission": "earth_moon"}


@pytest.mark.parametrize("name", names())
def test_task_smoke(name):
    task = make(name, num_envs=2, seed=1, preset=FAST_PRESETS[name])
    obs, _ = task.reset(seed=1)
    assert obs.shape == (2, task.obs_dim)
    rng = np.random.default_rng(0)
    for _ in range(3 if name in ("deploy", "route") else 10):
        a = rng.uniform(-1, 1, (2, task.act_dim))
        obs, r, te, tr, info = task.step(a)
        assert obs.shape == (2, task.obs_dim)
        assert np.all(np.isfinite(obs)) and np.all(np.isfinite(r))


@pytest.mark.parametrize("name", names())
def test_every_preset_builds(name):
    cls = get_class(name)
    for preset in cls.PRESETS:
        if name == "recovery" and preset.endswith("_full"):
            continue  # needs a full ascent to find the separation state (slow)
        t = make(name, num_envs=1, seed=0, preset=preset)
        t.reset(seed=0)


@pytest.mark.parametrize("rocket", available())
def test_rockets_parse_and_report(rocket):
    vm = VehicleModel(rocket)
    rep = performance_report(vm)
    assert rep["total_dv_vac_ms"] > 300 or not vm.engines.count  # (an unpowered entry probe)
    assert rep["gross_mass_kg"] > 0


def test_spec_errors_are_helpful():
    with pytest.raises(SpecError, match="missing required field 'diameter'"):
        parse({"name": "x", "stages": [{"name": "a", "length": 10, "structure_mass": 1}]})
    with pytest.raises(SpecError, match="unknown engine"):
        parse({"name": "x", "stages": [{"name": "a", "length": 10, "diameter": 1, "structure_mass": 1,
                                         "engines": [{"type": "warp-drive"}]}]})
    with pytest.raises(SpecError, match="tanks need"):
        parse({"name": "x", "stages": [{"name": "a", "length": 2, "diameter": 1, "structure_mass": 1,
                                         "tanks": {"type": "kerolox", "mass": 50000}}]})


def test_subset_and_custom_rocket():
    spec = load("nezha_9r")
    booster = spec.subset(["booster"])
    assert [s.name for s in booster.stages] == ["booster"] and booster.payload.items == []
    upper = spec.subset(["upper"])
    assert upper.stages[0].s0 == 0.0 and len(upper.payload.items) == 4
    # A task accepts an inline rocket description.
    raw = load("nezha_belt_runner").to_dict()
    raw["stages"][0]["tanks"]["mass"] = 2000
    t = make("belt", num_envs=1, preset="sparse", rocket=raw)
    t.reset(seed=0)


def test_recovery_baseline_lands():
    task = make("recovery", num_envs=2, seed=3, preset="terminal")
    res = evaluate(task, episodes=2, seed=3)
    assert res["summary"]["success_rate"] >= 0.5


def test_route_plan_mars():
    task = make("route", num_envs=1, preset="mars_orbit")
    plan = task.plan()
    assert plan.feasible and plan.sequence[-1] == "mars"
    vinf = np.linalg.norm(plan.legs[0].vinf_out) / 1e3
    assert 2.5 < vinf < 4.5            # 2030-31 Earth-Mars window: C3 ~ 8-20 km^2/s^2


def test_cw_closed_form_matches_integration():
    n = 1e-3
    p0 = np.array([[100.0, -50.0, 20.0]])
    v0 = np.array([[0.3, -0.1, 0.05]])
    f = cw_accel(n)
    p, v = p0.copy(), v0.copy()
    dt = 0.05
    for _ in range(4000):  # RK4
        def d(p_, v_):
            return v_, f(p_, v_, None)
        k1 = d(p, v)
        k2 = d(p + 0.5 * dt * k1[0], v + 0.5 * dt * k1[1])
        k3 = d(p + 0.5 * dt * k2[0], v + 0.5 * dt * k2[1])
        k4 = d(p + dt * k3[0], v + dt * k3[1])
        p = p + dt / 6 * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0])
        v = v + dt / 6 * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1])
    pc, vc = cw_propagate(p0, v0, np.array([200.0]), n)
    np.testing.assert_allclose(p, pc, atol=1e-6)
    np.testing.assert_allclose(v, vc, atol=1e-8)


def test_segment_distance():
    d = segment_segment_distance(np.array([0.0, 0, 0]), np.array([10.0, 0, 0]),
                                 np.array([5.0, 3, -1]), np.array([5.0, 3, 1]))
    assert abs(d - 3.0) < 1e-9
    d = segment_segment_distance(np.array([0.0, 0, 0]), np.array([10.0, 0, 0]),
                                 np.array([12.0, 0, 0]), np.array([20.0, 0, 0]))
    assert abs(d - 2.0) < 1e-9


def test_belt_collision_detected():
    task = make("belt", num_envs=1, seed=0, preset="sparse")
    task.reset(seed=0)
    f = task.field
    f.p0[0, 0] = task.sim.r[0] + np.array([40.0, 0.0, 0.0])
    f.v0[0, 0] = 0.0
    f.r[0, 0] = 10.0
    hit = False
    for _ in range(20):
        _, _, te, _, info = task.step(np.array([[-1.0, 1.0, 0, 0, 0, 0]]))
        if te[0]:
            hit = task.OUTCOMES[int(info["outcome"][0])] == "collision"
            break
    assert hit


def test_gym_registration():
    gym = pytest.importorskip("gymnasium")
    import rocketsim.learn.gym_env  # noqa: F401
    env = gym.make("RocketSim/Recovery-v0", preset="terminal")
    obs, _ = env.reset(seed=0)
    assert env.observation_space.contains(obs.astype(np.float32))
    obs, r, te, tr, info = env.step(env.action_space.sample())
    assert np.isfinite(r)


def test_expert_actions_follow_the_baseline():
    """The DAgger teacher signal stays inside the action box and fires the engine
    when the baseline does."""
    pytest.importorskip("torch")
    from rocketsim.learn.imitation import expert_actions
    t = make("recovery", num_envs=4, seed=1, preset="terminal")
    t.reset(seed=1)
    p = t.baseline()
    p.reset(np.ones(4, dtype=bool))
    lit = False
    for _ in range(300):
        a = expert_actions(t, p)
        assert a.shape == (4, t.act_dim) and np.all(np.abs(a) <= 1.0)
        lit |= bool((a[:, 0] > -1.0).any())
        t.step(a)
    assert lit


def test_lateral_tilt_solved_on_the_model():
    """The landing burn's lateral command is solved on the vehicle model: the
    horizontal force at the returned tilt meets the demand in the air (where the
    crossflow force at zero tilt is not zero), and without air the tilt is the
    thrust's own, tan(tilt) = a_lat / a_z."""
    task = make("recovery", num_envs=4, seed=2, preset="terminal")
    task.reset(seed=2)
    pilot = task.baseline()
    pilot.reset(np.ones(4, dtype=bool))
    for _ in range(40):
        task.step_command(lambda: pilot.command(task))
    g, d = pilot.ap.g, task.sim.diag
    assert (d["q"] > 1e3).all()
    amin, amax = g.thrust_bounds(pilot.ap.p.landing_group)
    az = 0.5 * (amin + amax)
    a_lat = np.tile([1.5, -1.0], (4, 1))
    tmax = np.radians(np.full(4, 20.0))
    th, e = g.lateral_tilt(a_lat, az, amin, amax, tmax, K=41)
    F_des = d["mass"][:, None] * a_lat
    miss = np.einsum("ni,ni->n", g.horizontal_force(th, e, az, amin, amax) - F_des, e)
    # Along e on a fine grid: reachable demands are met, others come as close as the model allows.
    fine = np.stack([np.einsum("ni,ni->n", g.horizontal_force(np.full(4, t), e, az, amin, amax) - F_des, e)
                     for t in np.radians(np.linspace(-20.0, 20.0, 161))], 1)
    reach = (fine.min(1) < 0) & (fine.max(1) > 0)
    tol = 0.02 * np.linalg.norm(F_des, axis=1)
    assert np.all(np.where(reach, np.abs(miss) < tol, np.abs(miss) < np.abs(fine).min(1) + tol))
    d["rho"] = np.zeros_like(d["rho"])                 # no air: thrust only
    th, e = g.lateral_tilt(a_lat, az, amin, amax, tmax, K=41)
    assert np.allclose(np.tan(th), np.linalg.norm(a_lat, axis=1) / az, rtol=0.02)
    assert np.allclose(e, a_lat / np.linalg.norm(a_lat, axis=1)[:, None], atol=1e-6)


def test_lateral_law_candidates_in_one_model_call_match_one_call_each():
    """The lateral law evaluates its candidate tilts (and its crossflow table) in one call
    of the aerodynamic model, K rows per environment: bit for bit what one call per
    candidate gives, in the air and with the fins deflected."""
    task = make("recovery", num_envs=4, seed=2, preset="terminal")
    task.reset(seed=2)
    pilot = task.baseline()
    pilot.reset(np.ones(4, dtype=bool))
    for _ in range(40):
        task.step_command(lambda: pilot.command(task))
    g, d, sim = pilot.ap.g, task.sim.diag, task.sim
    assert (d["q"] > 1e3).all()
    if sim.fin.size:
        sim.fin[:] = np.linspace(-0.2, 0.2, sim.fin.size).reshape(sim.fin.shape)
    amin, amax = g.thrust_bounds(pilot.ap.p.landing_group)
    az = 0.5 * (amin + amax)
    e = np.array([[1.0, 0.0], [0.6, 0.8], [0.0, -1.0], [-0.8, 0.6]])
    ths = np.radians(np.linspace(-20.0, 20.0, 13))[None, :] * np.array([1.0, 0.5, 0.8, 1.2])[:, None]
    one_each = np.stack([g.horizontal_force(ths[:, k], e, az, amin, amax) for k in range(13)], 1)
    assert np.array_equal(g._horizontal_force_k(ths, e, az, amin, amax), one_each)
    from rocketsim.vehicle import aero
    vm = sim.vm
    fin_act = vm.fin_attached[sim.cfg] if vm.fins.count else np.zeros((4, 0))
    V = np.linalg.norm(d["airspeed_body"], axis=1)
    al = np.radians([0.0, 12.0, 50.0])
    u = np.stack([np.stack([-V * np.cos(a), V * np.sin(a), np.zeros(4)], 1) for a in al], 1).reshape(-1, 3)
    each = np.stack([aero.aero_forces(vm.aero, vm.fins, sim.cfg, u.reshape(4, 3, 3)[:, j], np.zeros((4, 3)), d["cm"],
                                      d["rho"], d["sound"], d["thrust"] > 0, d["thrust"], sim.fin, fin_act).force
                     for j in range(3)], 1).reshape(-1, 3)
    assert np.array_equal(g._aero_k(3, u, np.zeros((4, 3))), each)


def test_landing_engine_switch_hysteresis():
    from rocketsim.tasks.common import action_from_throttle, throttle_from_action
    a = np.array([-1.0, -0.6, -0.4, 0.0, 0.2, 0.3, 0.5, 1.0])
    off = throttle_from_action(a, 0.4, np.zeros(8, dtype=bool))
    lit = throttle_from_action(a, 0.4, np.ones(8, dtype=bool))
    assert np.allclose(off, [0, 0, 0, 0, 0, 0.4, 0.4, 1.0])
    assert np.allclose(lit, [0, 0, 0.4, 0.4, 0.4, 0.4, 0.4, 1.0])
    thr = np.array([0.0, 0.02, 0.4, 0.7, 1.0])
    back = throttle_from_action(action_from_throttle(thr, 0.4), 0.4, np.zeros(5, dtype=bool))
    assert np.allclose(back, [0.0, 0.4, 0.4, 0.7, 1.0])


@pytest.mark.parametrize("algo", ["sac", "td3"])
def test_offpolicy_trains_and_loads(tmp_path, algo):
    pytest.importorskip("torch")
    from rocketsim.learn import load_policy
    from rocketsim.learn.offpolicy import train
    train("recovery", "terminal", str(tmp_path), algo, steps=256, num_envs=8, start_steps=64, batch=32,
          demos=64 if algo == "td3" else 0, bc_coef=1.0, eval_every=1e9, eval_episodes=2, threads=1,
          verbose=False)
    ag = load_policy(tmp_path / "last.pt")
    t = make("recovery", num_envs=3, seed=0, preset="terminal")
    obs, _ = t.reset(seed=0)
    a = ag.act(obs)
    assert a.shape == (3, t.act_dim) and np.all(np.abs(a) <= 1.0)


def test_deceleration_floor_of_an_engine_that_cannot_hover():
    """With decel_floor set, a booster whose minimum thrust will outweigh it by
    touchdown and that has no ignition left holds minimum thrust while the
    constant deceleration to the ground is below the floor (it would stop short
    and climb), and brakes as before above it or with an ignition left."""
    from dataclasses import replace
    task = make("recovery", num_envs=4, seed=2, preset="terminal")
    task.reset(seed=2)
    pilot = task.baseline()
    pilot.reset(np.ones(4, dtype=bool))
    for _ in range(5):
        task.step_command(lambda: pilot.command(task))
    g, d = pilot.ap.g, task.sim.diag
    d["mdot"] = np.full_like(d["mdot"], 1e6)            # touchdown mass: half the mass now
    ign = task.sim.ign_left.copy()
    grp = pilot.ap.p.landing_group
    amin, _ = g.thrust_bounds(grp)
    gz = -g.gravity_enu()[:, 2]
    assert (2.0 * amin > gz).all()                       # cannot hover at the touchdown mass
    target = np.zeros((4, 3))
    pe = np.zeros((4, 3))
    for h, vz, coast in ((300.0, -10.0, True), (100.0, -60.0, False)):
        ve = np.tile([0.0, 0.0, vz], (4, 1))
        h_rel = np.full(4, h)
        g.p = replace(pilot.ap.p, decel_floor=None, lateral_inversion=False)
        a0 = g.terminal_command(pe, ve, target, np.zeros(4), h_rel, grp)[:, 2]
        g.p = replace(pilot.ap.p, decel_floor=0.25, lateral_inversion=False)
        assert (ign > 0).any(1).all()
        assert np.allclose(g.terminal_command(pe, ve, target, np.zeros(4), h_rel, grp)[:, 2], a0)
        task.sim.ign_left[:] = 0                         # no relight left
        a1 = g.terminal_command(pe, ve, target, np.zeros(4), h_rel, grp)[:, 2]
        task.sim.ign_left[:] = ign
        if coast:
            assert np.allclose(a1, amin) and not np.allclose(a0, a1)
        else:
            assert np.allclose(a1, a0)


def test_minimum_energy_lateral_inputs():
    """The lateral law's minimum-energy inputs (control/landing.py): they bring
    x' = v, v' = -k v + b u from rest to the demanded end state when integrated
    interval by interval; with k = 0 and b constant the first input tends to the
    E-guidance acceleration 6 dx / T^2 (from rest); and an effectiveness that
    vanishes after the first third moves the effort to the start."""
    from rocketsim.control.landing import min_energy_inputs
    rng = np.random.default_rng(3)
    N, n = 5, 24
    T = rng.uniform(8.0, 40.0, N)
    dt = T / n
    k = rng.uniform(0.0, 0.2, (N, n))
    b = rng.uniform(-20.0, 15.0, (N, n))
    rx, rv = rng.uniform(-300.0, 300.0, N), rng.uniform(-10.0, 10.0, N)
    u = min_energy_inputs(k, b, dt, rx, rv)
    x, v = np.zeros(N), np.zeros(N)
    for j in range(n):
        kd = k[:, j] * dt
        e = np.exp(-kd)
        f1 = np.where(kd > 1e-9, (1 - e) / np.maximum(k[:, j], 1e-12), dt)
        f2 = np.where(kd > 1e-9, (dt - f1) / np.maximum(k[:, j], 1e-12), 0.5 * dt ** 2)
        x, v = x + f1 * v + f2 * b[:, j] * u[:, j], e * v + f1 * b[:, j] * u[:, j]
    assert np.allclose(x, rx, atol=1e-6 * np.abs(rx).max()) and np.allclose(v, rv, atol=1e-6)
    # Double integrator: the first input converges on 6 dx / T^2 with the intervals.
    for n_, tol in ((24, 0.06), (400, 0.004)):
        u0 = min_energy_inputs(np.zeros((N, n_)), np.ones((N, n_)), T / n_, rx, np.zeros(N))[:, 0]
        assert np.allclose(u0, 6.0 * rx / T ** 2, rtol=tol)
    # No effectiveness after the first third: the effort moves to the start.
    dead = np.ones((N, n))
    dead[:, n // 3:] = 0.0
    u_flat = min_energy_inputs(np.zeros((N, n)), np.ones((N, n)), dt, rx, np.zeros(N))[:, 0]
    u_dead = min_energy_inputs(np.zeros((N, n)), dead, dt, rx, np.zeros(N))[:, 0]
    assert np.all(np.abs(u_dead) > 3.0 * np.abs(u_flat))


def test_lateral_law_on_the_predicted_effectiveness():
    """lateral_ltv: high up in a crosswind the zero-tilt motion drifts downwind
    (the end point to make up leans upwind) and the tilt acts against the thrust
    (the air dominates); low, slow, in still air and under a constant tilt
    envelope the law is E-guidance."""
    from dataclasses import replace
    task = make("recovery", num_envs=4, seed=2, preset="windy")
    task.reset(seed=2)
    pilot = task.baseline()
    pilot.reset(np.ones(4, dtype=bool))
    for _ in range(20):
        task.step_command(lambda: pilot.command(task))
    g, sim = pilot.ap.g, task.sim
    grp = pilot.ap.p.landing_group
    pe, ve, _ = sim.local_state()
    target = pilot.ap.target.copy()
    h_rel = pe[:, 2] - target[:, 2]
    assert (sim.diag["q"] > 1e4).all() and (h_rel > 2000).all()
    g.p = replace(pilot.ap.p, lateral_ltv=True)
    sim.wind_scale[:] = 1.0                            # the preset's full crosswind
    hh, vz = np.maximum(h_rel, 0.3), ve[:, 2]
    gz = -g.gravity_enu()[:, 2]
    dec = (vz * vz - 1.0) / (2.0 * hh)
    T = 2.0 * hh / (-vz + 1.0)
    a_ltv = g.ltv_lateral(pe, ve, target, T, hh, vz, dec, gz + dec, 1.0)
    assert np.isfinite(a_ltv).all()
    wind = g.ltv_dbg["wind"][:, 0]
    # The zero-tilt drift goes downwind: target minus free end point leans upwind.
    up = -wind / np.linalg.norm(wind, axis=1)[:, None]
    rx_still = target[:, :2] - pe[:, :2] - ve[:, :2] * T[:, None]
    assert np.all(np.einsum("ni,ni->n", g.ltv_dbg["rx"] - rx_still, up) > 0)
    # Strong air: the effectiveness has the opposite sign to the thrust's at first.
    assert np.all(g.ltv_dbg["b_par"][:, 0] < 0)
    # Low and slow, the air negligible, the same tilt allowed throughout: E-guidance.
    pe2 = pe.copy()
    pe2[:, 2] = target[:, 2] + 30.0
    ve2 = ve.copy()
    ve2[:, 2] = -5.0
    sim.wind_scale[:] = 0.0                            # still air
    g.p = replace(g.p, max_tilt_deg=2.0)               # envelope 2 deg at every height
    hh2 = np.full(4, 30.0)
    dec2 = (25.0 - 1.0) / 60.0
    T2 = 2.0 * 30.0 / 6.0
    a2 = g.ltv_lateral(pe2, ve2, target, np.full(4, T2), hh2, np.full(4, -5.0), np.full(4, dec2), gz + dec2, 1.0)
    dx = target[:, :2] - pe2[:, :2] - ve2[:, :2] * T2
    a_e = 6.0 * dx / T2 ** 2 + 2.0 * ve2[:, :2] / T2
    assert np.all(np.linalg.norm(a2 - a_e, axis=1) < 0.15 * np.linalg.norm(a_e, axis=1) + 0.05)


def test_curved_braking_frame():
    """The spherical braking frame: a lander uprange of the site, flying level along
    its own horizon, sits at its height over the sphere and its arc distance, with
    level velocity and gravity straight down; turning back is the inverse."""
    from rocketsim.control.planetary import DescentAutopilot
    task = make("landing", num_envs=2, seed=0, preset="moon_braking")
    task.reset(seed=0)
    ap = DescentAutopilot(task.sim)
    Rs = float(np.linalg.norm(task.world.site_F))
    h, th, vh, g = 15e3, 0.2, 1600.0, 1.62
    u = np.array([-np.sin(th), 0.0, np.cos(th)])                     # the lander's vertical, site axes
    east = np.array([np.cos(th), 0.0, np.sin(th)])
    pe = np.array([(Rs + h) * u - [0, 0, Rs], [0.0, 0.0, h]])
    ve = np.array([vh * east, [vh, 0.0, 0.0]])
    gv = np.array([-g * u, [0.0, 0.0, -g]])
    pc, vc, gc, vhn, rn, back = ap._curvilinear(pe, ve, gv)
    assert np.allclose(pc[0], [-Rs * th, 0.0, h], atol=1e-3)
    assert np.allclose(pc[1], [0.0, 0.0, h], atol=1e-6)
    assert np.allclose(vc[:, 0], vh * Rs / (Rs + h)) and np.allclose(vc[:, 1:], 0.0, atol=1e-9)
    assert np.allclose(gc, [[0, 0, -g]] * 2, atol=1e-9) and np.allclose(vhn, vh)
    a = np.array([[1.0, 0.3, 0.5], [0.2, -0.1, 1.0]])
    up = back(a)
    k = (Rs + h) / Rs                                                # arc rate to speed
    assert np.allclose([up[0] @ u, up[0] @ east, up[0, 1]], [0.5, k, 0.3 * k])
    assert np.allclose(up[1], [0.2 * k, -0.1 * k, 1.0])
    # Hovering (no horizontal speed) the time-to-go search is flat E-guidance.
    from rocketsim.control.landing import eguidance, select_tgo
    r, v = np.array([[-3000.0, 0, 2500]]), np.array([[60.0, 0, -30]])
    r_f, v_f = np.array([[0.0, 0, 100]]), np.array([[0.0, 0, -3]])
    gg, amin, amax = np.array([[0.0, 0, -g]]), np.array([0.8]), np.array([4.0])
    T1, a1 = DescentAutopilot._brake_tgo(r, v, r_f, v_f, gg, np.zeros(1), np.array([1.75e6]), amin, amax)
    T2, _ = select_tgo(r, v, r_f, v_f, gg, amin, amax, T_lo=5.0, T_hi=1200.0, K=128, margin=0.9, min_margin=1.02)
    a2, _ = eguidance(r, v, r_f, v_f, T2)
    assert np.allclose(T1, T2) and np.allclose(a1, a2 - gg, atol=1e-9)


def test_entry_state_on_the_sphere():
    """An entry state (speed, path angle, heading) far uprange is set in the local
    frame there: its height over the site's sphere and its flight-path angle."""
    task = make("landing", num_envs=4, seed=0, preset="mars_edl")
    task.reset(seed=0)
    sim, w = task.sim, task.world
    rn = np.linalg.norm(sim.r, axis=1)
    h = rn - w.body.radius - w.site.altitude
    v_rel = sim.v - w.corotation(sim.r)
    gam = np.degrees(np.arcsin(np.einsum("ni,ni->n", sim.r / rn[:, None], v_rel) / np.linalg.norm(v_rel, axis=1)))
    assert np.all(np.abs(h - 125e3) < 600.0)
    assert np.all((gam > -12.3) & (gam < -11.7))
    assert np.all(sim.prop[:, task.prop_el] > 60)                  # in the lander's tank, not the heat shield's


def test_aimed_burn_targets_the_arc():
    """Velocity-to-be-gained guidance: armed on the arc an impulse would give, the
    burn's remaining delta-v is that impulse."""
    from rocketsim.control.orbital import BurnExecutor
    from rocketsim.orbits import kepler
    task = make("landing", num_envs=2, seed=0, preset="moon_braking")
    task.reset(seed=0)
    sim = task.sim
    mu = task.world.body.mu
    r0 = 1.837e6
    sim.r[:] = [[r0, 0, 0], [0, r0, 0]]
    sim.v[:] = [[0, np.sqrt(mu / r0), 0], [-np.sqrt(mu / r0), 0, 0]]
    dv = np.array([[3.0, 40.0, -5.0], [0.0, -25.0, 10.0]])
    T = 3600.0
    r_aim, _ = kepler.propagate(sim.r, sim.v + dv, np.full(2, T), mu)
    b = BurnExecutor(sim)
    b.start(np.ones(2, dtype=bool), dv, aim=(r_aim, sim.t + T, mu))
    assert np.allclose(b.dv_rem, dv, atol=1e-3)


def test_mars_window_departure():
    """The earth_mars preset's window: C3 ~9 km^2/s^2 on 30 October 2026."""
    from rocketsim.celestial.ephemeris import t_from_date
    task = make("mission", num_envs=1, seed=0, preset="earth_mars")
    vi = task._v_inf_departure(t_from_date("2026-10-30T00:00:00"))
    assert 8.5 < float(np.sum(vi ** 2)) / 1e6 < 9.8


def test_velocity_for_an_outgoing_asymptote():
    """The hyperbola through r that leaves along V: a hyperbolic state's own
    asymptote gives back its velocity, at any point of its outbound leg."""
    from rocketsim.control.orbital import asymptote, v_for_asymptote
    mu = 3.986e14
    r = np.array([[6.578e6, 0, 0], [6.578e6, 0, 0], [0, 7.0e6, 1.0e6]])
    v = np.array([[0, 11.42e3, 0], [0, 10.0e3, 6.0e3], [-11.5e3, 0.5e3, 0.2e3]])
    V = asymptote(r, v, mu)
    assert np.allclose(np.linalg.norm(V, axis=1) ** 2, np.sum(v * v, 1) - 2 * mu / np.linalg.norm(r, axis=1))
    assert np.allclose(v_for_asymptote(r, V, mu), v, atol=1e-6)


def test_velocity_for_energy_plane_and_apse():
    """From a point of the conic the apse-line law gives back the velocity; from a
    point off it, an orbit of the same energy, plane and apse direction."""
    from rocketsim.control.orbital import v_for_apse
    mu = 3.986e14
    r = np.array([[6.578e6, 0, 0], [0, 7.0e6, 1.0e6]])
    v = np.array([[0, 10.9e3, 0.5e3], [-11.5e3, 0.5e3, 0.2e3]])
    h = np.cross(r, v)
    e = np.cross(v, h) / mu - r / np.linalg.norm(r, axis=1, keepdims=True)
    assert np.allclose(v_for_apse(r, h, e, mu), v, atol=1e-6)
    r2 = r * 1.004 + np.array([0, 2e4, 0])
    v2 = v_for_apse(r2, h, e, mu)
    eps = lambda rr, vv: 0.5 * np.sum(vv * vv, 1) - mu / np.linalg.norm(rr, axis=1)
    assert np.allclose(eps(r2, v2), eps(r, v), rtol=1e-9)
    h2 = np.cross(r2, v2)
    e2 = np.cross(v2, h2) / mu - r2 / np.linalg.norm(r2, axis=1, keepdims=True)
    cosang = np.sum(e2 * e, 1) / np.linalg.norm(e2, axis=1) / np.linalg.norm(e, axis=1)
    assert np.all(cosang > 0.9999)


def test_venus_touchdown_takes_short_steps():
    """Near the ground the Venus preset steps at 5 ms (dt_ground): its stiff landing
    ring rings at ~40 rad/s, and at the descent's 50 ms the touchdown went unstable.
    Dropped at 7.4 m/s from 80 m over the terrain, the probe settles upright."""
    from rocketsim.sim.placement import at_local
    from rocketsim.sim.simulator import Command
    task = make("landing", num_envs=1, seed=1, preset="venus", autoreset=False)
    task.reset(seed=1)
    sim = task.sim
    e0, n0 = -398300.0, 4548.0
    hz = float(task.world.site.terrain.height(np.array([e0]), np.array([n0]), sim.tile)[0][0])
    Rs = float(np.linalg.norm(task.world.site_F))
    th, b = np.hypot(e0, n0) / Rs, np.array([e0, n0]) / np.hypot(e0, n0)
    u = np.array([np.sin(th) * b[0], np.sin(th) * b[1], np.cos(th)])
    pos = (Rs + hz + 80.0) * u - np.array([0.0, 0.0, Rs])
    at_local(sim, pos[None], (-7.4 * u)[None], u[None], mask=np.ones(1, bool), t=0.0, tile=sim.tile.copy())
    sim.cfg[:], sim.legs[:], sim.chute_state[:] = 1, 1.0, 3
    sim._mass_dirty = True
    task.t0[:] = sim.t - 4000.0                      # (past the schedule's switch to 50 ms)
    dts = set()
    while sim.t[0] < 20.0 and not task.done[0]:
        task.step_command(lambda: Command.zeros(1))
        dts.add(round(sim.dt, 4))
    assert 0.005 in dts and 0.05 in dts
    assert task.OUTCOMES[task.outcome[0]] == "success"
    assert task.max_leg[0] < 60e3 and 6.0 < task.touch_speed[0] < 8.5


def test_ignition_coast_waits_while_the_coast_brakes_harder():
    """Falling fast through dense air the unlit booster's drag brakes harder than its landing burn: the default
    rule lights as soon as it is short on the burn alone (here at ~15 km), ignition_coast keeps coasting while that
    shortfall shrinks and lights low, as Falcon 9 does (scripts/descent_check.py: Iridium NEXT 8 lit at 4.2 km)."""
    start = {"mode": "local", "pos_e": [0.0, 0.0], "pos_n": [0.0, 0.0], "alt": [16000.0, 16000.0],
             "vel_e": [0.0, 0.0], "vel_n": [0.0, 0.0], "vel_u": [-650.0, -650.0], "propellant": [9000, 9000],
             "attitude_jitter_deg": 0.0}
    lit_at = {}
    for flag in (False, True):
        cfg = {"start": start, "dispersions": {"thrust": 0.0, "isp": 0.0, "aero": 0.0}, "max_time": 200.0,
               "baseline": {"ignition_coast": flag}}
        t = make("recovery", num_envs=1, seed=3, preset="landing_burn", config=cfg)
        t.autoreset = False
        t.reset(seed=3)
        p = t.baseline()
        p.reset(np.ones(1, dtype=bool))
        while not bool(t.done[0]):
            t.step_command(lambda: p.command(t))
            if flag not in lit_at and t.sim.throttle[0].max() > 0.01:
                lit_at[flag] = float(t.sim.diag["altitude"][0])
        assert flag in lit_at
    assert lit_at[False] > 12000.0
    assert lit_at[True] < 8000.0


def test_descent_matches_iridium_next_8():
    """The Falcon-9-class booster's coast after the entry burn against Iridium NEXT 8's telemetry
    (docs/data/falcon9_descents.json, SpaceXtract): from T+360 s, engines off, the speed from 20 to 5 km stays within
    3 % rms of the flight's for its fitted residual propellant (10.4 t, seven flights)."""
    import importlib.util
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location("descent_check", root / "scripts" / "descent_check.py")
    dc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(dc)
    t, v, h, vz = dc.telemetry(f"{root / 'docs' / 'data' / 'falcon9_descents.json'}::Iridium NEXT 8")
    h0, v0, vz0 = dc.state_at(t, v, h, vz, 360.0)
    m = (t >= 360.0) & (t <= 404.0)
    vh = np.sqrt(np.maximum(v[m] ** 2 - vz[m] ** 2, 0.0))
    r = dc.fly(h0, v0, vz0, 10400.0, float(np.trapezoid(vh, t[m])), float(h[np.searchsorted(t, 404.0)]))
    md = t >= 360.0
    err = [dc.at_alt(r["alt"], r["speed"], km) / dc.at_alt(h[md], v[md], km) - 1.0 for km in (20.0, 15.0, 12.5, 10.0, 8.0, 6.0, 5.0)]
    assert np.sqrt(np.mean(np.square(err))) < 0.03
