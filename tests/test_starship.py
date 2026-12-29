# SPDX-License-Identifier: BSD-3-Clause
"""Starship-class additions: the vehicle, hot staging, the tower catch, the
belly-flop start, the return's go/no-go and the engine-out draw by group."""
import numpy as np
import pytest

from rocketsim.control.ascent import AscentAutopilot, AscentParams
from rocketsim.control.landing import RecoveryAutopilot
from rocketsim.mathx import quat_rotate
from rocketsim.sim.placement import at_local
from rocketsim.sim.simulator import HOT_STAGE_CAPTURE, Command, RocketSim
from rocketsim.tasks import make
from rocketsim.tasks.base import deep_update
from rocketsim.tasks.common import make_world, vehicle
from rocketsim.vehicle.report import performance_report

LOCAL = {"start": {"mode": "local", "pos_e": [-50, 50], "pos_n": [-50, 50], "alt": [2000, 2500],
                   "vel_e": [-5, 5], "vel_n": [-5, 5], "vel_u": [-150, -120], "propellant": [60000, 80000]}}


def test_starship_vehicle():
    vm = vehicle("nezha_starship")
    e = vm.engines
    assert (e.element == 0).sum() == 33 and (e.element == 1).sum() == 6
    assert e.gimbaled[e.element == 0].sum() == 13          # 3 + 10 gimbaled, 20 fixed
    assert vm.group_names_global == ["all", "inner", "center", "two"]
    rep = performance_report(vm)
    assert 1.35 < rep["liftoff_twr"] < 1.55
    # The payload sits in the ship's bay, not on top of the stack.
    ship = vm.spec.stage("ship")
    assert ship.s0 < vm.pay_s.min() and vm.pay_s.max() < ship.s0 + ship.length
    assert np.allclose(vm.pay_eject, [0.0, 0.5, 0.0])


def _vacuum_stack(N=1):
    vm = vehicle("nezha_starship")
    w = make_world({"body": "earth", "site": {"name": "s", "lat_deg": 26.0, "lon_deg": -97.0}})
    sim = RocketSim(vm, w, N, dt=0.02, seed=0)
    at_local(sim, [0, 0, 300e3], [0, 0, 0], [0, 0, 1.0])
    return sim


def test_hot_staging_pushes_on_the_dome():
    """The upper stage's engines light while attached; the stack feels only the part
    of their thrust the booster's dome does not catch."""
    sim = _vacuum_stack()
    e = sim.vm.engines
    cmd = Command.zeros(1)
    cmd.hot_stage = np.ones(1)
    for _ in range(100):
        sim.step(cmd)
    ship = e.element == 1
    assert sim.lit[0, ship].all() and not sim.lit[0, ~ship].any() and sim.cfg[0] == 0
    gross = (sim.throttle[0, ship] * e.thrust_vac[ship]).sum()
    assert sim.diag["F_thrust"][0, 0] == pytest.approx((1.0 - HOT_STAGE_CAPTURE) * gross, rel=1e-3)


def test_hot_staging_separation_has_no_pushers_and_kicks_the_booster():
    sim = _vacuum_stack()
    cmd = Command.zeros(1)
    cmd.hot_stage = np.ones(1)
    for _ in range(100):
        sim.step(cmd)
    v0 = sim.v.copy()
    cmd.separate = np.ones(1, dtype=bool)
    sim.step(cmd)
    rel = sim.releases[-1]
    assert rel.kind == "stage" and rel.extra["plume_dv"] > 1.0
    axis = quat_rotate(sim.q, np.array([[1.0, 0.0, 0.0]]))[0]
    # The booster falls behind by the plume's push; the ship got no pusher kick.
    assert np.dot(sim.v[0] - rel.v, axis) == pytest.approx(rel.extra["plume_dv"], rel=0.05)
    assert np.dot(sim.v[0] - v0[0], axis) < 1.0
    # The push is a momentum: a booster half as heavy (no other force on it) loses twice the speed.
    on_low = sim.vm.engines.element == 0
    dv1 = sim._plume_kick(0, 1.4e7, 1.7e6, 6.0e5, on_low & False)
    dv2 = sim._plume_kick(0, 1.4e7, 1.7e6, 3.0e5, on_low & False)
    assert 1.5 < dv2 / dv1 < 2.0


def test_southbound_azimuth():
    class _S:
        world = type("W", (), {"omega": 7.29e-5})()
    ap = AscentAutopilot.__new__(AscentAutopilot)
    ap.sim, ap.R, ap.v_target = _S(), 6.371e6, 7750.0
    ap.p = AscentParams(inclination_deg=30.5)
    north = ap.launch_azimuth(np.radians(26.0))
    ap.p = AscentParams(inclination_deg=30.5, southbound=True)
    south = ap.launch_azimuth(np.radians(26.0))
    assert north < np.pi / 2 < south


def _catch_task(**cfg):
    t = make("recovery", num_envs=1, seed=0, preset="starship_catch", config={**LOCAL, **cfg})
    t.autoreset = False
    t.reset(seed=0)
    return t


def _place_catch_points(t, east, north, dz, vz):
    """Put the booster upright with its catch points at (east, north, arm_height + dz)."""
    sim = t.sim
    cm_s = sim.diag["cm"][0, 0]
    z = t.catch["arm_height"] + dz - (t.catch_s - cm_s)
    at_local(sim, [east, north, z], [0, 0, vz], [0, 0, 1.0], prop=sim.prop.copy())
    sim.step(Command.zeros(1))


@pytest.mark.parametrize("east,north,dz,vz,outcome", [
    (1.0, 0.5, 0.0, -1.0, "success"),       # in the arms' reach, slow, upright
    (6.0, 0.0, -0.7, -1.0, "off_target"),   # passed below the arms out of reach
    (0.0, 8.0, 5.0, -1.0, "crash"),         # catch points inside the tower
])
def test_catch_outcomes(east, north, dz, vz, outcome):
    t = _catch_task()
    _place_catch_points(t, east, north, dz, vz)
    r, term, trunc, oc = t._evaluate()
    assert t.OUTCOMES[oc[0]] == outcome and term[0]


def test_ship_starts_belly_first_without_its_payload():
    t = make("recovery", num_envs=4, seed=0, preset="ship_catch")
    t.reset(seed=0)
    pe, ve, Renu = t.sim.local_state()
    assert np.all(np.abs(Renu[:, 2, 0]) < 0.15)        # nose level
    assert np.all(Renu[:, 2, 1] > 0.95)                # body +y up: flaps level
    assert np.all(t.sim.pay_on == 0.0)


def test_go_no_go_diverts_on_low_propellant():
    t = _catch_task()
    pilot = t.baseline()
    pilot.reset(np.ones(1, dtype=bool))
    ap, sim = pilot.ap, t.sim
    at_local(sim, [0, 0, 30e3], [0, 0, -600.0], [0, 0, -1.0], prop=np.array([[180e3]]))
    sim.step(Command.zeros(1))
    ap.phase[:] = RecoveryAutopilot.AERO
    ap.iip[:] = 0.0
    ap._go_no_go()
    assert ap.go[0] == 1 and np.allclose(ap.target[0, :2], 0.0)
    pilot.reset(np.ones(1, dtype=bool))
    sim.prop[:, 0] = 2e3
    ap.phase[:] = RecoveryAutopilot.AERO
    ap._go_no_go()
    assert ap.go[0] == -1 and np.allclose(ap.target[0, :2], t.catch["divert"][:2])
    assert ap.g.catch_h[0] == 0.0


def test_engine_out_by_group_and_ring():
    t = _catch_task(dispersions={"engine_out": {"prob": 1.0, "t": [0.0, 0.0], "group": "inner",
                                                "count": 3, "min_radius": 2.0}})
    e = t.sim.vm.engines
    failed = np.isfinite(t.sim.fail_t[0])
    assert failed.sum() == 3
    assert np.all(e.groups[failed, 1]) and np.all(np.linalg.norm(e.pos[failed, 1:], axis=1) > 2.0)


def _ship_hovering(throttle0=0.5):
    vm = vehicle("nezha_starship", ["ship"])
    w = make_world({"body": "earth", "site": {"name": "s", "lat_deg": 26.0, "lon_deg": -97.0}})
    sim = RocketSim(vm, w, 1, dt=0.02, seed=0)
    at_local(sim, [0, 0, 300.0], [0, 0, 0], [0, 0, 1.0], pay_on=np.zeros(vm.n_pay))
    sim.throttle[:, 0] = throttle0            # one sea-level engine, 1 m off the axis
    sim.lit[:, 0] = True
    sim._diagnose()
    return sim


def test_single_off_axis_engine_gets_no_roll_command():
    """A lone off-axis engine's roll channel mixes its pitch and yaw tilts: without it the
    allocation meets a pitch demand with the two real gimbal axes and no clipping."""
    from rocketsim.control.attitude import AttitudeController, effectiveness
    sim = _ship_hovering()
    Bg, _, _ = effectiveness(sim)
    tau = np.array([[0.0, 2.0e6, 0.0]])
    gim, _, _ = AttitudeController(single_engine_roll=False, use_fins=False, use_rcs=False).allocate(sim, tau)
    assert gim[0, 2] == 0.0 and np.all(np.abs(gim) < 1.0)
    got = np.einsum("ij,j->i", Bg[0], gim[0])
    assert got[1] == pytest.approx(2.0e6, rel=0.02) and abs(got[2]) < 0.02 * 2.0e6


def test_lateral_observer_predicts_the_thrust_along_the_gimbals_line():
    """The landing burn's lateral observer predicts the thrust along its measured line, not
    the body axis: a lone engine off the axis, gimballed, pushes sideways with the body
    upright, and taken for a disturbance that push was taken off the demand twice (ship_catch
    in still air: 0/16, every ship 6-9 m off the arms)."""
    from rocketsim.control.landing import LandingGuidance, LandingParams
    sim = _ship_hovering()
    sim.gimbal[:, 0] = 1.0
    sim._diagnose()
    g = LandingGuidance(sim, LandingParams(lateral_inversion=True, lateral_observer_tau=2.0))
    pe, ve, _ = sim.local_state()
    g.terminal_command(pe, ve, np.zeros((1, 3)), 0.0, 300.0, 0)
    ft = np.einsum("nij,nj->ni", sim.world.enu_matrix_inertial(sim.t), quat_rotate(sim.q, sim.diag["F_thrust"]))
    side = ft[0, :2] / sim.diag["mass"][0]
    assert np.linalg.norm(side) > 0.1
    pred = g._obs_pred[0]
    assert pred @ side / (np.linalg.norm(pred) * np.linalg.norm(side)) > 0.99
    assert np.linalg.norm(pred) > 0.5 * np.linalg.norm(side)


def test_starship_catch_presets_fly_the_lateral_observer():
    from rocketsim.tasks.recovery import RecoveryTask
    for name in ("starship_catch", "starship_catch_f15", "ship_catch", "ship_catch_3flip", "ship_entry",
                 "ship_entry_f15", "ship_entry_shallow"):
        assert RecoveryTask.PRESETS[name]["baseline"]["lateral_observer_tau"] == 2.0


def test_braking_curve_caps_the_rate_set_point():
    """With alpha_brake the rate set point is never above sqrt(2 alpha angle): a slew that
    starts far away can still stop on the target."""
    from rocketsim.control.attitude import AttitudeController
    sim = _ship_hovering()
    up = sim.world.enu_matrix_inertial(sim.t)[:, 2]
    east = sim.world.enu_matrix_inertial(sim.t)[:, 0]
    for ang in (0.05, 0.3, 1.2):
        d_des = np.cos(ang) * up + np.sin(ang) * east
        ctrl = AttitudeController(k_att=1.5, k_rate=1e-9, max_rate=10.0, alpha_brake=0.15)
        tau = ctrl.torque_demand(sim, d_des)                 # k_rate ~ 0: tau ~ I (w_des k_rate) ...
        I = sim.diag["inertia"][0]
        w_des = np.linalg.solve(I, tau[0]) / 1e-9
        assert np.linalg.norm(w_des) <= np.sqrt(2.0 * 0.15 * ang) + 1e-6
        assert np.linalg.norm(w_des) <= 1.5 * ang + 1e-6


def test_detour_goes_round_the_tower_and_releases_past_its_face():
    """The landing burn's aim with the tower between the vehicle and the arms: a point of the
    detour circle on the side the vehicle moves to; the target itself once the line is clear
    or the vehicle is past the tower's face on the arms' side."""
    from types import SimpleNamespace
    from rocketsim.control.landing import LandingGuidance, LandingParams
    p = LandingParams(keep_out=(0.0, 17.0, 15.6, 220.0), keep_out_detour=18.0, keep_out_clear=11.5)
    g = LandingGuidance(SimpleNamespace(N=4), p)
    pe = np.array([[0.0, 60.0, 300.0],         # dead behind the tower, drifting east
                   [-20.0, 30.0, 200.0],       # beside it, the line to the arms cuts its corner
                   [40.0, -5.0, 200.0],        # from the open side: the line is clear
                   [-8.0, 4.0, 60.0]])         # past the face (y < 17 - 11.5): released
    ve = np.array([[1.0, -5.0, -30.0], [2.0, -4.0, -20.0], [-5.0, 0.0, -20.0], [1.0, -1.0, -2.0]])
    tgt = np.zeros((4, 3))
    aim = g.detour_target(pe, ve, tgt)
    r = np.linalg.norm(aim[:2, :2] - [0.0, 17.0], axis=1)
    assert np.allclose(r, 18.0)
    assert aim[0, 0] > 0.0 and aim[1, 0] < 0.0
    assert np.allclose(aim[2:], 0.0)
    assert np.allclose(LandingGuidance(SimpleNamespace(N=4), LandingParams(keep_out=(0.0, 17.0, 15.6)))
                       .detour_target(pe, ve, tgt), 0.0)


def test_pilot_reset_clears_the_landing_burn_handovers():
    """A new episode starts its landing burn on the main group: the latched hand-overs to
    the terminal and final groups are cleared on reset (with auto-reset they carried over)."""
    t = make("recovery", num_envs=2, seed=0, preset="starship_catch")
    p = t.baseline()
    ap = p.ap
    ap.switched = np.ones(2, dtype=bool)
    ap.final_sw = np.ones(2, dtype=bool)
    p.reset(np.array([True, False]))
    assert not ap.switched[0] and ap.switched[1]
    assert not ap.final_sw[0] and ap.final_sw[1]


def test_three_engine_flip_preset_hands_the_flip_to_the_landing_burn():
    """ship_catch_3flip flips on the landing group itself and goes straight on into the
    landing burn (held in the flip stage, three engines at minimum thrust lift the ship)."""
    t = make("recovery", num_envs=1, seed=0, preset="ship_catch_3flip")
    p = t.baseline().ap.p
    names = t.vm.group_names_global
    assert p.flip_ends_in_burn and p.landing_flip_group == names.index("inner")
    assert p.terminal_switch_height == 300.0 and p.belly_flip_offset == 250.0


def test_ship_go_no_go_on_the_wind_alone():
    """ship_catch calls the catch off above 8 m/s of steady surface wind (the sounding)
    and glides to the divert point; below it, it goes (no impact-point or propellant test)."""
    wind = {"world": {"wind": {"surface_speed": 10.0, "peak_speed": 25.0, "jet_altitude": 3000.0,
                               "jet_width": 3000.0, "gust_sigma": 0.0}}}
    t = make("recovery", num_envs=2, seed=0, preset="ship_catch", config=wind)
    t.autoreset = False
    t.reset(seed=0)
    t.sim.wind_scale[:] = [1.0, 0.5]                     # 10 and 5 m/s at the surface
    pilot = t.baseline()
    p = pilot.ap.p
    assert p.abort_wind == 8.0 and p.abort_iip_error is None and p.abort_prop_margin is None
    t.step_command(lambda: pilot.command(t))
    flying = [pilot.aps[m] for m in pilot.mode]          # (both above 2 m/s: the three-engine flip)
    assert [ap.go[i] for i, ap in enumerate(flying)] == [-1, 1]
    assert np.allclose(flying[0].target[0, :2], p.divert_target)
    assert make("recovery", num_envs=1, seed=0, preset="starship_catch").baseline().ap.p.abort_wind == 9.0


def test_ship_flips_on_three_engines_in_a_crosswind():
    """ship_catch chooses its flip per episode from the sounding: above 1 m/s of steady
    surface wind the second autopilot (three-engine flip) flies it."""
    wind = {"world": {"wind": {"surface_speed": 10.0, "peak_speed": 25.0, "jet_altitude": 3000.0,
                               "jet_width": 3000.0, "gust_sigma": 0.0}}}
    t = make("recovery", num_envs=2, seed=0, preset="ship_catch", config=wind)
    t.autoreset = False
    t.reset(seed=0)
    t.sim.wind_scale[:] = [0.05, 0.5]                    # 0.5 and 5 m/s at the surface
    pilot = t.baseline()
    assert len(pilot.aps) == 2 and pilot.aps[1].p.flip_ends_in_burn and not pilot.aps[0].p.flip_ends_in_burn
    t.step_command(lambda: pilot.command(t))
    assert list(pilot.mode) == [0, 1]
    assert len(make("recovery", num_envs=1, seed=0, preset="ship_catch_3flip").baseline().aps) == 1


def test_called_off_ship_glides_downwind_but_never_back_over_the_land():
    """divert_downwind: the divert point keeps divert_target's distance, turned downwind,
    with the part of the wind against divert_target's direction left out."""
    wind = {"world": {"wind": {"surface_speed": 10.0, "peak_speed": 25.0, "jet_altitude": 3000.0,
                               "jet_width": 3000.0, "gust_sigma": 0.0}}}
    t = make("recovery", num_envs=2, seed=0, preset="ship_catch", config=wind)
    t.autoreset = False
    t.reset(seed=0)
    t.sim.wind_scale[:] = 1.0                            # 10 m/s: called off
    t.sim.wind_dir[:] = np.radians([45.0, 300.0])        # air moving north-east / west-north-west
    pilot = t.baseline()
    t.step_command(lambda: pilot.command(t))
    for i, ap in enumerate(pilot.aps[m] for m in pilot.mode):
        assert ap.go[i] == -1
    tgt = np.array([pilot.aps[pilot.mode[i]].target[i, :2] for i in range(2)])
    assert np.allclose(np.linalg.norm(tgt, axis=1), 2000.0)
    assert tgt[0, 0] > 0 and tgt[0, 1] > 0                # downwind, offshore
    assert abs(tgt[1, 0]) < 1.0 and tgt[1, 1] > 0         # wind ashore: along the coast, downwind side


def test_catch_records_a_crash_into_the_tower():
    """A catch's crash into the tower is flagged in the episode record (tower_hit); a crash
    on the ground away from the tower is not."""
    from rocketsim.sim.placement import at_local
    for east, into in ((0.0, True), (300.0, False)):
        t = make("recovery", num_envs=1, seed=0, preset="ship_catch")
        t.autoreset = False
        t.reset(seed=0)
        te, tn, half, top = t.catch["tower"]
        z = 60.0 if into else 2.0
        at_local(t.sim, [te + east, tn, z], [0.0, 0.0, -5.0], [0.0, 0.0, 1.0], prop=t.sim.prop.copy())
        pilot = t.baseline()
        for _ in range(50):
            _, _, term, _, info = t.step_command(lambda: pilot.command(t))
            if term.any():
                break
        ep = info["episode"]
        assert ep["outcome_name"][0] == "crash"
        assert bool(ep["tower_hit"][0]) == into


def test_ship_entry_starts_at_the_entry_interface_and_glides_without_engines():
    """ship_entry: 120 km up, ~5300 km out, 7.3 km/s ground speed, 1.2 deg down, belly first at
    60 deg; the lifting entry neither flips nor lights the engines far from the site (whose
    tangent plane puts the ship "below" it), and flies an angle of attack in its range."""
    t = make("recovery", num_envs=2, seed=0, preset="ship_entry")
    t.autoreset = False
    t.reset(seed=0)
    sim = t.sim
    w = sim.world
    r, v = sim.r, sim.v
    vrel = v - w.corotation(r)
    up = r / np.linalg.norm(r, axis=1)[:, None]
    assert np.allclose(np.linalg.norm(r, axis=1) - w.R, 120e3, atol=1.0)
    assert np.all(np.abs(np.linalg.norm(vrel, axis=1) - 7300.0) < 40.0)
    fpa = np.degrees(np.arcsin(np.einsum("ni,ni->n", vrel, up) / np.linalg.norm(vrel, axis=1)))
    assert np.all((fpa > -1.3) & (fpa < -1.1))
    pilot = t.baseline()
    ap = pilot.ap
    assert ap.p.entry_glide and ap.att_entry is not None
    for _ in range(60):
        cmd = pilot.command(t)
        t.step_command(lambda c=cmd: c)
    assert not sim.lit.any() and np.all(ap.phase == ap.AERO)
    lo, hi = np.radians(ap.p.entry_aoa_range)
    assert np.all((ap.eg_goal >= lo - 1e-9) & (ap.eg_goal <= hi + 1e-9))
    assert np.all(np.isfinite(ap.entry_predict(ap.eg_goal)))


def test_entry_tables_follow_the_models_hypersonic_forces_up_to_85_deg():
    """ENTRY_CDS / ENTRY_LOD (the entry guidance's drag area and lift-to-drag ratio against the
    angle of attack, relative to 60 deg) follow the ship model's static hypersonic forces: the
    drag area grows and the ratio falls toward 85 deg, where little lift is left (a shallow
    entry descends at a high angle without banking)."""
    from rocketsim.control.landing import ENTRY_AOA, ENTRY_CDS, ENTRY_LOD
    from rocketsim.vehicle import aero
    t = make("recovery", num_envs=1, seed=1, preset="ship_entry")
    t.reset(seed=1)
    sim, vm, w = t.sim, t.sim.vm, t.sim.world
    atm = w.body.atmosphere(np.array([70e3]))
    rho, a_snd, V = float(atm[0][0]), float(atm[3][0]), 7000.0
    fin_active = vm.fin_attached[sim.cfg] if vm.fins.count else np.zeros((1, 0))

    def coeffs(alpha):
        u = V * np.array([[np.cos(np.radians(alpha)), 0.0, np.sin(np.radians(alpha))]])
        f = aero.aero_forces(vm.aero, vm.fins, sim.cfg, u, np.zeros((1, 3)), sim.diag["cm"], np.array([rho]),
                             np.array([a_snd]), np.array([False]), np.zeros(1), sim.fin, fin_active,
                             w.body.sutton_graves_k, None, None).force[0]
        D = -f @ (u[0] / V)
        return D, np.linalg.norm(f + D * u[0] / V) / D
    c = np.array([coeffs(a) for a in ENTRY_AOA])
    cds, lod = c[:, 0] / coeffs(60.0)[0], c[:, 1]
    assert ENTRY_AOA[-1] == 85.0 and np.all(np.diff(ENTRY_LOD) < 0) and np.all(np.diff(ENTRY_CDS) >= 0)
    assert np.all(np.abs(ENTRY_LOD - lod) < 0.07) and np.all(np.abs(ENTRY_CDS - cds) < 0.1)
    assert lod[-1] < 0.12


def test_entry_predictor_side_miss_and_its_shift_per_unit_bank_sine():
    """entry_predict(side=True): the side miss of the predicted flight and the shift a unit
    sine of bank adds agree with two predictions 10 deg of bank apart (within 15 %); at the
    entry interface the predicted miss is tens of km where the straight track's is ~0 (the
    Earth turns under the ship over its 20-minute glide)."""
    t = make("recovery", num_envs=4, seed=1, preset="ship_entry", config={"baseline": {"entry_bank_law": "predicted"}})
    t.autoreset = False
    t.reset(seed=1)
    pilot = t.baseline()
    pilot.reset(np.ones(t.N, dtype=bool))
    t.step_command(lambda: pilot.command(t))
    ap = pilot.aps[pilot.mode[0]]
    ap.eg_phi[:] = 0.0
    _, x0, shift = ap.entry_predict(ap.eg_goal, side=True)
    ap.eg_phi[:] = np.radians(10.0)
    _, x1, _ = ap.entry_predict(ap.eg_goal, side=True)
    assert np.all(np.abs((x0 - x1) / (shift * np.sin(np.radians(10.0))) - 1.0) < 0.15)
    pe, ve, _ = t.sim.local_state()
    to_t = ap.target[:, :2] - pe[:, :2]
    x_straight = (to_t[:, 0] * ve[:, 1] - to_t[:, 1] * ve[:, 0]) / np.linalg.norm(ve[:, :2], axis=1)
    assert np.all(np.abs(x_straight) < 1e3) and np.all(np.abs(x0) > 30e3)


def test_flap_effectiveness_from_the_plate_force_has_torque_about_the_flow():
    """attitude.effectiveness: with the flaps' effect taken as drag along the flow their
    torque has no part about the flow's axis; from their plate force (normal force along
    the plate's normal plus drag, as the aerodynamics have it) it does."""
    from rocketsim.control.attitude import effectiveness
    from rocketsim.mathx import quat_rotate_inv
    t = make("recovery", num_envs=1, seed=0, preset="ship_entry")
    t.autoreset = False
    t.reset(seed=0)
    pilot = t.baseline()
    for _ in range(3000):                                  # into the air (q of a few kPa)
        t.step_command(lambda: pilot.command(t))
        if t.sim.diag["q"][0] > 2000.0:
            break
    sim = t.sim
    u = sim.diag["airspeed_body"][0] / np.linalg.norm(sim.diag["airspeed_body"][0])
    along = lambda B: np.abs(u @ B[0]).max()                # torque about the flow per command
    full = lambda B: np.abs(B[0]).max()
    b0 = effectiveness(sim, False)[1]
    b1 = effectiveness(sim, True)[1]
    assert along(b0) < 1e-6 * full(b0)
    assert along(b1) > 0.05 * full(b1)


def test_starlink_dispense_flags_a_push_that_comes_back():
    """deploy starship_starlink: 26 satellites pushed out one by one; the preset's dispenser
    direction (part along-track) keeps them clear, a push along the orbit normal brings each
    back to the ship within half an orbit, one along the radius within an orbit (recontact:
    the ship's own track between releases is propagated from its own time, ship_t)."""
    for cfg, want in ((None, "success"), ({"target": {"release_dir_rtn": [0.0, 0.0, 1.0]}}, "recontact"),
                      ({"target": {"release_dir_rtn": [1.0, 0.0, 0.0]}}, "recontact")):
        t = make("deploy", num_envs=1, seed=0, preset="starship_starlink", config=cfg)
        t.autoreset = False
        obs, _ = t.reset(seed=0)
        pilot = t.baseline()
        pilot.reset(np.ones(1, dtype=bool))
        while not t.done.all():
            obs, _, _, _, info = t.step(pilot.act(obs))
        ep = info["episode"]
        assert ep["outcome_name"][0] == want and ep["satellites"][0] == 26
        assert (ep["min_separation_m"][0] >= 10.0) == (want == "success")
    assert 180e3 < t.sim.diag["mass"][0] < 260e3          # 110 t dry, ~100 t of propellant, the satellites gone


def test_ship_entry_f15_is_ship_entry_farther_out():
    a = make("recovery", num_envs=1, seed=0, preset="ship_entry").cfg
    b = make("recovery", num_envs=1, seed=0, preset="ship_entry_f15").cfg
    assert b["start"]["range"][0] > a["start"]["range"][1]
    assert b["baseline"] == a["baseline"]


def test_deorbit_start_keeps_the_burns_inertial_speed_and_angle():
    """Start mode "deorbit": at the interface the inertial speed and its horizontal part are
    those of the two-body ellipse after a retrograde burn of dv from the circular orbit
    (vis-viva, angular momentum), coming down; the ground-relative velocity, what is left
    after the Earth's rotation there, heads along the great circle to the site."""
    cfg = {"start": {"mode": "deorbit", "orbit_alt": 277e3, "dv": [55.0, 65.0], "crossrange": [0.0, 0.0]}}
    t = make("recovery", num_envs=6, seed=0, preset="ship_entry_shallow", config=cfg)
    t.autoreset = False
    t.reset(seed=0)
    sim = t.sim
    w = sim.world
    mu, r0 = w.body.mu, w.R + 277e3
    r, v = sim.r, sim.v
    rn = np.linalg.norm(r, axis=1)
    vin = np.linalg.norm(v, axis=1)
    v_up = np.einsum("ni,ni->n", r, v) / rn
    dv = np.sqrt(mu / r0) - np.sqrt(vin ** 2 - 2.0 * mu * (1.0 / rn - 1.0 / r0))     # the burn the energy implies
    assert np.all((dv > 55.0 - 1e-6) & (dv < 65.0 + 1e-6)) and np.all(v_up < 0.0)
    v_h = np.sqrt(vin ** 2 - v_up ** 2)
    assert np.allclose(v_h * rn, r0 * (np.sqrt(mu / r0) - dv), rtol=1e-9)    # ... and the angular momentum
    pe, ve, _ = sim.local_state()
    Rs = w.R + w.site.altitude
    n = np.cross(pe + np.array([0.0, 0.0, Rs]), np.array([0.0, 0.0, Rs]))
    assert np.all(np.abs(np.einsum("ni,ni->n", ve, n)) < 1e-6 * np.linalg.norm(ve, axis=1) * np.linalg.norm(n, axis=1))
    # the draws after the start are an "entry" start's: same propellant and wind, episode by episode
    wind = {"dispersions": {"wind_direction_deg": [0, 360], "wind_scale": [0.0, 1.0]}}
    a, b = (make("recovery", num_envs=6, seed=0, preset="ship_entry_shallow", config=deep_update(c, wind))
            for c in ({}, cfg))
    for x in (a, b):
        x.autoreset = False
        x.reset(seed=0)
    assert np.array_equal(a.sim.prop, b.sim.prop) and np.array_equal(a.sim.wind_dir, b.sim.wind_dir)
    assert np.array_equal(a.sim.wind_scale, b.sim.wind_scale) and not np.array_equal(a.sim.v, b.sim.v)


def test_ship_entry_shallow_starts_where_flight_15s_deorbit_burn_puts_it():
    """ship_entry_shallow: 120 km up, 7462-7470 m/s over the ground at -0.74 to -0.82 deg and
    7.86-7.89 km/s inertial (a ~60 m/s deorbit burn from flight 15's orbit: 7870 m/s), coming
    in on 70-77 deg; the glide may fly up to 85 deg, the loops use the flaps from 100 Pa, the
    rest is ship_entry's baseline."""
    a = make("recovery", num_envs=1, seed=0, preset="ship_entry").cfg
    t = make("recovery", num_envs=8, seed=0, preset="ship_entry_shallow")
    b = t.cfg
    assert {k: v for k, v in b["baseline"].items() if k not in ("entry_aoa_range", "entry_fin_min_q")} == a["baseline"]
    assert b["start"]["heading_deg"] == [70.0, 77.0] and b["start"]["range"][0] > 8e6
    t.autoreset = False
    t.reset(seed=0)
    sim = t.sim
    r, v = sim.r, sim.v
    vrel = v - sim.world.corotation(r)
    up = r / np.linalg.norm(r, axis=1)[:, None]
    assert np.allclose(np.linalg.norm(r, axis=1) - sim.world.R, 120e3, atol=1.0)
    assert np.all(np.abs(np.linalg.norm(vrel, axis=1) - 7466.0) < 5.0)
    fpa = np.degrees(np.arcsin(np.einsum("ni,ni->n", vrel, up) / np.linalg.norm(vrel, axis=1)))
    assert np.all((fpa > -0.83) & (fpa < -0.73))
    vin = np.linalg.norm(v, axis=1)
    assert np.all((vin > 7860.0) & (vin < 7889.0))
    for ap in t.baseline().aps:
        assert tuple(ap.p.entry_aoa_range) == (52.0, 85.0) and ap.p.entry_bank_law == "straight"
        assert ap.att_entry.fin_min_q == 100.0 and ap.att_glide.fin_min_q == 100.0


def test_ship_keeps_the_detour_without_the_keep_out_push():
    """ship_catch: no push out of the tower's keep-out circle (it reaches to 1.4 m of the
    arms' centre), the detour round the tower and the aim bias kept; the booster keeps its
    push. The push is the only effect of the gain: off, a ship inside the circle gets no
    lateral demand from it."""
    for preset in ("ship_catch", "ship_entry"):
        for ap in make("recovery", num_envs=1, seed=0, preset=preset).baseline().aps:
            p = ap.p
            assert p.keep_out_gain == 0.0 and p.keep_out is not None
            assert p.keep_out_detour == 22.0 and p.keep_out_bias == 1.0
            assert p.keep_out[2] > 17.0 - 3.0          # the circle covers part of the arms' reach
    assert make("recovery", num_envs=1, seed=0, preset="starship_catch").baseline().ap.p.keep_out_gain == 0.5


def test_ship_waits_over_the_arms_only_above_0_9_m_s_sideways():
    """Ship presets (every wind mode): the low hover's wait over the last 15 m only while
    moving sideways faster than 0.9 m/s (the window takes 1 m/s), at most 3 s."""
    for preset in ("ship_catch", "ship_catch_3flip", "ship_entry", "ship_entry_f15", "ship_entry_shallow"):
        for ap in make("recovery", num_envs=1, seed=0, preset=preset).baseline().aps:
            p = ap.p
            assert p.wait_speed == 0.9 and p.wait_height == 15.0 and p.hover_wait_max == 3.0


def test_overshoot_limit_brakes_only_a_path_into_the_keep_out_circle():
    """keep_out_overshoot (the booster): a vehicle 12 m short of the arms moving 6.8 m/s
    toward the tower plans ~14 m past them, into the keep-out circle: braked toward the
    arms (at most keep_out_overshoot_amax more). The same motion 130 m to the tower's side
    passes it and is left alone, as is one moving away from the tower."""
    task = make("recovery", num_envs=3, seed=0, preset="starship_catch")
    ap = task.baseline().ap
    g = ap.g
    assert g.p.keep_out_overshoot == 3.0
    target = np.tile([0.0, -1.0, 50.0], (3, 1))
    pe = np.array([[0.0, -13.0, 460.0], [130.0, -13.0, 460.0], [0.0, -13.0, 460.0]])
    ve = np.array([[0.0, 6.8, -42.0], [0.0, 6.8, -42.0], [0.0, -6.8, -42.0]])
    T = np.full(3, 22.0)
    a = 6.0 * (target[:, :2] - pe[:, :2] - ve[:, :2] * T[:, None]) / T[:, None] ** 2 + 2.0 * ve[:, :2] / T[:, None]
    out = g._limit_overshoot(pe, ve, target, T, a.copy())
    d = out - a
    assert -g.p.keep_out_overshoot_amax - 1e-9 <= d[0, 1] < -0.3 and abs(d[0, 0]) < 1e-12
    assert np.allclose(d[1:], 0.0)


def test_deploy_feeds_the_recorder_through_coasts_without_changing_the_episode():
    """DeployTask calls the recorders on its release and burn steps and every
    coast_frame_dt through its analytic coasts (viz.record, scripts/record_deploy.py);
    the episode is the same with a recorder as without."""
    from rocketsim.viz.record import Recorder
    res = []
    for with_rec in (False, True):
        t = make("deploy", num_envs=1, seed=2, preset="starship_starlink")
        t.autoreset = False
        obs, _ = t.reset(seed=2)
        pilot = t.baseline()
        pilot.reset(np.ones(1, dtype=bool))
        rec = Recorder(t, env=0, every=1) if with_rec else None
        while not t.done.all():
            obs, _, _, _, info = t.step(pilot.act(obs))
        res.append((info["episode"]["min_separation_m"][0], t.sim.r.copy(), t.sim.t.copy()))
    assert res[0][0] == res[1][0] and np.array_equal(res[0][1], res[1][1]) and np.array_equal(res[0][2], res[1][2])
    ts = np.array([f["t"] for f in rec.frames])
    assert len(rec.releases) == 26 and np.max(np.diff(ts)) <= t.coast_frame_dt + 1e-6
    assert ts[-1] > 25 * 98.0


def test_dispensing_stage_holds_its_release_attitude_through_the_coasts():
    """deploy (dispense): the stage holds the release attitude in the local orbital frame
    through the coasts (coast_attitude), so its attitude does not jump at the releases;
    prograde in the other modes."""
    from rocketsim.sim.placement import attitude_from_axes
    t = make("deploy", num_envs=1, seed=2, preset="starship_starlink")
    t.autoreset = False
    obs, _ = t.reset(seed=2)
    pilot = t.baseline()
    pilot.reset(np.ones(1, dtype=bool))
    for _ in range(3):
        q0 = t.sim.q.copy()
        obs, *_ = t.step(pilot.act(obs))
        assert np.allclose(np.abs(np.sum(t.sim.q * t.release_attitude(t.sim.r, t.sim.v), 1)), 1.0)
    assert np.abs(np.sum(q0 * t.sim.q)) < 0.999                # (it turns with the orbit)
    c = make("deploy", num_envs=1, seed=2, preset="constellation")
    c.reset(seed=2)
    assert np.allclose(c.coast_attitude(c.sim.r, c.sim.v), attitude_from_axes(c.sim.v, -c.sim.r))
