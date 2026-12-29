# SPDX-License-Identifier: BSD-3-Clause
"""Least-propellant route planner: arcs, costs, optimality on closed-form cases."""
import numpy as np
import pytest

from rocketsim.celestial import bodies, ephemeris
from rocketsim.celestial.ephemeris import t_from_date
from rocketsim.constants import AU, DAY
from rocketsim.orbits import kepler
from rocketsim.orbits.lambert import lambert
from rocketsim.orbits.lambert_multirev import lambert_multirev
from rocketsim.orbits.maneuvers import capture_dv, departure_dv, hohmann
from rocketsim.planning.min_fuel import (FlyTo, _solve_leg, arrival_target, arcs_close, best_verified, build_plan,
                                         default_flybys, default_via, differential_evolution, make_problem,
                                         plan_min_fuel, polish_plan, propellant_used, route_cost, summarize,
                                         verify_route)
from rocketsim.planning.route import RouteProblem, Stage, Target, VehicleBudget, evaluate_sequence, plan_beam

MU_SUN = bodies.get("sun").mu


@pytest.mark.parametrize("revs,side", [(1, 0), (1, 1), (2, 0), (2, 1)])
def test_multirev_arc_closes(revs, side):
    r1 = np.array([1.0 * AU, 0.0, 0.0])
    r2 = np.array([-0.3 * AU, 1.2 * AU, 0.02 * AU])
    tof = (revs + 1.2) * 400 * DAY
    v1, v2, ok = lambert_multirev(r1, r2, tof, MU_SUN, revs, side)
    assert ok
    rr, vv = kepler.propagate(r1, v1, tof, MU_SUN)
    np.testing.assert_allclose(rr, r2, rtol=1e-6, atol=1e3)
    np.testing.assert_allclose(vv, v2, rtol=1e-6, atol=1e-3)
    # It really goes round: the transfer period is shorter than the flight by the revolutions flown.
    a = kepler.state_to_elements(r1, v1, MU_SUN).a
    period = kepler.period(a, MU_SUN)
    assert revs < tof / period < revs + 1


def test_multirev_has_no_solution_below_the_minimum_time():
    r1 = np.array([1.0 * AU, 0.0, 0.0])
    r2 = np.array([0.0, 1.5 * AU, 0.0])
    _, _, ok = lambert_multirev(r1, r2, 100 * DAY, MU_SUN, 1, 0)
    assert not ok


def test_multirev_roots_differ_and_are_batched():
    r1 = np.tile([1.0 * AU, 0.0, 0.0], (3, 1))
    r2 = np.tile([0.0, 1.0 * AU, 0.0], (3, 1))
    tof = np.array([500.0, 700.0, 900.0]) * DAY
    va, _, oka = lambert_multirev(r1, r2, tof, MU_SUN, 1, 0)
    vb, _, okb = lambert_multirev(r1, r2, tof, MU_SUN, 1, 1)
    assert oka.all() and okb.all()
    assert (np.linalg.norm(va - vb, axis=1) > 10.0).all()


def test_propellant_depends_only_on_the_summed_delta_v():
    budget = VehicleBudget([Stage("kick", 20000.0, 2100.0, 460.0), Stage("sc", 4200.0, 1250.0, 325.0)], 1000.0)
    one, _ = budget.apply(budget.initial(), 6500.0)
    split = budget.initial()
    for dv in (3500.0, 120.0, 880.0, 2000.0):
        split, ok = budget.apply(split, dv)
        assert ok
    np.testing.assert_allclose(one, split, atol=1e-6)
    a = propellant_used(budget, 4000.0)["total_kg"]
    b = propellant_used(budget, 6000.0)["total_kg"]
    assert 0.0 < a < b


def _circular_system():
    """Two coplanar circular planets: the optimum is the textbook Hohmann transfer."""
    return ephemeris.from_dict({
        "name": "toy", "central": {"name": "sun", "mu": MU_SUN, "radius": 6.957e8},
        "bodies": [{"name": "inner", "mu": 4e14, "radius": 6.4e6, "a_au": 1.0, "M0": 0.0},
                   {"name": "outer", "mu": 4e13, "radius": 3.4e6, "a_au": 1.5, "M0": 40.0}]})


def _coplanar_transfer_dv(rp, ra, r1=1.0 * AU, r2=1.5 * AU):
    """Departure and capture burns of the transfer ellipse (rp, ra), with no Lambert solver involved."""
    a = 0.5 * (rp + ra)
    h = np.sqrt(MU_SUN * 2.0 * rp * ra / (rp + ra))
    total = 0.0
    for r, mu, R, kind in ((r1, 4e14, 6.4e6, departure_dv), (r2, 4e13, 3.4e6, capture_dv)):
        vt = h / r
        vr2 = max(MU_SUN * (2.0 / r - 1.0 / a) - vt * vt, 0.0)
        vinf = np.sqrt((vt - np.sqrt(MU_SUN / r)) ** 2 + vr2)
        total = total + kind(mu, R + 300e3, vinf)
    return float(total)


def test_direct_route_reaches_the_closed_form_optimum():
    """Over coplanar transfer ellipses, with no Lambert solver, Hohmann is the optimum."""
    system = _circular_system()
    req = FlyTo("outer", ("circular",), system=system, start="inner", window=(0.0, 1500.0), max_days=800.0,
                via=[], max_flybys=0, max_revs=0, dt_days=4.0, workers=1, grids=(1.0,))
    plan = plan_min_fuel(req).best("circular")
    d1, d2, tof = hohmann(MU_SUN, 1.0 * AU, 1.5 * AU)
    hoh = float(departure_dv(4e14, 6.4e6 + 300e3, d1) + capture_dv(4e13, 3.4e6 + 300e3, d2))
    grid = [_coplanar_transfer_dv(rp * AU, ra * AU) for rp in np.linspace(0.8, 1.0, 41) for ra in np.linspace(1.5, 2.0, 51)]
    assert min(grid) == pytest.approx(hoh, abs=1e-6)
    assert plan.dv_total == pytest.approx(hoh, abs=2.0)
    assert plan.duration == pytest.approx(tof, rel=0.01)


def test_the_singular_transfer_angle_is_not_an_arc():
    """At 180 deg the orbit plane is undefined; the planner must refuse the arc."""
    r1 = np.array([1.0 * AU, 0.0, 0.0])
    eps = 7.6e-8
    r2 = 1.5 * AU * np.array([-np.cos(eps), np.sin(eps), 0.0])
    tof = 765.7 * DAY
    _, _, ok = _solve_leg(r1, r2, tof, MU_SUN, 0)
    assert not ok


def test_costs_match_the_stock_evaluator_on_zero_rev_arcs():
    problem = make_problem(FlyTo("jupiter", ("orbit",), via=["venus", "earth"]), "orbit")
    seq = ["earth", "venus", "earth", "jupiter"]
    modes = ["start", "flyby", "flyby", "orbit"]
    t0 = t_from_date("2031-01-20") / DAY
    x = np.array([t0, 150.0, 300.0, 900.0])
    plan = build_plan(problem, seq, [0, 0, 0], modes, x)
    t1 = t0 + 150.0
    t2 = t1 + 300.0
    stock = evaluate_sequence(problem, seq, modes, np.array([t0, t1, t1, t2, t2, t2 + 900.0]) * DAY)
    assert plan.dv_total == pytest.approx(stock.dv_total, abs=1e-3)
    batch = route_cost(problem, seq, [0, 0, 0], modes, x[None, :], iters=100)
    assert batch[0] == pytest.approx(plan.dv_total, abs=1e-3)


def test_arrival_modes():
    system = ephemeris.solar_system()
    assert arrival_target(system, "jupiter", "orbit").apo_altitude > 1e10
    assert arrival_target(system, "mars", "circular").apo_altitude is None
    assert arrival_target(system, "mars", "land").mode == "land"
    with pytest.raises(ValueError):
        arrival_target(system, "jupiter", "land")
    # A loose capture is cheaper than a low circular orbit, by far at a giant planet.
    b = system.body("jupiter")
    t = arrival_target(system, "jupiter", "orbit")
    loose = capture_dv(b.mu, b.radius + t.orbit_altitude, 5600.0, b.radius + t.apo_altitude)
    low = capture_dv(b.mu, b.radius + 300e3, 5600.0)
    assert loose < 800.0 < 15000.0 < low


def test_default_via_stays_between_start_and_destination():
    system = ephemeris.solar_system()
    assert "mercury" not in default_via(system, "earth", "jupiter")
    assert "mercury" in default_via(system, "earth", "mercury")
    assert "saturn" not in default_via(system, "earth", "jupiter")
    assert "jupiter" in default_via(system, "earth", "saturn")
    assert not {"ceres", "vesta", "pluto"} & set(default_via(system, "earth", "neptune"))


def test_moon_is_refused_with_a_pointer():
    with pytest.raises(ValueError, match="mission task"):
        plan_min_fuel(FlyTo("moon"))


def test_the_label_bound_does_not_change_the_answer():
    """Asking for a dear arrival as well must not change the route of a cheap one."""
    kw = dict(window=("2036-01-01", "2036-12-31"), max_days=2920.0, via=["venus", "earth"], max_flybys=3, workers=2,
              candidates=16, grids=(1.0,))
    alone = plan_min_fuel(FlyTo("jupiter", ("orbit",), **kw)).best("orbit")
    both = plan_min_fuel(FlyTo("jupiter", ("orbit", "circular"), **kw))
    assert both.best("orbit").dv_total == pytest.approx(alone.dv_total, abs=5.0)
    assert both.best("circular").dv_total > both.best("orbit").dv_total + 5000.0


def test_a_flyby_outside_the_sphere_of_influence_is_no_flyby():
    """Leaving Earth to return a year later on nearly the same orbit: the turn is tiny, so
    the hyperbola's periapsis lies beyond the sphere of influence."""
    problem = make_problem(FlyTo("mars", ("orbit",), via=["earth"]), "orbit")
    system = problem.system
    t0 = t_from_date("2031-01-01") / DAY
    seq, modes = ["earth", "earth", "mars"], ["start", "flyby", "orbit"]
    grid = []
    for tof1 in np.arange(350.0, 380.0, 1.0):
        for tof2 in np.arange(150.0, 400.0, 5.0):
            grid.append([t0, tof1, tof2])
    grid = np.array(grid)
    costs = route_cost(problem, seq, [0, 0], modes, grid)
    for x, c in zip(grid, costs):
        if np.isfinite(c):
            plan = build_plan(problem, seq, [0, 0], modes, x)
            assert plan.legs[1].flyby_rp <= system.soi("earth") * (1 + 1e-9)


def test_a_near_tie_goes_to_the_route_with_fewer_flybys():
    res = plan_min_fuel(FlyTo("venus", ("orbit",), window=("2030-06-01", "2031-06-01"), max_days=1500.0,
                              via=["venus", "earth"], max_flybys=2, workers=2, candidates=16, grids=(1.0,)))
    best = res.best("orbit")
    cheapest = min(p.dv_total for p in res.plans["orbit"])
    assert best.dv_total <= cheapest + res.request.simpler_within
    assert len(best.sequence) == 2


def test_polish_keeps_the_route_and_never_costs_more():
    problem = make_problem(FlyTo("mars", ("orbit",), via=[]), "orbit")
    t0 = t_from_date("2033-03-01") / DAY
    modes = ["start", "orbit"]
    plan = build_plan(problem, ["earth", "mars"], [0], modes, np.array([t0, 230.0]))
    last = t0 + 4000.0
    better = polish_plan(problem, plan, 5.0, last)
    assert better.sequence == plan.sequence and better.dv_total < plan.dv_total
    assert arcs_close(problem, better)
    again = polish_plan(problem, better, 5.0, last)
    assert again.dv_total <= better.dv_total


def test_default_flybys_only_rise_for_deep_inner_targets():
    system = ephemeris.solar_system()
    assert default_flybys(system, "earth", "mercury") == 7
    assert default_flybys(system, "earth", "venus") == 5
    assert default_flybys(system, "earth", "jupiter") == 5


def test_verify_survives_an_arc_that_is_bad_to_correct_half_way():
    """A whole-revolution Venus arc at a mission-like v_inf, the worst conditioned half-way: the
    check must find a course correction instead of reporting a false failure."""
    problem = make_problem(FlyTo("mercury", ("flyby",), start="venus", via=["venus"]), "flyby")
    system, mu = problem.system, problem.system.central.mu
    t0 = t_from_date("2042-07-31") / DAY
    r1, vb = system.state("venus", t0 * DAY)
    worst, cond = None, 0.0
    for tof in np.arange(300.0, 640.0, 0.5):
        r2 = system.position("venus", (t0 + tof) * DAY)
        v1, _, ok = _solve_leg(r1[None], r2[None], np.array([tof * DAY]), mu, 2)
        if not ok[0] or np.linalg.norm(v1[0] - vb) > 9000.0:
            continue
        rm, vm = kepler.propagate(r1, v1[0], 0.5 * tof * DAY, mu)
        J = np.zeros((3, 3))
        base, _ = kepler.propagate(rm, vm, 0.5 * tof * DAY, mu)
        for k in range(3):
            d = np.zeros(3)
            d[k] = 0.1
            J[:, k] = (kepler.propagate(rm, vm + d, 0.5 * tof * DAY, mu)[0] - base) / 0.1
        c = np.linalg.cond(J)
        if c > cond:
            worst, cond = tof, c
    assert worst is not None and cond > 20.0
    x = np.array([t0, worst, 80.0])
    plan = build_plan(problem, ["venus", "venus", "mercury"], [2, 0], ["start", "flyby", "flyby"], x)
    assert plan.legs and arcs_close(problem, plan)
    leg = verify_route(problem, plan)["legs"][0]
    assert leg["corrected_miss_km"] < 1.0
    assert leg["midcourse_tcm_ms"] < 60.0


def test_best_verified_returns_a_route_that_passes_and_is_reproducible():
    req = FlyTo("jupiter", ("orbit",), window=("2036-01-01", "2036-12-31"), max_days=2920.0, via=["venus", "earth"],
                max_flybys=3, workers=2, candidates=16, grids=(1.0,))
    res = plan_min_fuel(req)
    plan, check = best_verified(res, "orbit")
    assert check["passed"] and res.best("orbit") is plan
    s = summarize(res.problems["orbit"], plan, check)
    again = build_plan(res.problems["orbit"], s["route"], s["branches"], s["modes"], np.array(s["epochs_days"]))
    assert again.dv_total == pytest.approx(plan.dv_total, abs=1e-6)


def test_differential_evolution_finds_a_quadratic_minimum():
    rng = np.random.default_rng(0)
    target = np.array([1.0, -2.0, 3.0])
    x, c = differential_evolution(lambda X: ((X - target) ** 2).sum(axis=1), -np.full(3, 5.0), np.full(3, 5.0),
                                  None, 30, 200, rng)
    np.testing.assert_allclose(x, target, atol=1e-3)


def test_mars_at_least_as_cheap_as_the_stock_planner():
    """Same window, rocket and arrival orbit as the stock beam search."""
    window = ("2030-01-01", "2031-12-31")
    req = FlyTo("mars", ("circular",), window=window, max_days=3650.0, via=[], max_flybys=0, dt_days=4.0, workers=1,
                grids=(1.0,))
    ours = plan_min_fuel(req).best("circular")
    problem = make_problem(req, "circular")
    stock = plan_beam(RouteProblem(problem.system, "earth", 300e3, problem.window, [Target("mars", "orbit", required=True)],
                                   max_duration=problem.max_duration, max_legs=1, budget=problem.budget))
    assert ours.dv_total <= stock.dv_total + 0.5
    check = verify_route(problem, ours)
    assert check["passed"]
    assert check["tcm_total_ms"] < 50.0


def test_an_assist_beats_the_direct_flight_to_jupiter():
    """The Venus-Earth-Earth window of 2036: assists must cut well over a km/s."""
    req = FlyTo("jupiter", ("orbit",), window=("2036-01-01", "2036-12-31"), max_days=2920.0, via=["venus", "earth"],
                max_flybys=3, workers=2, candidates=16, grids=(1.0,))
    res = plan_min_fuel(req)
    best, direct = res.best("orbit"), res.direct("orbit")
    assert direct is not None and best.dv_total < direct.dv_total - 1500.0
    assert best.sequence[0] == "earth" and best.sequence[1] == "venus" and best.sequence[-1] == "jupiter"
    assert arcs_close(res.problems["orbit"], best)
    check = verify_route(res.problems["orbit"], best)
    assert check["passed"] and check["flybys"]
    assert all(f["altitude_km"] <= f["soi_km"] for f in check["flybys"])
    assert res.tradeoff("orbit")[0] is best


def test_flyby_geometry_matches_a_numerical_hyperbola():
    """Integrate an unpowered planet-centred flyby: the turn is what the patched-conic cost assumes."""
    from scipy.integrate import solve_ivp
    from rocketsim.orbits.maneuvers import flyby_dv
    b = bodies.get("earth")
    vinf = 9000.0
    delta = np.radians(40.0)
    v_in = np.array([vinf, 0.0, 0.0])
    v_out = vinf * np.array([np.cos(delta), np.sin(delta), 0.0])
    dv, rp = flyby_dv(b.mu, v_in, v_out, b.radius + 300e3)
    assert float(dv) == pytest.approx(0.0, abs=1e-6)
    vp = np.sqrt(vinf ** 2 + 2.0 * b.mu / float(rp))
    # Periapsis on the -y side, moving along the bisector of v_in and v_out.
    u = np.array([np.cos(delta / 2.0), np.sin(delta / 2.0), 0.0])
    n = np.array([np.sin(delta / 2.0), -np.cos(delta / 2.0), 0.0])

    def rhs(t, y):
        return np.concatenate([y[3:], -b.mu * y[:3] / np.linalg.norm(y[:3]) ** 3])

    y0 = np.concatenate([float(rp) * n, vp * u])
    end = solve_ivp(rhs, (0.0, 4e6), y0, rtol=1e-10, atol=1e-3, method="DOP853").y[:, -1]
    start = solve_ivp(rhs, (0.0, -4e6), y0, rtol=1e-10, atol=1e-3, method="DOP853").y[:, -1]

    def asymptote(y):
        speed = np.sqrt(max(y[3:] @ y[3:] - 2.0 * b.mu / np.linalg.norm(y[:3]), 0.0))
        return y[3:] / np.linalg.norm(y[3:]), speed

    d_out, s_out = asymptote(end)
    d_in, s_in = asymptote(start)
    turn = np.degrees(np.arccos(np.clip(d_in @ d_out, -1.0, 1.0)))
    assert s_out == pytest.approx(vinf, rel=1e-6) and s_in == pytest.approx(vinf, rel=1e-6)
    assert turn == pytest.approx(40.0, abs=0.2)


def test_lambert_closes_an_arc_of_almost_a_whole_revolution():
    from rocketsim.celestial import ephemeris
    from rocketsim.constants import DAY
    from rocketsim.orbits import kepler
    from rocketsim.orbits.lambert import lambert
    system = ephemeris.solar_system()
    mu = system.central.mu
    t0, tof = -631.51 * DAY, 449.385873819743 * DAY
    r1, _ = system.state("venus", np.array([t0]))
    r2, _ = system.state("venus", np.array([t0 + tof]))
    assert np.cross(r1, r2)[0, 2] < 0.0
    v1, _, ok = lambert(r1, r2, np.array([tof]), mu)
    assert ok[0]
    r, _ = kepler.propagate(r1[0], v1[0], tof, mu)
    assert np.linalg.norm(r - r2[0]) < 100e3
