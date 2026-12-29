"""Scene files of planned routes for the route mode of the viewer (/viewer?episode=<file>&scene=...).

``route_episode`` writes one planned route (``rocketsim.planning`` RoutePlan) as a heliocentric flight: the arcs sampled
uniformly in time, the planets on one time grid and their orbits, the departure, every flyby and the arrival with their
planet-relative excess velocities, and every burn in time order with the staged mass before and after it and the
thrust of the firing stage. The viewer draws the forces on the probe from these numbers and the replayed state:
gravity of the Sun and of the planet being passed (mass times mu over r squared) and the thrust during a burn.
``nbody_arc_episode`` writes one arc flown in the N-body check (as ``min_fuel.verify_route`` flies it), uncorrected
and with its course correction, relative to the arrival body, with the gravity of the Sun and the summed pull of the
other planets on the probe along it.

Scenes of the viewer: scene=depart (departure burn, planet frame), solar (whole route), flyby&k= (one flyby, planet
frame, to scale), arrive (capture burn), grid (several routes side by side, from a panel list), miss (N-body arc).
"""
from __future__ import annotations

import json
import pathlib

import numpy as np

from ..constants import AU, DAY


def _vec(v, nd=3):
    return [round(float(x), nd) for x in np.ravel(v)]


def stage_thrust(rocket: str) -> dict:
    """Vacuum thrust of each stage of a rocket [N], by stage name."""
    from ..vehicle.model import VehicleModel
    vm = VehicleModel(rocket)
    return {vm.spec.stages[i].name: float(vm.engines.thrust_vac[vm.engines.element == i].sum()) for i in vm.serial}


def _burns(problem, plan, record, thrust):
    """Burns in time order with the staged mass before and after each, the firing stage, its thrust and Isp."""
    budget = problem.budget
    legs = plan.legs
    check = (record or {}).get("check") or {}
    ev = [(legs[0].t_dep, "departure", legs[0].frm, legs[0].dv_dep)]
    for k, leg in enumerate(legs):
        c = check.get("legs", [None] * len(legs))[k] if check.get("legs") else None
        if c is not None:
            ev.append((leg.t_dep + c["retarget_at"] * (leg.t_arr - leg.t_dep), "correction", None, c["midcourse_tcm_ms"]))
        if k + 1 < len(legs):
            fb = check["flybys"][k]["dv_ms"] if check.get("flybys") else legs[k + 1].dv_dep
            ev.append((leg.t_arr, "flyby", leg.to, fb))
    ev.append((legs[-1].t_arr, "arrival", legs[-1].to, legs[-1].dv_arr))
    ev.sort(key=lambda e: e[0])
    state, out = budget.initial(), []
    for t, kind, body, dv in ev:
        k = min(budget.current(state), len(budget.stages) - 1)
        st = budget.stages[k]
        m0 = budget.mass(state)
        state, _ = budget.apply(state, float(dv))
        out.append(dict(day=round((t - legs[0].t_dep) / DAY, 4), kind=kind, body=body, dv_ms=round(float(dv), 2),
                        mass_before_kg=round(m0, 1), mass_after_kg=round(budget.mass(state), 1), stage=st.name,
                        thrust_n=round(thrust.get(st.name, 0.0), 1), isp_s=st.isp))
    return out


def route_episode(problem, plan, record: dict | None = None, rocket: str = "nezha_probe", n_arc: int = 600,
                  n_track: int = 2400, bodies: list | None = None, path=None, extra: dict | None = None) -> dict:
    """Scene of one planned route. record: the result dict of the run (``min_fuel`` arrival block with "check",
    "depart", "arrive"), when there is one; bodies: the bodies to draw (default all primaries and the destination)."""
    from ..orbits.maneuvers import capture_dv
    from ..planning.route import body_radius_orbit
    sys_ = problem.system
    legs = plan.legs
    t0, t1 = legs[0].t_dep, legs[-1].t_arr
    day = lambda t: round((t - t0) / DAY, 4)  # noqa: E731
    arcs = []
    for leg, pts in zip(legs, plan.trajectory(sys_, n=n_arc)):
        assert np.linalg.norm(pts[-1] - sys_.position(leg.to, leg.t_arr)) < 1e-4 * AU, leg.to
        t = np.linspace(leg.t_dep, leg.t_arr, n_arc)
        arcs.append(dict(frm=leg.frm, to=leg.to, t=((t - t0) / DAY).round(4).tolist(), xyz=(pts / AU).round(6).tolist()))
    thrust = stage_thrust(rocket)
    burns = _burns(problem, plan, record, thrust)
    mass_at = lambda d: next((b["mass_before_kg"] for b in burns if b["day"] >= d - 1e-6), burns[-1]["mass_after_kg"])  # noqa: E731
    check = (record or {}).get("check") or {}
    flybys = []
    for k, (a, b) in enumerate(zip(legs, legs[1:])):
        body = sys_.body(a.to)
        rec = check["flybys"][k] if check.get("flybys") else None
        r, v = sys_.state(a.to, np.array([a.t_arr]))
        vin, vout = np.asarray(a.vinf_in), np.asarray(b.vinf_out)
        turn = float(np.degrees(np.arccos(np.clip(vin @ vout / np.linalg.norm(vin) / np.linalg.norm(vout), -1, 1))))
        rp = b.flyby_rp
        if rec is not None:
            assert rec["body"] == a.to and abs(turn - rec["turn_of_hyperbola_deg"]) < 0.05, (a.to, turn)
        flybys.append(dict(body=a.to, day=day(a.t_arr), date=rec["date"] if rec else None, mu=body.mu, radius_m=body.radius,
                           alt_km=rec["altitude_km"] if rec else round((rp - body.radius) / 1e3, 1),
                           rp_m=body.radius + rec["altitude_km"] * 1e3 if rec else rp, turn_deg=round(turn, 3),
                           vinf_in=_vec(vin), vinf_out=_vec(vout), r_planet_au=_vec(np.ravel(r) / AU, 6), v_planet=_vec(v),
                           dv_ms=rec["dv_ms"] if rec else round(b.dv_dep, 2), mass_kg=mass_at(day(a.t_arr))))
    d0, dn = legs[0], legs[-1]
    mu_e, rp_e = body_radius_orbit(problem, d0.frm)
    r_e, v_e = sys_.state(d0.frm, np.array([t0]))
    mu_s, rp_s = body_radius_orbit(problem, dn.to)
    tgt = problem.target(dn.to)
    ra_s = sys_.body(dn.to).radius + tgt.apo_altitude if tgt is not None and tgt.apo_altitude else rp_s
    if dn.dv_arr > 0:
        assert abs(float(capture_dv(mu_s, rp_s, np.linalg.norm(dn.vinf_in), ra_s)) - dn.dv_arr) < 0.1
    r_s, v_s = sys_.state(dn.to, np.array([t1]))
    b_dep, b_arr = burns[0], burns[-1]
    names = list(bodies) if bodies is not None else list(dict.fromkeys(sys_.primaries() + [dn.to]))
    tt = np.linspace(t0, t1, n_track)
    period = lambda b: min(sys_.period(b), 400 * 365.25 * DAY)  # noqa: E731
    # The total of the run record when there is one (the plan rebuilt from the epochs agrees within 0.1 m/s).
    total = (record["dv_total_ms"] if record and "dv_total_ms" in record else plan.dv_total) + check.get("tcm_total_ms", 0.0)
    out = dict(kind="route_flight", route=plan.sequence, depart=(record or {}).get("depart"), arrive=(record or {}).get("arrive"),
               days=day(t1), dv_ms=round(plan.dv_total, 2), tcm_ms=check.get("tcm_total_ms", 0.0), total_ms=round(total, 2),
               passed=check.get("passed", None), mu_sun=sys_.central.mu, arcs=arcs, burns=burns, flybys=flybys,
               departure=dict(body=d0.frm, mu=mu_e, radius_m=sys_.body(d0.frm).radius, rp_m=rp_e, vinf_out=_vec(d0.vinf_out),
                              dv_ms=round(d0.dv_dep, 1), r_planet_au=_vec(np.ravel(r_e) / AU, 6), v_planet=_vec(v_e),
                              mass_kg=b_dep["mass_before_kg"], thrust_n=b_dep["thrust_n"], isp_s=b_dep["isp_s"]),
               arrival=dict(body=dn.to, mu=mu_s, radius_m=sys_.body(dn.to).radius, rp_m=rp_s, ra_m=ra_s, vinf_in=_vec(dn.vinf_in),
                            dv_ms=round(dn.dv_arr, 1), r_planet_au=_vec(np.ravel(r_s) / AU, 6), v_planet=_vec(v_s),
                            mass_kg=b_arr["mass_before_kg"], thrust_n=b_arr["thrust_n"], isp_s=b_arr["isp_s"]),
               track_days=((tt - t0) / DAY).round(3).tolist(),
               tracks={b: (sys_.position(b, tt) / AU).round(6).tolist() for b in names},
               orbits={b: (sys_.position(b, t0 + np.linspace(0.0, period(b), 721)) / AU).round(6).tolist() for b in names},
               radii_m={b: sys_.body(b).radius for b in names}, check_legs=check.get("legs"))
    if extra:
        out.update(extra)
    if path is not None:
        pathlib.Path(path).write_text(json.dumps(out), encoding="utf-8")
    return out


def nbody_arc_episode(problem, plan, k: int, record: dict, hours: float = 72.0, rocket: str = "nezha_probe", path=None) -> dict:
    """Arc k of a plan in the N-body check: the planned Kepler arc, the uncorrected flight and the flight with the
    course correction at the recorded fraction of the arc, relative to the arrival body over its last hours, and the
    forces on the probe along it (the Sun, and the other planets of the check summed)."""
    from scipy.integrate import solve_ivp

    from ..orbits import kepler
    sys_ = problem.system
    mu = sys_.central.mu
    leg = plan.legs[k]
    rec = record["check"]["legs"][k]
    others = [b for b in sys_.primaries() if b not in (leg.frm, leg.to)]

    def rhs(t, y):
        return np.concatenate([y[3:], sys_.gravity(y[None, :3], t, others)[0]])

    def sol(y0, a, b):
        return solve_ivp(rhs, (a, b), y0, rtol=1e-9, atol=1.0, method="DOP853", dense_output=True)

    r_t = sys_.position(leg.to, leg.t_arr)
    tm = leg.t_dep + rec["retarget_at"] * (leg.t_arr - leg.t_dep)
    ym = sol(np.concatenate([sys_.position(leg.frm, leg.t_dep), leg.v_dep]), leg.t_dep, tm).y[:, -1]

    def miss_of(b):
        y = ym.copy()
        y[3:] += b
        return r_t - sol(y, tm, leg.t_arr).y[:3, -1]
    # The burn of min_fuel._retarget, kept as a vector.
    burn = np.zeros(3)
    e = miss_of(burn)
    err = float(np.linalg.norm(e))
    for _ in range(10):
        if err < 1e3:
            break
        v = ym[3:] + burn
        base, _ = kepler.propagate(ym[:3], v, leg.t_arr - tm, mu)
        J = np.zeros((3, 3))
        for j in range(3):
            d = np.zeros(3)
            d[j] = 0.1
            J[:, j] = (kepler.propagate(ym[:3], v + d, leg.t_arr - tm, mu)[0] - base) / 0.1
        U, sv, Vt = np.linalg.svd(J)
        use = sv > 1e-3 * sv[0]
        step = Vt[use].T @ ((U[:, use].T @ e) / sv[use])
        for scale in (1.0, 0.5, 0.25, 0.125):
            e2 = miss_of(burn + scale * step)
            if float(np.linalg.norm(e2)) < err:
                burn, e, err = burn + scale * step, e2, float(np.linalg.norm(e2))
                break
        else:
            break
    free, fixed = sol(ym, tm, leg.t_arr), sol(np.concatenate([ym[:3], ym[3:] + burn]), tm, leg.t_arr)
    tail = np.linspace(leg.t_arr - hours * 3600.0, leg.t_arr, 721)
    assert tail[0] > tm
    target = sys_.position(leg.to, tail)
    t_plan = np.linspace(leg.t_dep, leg.t_arr, 4001)
    plan_pts = plan.trajectory(sys_, n=4001)[k]
    planned = np.stack([np.interp(tail, t_plan, plan_pts[:, j]) for j in range(3)], axis=1)
    rel = lambda p: ((p - target) / 1e3).round(1).tolist()  # noqa: E731
    miss = float(np.linalg.norm(free.y[:3, -1] - r_t)) / 1e3
    after = float(np.linalg.norm(fixed.y[:3, -1] - r_t)) / 1e3
    tcm = float(np.linalg.norm(burn))
    assert abs(miss - rec["uncorrected_miss_km"]) < 0.06 and abs(tcm - rec["midcourse_tcm_ms"]) < 0.006, (miss, tcm, rec)
    assert abs(after - rec["corrected_miss_km"]) < 0.0006, (after, rec)
    burns = _burns(problem, plan, record, stage_thrust(rocket))
    t_day = (leg.t_arr - plan.legs[0].t_dep) / DAY
    m = next(b["mass_before_kg"] for b in burns if b["kind"] == "flyby" and abs(b["day"] - t_day) < 1e-3)
    # Forces along the corrected flight [N, ecliptic]: the Sun, and the other planets of the check summed.
    yy = fixed.sol(tail)[:3].T
    f_sun = -mu * yy / np.linalg.norm(yy, axis=1)[:, None] ** 3 * m
    f_pl = np.array([sys_.gravity(y[None], t, others)[0] for y, t in zip(yy, tail)]) * m - f_sun
    out = dict(kind="nbody_arc", leg=f"{leg.frm}->{leg.to}", hours=((tail - leg.t_arr) / 3600).round(3).tolist(),
               planned_km=rel(planned), uncorrected_km=rel(free.sol(tail)[:3].T), corrected_km=rel(yy),
               miss_km=round(miss, 1), tcm_ms=round(tcm, 2), after_km=round(after, 4), radius_m=sys_.body(leg.to).radius,
               body=leg.to, mass_kg=m, others=others,
               sun_dir=(-target[-1] / np.linalg.norm(target[-1])).round(6).tolist(),
               force_sun_n=f_sun.round(4).tolist(), force_planets_n=f_pl.round(7).tolist())
    if path is not None:
        pathlib.Path(path).write_text(json.dumps(out), encoding="utf-8")
    return out
