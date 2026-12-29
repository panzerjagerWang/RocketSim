# SPDX-License-Identifier: BSD-3-Clause
"""Multi-body route planning with patched conics.

A mission starts in a parking orbit around one body and visits a set of
target bodies — flybys or rendezvous (capture into orbit, optionally a
landing) — possibly returning home. Legs are Lambert arcs between the bodies'
ephemeris positions; costs follow the patched-conic model:

  * departure from a circular parking/capture orbit:  sqrt(v_inf^2 + 2 mu/r) - sqrt(mu/r)
  * powered flyby: periapsis burn matching |v_inf| with the turn achieved by
    the hyperbola (no closer than the body's minimum flyby radius)
  * capture into a circular orbit at the arrival body
  * landing: capture + the body's orbit-to-surface delta-v estimate (and back)

The vehicle's delta-v is NOT a free number: it comes from the rocket
description (stage propellant, dry mass, Isp, payload) and is consumed stage by
stage, so a heavier spacecraft or a weaker kick stage changes which routes are
feasible.

Planners: greedy, beam search over sequences and dates (with porkchop-grid
leg evaluation) and Nelder-Mead refinement of the epochs; ``verify_nbody``
re-flies the plan with all planets' gravity and estimates the correction
manoeuvres a real mission would need.
"""
from __future__ import annotations

import copy
import itertools
from dataclasses import dataclass, field

import numpy as np

from ..celestial.ephemeris import PlanetarySystem, date_from_t
from ..constants import AU, DAY, G0
from ..orbits import kepler
from ..orbits.lambert import lambert
from ..orbits.maneuvers import capture_dv, departure_dv, flyby_dv


# ------------------------------------------------------------------ budget
@dataclass
class Stage:
    name: str
    prop: float
    dry: float
    isp: float


class VehicleBudget:
    """Staged rocket-equation budget. A state is the remaining propellant per stage."""

    def __init__(self, stages: list[Stage], payload: float):
        self.stages = stages
        self.payload = payload

    @classmethod
    def from_rocket(cls, rocket, stages: list[str] | None = None) -> "VehicleBudget":
        from ..vehicle.model import VehicleModel
        vm = rocket if isinstance(rocket, VehicleModel) else VehicleModel(rocket)
        spec = vm.spec
        out = []
        for i in vm.serial:
            st = spec.stages[i]
            if stages is not None and st.name not in stages:
                continue
            sel = vm.engines.element == i
            if not sel.any() or not st.tanks:
                continue
            isp = float(np.average(vm.engines.isp_vac[sel], weights=vm.engines.thrust_vac[sel]))
            dry = float(vm.el_m[i]) + float(vm.el_rcs_cap[i])
            out.append(Stage(st.name, float(st.propellant_mass), dry, isp))
        payload = float(vm.pay_m.sum()) + float(vm.fair_m)
        return cls(out, payload)

    def initial(self) -> tuple:
        return tuple(s.prop for s in self.stages)

    def mass(self, state) -> float:
        k = self.current(state)
        return self.payload + sum(s.dry + p for s, p in list(zip(self.stages, state))[k:])

    def current(self, state) -> int:
        for k, p in enumerate(state):
            if p > 1e-6:
                return k
        return len(state)

    def apply(self, state, dv: float) -> tuple[tuple, bool]:
        """Burn dv [m/s]; returns (new state, feasible)."""
        st = list(state)
        dv = float(dv)
        while dv > 1e-9:
            k = self.current(st)
            if k >= len(st):
                return tuple(st), False
            m0 = self.mass(st)
            ve = self.stages[k].isp * G0
            need = m0 * (1.0 - np.exp(-dv / ve))
            if need <= st[k]:
                st[k] -= need
                dv = 0.0
            else:
                dv -= ve * np.log(m0 / (m0 - st[k]))
                st[k] = 0.0
        return tuple(st), True

    def dv_left(self, state) -> float:
        st = list(state)
        total = 0.0
        for k in range(len(st)):
            if st[k] <= 0:
                continue
            m0 = self.mass(st)
            ve = self.stages[k].isp * G0
            total += ve * np.log(m0 / (m0 - st[k]))
            st[k] = 0.0
        return total


# ----------------------------------------------------------------- problem
@dataclass
class Target:
    body: str
    mode: str = "flyby"          # flyby | orbit | land
    required: bool = False
    orbit_altitude: float = 300e3          # capture periapsis altitude
    apo_altitude: float | None = None      # capture apoapsis altitude (None: circular)
    stay_days: tuple = (10.0, 120.0)


@dataclass
class RouteProblem:
    system: PlanetarySystem
    start: str = "earth"
    park_altitude: float = 300e3
    window: tuple = (0.0, 365 * DAY)     # departure window [s past J2000]
    targets: list[Target] = field(default_factory=list)
    return_home: bool = False
    max_entry_vinf: float = 12e3         # Earth return: direct entry limit
    max_duration: float = 12 * 365 * DAY
    max_legs: int = 6
    allow_repeat_flybys: bool = False
    budget: VehicleBudget | None = None

    def target(self, name: str) -> Target | None:
        for t in self.targets:
            if t.body == name:
                return t
        return None


@dataclass
class Leg:
    frm: str
    to: str
    t_dep: float
    t_arr: float
    v_dep: np.ndarray            # heliocentric velocity after departure
    v_arr: np.ndarray            # heliocentric velocity at arrival
    vinf_out: np.ndarray
    vinf_in: np.ndarray
    dv_dep: float = 0.0          # burn charged at departure (escape / flyby / restart from orbit)
    dv_arr: float = 0.0          # burn charged at arrival (capture / landing)
    flyby_rp: float = 0.0
    note: str = ""


@dataclass
class RoutePlan:
    sequence: list[str]
    legs: list[Leg]
    dv_total: float
    duration: float
    feasible: bool
    budget_state: tuple = ()
    visited: list[str] = field(default_factory=list)
    score: float = 0.0
    info: dict = field(default_factory=dict)

    def summary(self) -> dict:
        return {
            "sequence": self.sequence, "feasible": self.feasible,
            "dv_total_ms": round(self.dv_total, 1), "duration_days": round(self.duration / DAY, 1),
            "visited": self.visited,
            "legs": [{"from": l.frm, "to": l.to, "depart": date_from_t(l.t_dep), "arrive": date_from_t(l.t_arr),
                      "tof_days": round((l.t_arr - l.t_dep) / DAY, 1),
                      "vinf_out_kms": round(float(np.linalg.norm(l.vinf_out)) / 1e3, 3),
                      "vinf_in_kms": round(float(np.linalg.norm(l.vinf_in)) / 1e3, 3),
                      "dv_dep_ms": round(l.dv_dep, 1), "dv_arr_ms": round(l.dv_arr, 1),
                      "flyby_alt_km": round(l.flyby_rp / 1e3, 1) if l.flyby_rp else None, "note": l.note}
                     for l in self.legs],
            "budget_left_ms": self.info.get("dv_left"),
        }

    def trajectory(self, system: PlanetarySystem, n: int = 200) -> list[np.ndarray]:
        """Sampled heliocentric arcs (one array (n,3) per leg)."""
        mu = system.central.mu
        out = []
        for l in self.legs:
            r0 = system.position(l.frm, l.t_dep)
            ts = np.linspace(0.0, l.t_arr - l.t_dep, n)
            pts, _ = kepler.propagate(np.broadcast_to(r0, (n, 3)), np.broadcast_to(l.v_dep, (n, 3)), ts, mu)
            out.append(pts)
        return out


# ------------------------------------------------------------- evaluation
def hohmann_tof(system: PlanetarySystem, a: str, b: str) -> float:
    mu = system.central.mu
    ra = system.members[a].orbit.a if a in system.members else 1 * AU
    rb = system.members[b].orbit.a if b in system.members else 1 * AU
    return float(np.pi * np.sqrt((0.5 * (ra + rb)) ** 3 / mu))


def leg_grid(system: PlanetarySystem, a: str, b: str, t_dep: np.ndarray, tof: np.ndarray):
    """Lambert arcs for all (t_dep, tof) pairs (broadcast). Returns dict of arrays."""
    mu = system.central.mu
    t_dep, tof = np.broadcast_arrays(np.asarray(t_dep, float), np.asarray(tof, float))
    r1, vb1 = system.state(a, t_dep)
    r2, vb2 = system.state(b, t_dep + tof)
    v1, v2, ok = lambert(r1, r2, tof, mu, prograde=True)
    return {"t_dep": t_dep, "tof": tof, "v1": v1, "v2": v2, "ok": ok,
            "vinf_out": v1 - vb1, "vinf_in": v2 - vb2}


def body_radius_orbit(problem: RouteProblem, name: str, alt: float | None = None) -> tuple[float, float]:
    b = problem.system.body(name)
    t = problem.target(name)
    h = alt if alt is not None else (t.orbit_altitude if t else problem.park_altitude)
    return b.mu, b.radius + h


class Evaluator:
    """Charges a sequence of legs and tracks the propellant budget."""

    def __init__(self, problem: RouteProblem):
        self.p = problem

    def departure_cost(self, body: str, vinf_out: np.ndarray, vinf_in: np.ndarray | None, mode_here: str):
        """Burn at a body before leaving it (vectorised over vinf_out)."""
        p = self.p
        b = p.system.body(body)
        vo = np.linalg.norm(vinf_out, axis=-1)
        if vinf_in is None or mode_here in ("orbit", "land", "start"):
            mu, r = body_radius_orbit(p, body, p.park_altitude if mode_here == "start" else None)
            t = p.target(body)
            if mode_here == "orbit" and t is not None and t.apo_altitude:
                ra = b.radius + t.apo_altitude
                v_p = np.sqrt(mu * (2.0 / r - 2.0 / (r + ra)))
                dv = np.sqrt(vo ** 2 + 2.0 * mu / r) - v_p
            else:
                dv = departure_dv(mu, r, vo)
            if mode_here == "land":
                dv = dv + (b.landing_dv_estimate or 0.0)
            return dv, np.zeros_like(vo)
        dv, rp = flyby_dv(b.mu, np.broadcast_to(vinf_in, vinf_out.shape), vinf_out, b.radius + b.min_flyby_altitude)
        return dv, rp

    def arrival_cost(self, body: str, vinf_in: np.ndarray, mode: str):
        p = self.p
        b = p.system.body(body)
        vi = np.linalg.norm(vinf_in, axis=-1)
        if mode in ("orbit", "land"):
            mu, r = body_radius_orbit(p, body)
            t = p.target(body)
            ra = (b.radius + t.apo_altitude) if (t is not None and t.apo_altitude and mode == "orbit") else None
            dv = capture_dv(mu, r, vi, ra)
            if mode == "land":
                dv = dv + (b.landing_dv_estimate or 0.0)
            return dv
        if mode == "home":
            return np.where(vi <= p.max_entry_vinf, 0.0, 1e6)
        return np.zeros_like(vi)


# ---------------------------------------------------------------- planners
@dataclass
class _Node:
    seq: list
    modes: list
    legs: list
    t: float
    vinf_in: np.ndarray | None
    state: tuple
    dv: float
    feasible: bool = True


def _score(problem: RouteProblem, node: _Node, budget: VehicleBudget) -> float:
    visited = set(node.seq[1:])
    req = [t.body for t in problem.targets if t.required]
    n_req = sum(1 for r in req if r in visited)
    n_any = len([b for b in visited if problem.target(b) is not None])
    # Lexicographic-ish: required first, then more visits, then propellant left.
    left = budget.dv_left(node.state) if budget else -node.dv
    return 1e7 * n_req + 1e5 * n_any + left - 0.0 * node.dv


def _diverse_options(C: np.ndarray, per_cand: int, min_sep: int = 2) -> list[tuple[int, int]]:
    """Cheapest (departure, tof) cells, spread over departure dates (or over
    times of flight when there is a single departure time)."""
    if C.shape[0] == 1:
        row = C[0]
        order = np.argsort(row)
        chosen: list[int] = []
        for j in order:
            if not np.isfinite(row[j]):
                break
            if all(abs(j - c) >= min_sep for c in chosen):
                chosen.append(int(j))
            if len(chosen) >= per_cand:
                break
        return [(0, j) for j in chosen]
    best = C.min(1)
    arg = C.argmin(1)
    order = np.argsort(best)
    rows: list[int] = []
    for r in order:
        if not np.isfinite(best[r]):
            break
        if all(abs(r - c) >= min_sep for c in rows):
            rows.append(int(r))
        if len(rows) >= per_cand:
            break
    return [(r, int(arg[r])) for r in rows]


def plan_beam(problem: RouteProblem, beam: int = 24, n_dep: int = 36, n_tof: int = 24,
              n_stay: int = 4, refine: bool = True, verbose: bool = False, per_cand: int = 6,
              tof_range: tuple = (0.1, 2.0)) -> RoutePlan:
    sys_ = problem.system
    budget = problem.budget or VehicleBudget([Stage("infinite", 1e12, 1.0, 1e5)], 1.0)
    ev = Evaluator(problem)
    root = _Node([problem.start], ["start"], [], problem.window[0], None, budget.initial(), 0.0)
    frontier = [root]
    best: _Node | None = None
    t_end = problem.window[0] + problem.max_duration
    for depth in range(problem.max_legs):
        children: list[_Node] = []
        for node in frontier:
            here = node.seq[-1]
            mode_here = node.modes[-1]
            cands = [t.body for t in problem.targets
                     if (t.body not in node.seq or problem.allow_repeat_flybys) and t.body != here]
            if problem.return_home and len(node.seq) > 1:
                cands.append(problem.start)
            for nxt in cands:
                if nxt == problem.start and here == problem.start:
                    continue
                tgt = problem.target(nxt)
                mode = "home" if (nxt == problem.start and problem.return_home) else (tgt.mode if tgt else "flyby")
                th = hohmann_tof(sys_, here, nxt)
                tofs = th * np.geomspace(tof_range[0], tof_range[1], n_tof)
                if mode_here == "start":
                    deps = np.linspace(problem.window[0], problem.window[1], n_dep)
                elif mode_here in ("orbit", "land"):
                    tg = problem.target(here)
                    deps = node.t + np.linspace(tg.stay_days[0], tg.stay_days[1], n_stay) * DAY
                else:
                    deps = np.array([node.t])
                D, T = np.meshgrid(deps, tofs, indexing="ij")
                g = leg_grid(sys_, here, nxt, D.ravel(), T.ravel())
                ok = g["ok"] & (g["t_dep"] + g["tof"] <= t_end)
                if not ok.any():
                    continue
                vin = None if node.vinf_in is None else node.vinf_in
                dv_d, rp = ev.departure_cost(here, g["vinf_out"], vin, mode_here)
                dv_a = ev.arrival_cost(nxt, g["vinf_in"], mode)
                cost = np.where(ok, dv_d + dv_a, np.inf)
                cost = np.where(np.isfinite(cost) & (cost < 3e4), cost, np.inf)
                # Keep several cheap options per candidate, spread in time (diversity).
                opts = _diverse_options(cost.reshape(len(deps), len(tofs)), per_cand)
                for (ri, ci) in opts:
                    j = ri * len(tofs) + ci
                    st, feas = budget.apply(node.state, float(dv_d[j]))
                    st, feas2 = budget.apply(st, float(dv_a[j]))
                    if not (feas and feas2):
                        continue
                    leg = Leg(here, nxt, float(g["t_dep"][j]), float(g["t_dep"][j] + g["tof"][j]),
                              g["v1"][j].copy(), g["v2"][j].copy(), g["vinf_out"][j].copy(), g["vinf_in"][j].copy(),
                              float(dv_d[j]), float(dv_a[j]), float(rp[j]) if np.ndim(rp) else 0.0,
                              note=f"{mode_here}->{mode}")
                    child = _Node(node.seq + [nxt], node.modes + [mode], node.legs + [leg], leg.t_arr,
                                  None if mode in ("orbit", "land", "home") else g["vinf_in"][j].copy(),
                                  st, node.dv + float(cost[j]))
                    children.append(child)
        if not children:
            break
        children.sort(key=lambda c: -_score(problem, c, budget))
        frontier = children[:beam]
        for c in frontier:
            done_req = all(t.body in c.seq for t in problem.targets if t.required)
            home_ok = (not problem.return_home) or c.seq[-1] == problem.start
            if done_req and home_ok and (best is None or _score(problem, c, budget) > _score(problem, best, budget)):
                best = c
        if verbose:
            top = frontier[0]
            print(f"depth {depth + 1}: best {'-'.join(top.seq)} dv={top.dv:.0f} left={budget.dv_left(top.state):.0f}")
    if best is None:
        best = max(frontier, key=lambda c: _score(problem, c, budget)) if frontier else root
    plan = _to_plan(problem, best, budget)
    if refine and plan.legs:
        plan = refine_epochs(problem, plan)
    return plan


def plan_greedy(problem: RouteProblem, **kw) -> RoutePlan:
    """Beam width 1: always the cheapest next body."""
    return plan_beam(problem, beam=1, refine=False, **kw)


def _to_plan(problem: RouteProblem, node: _Node, budget: VehicleBudget) -> RoutePlan:
    visited = [b for b in node.seq[1:] if problem.target(b) is not None]
    dur = (node.legs[-1].t_arr - node.legs[0].t_dep) if node.legs else 0.0
    feas = all(t.body in node.seq for t in problem.targets if t.required)
    plan = RoutePlan(node.seq, node.legs, node.dv, dur, feas, node.state, visited)
    plan.info["dv_left"] = round(budget.dv_left(node.state), 1)
    plan.info["modes"] = node.modes
    plan.score = _score(problem, node, budget)
    return plan


def evaluate_sequence(problem: RouteProblem, seq: list[str], modes: list[str], epochs: np.ndarray) -> RoutePlan:
    """Re-cost a fixed sequence at given epochs (t_dep_0, t_arr_1, [t_dep_1,] ...).

    ``epochs`` lists, per leg, (t_dep, t_arr); for flybys t_dep equals the
    previous arrival and is ignored.
    """
    sys_ = problem.system
    budget = problem.budget or VehicleBudget([Stage("infinite", 1e12, 1.0, 1e5)], 1.0)
    ev = Evaluator(problem)
    state = budget.initial()
    legs = []
    vin = None
    total = 0.0
    feasible = True
    t_prev = None
    for k in range(len(seq) - 1):
        a, b = seq[k], seq[k + 1]
        mode_here, mode = modes[k], modes[k + 1]
        t_dep = epochs[2 * k] if (mode_here in ("start", "orbit", "land") or t_prev is None) else t_prev
        t_arr = epochs[2 * k + 1]
        if t_arr <= t_dep + DAY:
            return RoutePlan(seq, legs, 1e9, 0.0, False)
        g = leg_grid(sys_, a, b, np.array([t_dep]), np.array([t_arr - t_dep]))
        if not g["ok"][0]:
            return RoutePlan(seq, legs, 1e9, 0.0, False)
        dv_d, rp = ev.departure_cost(a, g["vinf_out"], None if vin is None else vin[None], mode_here)
        dv_a = ev.arrival_cost(b, g["vinf_in"], mode)
        state, f1 = budget.apply(state, float(dv_d[0]))
        state, f2 = budget.apply(state, float(dv_a[0]))
        feasible &= f1 and f2
        total += float(dv_d[0] + dv_a[0])
        legs.append(Leg(a, b, float(t_dep), float(t_arr), g["v1"][0], g["v2"][0], g["vinf_out"][0], g["vinf_in"][0],
                        float(dv_d[0]), float(dv_a[0]), float(np.ravel(rp)[0]) if np.ndim(rp) else 0.0,
                        note=f"{mode_here}->{mode}"))
        vin = None if mode in ("orbit", "land", "home") else g["vinf_in"][0]
        t_prev = t_arr
    dur = legs[-1].t_arr - legs[0].t_dep if legs else 0.0
    feasible &= dur <= problem.max_duration
    feasible &= all(t.body in seq for t in problem.targets if t.required)
    plan = RoutePlan(seq, legs, total, dur, feasible, state,
                     [b for b in seq[1:] if problem.target(b) is not None])
    plan.info["dv_left"] = round(budget.dv_left(state), 1)
    plan.info["modes"] = modes
    return plan


def refine_epochs(problem: RouteProblem, plan: RoutePlan, iters: int = 400) -> RoutePlan:
    """Nelder-Mead on the epochs of a fixed sequence (minimise total delta-v)."""
    from scipy.optimize import minimize
    modes = plan.info.get("modes") or ["start"] + ["flyby"] * (len(plan.sequence) - 1)
    x0 = []
    for l in plan.legs:
        x0 += [l.t_dep / DAY, l.t_arr / DAY]
    x0 = np.array(x0)

    def f(x):
        p = evaluate_sequence(problem, plan.sequence, modes, x * DAY)
        pen = 0.0 if p.feasible else 5e4
        w0 = (x[0] * DAY < problem.window[0]) or (x[0] * DAY > problem.window[1])
        return p.dv_total + pen + (1e5 if w0 else 0.0)

    res = minimize(f, x0, method="Nelder-Mead", options={"maxiter": iters, "xatol": 0.05, "fatol": 0.5})
    best = evaluate_sequence(problem, plan.sequence, modes, res.x * DAY)
    if best.feasible and best.dv_total <= plan.dv_total:
        best.score = plan.score
        best.info["refined_from_ms"] = round(plan.dv_total, 1)
        return best
    return plan


# ------------------------------------------------------------ verification
def verify_nbody(problem: RouteProblem, plan: RoutePlan, rtol: float = 1e-9) -> list[dict]:
    """Re-fly each leg with all primaries' gravity (heliocentric N-body) and
    estimate the trajectory-correction delta-v needed at mid-course to still
    reach the target (Lambert retargeting from the perturbed mid-point)."""
    from scipy.integrate import solve_ivp
    sys_ = problem.system
    mu = sys_.central.mu
    out = []
    for l in plan.legs:
        r0 = sys_.position(l.frm, l.t_dep)
        y0 = np.concatenate([r0, l.v_dep])
        # Departure and arrival bodies are already in the patched-conic legs.
        bodies = [b for b in sys_.primaries() if b not in (l.frm, l.to)]

        def rhs(t, y):
            a = sys_.gravity(y[None, :3], t, bodies)[0]
            return np.concatenate([y[3:], a])

        tm = 0.5 * (l.t_dep + l.t_arr)
        sol = solve_ivp(rhs, (l.t_dep, tm), y0, rtol=rtol, atol=1.0, method="DOP853")
        ym = sol.y[:, -1]
        r_t = sys_.position(l.to, l.t_arr)
        v1, _, ok = lambert(ym[None, :3], r_t[None], np.array([l.t_arr - tm]), mu)
        tcm = float(np.linalg.norm(v1[0] - ym[3:])) if ok[0] else float("nan")
        sol2 = solve_ivp(rhs, (l.t_dep, l.t_arr), y0, rtol=rtol, atol=1.0, method="DOP853")
        miss = float(np.linalg.norm(sol2.y[:3, -1] - r_t))
        out.append({"leg": f"{l.frm}->{l.to}", "uncorrected_miss_km": round(miss / 1e3, 1),
                    "midcourse_tcm_ms": round(tcm, 2)})
    return out
