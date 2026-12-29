# SPDX-License-Identifier: BSD-3-Clause
"""Least-propellant route to one destination.

``planning.route`` scores visits before propellant and only tries the bodies
listed as targets, once each. Here the only objective is the propellant burned
to reach one destination, and the search itself picks the gravity assists: any
planet, any number of times, including the start body and whole-revolution
(resonant) arcs.

Delta-v and propellant are the same objective: ``VehicleBudget`` burns its
stages in a fixed order, so the propellant used depends only on the summed
delta-v, not on how it is split between burns.

The costs are those of ``planning.route`` (``Evaluator``, patched conics):

  1. Forward search on a time grid. A label is (body, arrival time, arrival
     v_inf, delta-v so far). Of labels at the same body and time whose v_inf
     falls in the same cell, only the cheapest is expanded, so the work grows
     with the grid and not with the number of possible sequences. A label that
     already costs more than the best complete route (less the cheapest possible
     arrival, the burn at v_inf = 0) is dropped. The outcome
     depends a little on where the grid points fall (tens of m/s), so the search
     runs on several staggered grids and their candidates are pooled.
  2. Differential evolution on the epochs of the best sequences (the grid only
     has to land in the right basin).
  3. ``verify_route`` re-flies each leg with all planets' gravity, retargets at
     mid-course and checks each flyby's geometry.

This is a heuristic: the routes are verified, their optimality is not proved.
Not in the search: deep-space manoeuvres between bodies, low thrust, launch-site
limits on the departure asymptote, and low-energy (three-body) capture.
"""
from __future__ import annotations

import datetime as _dt
import multiprocessing as mp
from dataclasses import dataclass, field

import numpy as np

from ..celestial.ephemeris import PlanetarySystem, date_from_t, get as get_system, t_from_date
from ..constants import AU, DAY
from ..orbits import kepler
from ..orbits.lambert import lambert
from ..orbits.lambert_multirev import lambert_multirev
from ..orbits.maneuvers import departure_dv, flyby_dv
from .route import Evaluator, Leg, RoutePlan, RouteProblem, Target, VehicleBudget, hohmann_tof

ARRIVALS = ("flyby", "orbit", "circular", "land")
BRANCHES = ((0, 0), (1, 0), (1, 1), (2, 0), (2, 1))     # (whole revolutions, side of the minimum-time point)
EPHEMERIS_END = "2050-01-01"                            # end of the Standish elements' validity
SINGULAR_SIN = 1e-4                                     # |sin(transfer angle)| below this: no arc
RETARGET_AT = (0.5, 0.35, 0.65, 0.2)                    # where in an arc a course correction may burn
YEAR = 365.25 * DAY
SOI_LIMIT = True                                        # set from FlyTo.soi_limit, read by route_cost in the workers


@dataclass
class FlyTo:
    """A request. ``window`` entries are dates, or days past J2000 for systems without a calendar."""
    dest: str
    arrive: tuple = ("orbit",)
    system: str | dict | PlanetarySystem = "solar_system"
    start: str | None = None
    rocket: str = "nezha_probe"
    park_altitude: float = 300e3
    window: tuple | None = None
    max_days: float | None = None
    via: list | None = None
    max_flybys: int | None = None       # default: default_flybys()
    dt_days: float | None = None
    n_tof: int = 72                     # flight times per pair of bodies
    box_scale: float = 1.0              # refinement boxes in units of this many grid steps, so a finer grid keeps their width
    max_revs: int = 2
    max_flyby_dv: float = 1500.0        # a flyby burn above this on the grid is not worth expanding
    v_cell: float = 400.0               # v_inf cell of the dominance rule [m/s]
    bound_margin: float = 300.0         # grid costs are coarse: keep labels this far above the best route
    candidates: int = 96                # sequences refined per arrival mode and grid
    per_route: int = 3                  # of which at most this many of one sequence and arc shapes
    polish: int = 4                     # routes per arrival mode given the wider final search
    simpler_within: float = 15.0        # prefer fewer flybys unless more save over this [m/s]: each adds course corrections
    grids: tuple = (1.0, 0.83, 0.69)    # the staggered grids, as fractions of the step
    soi_limit: bool = True              # a flyby periapsis must lie inside the sphere of influence
    share_flybys: bool = True           # share half of the refinement among the numbers of flybys
    beam: int | None = None             # replace the v_inf dominance by the cheapest labels up to this count
    merge: str = "vector"               # what labels merge on: v_inf "vector" cell, "speed" cell, or the exact last "leg"
    pin: tuple | None = None            # search this one sequence of bodies only
    workers: int = 4
    seed: int = 0


# ----------------------------------------------------------------- problem
def arrival_target(system: PlanetarySystem, dest: str, arrive: str) -> Target:
    """``flyby``: pass by; ``orbit``: cheapest bound orbit (periapsis at the minimum
    flyby altitude, apoapsis at half the sphere of influence); ``circular``: 300 km
    circular; ``land``: 300 km circular plus the body's landing delta-v."""
    b = system.body(dest)
    if arrive == "flyby":
        return Target(dest, "flyby", required=True)
    if arrive == "orbit":
        return Target(dest, "orbit", required=True, orbit_altitude=b.min_flyby_altitude,
                      apo_altitude=0.5 * system.soi(dest) - b.radius)
    if arrive == "circular":
        return Target(dest, "orbit", required=True, orbit_altitude=300e3)
    if arrive == "land":
        if b.landing_dv_estimate is None:
            raise ValueError(f"'{dest}' has no landing delta-v estimate (no solid surface modelled)")
        return Target(dest, "land", required=True, orbit_altitude=300e3)
    raise ValueError(f"unknown arrival '{arrive}' (choose from {ARRIVALS})")


def default_via(system: PlanetarySystem, start: str, dest: str) -> list[str]:
    """Bodies heavy enough to bend a trajectory, between the start and the destination."""
    a = {n: float(system.members[n].orbit.a) for n in system.primaries()}
    lo = 0.6 * min(a[start], a[dest])
    hi = max(a[dest], 1.6 * a[start])
    return [n for n in system.primaries()
            if system.body(n).mu >= 1e-8 * system.central.mu and lo <= a[n] <= hi]


def default_flybys(system: PlanetarySystem, start: str, dest: str) -> int:
    """Deep inner targets need more encounters to shed their arrival speed (Mercury: 7 beat 5 by 5 %)."""
    a = {n: float(system.members[n].orbit.a) for n in (start, dest)}
    return 7 if a[dest] < 0.6 * a[start] else 5


def _epoch(x) -> float:
    return t_from_date(x) if isinstance(x, str) else float(x) * DAY


def resolve(req: FlyTo) -> tuple[PlanetarySystem, str, tuple, float, float, list[str], float]:
    """Fill in the defaults: (system, start, window, last arrival, longest flight, via, grid step)."""
    system = get_system(req.system)
    solar = system.central.name == "sun"
    start = req.start or ("earth" if solar else system.primaries()[0])
    if req.dest == start:
        raise ValueError("the destination is the start body")
    if req.dest not in system.primaries():
        parent = system.members[req.dest].parent if req.dest in system.members else None
        raise ValueError(f"'{req.dest}' is not a body orbiting {system.central.name} "
                         + (f"(it orbits {parent}: use the mission task)" if parent else f"(known: {system.primaries()})"))
    if start not in system.primaries():
        raise ValueError(f"unknown start '{start}' (known: {system.primaries()})")
    P_out = max(system.period(n) for n in (start, req.dest))
    if req.window is not None:
        window = (_epoch(req.window[0]), _epoch(req.window[1]))
    elif solar:
        today = _dt.date.today()
        window = (t_from_date(today.isoformat()), t_from_date(today.replace(year=today.year + 10).isoformat()))
    else:
        window = (0.0, 3.0 * P_out)
    th = hohmann_tof(system, start, req.dest)
    if req.max_days is not None:
        max_dur = req.max_days * DAY
    elif solar:
        max_dur = min(max(12.0 * YEAR, 1.5 * th), 22.0 * YEAR)
    else:
        max_dur = 6.0 * P_out
    t_last = window[1] + max_dur
    if solar:
        t_last = min(t_last, t_from_date(EPHEMERIS_END))
    via = list(req.via) if req.via is not None else default_via(system, start, req.dest)
    for n in via:
        if n not in system.primaries():
            raise ValueError(f"unknown flyby body '{n}' (known: {system.primaries()})")
    P_min = min(system.period(n) for n in set(via) | {start, req.dest})
    dt = req.dt_days * DAY if req.dt_days else P_min / 40.0
    return system, start, window, t_last, max_dur, via, dt


def make_problem(req: FlyTo, arrive: str) -> RouteProblem:
    system, start, window, _, max_dur, _, _ = resolve(req)
    flybys = req.max_flybys if req.max_flybys is not None else default_flybys(system, start, req.dest)
    return RouteProblem(system, start, req.park_altitude, window, [arrival_target(system, req.dest, arrive)],
                        max_duration=max_dur, max_legs=flybys + 1,
                        budget=VehicleBudget.from_rocket(req.rocket))


def _solve_leg(r1, r2, tof, mu, branch: int, iters: int | None = None):
    revs, side = BRANCHES[branch]
    with np.errstate(all="ignore"):
        if revs == 0:
            v1, v2, ok = lambert(r1, r2, tof, mu, iters=iters or 100)
        else:
            v1, v2, ok = lambert_multirev(r1, r2, tof, mu, revs, side, iters=iters or 60)
    # Within ~0.006 deg of 0 or 180 deg the arccos transfer angle of the solvers has lost
    # its precision: the velocities no longer reach r2, and in a coplanar system an
    # optimiser walks straight into the resulting spurious low cost.
    sin_th = np.linalg.norm(np.cross(r1, r2), axis=-1) / (np.linalg.norm(r1, axis=-1) * np.linalg.norm(r2, axis=-1))
    singular = sin_th < SINGULAR_SIN
    if singular.any():
        v1 = np.where(singular[..., None], np.nan, v1)
        v2 = np.where(singular[..., None], np.nan, v2)
        ok = ok & ~singular
    return v1, v2, ok


# -------------------------------------------------------------- evaluation
def route_cost(problem: RouteProblem, seq, branches, modes, X: np.ndarray, iters: int = 48) -> np.ndarray:
    """Total delta-v [m/s] of a fixed route for a batch of epochs: X (n, 1 + legs)
    = departure [days past J2000] and each leg's time of flight [days]."""
    sys_ = problem.system
    mu = sys_.central.mu
    ev = Evaluator(problem)
    t = X[:, 0] * DAY
    total = np.zeros(len(X))
    vin = None
    with np.errstate(all="ignore"):
        for k in range(len(seq) - 1):
            tof = X[:, k + 1] * DAY
            r1, vb1 = sys_.state(seq[k], t)
            r2, vb2 = sys_.state(seq[k + 1], t + tof)
            v1, v2, ok = _solve_leg(r1, r2, np.maximum(tof, 1.0), mu, branches[k], iters)
            vo, vi = v1 - vb1, v2 - vb2
            dep, rp = ev.departure_cost(seq[k], vo, vin, modes[k])
            if modes[k] == "flyby" and SOI_LIMIT:
                # Beyond the sphere of influence it is no encounter, just a loop near the body.
                dep = np.where(rp <= sys_.soi(seq[k]), dep, np.inf)
            arr = ev.arrival_cost(seq[k + 1], vi, modes[k + 1])
            total = total + np.where(ok & (tof > 0.0), dep + arr, np.inf)
            vin = vi
            t = t + tof
    return np.where(np.isfinite(total), total, np.inf)


def build_plan(problem: RouteProblem, seq, branches, modes, x: np.ndarray) -> RoutePlan:
    """The route at epochs x as a ``RoutePlan``, with full-accuracy arcs."""
    sys_ = problem.system
    mu = sys_.central.mu
    ev = Evaluator(problem)
    budget = problem.budget
    state = budget.initial()
    t = float(x[0]) * DAY
    legs, vin, total, feasible = [], None, 0.0, True
    for k in range(len(seq) - 1):
        tof = float(x[k + 1]) * DAY
        r1, vb1 = sys_.state(seq[k], np.array([t]))
        r2, vb2 = sys_.state(seq[k + 1], np.array([t + tof]))
        v1, v2, ok = _solve_leg(r1, r2, np.array([tof]), mu, branches[k])
        if not ok[0]:
            return RoutePlan(list(seq), legs, 1e9, 0.0, False)
        vo, vi = v1 - vb1, v2 - vb2
        dep, rp = ev.departure_cost(seq[k], vo, None if vin is None else vin, modes[k])
        arr = ev.arrival_cost(seq[k + 1], vi, modes[k + 1])
        state, f1 = budget.apply(state, float(dep[0]))
        state, f2 = budget.apply(state, float(arr[0]))
        feasible &= f1 and f2
        total += float(dep[0] + arr[0])
        revs, side = BRANCHES[branches[k]]
        note = f"{modes[k]}->{modes[k + 1]}" + (f" revs={revs}/{side}" if revs else "")
        legs.append(Leg(seq[k], seq[k + 1], t, t + tof, v1[0], v2[0], vo[0], vi[0], float(dep[0]), float(arr[0]),
                        float(np.ravel(rp)[0]), note=note))
        vin = vi
        t += tof
    dur = legs[-1].t_arr - legs[0].t_dep
    plan = RoutePlan(list(seq), legs, total, dur, feasible and dur <= problem.max_duration + DAY, state,
                     [seq[-1]])
    plan.info["dv_left"] = round(budget.dv_left(state), 1)
    plan.info["modes"] = list(modes)
    plan.info["branches"] = list(branches)
    return plan


def arcs_close(problem: RouteProblem, plan: RoutePlan, tol: float = 100e3) -> bool:
    """Every arc, propagated two-body from its departure, reaches the next body."""
    sys_ = problem.system
    for l in plan.legs:
        r, _ = kepler.propagate(sys_.position(l.frm, l.t_dep), l.v_dep, l.t_arr - l.t_dep, sys_.central.mu)
        if not np.linalg.norm(r - sys_.position(l.to, l.t_arr)) < tol:
            return False
    return True


def propellant_used(budget: VehicleBudget, dv: float) -> dict:
    """Propellant burned for a total delta-v: per stage, in total, and the shortfall if any."""
    state, ok = budget.apply(budget.initial(), dv)
    used = {s.name: round(s.prop - p, 1) for s, p in zip(budget.stages, state)}
    dv0 = budget.dv_left(budget.initial())
    return {"feasible": bool(ok), "total_kg": round(sum(used.values()), 1), "by_stage_kg": used,
            "budget_dv_ms": round(dv0, 1), "shortfall_ms": round(max(dv - dv0, 0.0), 1),
            "left_kg": round(sum(p for p in state), 1)}


# ------------------------------------------------------------ forward search
class _Table:
    """Lambert arcs of one (from, to, branch) on the time grid; rows are filled on demand."""

    def __init__(self, tof_idx: np.ndarray, K: int):
        self.tof_idx = tof_idx
        self.vout = np.empty((K, len(tof_idx), 3), dtype=np.float32)
        self.vin = np.empty((K, len(tof_idx), 3), dtype=np.float32)
        self.have = np.zeros(K, dtype=bool)


@dataclass
class _Labels:
    i: np.ndarray                # grid index of the arrival
    cost: np.ndarray             # delta-v so far [m/s]
    vin: np.ndarray              # arrival v_inf [m/s]
    i0: np.ndarray               # grid index of the mission's departure
    code: np.ndarray             # route code (bodies and arc branches so far)
    parent: np.ndarray           # index in the previous layer
    i_dep: np.ndarray            # grid index of this leg's departure
    body: np.ndarray             # index of the arrival body


@dataclass
class _Search:
    req: FlyTo
    system: PlanetarySystem
    start: str
    window: tuple
    t_grid: np.ndarray
    t_last: float
    dt: float
    max_steps: int
    bodies: list
    via: list
    R: dict = field(default_factory=dict)
    V: dict = field(default_factory=dict)
    frame: dict = field(default_factory=dict)
    tables: dict = field(default_factory=dict)
    current: dict = field(default_factory=dict)
    bound: float = 20000.0
    problems: dict = field(default_factory=dict)
    stats: list = field(default_factory=list)


_S: _Search | None = None        # read by the forked workers


def _tof_grid(S: _Search, a: str, b: str) -> np.ndarray:
    th = hohmann_tof(S.system, a, b)
    lo, hi = (1.1, 8.0) if a == b else (0.25, 4.0)
    tofs = np.geomspace(lo * th, hi * th, S.req.n_tof) / S.dt
    idx = np.unique(np.maximum(np.round(tofs), 1.0).astype(np.int32))
    return idx[idx <= S.max_steps]


def _branches_of(S: _Search, a: str, b: str, tof_idx: np.ndarray) -> list[int]:
    """Whole-revolution arcs are only tried where they can exist."""
    if len(tof_idx) == 0:
        return []
    revs_max = S.req.max_revs if a == b else min(1, S.req.max_revs)
    ra = float(S.system.members[a].orbit.a)
    rb = float(S.system.members[b].orbit.a)
    a_min = 0.5 * (ra + rb) if a != b else ra
    P = 2.0 * np.pi * np.sqrt(a_min ** 3 / S.system.central.mu)
    out = [0]
    for k, (revs, _) in enumerate(BRANCHES):
        if 0 < revs <= revs_max and tof_idx[-1] * S.dt > 0.9 * revs * P:
            out.append(k)
    return out


def _fill_rows(task):
    key, rows = task
    S = _S
    a, b, br = key
    T = S.tables[key]
    F = len(T.tof_idx)
    vout = np.full((len(rows), F, 3), np.nan, dtype=np.float32)
    vin = np.full((len(rows), F, 3), np.nan, dtype=np.float32)
    k = rows[:, None] + T.tof_idx[None, :]
    ir, jt = np.nonzero(k < len(S.t_grid))
    if len(ir):
        i, k = rows[ir], k[ir, jt]
        v1, v2, _ = _solve_leg(S.R[a][i], S.R[b][k], (k - i) * S.dt, S.system.central.mu, br, 40)
        vout[ir, jt] = v1 - S.V[a][i]
        vin[ir, jt] = v2 - S.V[b][k]
    return key, rows, vout, vin


def _fill_tables(S: _Search, wanted: dict, pool_size: int):
    """Compute the table rows the next expansion reads."""
    global _S
    _S = S
    tasks = []
    for key, rows in wanted.items():
        T = S.tables[key]
        rows = rows[~T.have[rows]]
        for c in range(0, len(rows), 48):
            tasks.append((key, rows[c:c + 48]))
    if not tasks:
        return
    if pool_size > 1:
        with mp.get_context("fork").Pool(pool_size) as pool:
            for key, rows, vout, vin in pool.imap_unordered(_fill_rows, tasks, chunksize=4):
                T = S.tables[key]
                T.vout[rows], T.vin[rows], T.have[rows] = vout, vin, True
    else:
        for task in tasks:
            key, rows, vout, vin = _fill_rows(task)
            T = S.tables[key]
            T.vout[rows], T.vin[rows], T.have[rows] = vout, vin, True


def _cell_keys(S: _Search, body: np.ndarray, i: np.ndarray, vin: np.ndarray, i_dep=None, code=None) -> np.ndarray:
    """Integer key of (body, time, v_inf cell in the body's local frame)."""
    keys = np.zeros(len(i), dtype=np.int64)
    if S.req.merge == "leg":
        # The last leg fixes v_inf exactly, so merging on it loses nothing on this grid.
        base = len(S.bodies) * len(BRANCHES)
        leg = code % base
        before = (code // base) % base // len(BRANCHES)    # the body this leg left
        return (body.astype(np.int64) << 56) | (i.astype(np.int64) << 38) | (i_dep.astype(np.int64) << 20) | (before << 10) | leg
    if S.req.merge == "speed":
        q = np.clip(np.floor(np.linalg.norm(vin, axis=1) / S.req.v_cell).astype(np.int64), 0, 1023)
        return (body.astype(np.int64) << 56) | (i.astype(np.int64) << 30) | q
    for bi in np.unique(body):
        m = body == bi
        fr = S.frame[S.bodies[bi]][i[m]]
        comp = np.einsum("nij,nj->ni", fr, vin[m])
        q = np.clip(np.floor(comp / S.req.v_cell).astype(np.int64) + 512, 0, 1023)
        keys[m] = (int(bi) << 56) | (i[m].astype(np.int64) << 30) | (q[:, 0] << 20) | (q[:, 1] << 10) | q[:, 2]
    return keys


def _dominance(S: _Search, ch: dict) -> dict:
    """The cheapest label per (body, time, v_inf cell)."""
    if len(ch["i"]) == 0:
        return ch
    if S.req.beam:
        keep = np.argsort(ch["cost"])[:S.req.beam]
        return {k: v[keep] for k, v in ch.items()}
    keys = _cell_keys(S, ch["body"], ch["i"], ch["vin"], ch["i_dep"], ch["code"])
    order = np.lexsort((ch["cost"], keys))
    first = np.ones(len(order), dtype=bool)
    first[1:] = keys[order[1:]] != keys[order[:-1]]
    keep = order[first]
    return {k: v[keep] for k, v in ch.items()}


def _expand(key):
    """Children of the labels at ``a`` over the arcs of one table."""
    S = _S
    a, b, br = key
    L = S.current[a]
    T = S.tables[key]
    body = S.system.body(a)
    rmin = body.radius + body.min_flyby_altitude
    soi = S.system.soi(a)
    ve2 = 2.0 * body.mu / rmin
    base = len(S.bodies) * len(BRANCHES)
    leg_code = S.bodies.index(b) * len(BRANCHES) + br
    bi = S.bodies.index(b)
    flown = L.vin is not None
    n_in = np.linalg.norm(L.vin, axis=1) if flown else None
    out = []
    for j, tj in enumerate(T.tof_idx):
        ia = L.i + tj
        idx = np.nonzero((ia < len(S.t_grid)) & (ia - L.i0 <= S.max_steps))[0]
        if len(idx) == 0:
            continue
        vo = T.vout[L.i[idx], j].astype(np.float64)
        n_out = np.linalg.norm(vo, axis=1)
        if flown:
            # Lower bound of the flyby burn: speed matching at the lowest periapsis.
            lb = np.abs(np.sqrt(n_out ** 2 + ve2) - np.sqrt(n_in[idx] ** 2 + ve2))
        else:
            lb = departure_dv(body.mu, body.radius + S.req.park_altitude, n_out)
        with np.errstate(all="ignore"):
            keep = np.isfinite(n_out) & (L.cost[idx] + lb <= S.bound)
            if flown:
                keep &= lb <= S.req.max_flyby_dv
        idx, vo = idx[keep], vo[keep]
        if len(idx) == 0:
            continue
        if flown:
            with np.errstate(all="ignore"):
                dv, rp = flyby_dv(body.mu, L.vin[idx].astype(np.float64), vo, rmin, iters=14)
            keep = (dv <= S.req.max_flyby_dv) & (L.cost[idx] + dv <= S.bound)
            if S.req.soi_limit:
                keep &= rp <= soi
            idx, dv = idx[keep], dv[keep]
            if len(idx) == 0:
                continue
        else:
            dv = lb[keep]
        vi = T.vin[L.i[idx], j]
        good = np.isfinite(vi).all(axis=1)
        idx, dv, vi = idx[good], dv[good], vi[good]
        if len(idx) == 0:
            continue
        out.append({"i": (L.i[idx] + tj).astype(np.int32), "cost": (L.cost[idx] + dv).astype(np.float32),
                    "vin": vi, "i0": L.i0[idx], "code": L.code[idx] * base + leg_code,
                    "parent": L.parent[idx], "i_dep": L.i[idx],
                    "body": np.full(len(idx), bi, dtype=np.int8)})
    if not out:
        return None
    ch = {k: np.concatenate([o[k] for o in out]) for k in out[0]}
    return _dominance(S, ch), len(ch["i"])


def _decode(S: _Search, code: int, n_legs: int) -> tuple[list, list]:
    base = len(S.bodies) * len(BRANCHES)
    seq, branches = [], []
    for _ in range(n_legs):
        code, leg = divmod(int(code), base)
        bi, br = divmod(leg, len(BRANCHES))
        seq.append(S.bodies[bi])
        branches.append(br)
    return [S.start] + seq[::-1], branches[::-1]


def _forward_search(req: FlyTo, verbose: bool, step: float = 1.0) -> tuple[_Search, dict]:
    """Returns the search state and, per arrival mode, raw candidates
    (delta-v on the grid, sequence, branches, epochs in days)."""
    global _S
    system, start, window, t_last, max_dur, via, dt = resolve(req)
    dt = dt * step
    max_flybys = req.max_flybys if req.max_flybys is not None else default_flybys(system, start, req.dest)
    bodies = list(dict.fromkeys(via + [start, req.dest]))
    K = int(np.ceil((t_last - window[0]) / dt)) + 1
    t_grid = window[0] + dt * np.arange(K)
    S = _Search(req, system, start, window, t_grid, t_last, dt, int(max_dur / dt), bodies, via)
    for n in bodies:
        r, v = system.state(n, t_grid)
        S.R[n], S.V[n] = r, v
        tang = v / np.linalg.norm(v, axis=1, keepdims=True)
        norm = np.cross(r, v)
        norm /= np.linalg.norm(norm, axis=1, keepdims=True)
        S.frame[n] = np.stack([tang, np.cross(norm, tang), norm], axis=1).astype(np.float32)
    for arrive in req.arrive:
        p = make_problem(req, arrive)
        S.problems[arrive] = (p, Evaluator(p), arrival_target(system, req.dest, arrive).mode)

    # Which arcs exist.
    for a in bodies:
        for b in bodies:
            if a == b and (system.period(a) > 0.2 * max_dur or a == req.dest and a not in via):
                continue
            tof_idx = _tof_grid(S, a, b)
            for br in _branches_of(S, a, b, tof_idx):
                revs = BRANCHES[br][0]
                keep = tof_idx
                if revs:
                    a_min = 0.5 * (float(system.members[a].orbit.a) + float(system.members[b].orbit.a))
                    P = 2.0 * np.pi * np.sqrt(a_min ** 3 / system.central.mu)
                    keep = tof_idx[tof_idx * dt > 0.9 * revs * P]
                if len(keep):
                    S.tables[(a, b, br)] = _Table(keep, K)

    n_window = int(np.searchsorted(t_grid, window[1], side="right"))
    i0 = np.arange(n_window, dtype=np.int32)
    S.current = {start: _Labels(i0, np.zeros(n_window, dtype=np.float32), None, i0,
                                np.ones(n_window, dtype=np.int64), np.arange(n_window, dtype=np.int32), i0,
                                np.full(n_window, bodies.index(start), dtype=np.int8))}
    layers = [S.current[start]]
    best = {m: np.inf for m in req.arrive}
    found = {m: [] for m in req.arrive}
    least_arrival = {m: float(S.problems[m][1].arrival_cost(req.dest, np.zeros((1, 3)), S.problems[m][2])[0])
                     for m in req.arrive}
    for depth in range(max_flybys + 1):
        keys = [k for k in S.tables if k[0] in S.current and (depth < max_flybys or k[1] == req.dest)]
        keys = [k for k in keys if k[1] in via or k[1] == req.dest]
        if req.pin:
            keys = [k for k in keys if depth + 1 < len(req.pin) and k[:2] == tuple(req.pin[depth:depth + 2])]
        wanted = {k: np.unique(S.current[k[0]].i) for k in keys}
        _fill_tables(S, wanted, req.workers)
        _S = S
        if req.workers > 1:
            with mp.get_context("fork").Pool(req.workers) as pool:
                results = pool.map(_expand, keys, chunksize=1)
        else:
            results = [_expand(k) for k in keys]
        results = [r for r in results if r is not None]
        if not results:
            break
        generated = sum(r[1] for r in results)
        results = [r[0] for r in results]
        ch = {k: np.concatenate([r[k] for r in results]) for k in results[0]}
        ch = _dominance(S, ch)
        # Complete routes at the destination.
        at_dest = ch["body"] == bodies.index(req.dest)
        if at_dest.any():
            for m in req.arrive:
                p, ev, mode = S.problems[m]
                total = ch["cost"][at_dest].astype(np.float64) + ev.arrival_cost(
                    req.dest, ch["vin"][at_dest].astype(np.float64), mode)
                best[m] = min(best[m], float(total.min()))
                found[m].append((depth + 1, len(layers), np.nonzero(at_dest)[0], total))
        if np.isfinite(max(best.values())):
            S.bound = min(S.bound, max(best[m] - least_arrival[m] for m in req.arrive) + req.bound_margin)
        keep = ch["cost"] <= S.bound
        layer = _Labels(**ch)
        layers.append(layer)
        # The next expansion only sees labels that can still pay off.
        S.current = {}
        for bi in np.unique(ch["body"][keep]):
            name = bodies[bi]
            if name not in via:
                continue
            m = np.nonzero(keep & (ch["body"] == bi))[0]
            S.current[name] = _Labels(ch["i"][m], ch["cost"][m], ch["vin"][m], ch["i0"][m], ch["code"][m],
                                      m.astype(np.int32), ch["i_dep"][m], ch["body"][m])
        n_cur = sum(len(v.i) for v in S.current.values())
        S.stats.append({"depth": depth + 1, "generated": generated, "labels": len(ch["i"]), "expanded_next": n_cur,
                        "sequences": len(np.unique(ch["code"])), "bound_ms": float(S.bound),
                        "grid_best_ms": {m: float(best[m]) for m in req.arrive}})
        if verbose:
            print(f"depth {depth + 1}: {len(ch['i'])} labels, {n_cur} expanded next; best "
                  + ", ".join(f"{m} {best[m] / 1e3:.2f}" for m in req.arrive) + " km/s", flush=True)
        if not S.current:
            break

    # Raw candidates: best per (route, departure season), with epochs traced back through the layers.
    season = max(int(60.0 * DAY / dt), 1)
    raw: dict = {}
    for m in req.arrive:
        rows = []
        for n_legs, layer_k, idx, total in found[m]:
            order = np.argsort(total)
            lay = layers[layer_k]
            seen = set()
            for o in order:
                c = idx[o]
                sig = (int(lay.code[c]), int(lay.i0[c]) // season)
                if sig in seen:
                    continue
                seen.add(sig)
                rows.append((float(total[o]), n_legs, layer_k, int(c)))
                if len(seen) >= 4 * req.candidates:
                    break
        rows.sort(key=lambda r: r[0])
        # Grid costs of long sequences are noisy (each flyby can look a few hundred m/s dearer than
        # it is once refined), so half of the refinement is shared out among the numbers of flybys
        # and the other half goes by rank.
        # Without the share every place goes by rank, so the number of candidates stays the same.
        share = max(req.candidates // (2 * (max_flybys + 1)), 4) if req.share_flybys else 0
        chosen, spare, per_route, per_depth = [], [], {}, {}
        for row in rows:
            code = int(layers[row[2]].code[row[3]])
            per_route[code] = per_route.get(code, 0) + 1
            if per_route[code] > req.per_route:
                continue
            per_depth[row[1]] = per_depth.get(row[1], 0) + 1
            (chosen if per_depth[row[1]] <= share else spare).append(row)
        chosen += spare[:max(req.candidates - len(chosen), 0)]
        out = []
        for g, n_legs, layer_k, c in chosen:
            seq, branches = _decode(S, int(layers[layer_k].code[c]), n_legs)
            tofs = []
            kk, cc = layer_k, c
            i0_c = int(layers[kk].i0[c])
            while kk > 0:
                lay = layers[kk]
                tofs.append((int(lay.i[cc]) - int(lay.i_dep[cc])) * dt / DAY)
                cc = int(lay.parent[cc])
                kk -= 1
            out.append((g, seq, branches, np.array([t_grid[i0_c] / DAY] + tofs[::-1])))
        raw[m] = out
    return S, raw


# ---------------------------------------------------------------- refinement
def differential_evolution(f, lo: np.ndarray, hi: np.ndarray, x0: np.ndarray | None, pop: int, gens: int,
                           rng: np.random.Generator) -> tuple[np.ndarray, float]:
    """Vectorised DE/best-or-rand/1/bin: ``f`` takes a batch (n, dim)."""
    dim = len(lo)
    X = lo + rng.random((pop, dim)) * (hi - lo)
    if x0 is not None:
        X[0] = np.clip(x0, lo, hi)
    c = f(X)
    for _ in range(gens):
        a, b, d = (rng.integers(0, pop, pop) for _ in range(3))
        base = np.where(rng.random((pop, 1)) < 0.5, X[np.argmin(c)][None, :], X[a])
        V = base + rng.uniform(0.4, 0.9, (pop, 1)) * (X[b] - X[d])
        mask = rng.random((pop, dim)) < 0.9
        mask[np.arange(pop), rng.integers(0, dim, pop)] = True
        U = np.clip(np.where(mask, V, X), lo, hi)
        cu = f(U)
        better = cu <= c
        X[better], c[better] = U[better], cu[better]
    k = int(np.argmin(c))
    return X[k].copy(), float(c[k])


def _epoch_bounds(problem: RouteProblem, x: np.ndarray, width: float, t_last_days: float):
    lo = x - width
    hi = x + width
    lo[0] = max(lo[0], problem.window[0] / DAY)
    hi[0] = min(hi[0], problem.window[1] / DAY)
    lo[1:] = np.maximum(lo[1:], 1.0)
    return lo, hi


def _objective(problem, seq, branches, modes, t_last_days: float):
    def f(X):
        c = route_cost(problem, seq, branches, modes, X)
        over = (X[:, 1:].sum(axis=1) > problem.max_duration / DAY) | (X.sum(axis=1) > t_last_days)
        return np.where(over, np.inf, c)
    return f


REFINE_BOXES = ((2.5, 60), (0.8, 50), (0.2, 40), (0.03, 30))      # (half-width in grid steps, generations)
POLISH_BOXES = ((16.0, 240), (4.0, 120), (1.0, 80), (0.2, 60), (0.03, 40))


def refine_route(problem: RouteProblem, seq, branches, modes, x0: np.ndarray, dt_days: float, t_last_days: float,
                 seed: int = 0, boxes=REFINE_BOXES, pop_factor: int = 1) -> tuple[np.ndarray, float]:
    """DE in shrinking boxes around a solution; the first DE keeps x0, so the result is never worse."""
    rng = np.random.default_rng(seed)
    f = _objective(problem, seq, branches, modes, t_last_days)
    x, c = x0.copy(), float("inf")
    dim = len(x)
    for width, gens in boxes:
        lo, hi = _epoch_bounds(problem, x.copy(), width * dt_days, t_last_days)
        x, c = differential_evolution(f, lo, hi, x, (16 + 10 * dim) * pop_factor, gens, rng)
    return x, c


def polish_plan(problem: RouteProblem, plan: RoutePlan, dt_days: float, t_last_days: float, seed: int = 0) -> RoutePlan:
    """A wider and longer search around a finished route: the first boxes can settle in a
    neighbouring basin of the same sequence (Pluto: 29 m/s)."""
    x0 = np.array([plan.legs[0].t_dep / DAY] + [(l.t_arr - l.t_dep) / DAY for l in plan.legs])
    x, c = refine_route(problem, plan.sequence, plan.info["branches"], plan.info["modes"], x0, dt_days, t_last_days, seed,
                        POLISH_BOXES, 3)
    if not np.isfinite(c) or c >= plan.dv_total:
        return plan
    better = build_plan(problem, plan.sequence, plan.info["branches"], plan.info["modes"], x)
    if not better.legs or better.dv_total >= plan.dv_total or not arcs_close(problem, better):
        return plan
    better.info["grid_dv_ms"] = plan.info.get("grid_dv_ms")
    return better


def _polish_task(task):
    m, plan, k = task
    S = _S
    return m, k, polish_plan(S.problems[m][0], plan, S.dt / DAY * S.req.box_scale, S.t_last / DAY, S.req.seed + k)


def _refine_task(task):
    m, g, seq, branches, x0, dt_days, k = task
    S = _S
    p, _, mode = S.problems[m]
    modes = ["start"] + ["flyby"] * (len(seq) - 2) + [mode]
    x, c = refine_route(p, seq, branches, modes, x0, dt_days, S.t_last / DAY, S.req.seed + k)
    return m, seq, branches, modes, x, c, g


@dataclass
class MinFuelResult:
    request: FlyTo
    plans: dict                  # arrival -> RoutePlan candidates, cheapest first
    problems: dict               # arrival -> RouteProblem
    dt_days: float
    via: list
    stats: dict = field(default_factory=dict)

    def best(self, arrive: str | None = None) -> RoutePlan | None:
        ps = self.plans.get(arrive or self.request.arrive[0]) or []
        return ps[0] if ps else None

    def direct(self, arrive: str | None = None) -> RoutePlan | None:
        for p in self.plans.get(arrive or self.request.arrive[0]) or []:
            if len(p.sequence) == 2:
                return p
        return None

    def tradeoff(self, arrive: str | None = None) -> list[RoutePlan]:
        """The routes found that no cheaper route also beats on flight time, cheapest first."""
        out = []
        for p in self.plans.get(arrive or self.request.arrive[0]) or []:
            if not out or p.duration < out[-1].duration:
                out.append(p)
        return out


def plan_min_fuel(req: FlyTo, verbose: bool = False) -> MinFuelResult:
    """Cheapest route per arrival mode (with the other sequences found, for comparison)."""
    global _S, SOI_LIMIT
    if isinstance(req.arrive, str):
        req.arrive = (req.arrive,)
    SOI_LIMIT = req.soi_limit
    tasks, seen, stats = [], set(), {}
    for step in req.grids:
        S, raw = _forward_search(req, verbose, step)
        stats[step] = S.stats
        S.tables = {}
        S.current = {}
        for m, rows in raw.items():
            for g, seq, br, x0 in rows:
                sig = (m, tuple(seq), tuple(br), int(x0[0] // 20))
                if sig not in seen:
                    seen.add(sig)
                    tasks.append((m, g, seq, br, x0, S.dt / DAY * req.box_scale, len(tasks)))
    _S = S
    if req.workers > 1 and len(tasks) > 1:
        with mp.get_context("fork").Pool(req.workers) as pool:
            done = pool.map(_refine_task, tasks, chunksize=1)
    else:
        done = [_refine_task(t) for t in tasks]
    plans: dict = {m: [] for m in req.arrive}
    for m, seq, branches, modes, x, c, g in done:
        if not np.isfinite(c):
            continue
        plan = build_plan(S.problems[m][0], seq, branches, modes, x)
        if plan.legs and arcs_close(S.problems[m][0], plan):
            plan.info["grid_dv_ms"] = round(g, 1)
            plans[m].append(plan)
    for m in plans:
        # One entry per sequence and arc shape: its cheapest epochs.
        plans[m].sort(key=lambda p: p.dv_total)
        seen, uniq = set(), []
        for p in plans[m]:
            sig = (tuple(p.sequence), tuple(p.info["branches"]))
            if sig not in seen:
                seen.add(sig)
                uniq.append(p)
        plans[m] = uniq
    stats["before_polish_ms"] = {m: (plans[m][0].dv_total if plans[m] else None) for m in plans}
    # The front runners get a wider search before the final ranking.
    tasks = [(m, p, k) for m in plans for k, p in enumerate(plans[m][:req.polish])]
    if req.workers > 1 and len(tasks) > 1:
        with mp.get_context("fork").Pool(req.workers) as pool:
            done = pool.map(_polish_task, tasks, chunksize=1)
    else:
        done = [_polish_task(t) for t in tasks]
    for m, k, p in done:
        plans[m][k] = p
    for m in plans:
        uniq = sorted(plans[m], key=lambda p: p.dv_total)
        # A near tie goes to the route with fewer flybys.
        if uniq:
            close = [p for p in uniq if p.dv_total <= uniq[0].dv_total + req.simpler_within]
            pick = min(close, key=lambda p: (len(p.sequence), p.dv_total))
            uniq.remove(pick)
            uniq.insert(0, pick)
        plans[m] = uniq
    return MinFuelResult(req, plans, {m: S.problems[m][0] for m in req.arrive}, S.dt / DAY / req.grids[-1], S.via, stats)


# ------------------------------------------------------------ verification
def _retarget(fly, ym: np.ndarray, tm: float, r_t: np.ndarray, t_arr: float, mu: float) -> tuple[float, float]:
    """Burn at (ym, tm) that still reaches r_t at t_arr: Gauss-Newton on the N-body flight with
    two-body Jacobians, a line search, and no step along directions without authority.
    Returns (burn, final miss)."""
    def miss(b):
        y = ym.copy()
        y[3:] += b
        return r_t - fly(y, tm, t_arr)[:3]

    burn = np.zeros(3)
    e = miss(burn)
    err = float(np.linalg.norm(e))
    for _ in range(10):
        if err < 1e3:
            break
        v = ym[3:] + burn
        base, _ = kepler.propagate(ym[:3], v, t_arr - tm, mu)
        J = np.zeros((3, 3))
        for k in range(3):
            d = np.zeros(3)
            d[k] = 0.1
            J[:, k] = (kepler.propagate(ym[:3], v + d, t_arr - tm, mu)[0] - base) / 0.1
        U, sv, Vt = np.linalg.svd(J)
        use = sv > 1e-3 * sv[0]
        step = Vt[use].T @ ((U[:, use].T @ e) / sv[use])
        for scale in (1.0, 0.5, 0.25, 0.125):
            e2 = miss(burn + scale * step)
            err2 = float(np.linalg.norm(e2))
            if err2 < err:
                burn, e, err = burn + scale * step, e2, err2
                break
        else:
            break
    return float(np.linalg.norm(burn)), err


def verify_route(problem: RouteProblem, plan: RoutePlan, rtol: float = 1e-9) -> dict:
    """Independent check of a plan.

    Each arc is propagated two-body (it must close on the next body), then with
    all other planets' gravity: the uncorrected miss, and the cheapest course
    correction that still reaches the body (``_retarget``; handles whole-revolution
    arcs, which ``verify_nbody`` does not). Each flyby: periapsis above the limit and hyperbola turn equal to the
    turn between the v_inf vectors, up to what a burn pays for.
    """
    from scipy.integrate import solve_ivp
    sys_ = problem.system
    mu = sys_.central.mu
    legs = []
    for l in plan.legs:
        r0 = sys_.position(l.frm, l.t_dep)
        r_t = sys_.position(l.to, l.t_arr)
        rk, _ = kepler.propagate(r0, l.v_dep, l.t_arr - l.t_dep, mu)
        bodies = [b for b in sys_.primaries() if b not in (l.frm, l.to)]

        def rhs(t, y):
            return np.concatenate([y[3:], sys_.gravity(y[None, :3], t, bodies)[0]])

        def fly(y0, t0, t1):
            return solve_ivp(rhs, (t0, t1), y0, rtol=rtol, atol=1.0, method="DOP853").y[:, -1]

        y0 = np.concatenate([r0, l.v_dep])
        miss = None
        tries = []
        # Half-way can be a bad place: when the rest of the arc spans ~180 deg the burn has no
        # authority out of the plane. A real navigator would burn elsewhere, and so does this.
        for frac in RETARGET_AT:
            tm = l.t_dep + frac * (l.t_arr - l.t_dep)
            ym = fly(y0, l.t_dep, tm)
            if miss is None:
                miss = float(np.linalg.norm(fly(ym, tm, l.t_arr)[:3] - r_t))
            burn, err = _retarget(fly, ym, tm, r_t, l.t_arr, mu)
            tries.append((err >= 1e3, burn if err < 1e3 else err, burn, err, frac))
            if err < 1e3 and burn < 20.0:
                break
        _, _, burn, err, frac = min(tries, key=lambda x: x[:2])
        legs.append({"leg": f"{l.frm}->{l.to}", "two_body_closure_km": round(float(np.linalg.norm(rk - r_t)) / 1e3, 3),
                     "uncorrected_miss_km": round(miss / 1e3, 1), "midcourse_tcm_ms": round(burn, 2),
                     "retarget_at": frac, "corrected_miss_km": round(err / 1e3, 3)})
    flybys = []
    for k in range(1, len(plan.legs)):
        prev, nxt = plan.legs[k - 1], plan.legs[k]
        b = sys_.body(nxt.frm)
        a_, b_ = np.linalg.norm(prev.vinf_in), np.linalg.norm(nxt.vinf_out)
        delta = float(np.arccos(np.clip(prev.vinf_in @ nxt.vinf_out / (a_ * b_), -1.0, 1.0)))
        rp = nxt.flyby_rp
        turn = float(np.arcsin(1.0 / (1.0 + rp * a_ * a_ / b.mu)) + np.arcsin(1.0 / (1.0 + rp * b_ * b_ / b.mu)))
        flybys.append({"body": nxt.frm, "date": _stamp(sys_, nxt.t_dep), "altitude_km": round((rp - b.radius) / 1e3, 1),
                       "min_altitude_km": round(b.min_flyby_altitude / 1e3, 1), "soi_km": round(sys_.soi(nxt.frm) / 1e3, 1),
                       "dv_ms": round(nxt.dv_dep, 2),
                       "vinf_in_kms": round(float(a_) / 1e3, 3), "vinf_out_kms": round(float(b_) / 1e3, 3),
                       "turn_needed_deg": round(np.degrees(delta), 3), "turn_of_hyperbola_deg": round(np.degrees(turn), 3)})
    tcm = sum(x["midcourse_tcm_ms"] for x in legs)
    ok = all(x["two_body_closure_km"] < 100.0 and x["corrected_miss_km"] < 1.0 for x in legs) and \
        all(f["min_altitude_km"] - 0.01 <= f["altitude_km"] <= f["soi_km"] for f in flybys)
    return {"legs": legs, "flybys": flybys, "tcm_total_ms": round(tcm, 2), "passed": bool(ok)}


def best_verified(result: MinFuelResult, arrive: str, tries: int = 4, within: float = 150.0) -> tuple:
    """The route to fly and its check: the cheapest counting its course corrections, among
    the routes that pass ``verify_route``. It goes to the front of the result's list."""
    plans = result.plans.get(arrive) or []
    if not plans:
        return None, None
    problem = result.problems[arrive]
    scored = []
    for k, p in enumerate(plans):
        if k >= tries and scored:
            break
        if scored and p.dv_total > plans[0].dv_total + within:
            break
        c = verify_route(problem, p)
        if c["passed"]:
            scored.append((p.dv_total + c["tcm_total_ms"], k, p, c))
    if not scored:
        return plans[0], verify_route(problem, plans[0])
    pick = min(scored, key=lambda x: x[0])
    if pick[0] > scored[0][0] - result.request.simpler_within:
        pick = scored[0]
    plans.remove(pick[2])
    plans.insert(0, pick[2])
    return pick[2], pick[3]


def _stamp(system: PlanetarySystem, t: float) -> str:
    return date_from_t(t)[:10] if system.central.name == "sun" else f"day {t / DAY:.2f}"


def _span(system: PlanetarySystem, seconds: float) -> str:
    return f"{seconds / YEAR:.2f} yr" if system.central.name == "sun" else f"{seconds / DAY:.1f} d"


def report(result: MinFuelResult, arrive: str, check: dict | None = None, others: int = 6) -> str:
    """The cheapest route as text."""
    problem = result.problems[arrive]
    plan = result.best(arrive)
    budget = problem.budget
    system = problem.system
    t = problem.target(result.request.dest)
    dv0 = budget.dv_left(budget.initial())
    prop0 = sum(s.prop for s in budget.stages)
    head = f"{problem.start} -> {result.request.dest}, arrive: {arrive}"
    if arrive == "orbit":
        head += f" ({t.orbit_altitude / 1e3:.0f} x {t.apo_altitude / 1e3:.0f} km)"
    lines = [head, f"rocket {result.request.rocket}: {dv0:.0f} m/s, {prop0:.0f} kg of propellant; "
             f"search step {result.dt_days:.2f} d, flybys tried at {', '.join(result.via) or 'none'}"]
    if plan is None:
        lines.append("no route found in this window and flight-time limit")
        return "\n".join(lines)
    s = summarize(problem, plan, check)
    fuel = s["propellant"]
    lines += ["", "route   " + " > ".join(plan.sequence),
              f"depart  {s['depart']}   arrive {s['arrive']}   ({_span(system, plan.duration)})",
              f"delta-v {plan.dv_total:.0f} m/s" + (f" + {check['tcm_total_ms']:.0f} m/s mid-course" if check else "")]
    if not fuel["feasible"]:
        lines.append(f"NOT FEASIBLE with this rocket: {fuel['shortfall_ms']:.0f} m/s short")
    else:
        burn = s["propellant_with_tcm"] if check else fuel
        lines.append(f"propellant {burn['total_kg']:.0f} kg of {prop0:.0f} kg ("
                     + ", ".join(f"{k} {v:.0f}" for k, v in burn["by_stage_kg"].items()) + ")")
    direct = result.direct(arrive)
    if direct is not None and direct is not plan:
        d = propellant_used(budget, direct.dv_total)
        if d["feasible"] and fuel["feasible"]:
            lines.append(f"direct  {direct.dv_total:.0f} m/s, {d['total_kg']:.0f} kg, "
                         f"{_span(system, direct.duration)}: the route saves {d['total_kg'] - fuel['total_kg']:.0f} kg")
        else:
            lines.append(f"direct  {direct.dv_total:.0f} m/s, {_span(system, direct.duration)}"
                         + ("" if d["feasible"] else ": beyond this rocket"))
    w = max(len(l["from"] + l["to"]) for l in s["legs"]) + 5
    lines += ["", f"{'leg':<{w}}{'depart':<14}{'arrive':<14}{'days':>7}{'v_inf out':>11}{'v_inf in':>10}{'burn dep':>10}{'burn arr':>10}  arc"]
    for l in s["legs"]:
        lines.append(f"{l['from'] + ' > ' + l['to']:<{w}}{l['depart']:<14}{l['arrive']:<14}{l['tof_days']:>7.1f}"
                     f"{l['vinf_out_kms']:>11.2f}{l['vinf_in_kms']:>10.2f}{l['dv_dep_ms']:>10.0f}{l['dv_arr_ms']:>10.0f}  {l['arc']}")
    if check:
        lines += ["", "check: " + ("passed" if check["passed"] else "FAILED")
                  + " (N-body flight of each arc, mid-course retargeting, flyby geometry)"]
        for f in check["flybys"]:
            lines.append(f"  flyby {f['body']:<{w - 8}}{f['date']:<12}altitude {f['altitude_km']:>9.0f} km (min {f['min_altitude_km']:.0f})"
                         f"  burn {f['dv_ms']:.0f} m/s")
    rest = [p for p in result.tradeoff(arrive) if p is not plan][:others]
    if rest:
        lines += ["", "faster routes found, for more propellant:"]
        for p in rest:
            q = summarize(problem, p)
            burn = f"{q['propellant']['total_kg']:.0f} kg" if q["propellant"]["feasible"] else "beyond rocket"
            lines.append(f"  {p.dv_total:>7.0f} m/s {burn:>14} {_span(system, p.duration):>9}  {q['depart']:<11} "
                         + " > ".join(p.sequence))
    return "\n".join(lines)


def summarize(problem: RouteProblem, plan: RoutePlan, check: dict | None = None) -> dict:
    """A plan as plain data: legs, delta-v and the propellant it burns."""
    fuel = propellant_used(problem.budget, plan.dv_total)
    calendar = problem.system.central.name == "sun"
    fmt = (lambda t: date_from_t(t)[:10]) if calendar else (lambda t: f"day {t / DAY:.2f}")
    out = {
        "route": plan.sequence, "dv_total_ms": round(plan.dv_total, 1), "propellant": fuel,
        "depart": fmt(plan.legs[0].t_dep), "arrive": fmt(plan.legs[-1].t_arr),
        "duration_days": round(plan.duration / DAY, 1), "duration_years": round(plan.duration / YEAR, 2),
        "epochs_days": [plan.legs[0].t_dep / DAY] + [(l.t_arr - l.t_dep) / DAY for l in plan.legs],
        "branches": plan.info.get("branches"), "modes": plan.info.get("modes"),
        "legs": [{"from": l.frm, "to": l.to, "depart": fmt(l.t_dep), "arrive": fmt(l.t_arr),
                  "tof_days": round((l.t_arr - l.t_dep) / DAY, 1),
                  "vinf_out_kms": round(float(np.linalg.norm(l.vinf_out)) / 1e3, 3),
                  "vinf_in_kms": round(float(np.linalg.norm(l.vinf_in)) / 1e3, 3),
                  "dv_dep_ms": round(l.dv_dep, 1), "dv_arr_ms": round(l.dv_arr, 1), "arc": l.note} for l in plan.legs],
    }
    if check is not None:
        out["check"] = check
        out["propellant_with_tcm"] = propellant_used(problem.budget, plan.dv_total + check["tcm_total_ms"])
    return out
