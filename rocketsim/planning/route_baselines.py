# SPDX-License-Identifier: BSD-3-Clause
"""Two-level baselines of the least-propellant planner (``planning.min_fuel``).

The usual way to plan a gravity-assist route with a free flyby sequence is a
two-level search: an outer, discrete search over the sequence of bodies (and
here the arc shape of each leg), and for every sequence it proposes an inner,
continuous optimisation of the epochs (departure date and times of flight).
Both baselines below are of that kind and run on the planner's own costs
(``route_cost``: patched conics, the same departure, flyby and arrival burns,
the same sphere-of-influence rule), so a difference in the result is a
difference of the search, not of the model:

  hoc_ga    hybrid optimal control in the manner of Englander's outer-loop
            genetic algorithm: a chromosome is the arc shape of the last leg
            and one gene per possible flyby, each either empty or a (body, arc
            shape) pair, so the sequence length varies; tournament selection,
            uniform crossover, gene mutation, one elite. A sequence's fitness
            is the delta-v of an inner differential evolution on its epochs.
  enum_de   exhaustive enumeration: every sequence by rising number of flybys,
            in random order within a length, each with the same inner
            differential evolution, until the budget runs out.

The budget is CPU time spent in the inner optimisations (summed over the worker
processes), so the baselines can be given the CPU time the planner took
(``cpu_seconds`` around ``plan_min_fuel``). The best sequences found then get
the planner's own last steps -- epoch refinement in shrinking boxes, the wider
polish of the front runners and the N-body check (``verify_route``) -- whose
CPU time comes on top of the budget. The result is a ``MinFuelResult`` like the
planner's, so ``best_verified``, ``report`` and ``summarize`` apply.

    from rocketsim.planning.min_fuel import FlyTo, best_verified, summarize
    from rocketsim.planning.route_baselines import plan_hoc_ga
    req = FlyTo("mars", ("orbit",), window=("2026-11-01", "2036-11-01"), workers=4)
    res = plan_hoc_ga(req, budget_s=600.0)
    plan, check = best_verified(res, "orbit")

Ported from the baselines of the least-propellant route study (ESLS).
"""
from __future__ import annotations

import multiprocessing as mp
import resource
import time
from dataclasses import dataclass

import numpy as np

from ..constants import DAY
from . import min_fuel as mf
from .min_fuel import (BRANCHES, FlyTo, MinFuelResult, arcs_close, build_plan, default_flybys,
                       differential_evolution, make_problem, polish_plan, refine_route, resolve, route_cost,
                       verify_route)
from .route import hohmann_tof

INNER_GENS = 120            # generations of the inner differential evolution
GA_POP = 48                 # chromosomes per generation of hoc_ga
GA_STALL = 25               # hoc_ga stops after this many generations without a new sequence
ENUM_PERMUTE = 1 << 22      # enum_de shuffles up to this many sequences of one length, samples beyond
NONE = -1                   # an empty flyby gene


def cpu_seconds() -> float:
    """CPU time of this process and of its finished children (user + system) [s]."""
    a, b = resource.getrusage(resource.RUSAGE_SELF), resource.getrusage(resource.RUSAGE_CHILDREN)
    return a.ru_utime + a.ru_stime + b.ru_utime + b.ru_stime


@dataclass
class _Context:
    """What the outer search and the forked workers read."""
    req: FlyTo
    problem: object
    system: object
    start: str
    dest: str
    mode: str
    window: tuple
    t_last: float
    max_dur: float
    via: list
    dt: float
    max_flybys: int
    genes: list                 # (body, arc shape) of a flyby gene


_C: _Context | None = None      # read by the forked workers


def _context(req: FlyTo, arrive: str) -> _Context:
    system, start, window, t_last, max_dur, via, dt = resolve(req)
    problem = make_problem(req, arrive)
    flybys = req.max_flybys if req.max_flybys is not None else default_flybys(system, start, req.dest)
    return _Context(req, problem, system, start, req.dest, problem.target(req.dest).mode, window, t_last, max_dur,
                    via, dt, flybys, [(b, k) for b in via for k in range(len(BRANCHES))])


def _box(seq) -> tuple[np.ndarray, np.ndarray]:
    """Search box of the epochs: departure in the window, each time of flight in the
    planner's range (0.25-4 Hohmann times, 1.1-8 back to the same body) [days]."""
    C = _C
    lo, hi = [C.window[0] / DAY], [C.window[1] / DAY]
    for a, b in zip(seq[:-1], seq[1:]):
        th = hohmann_tof(C.system, a, b) / DAY
        lo.append(th * (1.1 if a == b else 0.25))
        hi.append(th * (8.0 if a == b else 4.0))
    return np.array(lo), np.array(hi)


def _inner(task):
    """Best delta-v and epochs of one sequence: task = (flyby bodies, arc shapes, seed)."""
    flybys, branches, seed = task
    C = _C
    c0 = time.process_time()
    seq = [C.start] + list(flybys) + [C.dest]
    modes = ["start"] + ["flyby"] * len(flybys) + [C.mode]
    lo, hi = _box(seq)
    max_days, last_days = C.max_dur / DAY, C.t_last / DAY

    def f(X):
        c = route_cost(C.problem, seq, list(branches), modes, X)
        return np.where((X[:, 1:].sum(1) > max_days) | (X.sum(1) > last_days), np.inf, c)

    x, c = differential_evolution(f, lo, hi, None, 16 + 10 * len(lo), INNER_GENS, np.random.default_rng(seed))
    return float(c), seq, list(branches), modes, x, time.process_time() - c0


def _shape(a, b, k):
    """Arc shape k on a leg from a to b. Two whole revolutions only return to one body, as in the planner."""
    revs, side = BRANCHES[k]
    return k if a == b or revs <= 1 else BRANCHES.index((1, side))


def _decode(g) -> tuple[list, list]:
    """A chromosome (shape of the last leg, then a gene or NONE per flyby) to its flyby bodies and arc shapes."""
    C = _C
    genes = [C.genes[k] for k in g[1:] if k != NONE]
    bodies = [b for b, _ in genes]
    seq = [C.start] + bodies + [C.dest]
    return bodies, [_shape(a, b, k) for a, b, k in zip(seq[:-1], seq[1:], [k for _, k in genes] + [int(g[0])])]


def _fresh(rng, count: int, flybys: int) -> np.ndarray:
    """Random chromosomes. A flyby gene is empty with probability one half, which spreads the sequence lengths."""
    F = rng.integers(0, len(_C.genes), (count, flybys))
    F[rng.random((count, flybys)) < 0.5] = NONE
    return np.column_stack([rng.integers(0, len(BRANCHES), count), F])


def _evaluate(keys, memo, rng, run, state):
    """Inner optimisation of the sequences not seen yet; returns how many were new."""
    todo = [k for k in dict.fromkeys(keys) if k not in memo]
    tasks = [(k[0], k[1], int(rng.integers(1 << 31))) for k in todo]
    for k, r in zip(todo, run(tasks)):
        memo[k] = r[:5]
        state["spent"] += r[5]
        state["evals"] += 1
    return len(todo)


def _hoc_ga(budget: float, seed: int, run, log: list, verbose: bool) -> tuple[dict, dict]:
    rng = np.random.default_rng(seed)
    n, pop = _C.max_flybys, GA_POP
    P = _fresh(rng, pop, n)
    memo, state = {}, {"spent": 0.0, "evals": 0}
    best, stall, gen = np.inf, 0, 0
    while True:
        keys = [tuple(map(tuple, _decode(p))) for p in P]
        new = _evaluate(keys, memo, rng, run, state)
        fit = np.array([memo[k][0] for k in keys])
        best = min(best, float(fit.min()))
        log.append((state["spent"], best, state["evals"]))
        gen += 1
        stall = 0 if new else stall + 1
        if verbose:
            print(f"hoc_ga gen {gen}: {state['evals']} sequences, {state['spent']:.0f} s CPU, best {best:.0f} m/s", flush=True)
        if state["spent"] > budget or stall >= GA_STALL:
            break
        # Tournament of three, uniform crossover, gene mutation, one elite.
        Q = [P[int(np.argmin(fit))].copy()]
        while len(Q) < pop:
            a, b = (P[min(rng.integers(0, pop, 3), key=lambda j: fit[j])] for _ in range(2))
            c = np.where(rng.random(n + 1) < 0.5, a, b)
            mut = rng.random(n + 1) < 0.15
            c[mut] = _fresh(rng, 1, n)[0][mut]
            Q.append(c)
        P = np.array(Q)
    state["generations"] = gen
    return memo, state


def _enum_de(budget: float, seed: int, run, log: list, verbose: bool, chunk: int) -> tuple[dict, dict]:
    rng = np.random.default_rng(seed)
    memo, state = {}, {"spent": 0.0, "evals": 0}
    best = np.inf
    G, S = len(_C.genes), len(BRANCHES)
    for depth in range(_C.max_flybys + 1):
        # Every chromosome of this length in random order, as indices decoded digit by digit:
        # a permutation of them, or past ENUM_PERMUTE (Mercury, seven flybys: ~1e9) indices drawn
        # without replacement, as only a few thousand sequences fit in any budget.
        total = S * G ** depth
        order = rng.permutation(total) if total <= ENUM_PERMUTE else None
        seen: set = set()
        for c in range(0, total, chunk):
            if order is not None:
                idx = order[c:c + chunk]
            else:
                idx = []
                while len(idx) < min(chunk, total - c):
                    i = int(rng.integers(total))
                    if i not in seen:
                        seen.add(i)
                        idx.append(i)
            chroms = []
            for i in idx:
                i = int(i)
                genes = []
                for _ in range(depth):
                    i, gk = divmod(i, G)
                    genes.append(gk)
                chroms.append([i] + genes[::-1])
            keys = [tuple(map(tuple, _decode(g))) for g in chroms]
            _evaluate(keys, memo, rng, run, state)
            best = min([best] + [memo[k][0] for k in keys])
            log.append((state["spent"], best, state["evals"]))
            if verbose and len(log) % 10 == 0:
                print(f"enum_de {depth} flybys: {state['evals']} sequences, {state['spent']:.0f} s CPU, best {best:.0f} m/s",
                      flush=True)
            if state["spent"] > budget:
                state["depth"] = depth
                return memo, state
    state["depth"] = _C.max_flybys
    state["exhausted"] = True
    return memo, state


def finish(memo: dict, seed: int) -> tuple:
    """The planner's last steps on the best routes found: epoch refinement of the 8 best,
    the wider polish of the 4 best, and the N-body check; the route that passes with
    the least delta-v plus course corrections wins. Returns (plan, check, plans)."""
    C = _C
    rows = sorted((r for r in memo.values() if np.isfinite(r[0])), key=lambda r: r[0])[:8]
    plans = []
    for c, seq, branches, modes, x in rows:
        x2, c2 = refine_route(C.problem, seq, branches, modes, x, C.dt / DAY, C.t_last / DAY, seed)
        plan = build_plan(C.problem, seq, branches, modes, x2 if c2 <= c else x)
        if plan.legs and arcs_close(C.problem, plan):
            plans.append(plan)
    plans.sort(key=lambda p: p.dv_total)
    plans = [polish_plan(C.problem, p, C.dt / DAY, C.t_last / DAY, seed + k) for k, p in enumerate(plans[:4])] + plans[4:]
    plans.sort(key=lambda p: p.dv_total)
    scored = []
    for p in plans[:4]:
        chk = verify_route(C.problem, p)
        if chk["passed"]:
            scored.append((p.dv_total + chk["tcm_total_ms"], p, chk))
    if not scored:
        return (plans[0], verify_route(C.problem, plans[0]), plans) if plans else (None, None, plans)
    _, p, chk = min(scored, key=lambda s: s[0])
    return p, chk, plans


def _plan(method: str, req: FlyTo, budget_s: float, seed: int | None, verbose: bool) -> MinFuelResult:
    global _C
    if isinstance(req.arrive, str):
        req.arrive = (req.arrive,)
    seed = req.seed if seed is None else seed
    mf.SOI_LIMIT = req.soi_limit                     # route_cost reads it, here and in the workers
    plans, problems, stats = {}, {}, {}
    workers = max(int(req.workers), 1)
    for arrive in req.arrive:
        _C = _context(req, arrive)
        problems[arrive] = _C.problem
        log: list = []
        t0, c0 = time.time(), cpu_seconds()
        budget = budget_s / len(req.arrive)
        pool = mp.get_context("fork").Pool(workers) if workers > 1 else None
        try:
            run = (lambda tasks: pool.map(_inner, tasks, chunksize=1)) if pool else (lambda tasks: list(map(_inner, tasks)))
            if method == "hoc_ga":
                memo, state = _hoc_ga(budget, seed, run, log, verbose)
            else:
                memo, state = _enum_de(budget, seed, run, log, verbose, 4 * workers)
        finally:
            if pool is not None:
                pool.close()
                pool.join()
        t1 = time.time()
        plan, check, finished = finish(memo, seed)
        plans[arrive] = [plan] if plan is not None else []
        finite = [r[0] for r in memo.values() if np.isfinite(r[0])]
        stats[arrive] = {"method": method, "cpu_budget_s": budget, "search_cpu_s": state["spent"],
                         "sequences_tried": state["evals"], "search_wall_s": t1 - t0, "finish_wall_s": time.time() - t1,
                         "total_cpu_s": cpu_seconds() - c0, "search_best_ms": min(finite) if finite else None,
                         "genes": len(_C.genes), "check": check, "log": log[-200:],
                         "others": [{"route": p.sequence, "branches": p.info["branches"], "dv_total_ms": p.dv_total}
                                    for p in finished if p is not plan],
                         **{k: v for k, v in state.items() if k not in ("spent", "evals")}}
        if verbose:
            s = stats[arrive]
            print(f"{method} {req.dest} {arrive}: {s['sequences_tried']} sequences, search {s['search_cpu_s']:.0f} s CPU, "
                  + ("no route" if plan is None else f"{plan.dv_total:.0f} m/s {' > '.join(plan.sequence)}"), flush=True)
    return MinFuelResult(req, plans, problems, _C.dt / DAY, _C.via, stats)


def plan_hoc_ga(req: FlyTo, budget_s: float, seed: int | None = None, verbose: bool = False) -> MinFuelResult:
    """Outer genetic algorithm over sequences and arc shapes, inner DE on the epochs, until
    ``budget_s`` seconds of inner CPU time (split equally among the arrival modes); then
    the planner's refinement and N-body check. ``req.workers`` processes."""
    return _plan("hoc_ga", req, budget_s, seed, verbose)


def plan_enum_de(req: FlyTo, budget_s: float, seed: int | None = None, verbose: bool = False) -> MinFuelResult:
    """Every sequence and arc shape by rising number of flybys, inner DE on the epochs, until
    ``budget_s`` seconds of inner CPU time or the sequences run out; then the planner's
    refinement and N-body check. ``req.workers`` processes."""
    return _plan("enum_de", req, budget_s, seed, verbose)


METHODS = {"hoc_ga": plan_hoc_ga, "enum_de": plan_enum_de}


def plan_baseline(method: str, req: FlyTo, budget_s: float, seed: int | None = None,
                  verbose: bool = False) -> MinFuelResult:
    """``plan_hoc_ga`` or ``plan_enum_de`` by name."""
    if method not in METHODS:
        raise ValueError(f"unknown route baseline '{method}' (choose from {sorted(METHODS)})")
    return METHODS[method](req, budget_s, seed, verbose)
