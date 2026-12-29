"""Cross-check the table of min_fuel_table.py against two other optimisers on the same costs:
a global differential evolution on each destination's best sequence (it never sees the
search grid or the route's epochs), and the stock beam search of ``plan``, given the same
flyby bodies, rocket, window and arrival orbit.
python scripts/min_fuel_crosscheck.py TABLE_DIR [ARRIVE] [DEST,DEST,...]"""
import json
import pathlib
import re
import sys
import time

import numpy as np

from rocketsim.constants import DAY
from rocketsim.planning.min_fuel import (BRANCHES, FlyTo, differential_evolution, make_problem, resolve, route_cost)
from rocketsim.planning.route import RouteProblem, Target, hohmann_tof, plan_beam

table_dir = pathlib.Path(sys.argv[1])
arrive = sys.argv[2] if len(sys.argv) > 2 else "orbit"
only = sys.argv[3].split(",") if len(sys.argv) > 3 else None
table = json.loads((table_dir / "routes.json").read_text())
out = {}
for dest, row in table.items():
    r = row.get(arrive)
    if r is None or (only and dest not in only):
        continue
    req = FlyTo(dest, (arrive,))
    problem = make_problem(req, arrive)
    system, _, window, t_last, _, via, _ = resolve(req)
    seq = r["route"]
    branches = []
    for leg in r["legs"]:
        m = re.search(r"revs=(\d)/(\d)", leg["arc"])
        branches.append(BRANCHES.index((int(m.group(1)), int(m.group(2)))) if m else 0)
    mode = problem.target(dest).mode
    modes = ["start"] + ["flyby"] * (len(seq) - 2) + [mode]
    lo, hi = [window[0] / DAY], [window[1] / DAY]
    for a, b in zip(seq[:-1], seq[1:]):
        th = hohmann_tof(system, a, b) / DAY
        lo.append(th * (1.1 if a == b else 0.25))
        hi.append(th * (8.0 if a == b else 4.0))
    lo, hi = np.array(lo), np.array(hi)
    max_days, last_days = problem.max_duration / DAY, t_last / DAY

    def f(X):
        c = route_cost(problem, seq, branches, modes, X)
        return np.where((X[:, 1:].sum(1) > max_days) | (X.sum(1) > last_days), np.inf, c)

    t0 = time.time()
    costs = [differential_evolution(f, lo, hi, None, 300 + 60 * len(lo), 500, np.random.default_rng(s))[1] for s in range(6)]
    wall_de = time.time() - t0
    stock_problem = RouteProblem(system, "earth", req.park_altitude, window,
                                 [Target(v, "flyby") for v in via if v != "earth" and v != dest] + [problem.target(dest)],
                                 max_duration=problem.max_duration, max_legs=5, budget=problem.budget)
    t0 = time.time()
    stock = plan_beam(stock_problem)
    row_out = {"route": "-".join(seq), "flyto_ms": r["dv_total_ms"], "global_de_best_ms": round(min(costs), 1),
               "global_de_all_ms": [round(c, 1) for c in sorted(costs)], "de_wall_s": round(wall_de),
               "stock_route": "-".join(stock.sequence), "stock_reaches": bool(stock.feasible and stock.sequence[-1] == dest),
               "stock_ms": round(stock.dv_total, 1), "stock_wall_s": round(time.time() - t0)}
    out[dest] = row_out
    print(json.dumps({dest: row_out}), flush=True)
    (table_dir / f"crosscheck_{arrive}_{'_'.join(only) if only else 'all'}.json").write_text(json.dumps(out, indent=1))
