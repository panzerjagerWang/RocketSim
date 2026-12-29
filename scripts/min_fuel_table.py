"""Least-propellant route from Earth to every body of the Solar System, for each
way of arriving: JSON of all routes, a Markdown table and one figure per destination.
python scripts/min_fuel_table.py OUT_DIR [WORKERS] [ROCKET] [WINDOW_FROM WINDOW_TO] [DEST,DEST,...]"""
import json
import pathlib
import sys
import time

from rocketsim.celestial import ephemeris
from rocketsim.planning.min_fuel import FlyTo, best_verified, plan_min_fuel, propellant_used, summarize
from rocketsim.viz.route_plot import plot_flyto

DESTS = ["mercury", "venus", "mars", "vesta", "ceres", "jupiter", "saturn", "uranus", "neptune", "pluto"]

out = pathlib.Path(sys.argv[1])
workers = int(sys.argv[2]) if len(sys.argv) > 2 else 4
rocket = sys.argv[3] if len(sys.argv) > 3 else "nezha_probe"
window = (sys.argv[4], sys.argv[5]) if len(sys.argv) > 5 else None
dests = sys.argv[6].split(",") if len(sys.argv) > 6 else DESTS
out.mkdir(parents=True, exist_ok=True)
system = ephemeris.solar_system()
table = {}
for dest in dests:
    arrive = ["orbit", "flyby", "circular"]
    if system.body(dest).landing_dv_estimate is not None:
        arrive.append("land")
    t0 = time.time()
    res = plan_min_fuel(FlyTo(dest, tuple(arrive), rocket=rocket, window=window, workers=workers), verbose=True)
    row = {"via": res.via, "dt_days": res.dt_days, "wall_s": round(time.time() - t0)}
    for m in arrive:
        plan, check = best_verified(res, m)
        if plan is None:
            row[m] = None
            continue
        direct = res.direct(m)
        row[m] = summarize(res.problems[m], plan, check)
        row[m]["max_duration_years"] = round(res.problems[m].max_duration / 86400.0 / 365.25, 2)
        row[m]["direct"] = None if direct is None else {
            "dv_total_ms": round(direct.dv_total, 1), "duration_years": round(direct.duration / 86400.0 / 365.25, 2),
            "propellant": propellant_used(res.problems[m].budget, direct.dv_total)}
        row[m]["alternatives"] = [summarize(res.problems[m], p) for p in res.plans[m][1:6]]
        if m == "orbit":
            plot_flyto(res.problems[m], plan, out / f"{dest}.png")
    table[dest] = row
    (out / "routes.json").write_text(json.dumps(table, indent=1, default=lambda x: x.tolist() if hasattr(x, "tolist") else str(x)))
    print(dest, "done in", row["wall_s"], "s", flush=True)

lines = ["| destination | arrive | route | depart | years | delta-v [m/s] | propellant [kg] | direct [m/s] | check |",
         "|---|---|---|---|---|---|---|---|---|"]
for dest, row in table.items():
    for m in ("flyby", "orbit", "circular", "land"):
        r = row.get(m)
        if r is None:
            continue
        route = "-".join(b[0].upper() if b not in ("mercury", "mars") else {"mercury": "Me", "mars": "Ma"}[b] for b in r["route"])
        burn = r["propellant_with_tcm"]
        fuel = f"{burn['total_kg']:.0f}" if burn["feasible"] else f"short by {burn['shortfall_ms']:.0f} m/s"
        d = r["direct"]
        lines.append(f"| {dest} | {m} | {route} | {r['depart']} | {r['duration_years']:.1f} | "
                     f"{r['dv_total_ms'] + r['check']['tcm_total_ms']:.0f} | {fuel} | "
                     f"{'-' if d is None else round(d['dv_total_ms'])} | {'ok' if r['check']['passed'] else 'FAILED'} |")
(out / "table.md").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
