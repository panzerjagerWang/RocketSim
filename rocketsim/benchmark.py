# SPDX-License-Identifier: BSD-3-Clause
"""Baseline results of every mission preset (the simulator's reference table)."""
from __future__ import annotations

import json
import pathlib
import time

from .tasks import evaluate, get_class, make

# (task, preset, metrics to report[, config overrides, episodes])
SUITE = [
    ("launch", "leo", ["perigee_km", "apogee_km", "upper_prop_left_kg"]),
    ("launch", "leo_reusable", ["perigee_km", "apogee_km", "upper_prop_left_kg"]),
    ("launch", "heavy_leo", ["perigee_km", "apogee_km", "upper_prop_left_kg"], None, 8),
    ("launch", "sso", ["perigee_km", "apogee_km", "inclination_deg"], None, 8),
    ("launch", "gto", ["perigee_km", "apogee_km", "upper_prop_left_kg"], None, 8),
    ("launch", "windy", ["perigee_km", "apogee_km", "max_q_kpa"], None, 8),
    ("deploy", "constellation", ["max_alt_err_km", "max_phase_err_deg", "dv_used_ms", "time_h"]),
    ("deploy", "multi_altitude", ["max_alt_err_km", "dv_used_ms", "time_h"]),
    ("deploy", "dense_plane", ["max_alt_err_km", "max_phase_err_deg", "dv_used_ms", "time_h"]),
    ("recovery", "terminal", ["miss_m", "touchdown_speed", "prop_left_kg"]),
    ("recovery", "landing_burn", ["miss_m", "touchdown_speed", "prop_left_kg"]),
    ("recovery", "droneship", ["miss_m", "touchdown_speed", "prop_left_kg"]),
    ("recovery", "post_entry", ["miss_m", "touchdown_speed", "prop_left_kg"]),
    ("landing", "moon_braking", ["miss_m", "touchdown_speed", "prop_left_kg"]),
    ("landing", "moon_terminal", ["miss_m", "touchdown_speed", "prop_left_kg"]),
    ("landing", "mars_srp", ["miss_m", "touchdown_speed", "prop_left_kg"]),
    ("landing", "titan", ["miss_m", "touchdown_speed", "prop_left_kg"]),
    ("landing", "ceres", ["miss_m", "touchdown_speed", "prop_left_kg"]),
    ("route", "mars_round_trip", ["visited", "dv_used_ms", "duration_days"]),
    ("route", "grand_tour", ["visited", "dv_used_ms", "duration_days"]),
    ("route", "trappist", ["visited", "dv_used_ms", "duration_days"]),
    ("recovery", "asds_full", ["miss_m", "touchdown_speed", "prop_left_kg"], None, 4),
    ("recovery", "rtls_full", ["miss_m", "touchdown_speed", "max_q_kpa"], None, 16),
    ("belt", "main_belt", ["progress_km", "min_clearance_m", "prop_used_kg"], None, 48),
    ("belt", "main_belt", ["progress_km", "min_clearance_m", "prop_used_kg"], {"baseline": {"kind": "apf"}}, 48),
    ("belt", "main_belt", ["progress_km", "min_clearance_m", "prop_used_kg"], {"baseline": {"kind": "planner"}}, 48),
    ("belt", "main_belt", ["progress_km", "min_clearance_m", "prop_used_kg"], {"baseline": {"kind": "coast"}}, 48),
    ("belt", "noisy_radar", ["progress_km", "min_clearance_m", "prop_used_kg"], None, 48),
    ("belt", "saturn_ring", ["progress_km", "min_clearance_m", "prop_used_kg"], None, 48),
]


def _key(entry) -> str:
    cfg = entry[3] if len(entry) > 3 else None
    kind = cfg["baseline"]["kind"] if cfg and "baseline" in cfg else None
    return f"{entry[0]}:{entry[1]}" + (f":{kind}" if kind else "")


def run_benchmark(episodes: int = 16, out: str = "benchmark.md", envs: int = 8, quick: bool = False,
                  only: list[str] | None = None):
    """``only``: run a subset, given as ``task:preset[:baseline kind]`` keys."""
    rows = []
    suite = SUITE[::3] if quick else SUITE
    if only:
        suite = [e for e in suite if _key(e) in only]
    for entry in suite:
        name, preset, metrics = entry[:3]
        cfg = entry[3] if len(entry) > 3 else None
        eps = entry[4] if len(entry) > 4 else episodes
        t0 = time.time()
        if name == "route":
            n, eps = 1, 1
        else:
            n = min(envs * (3 if eps > episodes else 1), eps)
        task = make(name, num_envs=n, seed=0, preset=preset, config=cfg)
        res = evaluate(task, episodes=eps, seed=0)
        s = res["summary"]
        label = preset + (" (" + cfg["baseline"]["kind"] + ")" if cfg and "baseline" in cfg else "")
        row = {"task": name, "preset": label, "episodes": s["episodes"], "success": s["success_rate"],
               "wall_s": round(time.time() - t0, 1)}
        for m in metrics:
            row[m] = s.get(f"mean_{m}")
        rows.append(row)
        print(json.dumps(row, default=str), flush=True)
    text = table(rows)
    pathlib.Path(out).write_text(text)
    print(text)
    return rows


def table(rows: list[dict]) -> str:
    lines = ["| mission | preset | episodes | success | metrics (mean) | wall [s] |", "|---|---|---|---|---|---|"]
    for r in rows:
        ms = ", ".join(f"{k} {v:.2f}" if isinstance(v, float) else f"{k} {v}" for k, v in r.items()
                       if k not in ("task", "preset", "episodes", "success", "wall_s"))
        lines.append(f"| {r['task']} | {r['preset']} | {r['episodes']} | {100 * r['success']:.0f} % | {ms} | {r['wall_s']} |")
    return "\n".join(lines) + "\n"


def merge_logs(logs: list[str]) -> list[dict]:
    """Rows printed by several (partial) runs, later logs winning, in suite order."""
    latest = {}
    for log in logs:
        for line in pathlib.Path(log).read_text().splitlines():
            if line.startswith("{"):
                r = json.loads(line)
                latest[(r["task"], r["preset"])] = r
    order = []
    for e in SUITE:
        cfg = e[3] if len(e) > 3 else None
        order.append((e[0], e[1] + (" (" + cfg["baseline"]["kind"] + ")" if cfg and "baseline" in cfg else "")))
    return [latest[k] for k in order if k in latest]
