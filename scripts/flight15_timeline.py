"""Starship flight 15 in RocketSim: the event times of the launch preset "starship"
and the booster's return "starship_catch" beside the flight's published timeline
(docs/data/starship_flight15.json).

    python scripts/flight15_timeline.py [OUT_JSON] [SEED] [RETURN_PRESET]

RETURN_PRESET is the booster's return (default starship_catch; starship_catch_f15 is
flight 15's own: boostback engines out, the catch called off).

T+ is counted from lift-off (the clamps' release), as on the webcast.
"""
import json
import pathlib
import sys

import numpy as np

from rocketsim.control.ascent import DONE, MECO, UPPER
from rocketsim.control.landing import RecoveryAutopilot as RA
from rocketsim.tasks import make

ROOT = pathlib.Path(__file__).resolve().parents[1]
REF = json.loads((ROOT / "docs" / "data" / "starship_flight15.json").read_text())
out = sys.argv[1] if len(sys.argv) > 1 else None
seed = int(sys.argv[2]) if len(sys.argv) > 2 else 0
return_preset = sys.argv[3] if len(sys.argv) > 3 else "starship_catch"


def ascent():
    t = make("launch", num_envs=1, seed=seed, preset="starship")
    t.autoreset = False
    t.reset(seed=seed)
    p = t.baseline()
    p.reset(np.ones(1, bool))
    sim, ap = t.sim, p.ap
    ev, t_lift, q_max, t_q = {}, None, 0.0, 0.0
    last = ap.phase[0]
    while True:
        obs, r, te, tr, info = t.step_command(lambda: p.command(t))
        d = sim.diag
        if t_lift is None and not sim.clamped[0]:
            t_lift = float(sim.t[0])
        if d["q"][0] > q_max:
            q_max, t_q = float(d["q"][0]), float(sim.t[0])
        ph = ap.phase[0]
        if ph != last:
            if ph == MECO:
                ev["booster_meco"] = float(sim.t[0])
            if ph == UPPER and "hot_staging" not in ev:
                ev["hot_staging"] = float(sim.t[0])
            if ph == DONE:
                ev["ship_seco"] = float(sim.t[0])
            last = ph
        if "episode" in info:
            ep = info["episode"]
            break
    ev = {k: v - t_lift for k, v in ev.items()}
    ev["max_q"] = t_q - t_lift
    orbit = {"perigee_km": float(ep["perigee_km"][0]), "apogee_km": float(ep["apogee_km"][0]),
             "inclination_deg": float(ep["inclination_deg"][0]), "outcome": ep["outcome_name"][0],
             "max_q_kpa": q_max / 1e3, "ship_prop_left_t": float(ep["upper_prop_left_kg"][0]) / 1e3}
    return ev, orbit, t_lift


def booster(t_lift):
    t = make("recovery", num_envs=1, seed=seed, preset=return_preset)
    t.autoreset = False
    t.reset(seed=seed)
    p = t.baseline()
    p.reset(np.ones(1, bool))
    sim, ap = t.sim, p.ap
    ev = {}
    last = ap.phase[0]
    lit13 = None
    while True:
        obs, r, te, tr, info = t.step_command(lambda: p.command(t))
        ph = ap.phase[0]
        if ph != last:
            name = {RA.BOOSTBACK: "boostback_start", RA.COAST: "boostback_end",
                    RA.LANDING: "booster_landing_burn_start"}.get(ph)
            if name and name not in ev:
                ev[name] = float(sim.t[0])
            last = ph
        if "episode" in info:
            ep = info["episode"]
            ev["booster_landing_burn_end"] = float(sim.t[0])
            break
    ev = {k: v - t_lift for k, v in ev.items()}
    res = {"outcome": ep["outcome_name"][0], "miss_m": float(ep["miss_m"][0]),
           "speed_at_arms": float(ep["touchdown_speed"][0]), "max_q_kpa": float(ep["max_q_kpa"][0]),
           "prop_left_t": float(ep["prop_left_kg"][0]) / 1e3, "go": int(ap.go[0])}
    return ev, res


def ship():
    """The ship's last minute (preset ship_catch): times from its first engine start [s]."""
    t = make("recovery", num_envs=1, seed=seed, preset="ship_catch")
    t.autoreset = False
    t.reset(seed=seed)
    p = t.baseline()
    p.reset(np.ones(1, bool))
    sim, ap = t.sim, p.ap
    ev = {}
    while True:
        obs, r, te, tr, info = t.step_command(lambda: p.command(t))
        now = float(sim.t[0])
        if "ignition" not in ev and sim.lit[0].any():
            ev["ignition"] = now
        if "flip" not in ev and getattr(ap, "flip_done", np.zeros(1, bool))[0]:
            ev["flip"] = now
        if "landing_burn_3" not in ev and ap.phase[0] == RA.LANDING:
            ev["landing_burn_3"] = now
        if "engines_3_to_1" not in ev and getattr(ap, "switched", np.zeros(1, bool))[0]:
            ev["engines_3_to_1"] = now
        if "episode" in info:
            ep = info["episode"]
            ev["catch"] = now
            break
    t0 = ev.get("ignition", 0.0)
    return {k: v - t0 for k, v in ev.items()}, ep["outcome_name"][0]


ev_a, orbit, t_lift = ascent()
ev_b, res_b = booster(t_lift)
sim_ev = {**ev_a, **ev_b}
ref = REF["events_s"]
rows = []
print(f"{'event':<28}{'flight 15':>11}{'RocketSim':>11}{'diff':>8}")
for k in ["throttle_down_max_q", "booster_meco", "hot_staging", "boostback_start", "boostback_end",
          "booster_landing_burn_start", "booster_landing_burn_end", "ship_seco"]:
    sk = "max_q" if k == "throttle_down_max_q" else k
    real, mine = ref.get(k), sim_ev.get(sk)
    rows.append({"event": k, "flight15_s": real, "rocketsim_s": mine})
    diff = f"{mine - real:+8.1f}" if (real is not None and mine is not None) else ""
    print(f"{k:<28}{real if real is not None else '-':>11}{(f'{mine:.1f}' if mine is not None else '-'):>11}{diff}")
print("orbit (sim):", {k: round(v, 2) if isinstance(v, float) else v for k, v in orbit.items()},
      "flight 15:", REF["orbit"])
print(f"booster (sim, {return_preset}):", {k: round(v, 2) if isinstance(v, float) else v for k, v in res_b.items()})
ev_s, out_s = ship()
r = REF["events_s"]
t_ign = r["ship_landing_burn_start"]
print(f"ship (sim, ship_catch, {out_s}), seconds from the first engine start:")
for k, real in [("flip", r["ship_flip"] - t_ign), ("landing_burn_3", 0.0),
                ("engines_3_to_1", r["ship_engines_3_to_1"][0] - t_ign), ("catch", r["ship_catch"] - t_ign)]:
    mine = ev_s.get(k)
    print(f"  {k:<16}{real:>8.0f}{(f'{mine:.1f}' if mine is not None else '-'):>10}")
if out:
    pathlib.Path(out).write_text(json.dumps({"events": rows, "orbit": orbit, "booster": res_b, "return_preset": return_preset,
                                             "ship_from_ignition_s": ev_s, "ship_outcome": out_s,
                                             "reference": REF["source"]}, indent=1))
    print("saved", out)
