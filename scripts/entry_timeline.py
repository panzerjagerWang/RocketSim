"""Event times of the ship's descent from its entry interface (preset ship_entry) against
flight 15's published timeline (docs/data/starship_flight15.json):

    python scripts/entry_timeline.py SEED NUM_ENVS [CONFIG_JSON]

Times are seconds from the entry interface (120 km); flight 15's are from its "ship entry"
event. Prints the mean [min-max] over the caught episodes.
"""
import json
import pathlib
import sys

import numpy as np

from rocketsim.tasks import make

ROOT = pathlib.Path(__file__).resolve().parents[1]
REF = json.loads((ROOT / "docs" / "data" / "starship_flight15.json").read_text())["events_s"]
seed, n = int(sys.argv[1]), int(sys.argv[2])
cfg = json.loads(sys.argv[3]) if len(sys.argv) > 3 and sys.argv[3] else None
t = make("recovery", num_envs=n, seed=seed, preset="ship_entry", config=cfg)
t.autoreset = False
t.reset(seed=seed)
pilot = t.baseline()
sim = t.sim
ev = {k: np.full(n, np.nan) for k in ("transonic", "subsonic", "landing_burn", "flip", "engines_3_to_1", "catch")}
ok = np.zeros(n, dtype=bool)
three = np.zeros(n, dtype=bool)           # three engines have burnt (the 3 -> 1 hand-over follows)
while not t.done.all():
    _, _, _, _, info = t.step_command(lambda: pilot.command(t))
    m = sim.diag["mach"]
    tt = sim.t
    nlit = sim.lit.sum(1)
    for k, cond in (("transonic", m < 1.0), ("subsonic", m < 0.8), ("landing_burn", nlit > 0)):
        ev[k] = np.where(np.isnan(ev[k]) & cond & ~t.done, tt, ev[k])
    ap_flip = np.array([pilot.aps[pilot.mode[i]].phase[i] == pilot.aps[0].LANDING for i in range(n)])
    ev["flip"] = np.where(np.isnan(ev["flip"]) & ap_flip & ~t.done, tt, ev["flip"])
    three |= nlit >= 3
    ev["engines_3_to_1"] = np.where(np.isnan(ev["engines_3_to_1"]) & three & (nlit == 1) & ~t.done,
                                    tt, ev["engines_3_to_1"])
    if "episode" in info:
        for k, e in enumerate(info["episode"]["env"]):
            ok[e] = info["episode"]["outcome_name"][k] == "success"
            ev["catch"][e] = tt[e]
e0 = REF["ship_entry"]
ref = {"transonic": REF["ship_transonic"] - e0, "subsonic": REF["ship_subsonic"] - e0,
       "landing_burn": REF["ship_landing_burn_start"] - e0, "flip": REF["ship_flip"] - e0,
       "engines_3_to_1": f"{REF['ship_engines_3_to_1'][0] - e0}-{REF['ship_engines_3_to_1'][1] - e0}",
       "catch": REF["ship_catch"] - e0}
print(f"seed {seed}: {ok.sum()}/{n} caught; seconds from the entry interface (caught episodes, mean [min-max]):")
for k, v in ev.items():
    x = v[ok & ~np.isnan(v)]
    s = f"{x.mean():7.0f} [{x.min():.0f}-{x.max():.0f}]" if len(x) else "      -"
    print(f"  {k:<16} {s:<22} flight 15: {ref[k]}")
