"""Outcome counts and failure list of eval_once.py runs: python scripts/catch_summary.py DIR [DIR ...]"""
import collections
import json
import pathlib
import sys

for d in sys.argv[1:]:
    files = sorted(pathlib.Path(d).glob("*.json"))
    cnt, fails, ok, tower = collections.Counter(), [], [], 0
    for f in files:
        seed = f.stem.split("__s")[-1]
        for e in json.load(open(f))["episodes"]:
            cnt[e["outcome_name"]] += 1
            tower += bool(e.get("tower_hit", False))
            if e["outcome_name"] == "success":
                ok.append(e)
            if e["outcome_name"] != "success":
                fails.append(f"s{seed}e{e['env']} {e['outcome_name']} miss={e['miss_m']:.1f} vz={e['touchdown_vz']:.1f} "
                             f"vlat={e['touchdown_lateral']:.1f} tilt={e['tilt_deg']:.1f}"
                             + (" (tower)" if e.get("tower_hit") else ""))
    n = sum(cnt.values())
    print(f"{d}: {cnt['success']}/{n}  " + "  ".join(f"{k} {v}" for k, v in sorted(cnt.items()) if k != "success")
          + (f"  (into the tower {tower})" if tower else ""))
    if ok:
        m = lambda k: sum(e[k] for e in ok) / len(ok)
        print(f"    caught: miss {m('miss_m'):.2f} m (max {max(e['miss_m'] for e in ok):.1f}), {m('touchdown_vz'):.2f} m/s down, "
              f"{m('touchdown_lateral'):.2f} m/s sideways, {m('tilt_deg'):.1f} deg tilt, {m('prop_left_kg') / 1e3:.1f} t left "
              f"({min(e['prop_left_kg'] for e in ok) / 1e3:.1f}-{max(e['prop_left_kg'] for e in ok) / 1e3:.1f}), "
              f"peak q {m('max_q_kpa'):.0f} kPa ({min(e['max_q_kpa'] for e in ok):.0f}-{max(e['max_q_kpa'] for e in ok):.0f})")
    for s in fails:
        print("   ", s)
