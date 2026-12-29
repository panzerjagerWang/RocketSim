"""Tower-catch counts of Section V-C from the episode records in paper/catches.

    python paper/scripts/catch_table.py

Every file holds one seed: 16 episodes, one per environment. Episode i of seed s has the same start, plant errors and
gusts with and without the observer, so the windy sets are compared pair by pair with the exact McNemar test.
"""
import json
from math import comb
from pathlib import Path

C = Path(__file__).resolve().parents[1] / "catches"
SHIPS = ["ship_catch", "ship_catch_3flip", "ship_entry", "ship_entry_f15", "ship_entry_shallow"]


def load(folder):
    out = {}
    for f in sorted((C / folder).glob("seed*.json")):
        d = json.load(open(f))
        for e in d["episodes"]:
            out[(d["seed"], e["env"])] = e
    return out


def count(r):
    return sum(e["outcome_name"] == "success" for e in r.values()), len(r), sum(bool(e.get("tower_hit")) for e in r.values())


def mcnemar(b, c):
    n = b + c
    return min(1.0, 2 * sum(comb(n, k) for k in range(min(b, c) + 1)) / 2 ** n) if n else 1.0


print("Still air, with the observer")
total = [0, 0]
for p in ["starship_catch"] + SHIPS:
    s, n, hit = count(load(f"still_air/{p}"))
    print(f"  {p:<20} {s}/{n}  tower collisions {hit}")
    if p != "starship_catch":
        total = [total[0] + s, total[1] + n]
print(f"  five ship presets    {total[0]}/{total[1]}")
s, n, _ = count(load("still_air_body_axis/ship_catch"))
print(f"  ship_catch with the thrust predicted along the body axis: {s}/{n}")

print("Windy, observer against no observer")
won = lost = 0
for p in SHIPS + ["starship_catch"]:
    a, b = load(f"windy_observer/{p}"), load(f"windy_no_observer/{p}")
    assert a.keys() == b.keys()
    ok = lambda r, k: r[k]["outcome_name"] == "success"
    w = sum(ok(a, k) and not ok(b, k) for k in a)
    l = sum(ok(b, k) and not ok(a, k) for k in a)
    (sa, n, ha), (sb, _, hb) = count(a), count(b)
    print(f"  {p:<20} {sa}/{n} against {sb}/{n}  won {w}, lost {l}, tower collisions {ha} against {hb}")
    if p != "starship_catch":
        won, lost = won + w, lost + l
print(f"  five ship presets    won {won}, lost {lost}, exact McNemar p = {mcnemar(won, lost):.4f}")
