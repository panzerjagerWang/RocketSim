"""Table of scripts/fit_kick.sh results: per flight, the errors at the default
kick and at each flight's best kick. fit_kick_table.py OUTDIR [DEFAULT_KICK]"""
import glob
import json
import os
import sys

d = sys.argv[1]
default = sys.argv[2] if len(sys.argv) > 2 else "6.0"
flights = [ln.split()[0] for ln in open("paper/telemetry/flights.txt") if ln.strip()]
pre = {ln.split()[0]: ln.split()[4] for ln in open("paper/telemetry/flights.txt") if ln.strip()}
res = {}
for f in glob.glob(os.path.join(d, "K*_*.json")):
    k, name = os.path.basename(f)[1:-5].split("_", 1)
    try:
        res.setdefault(name, {})[k] = json.loads(open(f).read())
    except json.JSONDecodeError:
        pass
sums = {"def": [0, 0], "best": [0, 0]}
print(f"{'flight':14s} {'orbit':6s} {'kick ' + default:>16s} {'best kick':>10s} {'alt / speed':>14s}  max-Q real/model")
for n in flights:
    r = res.get(n, {})
    if not r:
        continue
    best = min(r, key=lambda k: r[k]["alt_err"] + r[k]["speed_err"])
    dd, bb = r.get(default), r[best]
    if dd:
        sums["def"][0] += dd["alt_err"]; sums["def"][1] += dd["speed_err"]
    sums["best"][0] += bb["alt_err"]; sums["best"][1] += bb["speed_err"]
    ds = f"{dd['alt_err']:.1%} / {dd['speed_err']:.1%}" if dd else "-"
    print(f"{n:14s} {pre[n]:6s} {ds:>16s} {best:>10s} {bb['alt_err']:6.1%} / {bb['speed_err']:5.1%}  "
          f"T+{bb['maxq_real']:.0f} / T+{bb['maxq_model']:.0f}")
k = len([n for n in flights if n in res])
print(f"mean: default {sums['def'][0] / k:.1%} / {sums['def'][1] / k:.1%}, "
      f"best per flight {sums['best'][0] / k:.1%} / {sums['best'][1] / k:.1%}")
