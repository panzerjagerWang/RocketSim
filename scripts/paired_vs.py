"""Paired comparison of eval_once.py runs against a reference run (same seeds and batch):

    python scripts/paired_vs.py REF_DIR DIR [DIR ...]
"""
import collections
import json
import pathlib
import sys

from rocketsim.tasks.stats import mcnemar


def load(d):
    out = {}
    for f in sorted(pathlib.Path(d).glob("*.json")):
        s = f.stem.split("__s")[-1]
        for e in json.load(open(f))["episodes"]:
            out[(s, e["env"])] = e["outcome_name"]
    return out


ref = load(sys.argv[1])
cr = collections.Counter(ref.values())
print(f"{sys.argv[1]}: {cr['success']}/{len(ref)} {dict(cr)}")
for d in sys.argv[2:]:
    run = load(d)
    keys = [k for k in run if k in ref]
    g = [k for k in keys if run[k] == "success" and ref[k] != "success"]
    l = [k for k in keys if run[k] != "success" and ref[k] == "success"]
    c = collections.Counter(run[k] for k in keys)
    print(f"{d}: {c['success']}/{len(keys)} {dict(c)}  +{len(g)}:-{len(l)} p={mcnemar(len(g), len(l)):.3f}  "
          f"lost {['s%se%d' % k for k in l]}")
