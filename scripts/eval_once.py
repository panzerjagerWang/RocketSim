"""One episode per environment of a preset on several seeds (rocketsim.tasks.conditions.evaluate_once:
no auto-reset, so short failed episodes are not over-represented):

    python scripts/eval_once.py TASK PRESET ENVS OUT_DIR SEED [SEED ...]

RS_CONFIG='{json}' in the environment overrides the config. One JSON per seed in OUT_DIR.
"""
import json
import os
import pathlib
import sys
import time

import numpy as np

from rocketsim.tasks import make
from rocketsim.tasks.conditions import evaluate_once

name, preset, envs, out = sys.argv[1], sys.argv[2], int(sys.argv[3]), pathlib.Path(sys.argv[4])
out.mkdir(parents=True, exist_ok=True)
cfg = json.loads(os.environ["RS_CONFIG"]) if os.environ.get("RS_CONFIG") else None
tot = ok = 0
for seed in map(int, sys.argv[5:]):
    t0 = time.time()
    res = evaluate_once(make(name, num_envs=envs, seed=seed, preset=preset, config=cfg), seed=seed)
    s, eps = res["summary"], res["episodes"]
    n_ok = sum(e["outcome_name"] == "success" for e in eps)
    tot += len(eps)
    ok += n_ok
    good = [e for e in eps if e["outcome_name"] == "success"]
    means = {k: float(np.mean([e[k] for e in good])) for k in ("miss_m", "touchdown_speed", "prop_left_kg", "max_q_kpa")
             if good and k in good[0]}
    (out / f"{name}__{preset}__s{seed}.json").write_text(json.dumps({"summary": s, "config": cfg, "episodes": eps},
                                                                     default=float))
    print(f"{name}:{preset} seed {seed}: {n_ok}/{len(eps)} {({k: v for k, v in s['outcomes'].items() if v})} "
          f"{ {k: round(v, 2) for k, v in means.items()} } ({time.time() - t0:.0f} s)", flush=True)
print(f"{name}:{preset} total {ok}/{tot} = {ok / max(tot, 1):.3f}")
