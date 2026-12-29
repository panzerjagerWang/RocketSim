"""Baseline success of one preset on several seeds (held-out check):
python scripts/eval_seeds.py TASK PRESET EPISODES SEED [SEED ...]
(RS_CONFIG='{json}' in the environment: a config override, e.g. baseline parameters)."""
import json
import os
import sys
import time

from rocketsim.tasks import evaluate, make

name, preset, eps = sys.argv[1], sys.argv[2], int(sys.argv[3])
tot = ok = 0
for seed in map(int, sys.argv[4:]):
    t0 = time.time()
    cfg = json.loads(os.environ["RS_CONFIG"]) if os.environ.get("RS_CONFIG") else None
    s = evaluate(make(name, num_envs=min(eps, 16), seed=seed, preset=preset, config=cfg), episodes=eps, seed=seed)["summary"]
    tot += s["episodes"]
    ok += round(s["success_rate"] * s["episodes"])
    print(f"{name}:{preset} seed {seed}: {s['success_rate']:.3f} {({k: v for k, v in s['outcomes'].items() if v})} "
          f"({time.time() - t0:.0f} s)", flush=True)
print(f"{name}:{preset} total {ok}/{tot} = {ok / max(tot, 1):.3f}")
