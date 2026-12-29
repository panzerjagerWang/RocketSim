"""Evaluate a task's baseline over several JSON config overrides.
python scripts/sweep_config.py TASK PRESET N '{"baseline": {...}}' ..."""
import json
import sys

from rocketsim.tasks import evaluate, make

name, preset, n = sys.argv[1], sys.argv[2], int(sys.argv[3])
for js in sys.argv[4:]:
    cfg = json.loads(js)
    task = make(name, num_envs=n, seed=0, preset=preset, config=cfg)
    res = evaluate(task, episodes=n, seed=0)
    s = res["summary"]
    keys = [k for k in s if k.startswith("mean_") and k not in ("mean_return", "mean_length")]
    print(js, "| success", round(s["success_rate"], 2), {k: v for k, v in s["outcomes"].items() if v},
          {k[5:]: round(s[k], 1) for k in keys}, flush=True)
    ign = getattr(task.sim, "ign_left", None)
