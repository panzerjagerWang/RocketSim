"""One episode per environment of a learned policy on several seeds, like scripts/eval_once.py for the
reference autopilot (no auto-reset, the same starts, plant errors and gusts as the autopilot's runs):

    python scripts/eval_policy_once.py TASK PRESET ENVS OUT_DIR POLICY SEED [SEED ...]

POLICY is a checkpoint of the trainers (best.pt / last.pt; the task settings it was trained with are
used), or "replay": the reference autopilot flown through the policies' normalised action interface
(recovery / landing tasks). RS_CONFIG='{json}' overrides the config. One JSON per seed in OUT_DIR.
"""
import json
import os
import pathlib
import sys
import time

import numpy as np

from rocketsim.tasks import make
from rocketsim.tasks.conditions import evaluate_once


class Replay:
    """The task's reference autopilot, its command mapped to the normalised action."""

    def __init__(self, task):
        from rocketsim.learn.imitation import expert_actions
        self.task, self.pilot, self.expert_actions = task, task.baseline(), expert_actions
        self.pilot.reset(np.ones(task.N, dtype=bool))

    def act(self, obs, deterministic=True):
        return self.expert_actions(self.task, self.pilot)


name, preset, envs, out, pol = sys.argv[1], sys.argv[2], int(sys.argv[3]), pathlib.Path(sys.argv[4]), sys.argv[5]
out.mkdir(parents=True, exist_ok=True)
cfg = json.loads(os.environ["RS_CONFIG"]) if os.environ.get("RS_CONFIG") else None
policy = None
if pol != "replay":
    from rocketsim.learn import load_policy, policy_task_args
    policy = load_policy(pol)
    preset, cfg = policy_task_args(policy, name, preset, cfg)
tot = ok = 0
for seed in map(int, sys.argv[6:]):
    t0 = time.time()
    task = make(name, num_envs=envs, seed=seed, preset=preset, config=cfg)
    p = Replay(task) if pol == "replay" else policy
    res = evaluate_once(task, p, seed=seed)
    s, eps = res["summary"], res["episodes"]
    n_ok = sum(e["outcome_name"] == "success" for e in eps)
    tot += len(eps)
    ok += n_ok
    (out / f"{name}__{preset}__s{seed}.json").write_text(json.dumps({"summary": s, "config": cfg, "policy": pol,
                                                                     "episodes": eps}, default=float))
    print(f"{name}:{preset} {pol} seed {seed}: {n_ok}/{len(eps)} ({time.time() - t0:.0f} s)", flush=True)
print(f"{name}:{preset} {pol} total {ok}/{tot} = {ok / max(tot, 1):.3f}")
