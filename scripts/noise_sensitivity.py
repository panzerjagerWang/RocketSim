"""Success of a trained policy when Gaussian noise is added to its actions
(how much exploration noise a landing policy tolerates).
python scripts/noise_sensitivity.py CHECKPOINT [EPISODES]"""
import sys

import numpy as np

from rocketsim.learn import load_policy
from rocketsim.tasks import evaluate, make

ag = load_policy(sys.argv[1])
eps = int(sys.argv[2]) if len(sys.argv) > 2 else 16
meta = ag.meta


class Noisy:
    def __init__(self, sig, dims):
        self.sig, self.dims, self.rng = sig, dims, np.random.default_rng(0)

    def act(self, obs, deterministic=True):
        a = ag.act(obs).copy()
        a[:, self.dims] += self.rng.normal(0, self.sig, (len(a), len(self.dims)))
        return np.clip(a, -1, 1)


A = meta["act_dim"]
for sig, dims, lab in [(0.0, [0], "none"), (0.22, list(range(A)), "all 0.22"), (0.22, [0], "throttle 0.22"),
                       (0.22, [2, 3], "tilt 0.22"), (0.1, list(range(A)), "all 0.10"), (0.05, list(range(A)), "all 0.05")]:
    task = make(meta["task"], num_envs=min(eps, 16), seed=10000, preset=meta["preset"], config=meta.get("config"))
    s = evaluate(task, Noisy(sig, dims), episodes=eps, seed=10000)["summary"]
    print(f"{lab:>14}: success {s['success_rate']:.2f}  touchdown {s.get('mean_touchdown_speed', float('nan')):.2f} m/s  "
          f"{ {k: v for k, v in s['outcomes'].items() if v} }", flush=True)
