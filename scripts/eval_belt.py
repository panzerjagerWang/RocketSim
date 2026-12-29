"""Belt task: baseline vs. coasting straight (difficulty check)."""
import json, sys, time
import numpy as np
from rocketsim.tasks import make, evaluate
preset = sys.argv[1] if len(sys.argv) > 1 else "main_belt"
n = int(sys.argv[2]) if len(sys.argv) > 2 else 8
t0 = time.time()
task = make("belt", num_envs=n, seed=0, preset=preset)
res = evaluate(task, episodes=n)
print("baseline", json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in res["summary"].items()}))
task2 = make("belt", num_envs=n, seed=0, preset=preset)
class Coast:
    def act(self, obs, deterministic=True):
        a = np.zeros((n, 6)); a[:, 0] = -1.0; a[:, 1] = 1.0
        return a
res2 = evaluate(task2, Coast(), episodes=n)
print("coast   ", json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in res2["summary"].items()}))
print("wall", round(time.time() - t0, 1), "s; rocks per env", task.field.M)
