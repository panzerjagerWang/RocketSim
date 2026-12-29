"""Replaying a baseline through the normalised action interface must still land
(checks expert_actions before imitation learning)."""
import numpy as np

from rocketsim.learn.imitation import expert_actions
from rocketsim.tasks import evaluate, make

for name, preset in [("landing", "moon_terminal"), ("recovery", "terminal"), ("recovery", "landing_burn")]:
    t = make(name, num_envs=8, seed=3, preset=preset)
    p = t.baseline()
    p.reset(np.ones(8, bool))

    class Replay:
        def act(self, obs, deterministic=True):
            return expert_actions(t, p)

        def reset(self, m):
            p.reset(m)

    r = evaluate(t, Replay(), episodes=8, seed=3)["summary"]
    print(name, preset, "expert through the action interface:", r["success_rate"], r["outcomes"])
