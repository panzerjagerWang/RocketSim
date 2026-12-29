# SPDX-License-Identifier: BSD-3-Clause
"""Gymnasium adapters, so that any RL library (Stable-Baselines3, CleanRL,
RLlib ...) can drive the rocket missions.

    import gymnasium as gym
    import rocketsim.learn.gym_env  # registers the environments
    env = gym.make("RocketSim/Recovery-v0", preset="terminal")

``RocketGymEnv`` wraps one environment of a batched task (no auto-reset;
Gymnasium semantics). ``RocketVectorEnv`` exposes the whole batch with
Gymnasium's vector API (same-step auto-reset, ``final_obs`` in info).
"""
from __future__ import annotations

import numpy as np

from ..tasks import make, names

try:
    import gymnasium as gym
except ImportError:  # pragma: no cover
    gym = None


class RocketGymEnv(gym.Env if gym else object):
    metadata = {"render_modes": []}

    def __init__(self, task: str = "recovery", preset: str | None = None, config: dict | None = None,
                 rocket=None, seed: int = 0):
        self.task = make(task, num_envs=1, seed=seed, preset=preset, config=config, autoreset=False, rocket=rocket)
        self.observation_space = self.task.observation_space.to_gymnasium()
        self.action_space = self.task.action_space.to_gymnasium()

    def reset(self, *, seed: int | None = None, options=None):
        obs, info = self.task.reset(seed=seed)
        return obs[0], info

    def step(self, action):
        obs, r, te, tr, info = self.task.step(np.asarray(action, dtype=float)[None])
        out = {"outcome": self.task.OUTCOMES[int(info["outcome"][0])]}
        if "episode" in info:
            out["episode"] = {k: (v[0] if hasattr(v, "__len__") and len(v) else v) for k, v in info["episode"].items()}
        return obs[0], float(r[0]), bool(te[0]), bool(tr[0]), out


class RocketVectorEnv:
    """Minimal Gymnasium-style vector env over a batched task."""

    def __init__(self, task: str, num_envs: int = 16, preset: str | None = None, config: dict | None = None,
                 seed: int = 0):
        self.task = make(task, num_envs=num_envs, seed=seed, preset=preset, config=config)
        self.num_envs = num_envs
        self.single_observation_space = self.task.observation_space.to_gymnasium()
        self.single_action_space = self.task.action_space.to_gymnasium()

    def reset(self, seed=None, options=None):
        return self.task.reset(seed=seed)

    def step(self, actions):
        return self.task.step(actions)


def register():
    if gym is None:
        return
    for name in names():
        env_id = f"RocketSim/{name.capitalize()}-v0"
        if env_id not in gym.registry:
            gym.register(id=env_id, entry_point="rocketsim.learn.gym_env:RocketGymEnv",
                         kwargs={"task": name})


register()
