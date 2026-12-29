# SPDX-License-Identifier: BSD-3-Clause
"""Common machinery of the six missions: a batched, Gymnasium-style episodic
task wrapped around RocketSim.

    task = make("recovery", rocket="nezha_9r", num_envs=64, preset="landing_burn")
    obs, info = task.reset(seed=0)
    obs, reward, terminated, truncated, info = task.step(actions)   # (N, act_dim) in [-1, 1]

Episodes auto-reset: when an environment finishes, ``info["final_obs"]``
holds its last observation, ``info["outcome"]`` the termination code and
``info["episode"]`` the episode statistics; the returned observation already
belongs to the next episode. Baseline autopilots act through
``step_command`` with full actuator commands instead of normalised actions.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np

from ..sim.simulator import Command


@dataclass
class Box:
    low: np.ndarray
    high: np.ndarray

    @property
    def shape(self) -> tuple[int, ...]:
        return tuple(np.shape(self.low))

    def sample(self, rng: np.random.Generator, n: int) -> np.ndarray:
        return rng.uniform(self.low, self.high, (n,) + self.shape)

    def to_gymnasium(self):
        import gymnasium as gym
        return gym.spaces.Box(self.low.astype(np.float32), self.high.astype(np.float32), dtype=np.float32)


def deep_update(base: dict, upd: dict | None) -> dict:
    out = copy.deepcopy(base)
    for k, v in (upd or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_update(out[k], v)
        else:
            out[k] = v
    return out


def rng_range(rng: np.random.Generator, spec, n: int) -> np.ndarray:
    """Sample n values from a scalar or a [lo, hi] range."""
    if isinstance(spec, (list, tuple)) and len(spec) == 2:
        return rng.uniform(spec[0], spec[1], n)
    return np.full(n, float(spec))


@dataclass
class EpisodeStats:
    ret: np.ndarray
    length: np.ndarray
    start_t: np.ndarray
    extra: dict = field(default_factory=dict)


class RocketTask:
    """Base class; subclasses implement the hooks marked ``# hook``."""

    name = "base"
    OUTCOMES = ["running", "success", "crash", "timeout"]
    DEFAULTS: dict[str, Any] = {}
    PRESETS: dict[str, dict] = {}

    def __init__(self, num_envs: int = 1, seed: int = 0, preset: str | None = None,
                 config: dict | None = None, autoreset: bool = True, rocket=None):
        cfg = copy.deepcopy(self.DEFAULTS)
        if preset is not None:
            if preset not in self.PRESETS:
                raise ValueError(f"{self.name}: unknown preset '{preset}' (choose from {sorted(self.PRESETS)})")
            cfg = deep_update(cfg, self.PRESETS[preset])
        cfg = deep_update(cfg, config)
        if rocket is not None:
            cfg["rocket"] = rocket
        self.cfg = cfg
        self.preset = preset
        self.N = num_envs
        self.seed_value = seed
        self.rng = np.random.default_rng(seed)
        self.autoreset = autoreset
        self.decimation = int(cfg.get("decimation", 1))
        self._build()                                                # hook
        self.ep = EpisodeStats(np.zeros(num_envs), np.zeros(num_envs, int), np.zeros(num_envs))
        self.done = np.zeros(num_envs, dtype=bool)
        self.outcome = np.zeros(num_envs, dtype=int)
        self.recorders: list[Callable] = []

    # ------------------------------------------------------------ hooks
    def _build(self):
        raise NotImplementedError

    def _reset_envs(self, mask: np.ndarray):
        raise NotImplementedError

    def _decode(self, action: np.ndarray) -> Command:
        raise NotImplementedError

    def _observe(self) -> np.ndarray:
        raise NotImplementedError

    def _evaluate(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Per physics step: reward, terminated, truncated, outcome code."""
        raise NotImplementedError

    def _episode_extra(self, mask: np.ndarray) -> dict:
        """Mission metrics of the environments finishing now (lists)."""
        return {}

    def baseline(self):
        """The task's reference autopilot (an object with __call__(task) -> Command
        and reset(mask))."""
        raise NotImplementedError

    # ------------------------------------------------------------- API
    @property
    def obs_dim(self) -> int:
        return self.observation_space.shape[0]

    @property
    def act_dim(self) -> int:
        return self.action_space.shape[0]

    def reset(self, seed: int | None = None, mask: np.ndarray | None = None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
            if getattr(self, "sim", None) is not None:
                self.sim.rng = np.random.default_rng(seed + 1)
        m = np.ones(self.N, dtype=bool) if mask is None else mask
        self._reset_envs(m)
        self.ep.ret[m] = 0.0
        self.ep.length[m] = 0
        self.ep.start_t[m] = self.sim.t[m] if getattr(self, "sim", None) is not None else 0.0
        self.done[m] = False
        self.outcome[m] = 0
        for f in self.recorders:
            f(self, "reset", m)
        return self._observe(), {}

    def step(self, action: np.ndarray):
        action = np.clip(np.asarray(action, dtype=float).reshape(self.N, -1), -1.0, 1.0)
        return self._advance(lambda: self._decode(action))

    def step_command(self, cmd: Command | Callable[[], Command]):
        return self._advance(cmd if callable(cmd) else (lambda: cmd))

    def _advance(self, make_cmd: Callable[[], Command]):
        N = self.N
        reward = np.zeros(N)
        term = np.zeros(N, dtype=bool)
        trunc = np.zeros(N, dtype=bool)
        outc = np.zeros(N, dtype=int)
        alive = ~self.done
        for _ in range(self.decimation):
            cmd = make_cmd()
            self._freeze(cmd, ~alive)
            self.sim.step(cmd)
            r, te, tr, oc = self._evaluate()
            bad = self.sim.invalid
            if bad.any():
                # Numerically invalid state: end as the task's generic failure.
                te = te | bad
                oc = np.where(bad & (oc == 0), 2, oc)
                r = np.where(bad, np.nan_to_num(r, nan=0.0), r)
            reward += np.where(alive, r, 0.0)
            new_te = alive & te
            new_tr = alive & tr & ~te
            term |= new_te
            trunc |= new_tr
            outc = np.where(new_te | new_tr, oc, outc)
            alive &= ~(new_te | new_tr)
            for f in self.recorders:
                f(self, "step", None)
            if not alive.any():
                break
        self.ep.ret += reward
        self.ep.length += 1
        finished = term | trunc
        info: dict[str, Any] = {"outcome": outc.copy()}
        if finished.any():
            info["final_obs"] = self._observe()
            info["episode"] = {"return": self.ep.ret[finished].copy(), "length": self.ep.length[finished].copy(),
                               "outcome": outc[finished].copy(),
                               "outcome_name": [self.OUTCOMES[o] for o in outc[finished]],
                               "env": np.nonzero(finished)[0], **self._episode_extra(finished)}
            self.outcome[finished] = outc[finished]
            if self.autoreset:
                self.reset(mask=finished)
            else:
                self.done |= finished
        obs = self._observe()
        return obs, reward, term, trunc, info

    def _freeze(self, cmd: Command, mask: np.ndarray):
        """Environments that are done (no autoreset) get null commands."""
        if not mask.any():
            return
        cmd.throttle[mask] = 0.0
        cmd.gimbal[mask] = 0.0
        cmd.fins[mask] = 0.0
        cmd.rcs[mask] = 0.0

    # --------------------------------------------------------- helpers
    def describe(self) -> dict:
        return {"task": self.name, "preset": self.preset, "num_envs": self.N, "config": self.cfg,
                "obs_dim": self.obs_dim, "act_dim": self.act_dim, "outcomes": self.OUTCOMES}


def evaluate(task: RocketTask, policy=None, episodes: int = 32, max_steps: int = 10 ** 7,
             seed: int | None = 0, deterministic: bool = True, verbose: bool = False) -> dict:
    """Run ``episodes`` episodes (policy=None: the task's baseline autopilot).

    ``policy`` may be an autopilot (``__call__(task) -> Command``) or an action
    policy (``act(obs) -> actions``). Returns per-episode records and a summary.
    """
    obs, _ = task.reset(seed=seed)
    pilot = task.baseline() if policy is None else policy
    is_pilot = hasattr(pilot, "command")
    if hasattr(pilot, "reset"):
        pilot.reset(np.ones(task.N, dtype=bool))
    records: list[dict] = []
    steps = 0
    while len(records) < episodes and steps < max_steps:
        if is_pilot:
            obs, r, te, tr, info = task.step_command(lambda: pilot.command(task))
        else:
            obs, r, te, tr, info = task.step(pilot.act(obs, deterministic=deterministic)
                                             if hasattr(pilot, "act") else pilot(obs))
        steps += 1
        if "episode" in info:
            ep = info["episode"]
            for k in range(len(ep["return"])):
                rec = {key: (val[k] if hasattr(val, "__len__") and len(val) == len(ep["return"]) else val)
                       for key, val in ep.items()}
                records.append({k2: (v2.item() if hasattr(v2, "item") else v2) for k2, v2 in rec.items()})
            if hasattr(pilot, "reset"):
                m = np.zeros(task.N, dtype=bool)
                m[ep["env"]] = True
                pilot.reset(m)
            if verbose:
                print(f"{len(records)}/{episodes} episodes, last outcome {ep['outcome_name']}")
    records = records[:episodes]
    succ = [r["outcome_name"] == "success" for r in records]
    summary = {"episodes": len(records), "success_rate": float(np.mean(succ)) if records else 0.0,
               "mean_return": float(np.mean([r["return"] for r in records])) if records else 0.0,
               "outcomes": {o: sum(r["outcome_name"] == o for r in records) for o in task.OUTCOMES}}
    numeric = {k for r in records for k, v in r.items() if isinstance(v, (int, float)) and k not in ("env", "outcome")}
    for k in sorted(numeric):
        vals = [r[k] for r in records if isinstance(r.get(k), (int, float))]
        if vals:
            summary[f"mean_{k}"] = float(np.mean(vals))
    return {"summary": summary, "episodes": records}
