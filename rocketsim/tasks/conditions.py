# SPDX-License-Identifier: BSD-3-Clause
"""Paired evaluation: one episode per environment.

``tasks.evaluate(task, policy, episodes=N)`` auto-resets and keeps the first N
episodes to finish: an environment that fails fast starts a second episode that
can finish before a slow environment's first, so short (usually failed)
episodes are over-represented, and after the first N starts each method sees
different initial states. ``evaluate_once`` runs the task without auto-reset
until every environment has finished its single episode: with the same seed,
every method starts from the same N initial states and, as the physics steps
all environments every step, sees the same gust history. Environment i of seed
s is then the same episode for every method, which is what the paired tests of
``tasks/stats.py`` need.
"""
from __future__ import annotations

import numpy as np


def evaluate_once(task, policy=None, seed: int = 0, deterministic: bool = True, max_steps: int = 10 ** 6) -> dict:
    """One episode per environment, without auto-reset.

    ``policy`` None: the task's reference autopilot; else an autopilot (``command(task) -> Command``) or
    an action policy (``act(obs) -> actions``). Returns the per-episode records
    in environment order and a summary, like ``tasks.evaluate``.
    """
    task.autoreset = False
    obs, _ = task.reset(seed=seed)
    if policy is None:
        pilot = task.baseline()
    else:
        pilot = policy
    is_pilot = hasattr(pilot, "command")
    if hasattr(pilot, "reset"):
        pilot.reset(np.ones(task.N, dtype=bool))
    records: list[dict | None] = [None] * task.N
    for _ in range(max_steps):
        if is_pilot:
            obs, r, te, tr, info = task.step_command(lambda: pilot.command(task))
        else:
            obs, r, te, tr, info = task.step(pilot.act(obs, deterministic=deterministic)
                                             if hasattr(pilot, "act") else pilot(obs))
        if "episode" in info:
            ep = info["episode"]
            for k, env in enumerate(ep["env"]):
                rec = {key: (val[k] if hasattr(val, "__len__") and len(val) == len(ep["env"]) else val)
                       for key, val in ep.items()}
                records[int(env)] = {k2: (v2.item() if hasattr(v2, "item") else v2) for k2, v2 in rec.items()}
        if task.done.all():
            break
    recs = [r for r in records if r is not None]
    succ = [r["outcome_name"] == "success" for r in recs]
    summary = {"episodes": len(recs), "success_rate": float(np.mean(succ)) if recs else 0.0,
               "mean_return": float(np.mean([r["return"] for r in recs])) if recs else 0.0,
               "outcomes": {o: sum(r["outcome_name"] == o for r in recs) for o in task.OUTCOMES}}
    return {"summary": summary, "episodes": recs}


def outcome_counts(records: list[dict]) -> dict:
    out: dict[str, int] = {}
    for r in records:
        out[r["outcome_name"]] = out.get(r["outcome_name"], 0) + 1
    return out


def summarise(records: list[dict]) -> dict:
    """Successes, outcome counts and the mean landing metrics over the successes."""
    ok = [r for r in records if r["outcome_name"] == "success"]
    s = {"episodes": len(records), "success": len(ok), "outcomes": outcome_counts(records)}
    for k in ("miss_m", "touchdown_speed", "prop_left_kg", "time_s", "max_leg_load_kN"):
        if ok:
            s[f"{k}_success_mean"] = float(np.mean([r[k] for r in ok]))
    return s
