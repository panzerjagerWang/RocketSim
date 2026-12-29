# SPDX-License-Identifier: BSD-3-Clause
"""Learning on the rocket missions: PPO (``ppo``), SAC/TD3 (``offpolicy``), DAgger
imitation of the baselines (``imitation``) and a Gymnasium adapter (``gym_env``)."""


def load_policy(path, device="cpu"):
    """Any checkpoint written by the trainers here -> an object with ``act(obs)``."""
    import torch
    ck = torch.load(path, map_location=device, weights_only=False)
    if ck.get("method") in ("sac", "td3"):
        from .offpolicy import OffPolicyAgent
        return OffPolicyAgent.load(path, device)
    from .ppo import PPOAgent
    return PPOAgent.load(path, device)


def policy_task_args(policy, task: str, preset: str | None, config: dict | None):
    """(preset, config) for evaluating ``policy`` on ``task``: the task settings the
    policy was trained with (control period, action mode, ...) under the given
    overrides."""
    from ..tasks.base import deep_update
    meta = getattr(policy, "meta", {}) or {}
    if meta.get("task") and meta["task"] != task:
        raise ValueError(f"the policy was trained on '{meta['task']}', not '{task}'")
    base = dict(meta.get("config") or {})
    return preset or meta.get("preset"), deep_update(base, config) if config else (base or None)
