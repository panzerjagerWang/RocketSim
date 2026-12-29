# SPDX-License-Identifier: BSD-3-Clause
"""Imitation of the guidance-and-control baselines (DAgger).

Landing problems are hard to discover from scratch: a booster that cannot
hover must light its engine at the right height, at full authority, once. The
baselines solve them, so they make good teachers:

    python -m rocketsim.learn.imitation --task landing --preset moon_terminal --out runs/moon_bc

``expert_actions`` maps an autopilot command back into the task's normalised
thrust-vector action (throttle, tilt east / north from the vertical, auxiliary
channel, legs), so the student uses exactly the interface an RL policy uses.
DAgger rolls out a mixture of student and teacher, labels every visited state
with the teacher's action and regresses the policy mean on the aggregate. The
checkpoint is a regular PPO checkpoint (``PPOAgent.load``), usable for
evaluation or as the start of PPO fine-tuning.
"""
from __future__ import annotations

import argparse
import json
import pathlib

import numpy as np
import torch

from ..tasks import evaluate, make
from ..tasks.common import action_from_throttle
from .ppo import ActorCritic, PPOAgent, RunningNorm


def expert_actions(task, pilot) -> np.ndarray:
    """Teacher command -> normalised action (recovery / landing tasks, thrust-vector mode)."""
    cmd = pilot.command(task)
    sim = task.sim
    N = sim.N
    a = np.zeros((N, task.act_dim))
    g = task.landing_group
    a[:, 0] = action_from_throttle(cmd.throttle[:, g], task.min_thr)
    d = pilot.ap.last_d_des
    M = task.world.enu_matrix_inertial(sim.t)
    d_enu = np.einsum("nij,nj->ni", M, d)
    up = np.maximum(d_enu[:, 2], 1e-3)
    tmax = task.dec.max_tilt
    a[:, 2] = np.arctan(d_enu[:, 0] / up) / tmax
    a[:, 3] = np.arctan(d_enu[:, 1] / up) / tmax
    a[:, 4] = np.where(cmd.deploy_legs, 1.0, -1.0)
    if task.name == "landing":
        cut = cmd.cut_chute if cmd.cut_chute is not None else np.zeros(N, dtype=bool)
        a[:, 1] = np.where(cmd.deploy_chute, 1.0, np.where(cut, -1.0, 0.0))
    elif getattr(task, "full", False) and task.aux_group != task.landing_group:
        aux = cmd.throttle[:, task.aux_group]
        a[:, 1] = np.where(aux > 0, aux, -1.0)
    return np.clip(a, -1.0, 1.0)


def dagger(task_name: str, preset: str | None, out: str, iterations: int = 8, steps_per_iter: int = 20000,
           num_envs: int = 32, epochs: int = 30, seed: int = 0, config: dict | None = None,
           hidden=(256, 256), eval_episodes: int = 32, verbose: bool = True, threads: int = 4,
           throttle_weight: float = 1.0) -> dict:
    """``throttle_weight`` scales the throttle term of the regression loss."""
    torch.manual_seed(seed)
    torch.set_num_threads(threads)
    rng = np.random.default_rng(seed)
    outp = pathlib.Path(out)
    outp.mkdir(parents=True, exist_ok=True)
    task = make(task_name, num_envs=num_envs, seed=seed, preset=preset, config=config)
    pilot = task.baseline()
    model = ActorCritic(task.obs_dim, task.act_dim, hidden, log_std0=-1.5)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    norm = RunningNorm(task.obs_dim)
    X, Y = [], []
    history = []
    meta = {"task": task_name, "preset": preset, "config": config, "obs_dim": task.obs_dim,
            "act_dim": task.act_dim, "hidden": list(hidden), "seed": seed, "method": "dagger",
            "throttle_weight": throttle_weight}
    (outp / "meta.json").write_text(json.dumps(meta, indent=1, default=str))
    best = -1.0
    loss = torch.tensor(0.0)
    for it in range(iterations):
        beta = max(0.0, 1.0 - it / max(iterations - 2, 1))      # teacher share of the roll-outs
        obs, _ = task.reset(seed=seed + it)
        pilot.reset(np.ones(task.N, dtype=bool))
        agent = PPOAgent(model, norm)
        n = 0
        while n < steps_per_iter:
            act_t = expert_actions(task, pilot)
            X.append(obs.copy())
            Y.append(act_t.copy())
            act = act_t if (it == 0 or rng.random() < beta) else agent.act(obs, deterministic=True)
            obs, r, te, tr, info = task.step(act)
            if "episode" in info:
                m = np.zeros(task.N, dtype=bool)
                m[info["episode"]["env"]] = True
                pilot.reset(m)
            n += task.N
        Xa = np.concatenate(X)
        Ya = np.concatenate(Y)
        norm = RunningNorm(task.obs_dim)
        norm.update(Xa)
        xt = torch.as_tensor(norm(Xa), dtype=torch.float32)
        yt = torch.as_tensor(Ya, dtype=torch.float32)
        w = torch.ones(task.act_dim)
        w[0] = throttle_weight
        for _ in range(epochs):
            perm = torch.randperm(len(xt))
            for k in range(0, len(xt), 4096):
                idx = perm[k:k + 4096]
                loss = ((model.pi(xt[idx]) - yt[idx]).pow(2) * w).mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
        agent = PPOAgent(model, norm)
        et = make(task_name, num_envs=min(num_envs, eval_episodes), seed=10_000 + seed, preset=preset, config=config)
        res = evaluate(et, agent, episodes=eval_episodes, seed=10_000 + seed)
        s = res["summary"]
        history.append({"iteration": it, "samples": int(len(Xa)), "beta": beta, "loss": loss.item(), **s})
        ck = {"model": model.state_dict(), "norm": norm.state_dict(), **meta, "eval": s, "iteration": it}
        torch.save(ck, outp / "last.pt")
        (outp / "history.json").write_text(json.dumps(history, indent=1, default=float))
        if s["success_rate"] >= best:
            best = s["success_rate"]
            torch.save(ck, outp / "best.pt")
        if verbose:
            print(f"[DAgger {it}] samples {len(Xa)} beta {beta:.2f} loss {loss.item():.4f} "
                  f"eval success {s['success_rate']:.2f} return {s['mean_return']:.1f}", flush=True)
    return {"out": str(outp), "history": history}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--task", required=True)
    ap.add_argument("--preset")
    ap.add_argument("--out", required=True)
    ap.add_argument("--iterations", type=int, default=8)
    ap.add_argument("--steps", type=int, default=20000, help="environment steps collected per iteration")
    ap.add_argument("--envs", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--config")
    ap.add_argument("--throttle-weight", type=float, default=1.0)
    a = ap.parse_args(argv)
    dagger(a.task, a.preset, a.out, a.iterations, a.steps, a.envs, seed=a.seed,
           config=json.loads(a.config) if a.config else None, throttle_weight=a.throttle_weight)


if __name__ == "__main__":
    main()
