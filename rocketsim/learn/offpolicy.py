# SPDX-License-Identifier: BSD-3-Clause
"""Off-policy learners for the batched rocket tasks: SAC and TD3 (PyTorch, CPU).

    ./rocketsim.sh train landing --preset moon_terminal --algo sac --out runs/moon_sac
    ./rocketsim.sh train recovery --preset terminal --algo td3 --demos 50000 --bc-coef 1 --out runs/rec_td3

All N environments step together; every vector step adds N transitions to a
replay buffer and runs ``utd * N`` gradient steps (update-to-data ratio).
Terminations end the bootstrap, time-limit truncations do not (the next state
comes from ``info["final_obs"]``). Observations are normalised with running
statistics gathered during the first ``start_steps`` transitions and frozen
afterwards, so the stored transitions keep one meaning.

``demos`` > 0 records that many transitions of the task's baseline autopilot
through the policy's own action interface (``learn.imitation.expert_actions``;
recovery and landing tasks), keeps them in their own buffer and mixes them into
every batch (``demo_frac``, as in DDPGfD). ``bc_coef`` adds a behaviour-cloning
term on the demonstration samples to the actor loss, scaled by the mean |Q| so
that the coefficient is dimensionless (as in TD3+BC).

Checkpoints load with ``learn.load_policy`` like the PPO and DAgger ones.
"""
from __future__ import annotations

import argparse
import copy
import csv
import json
import math
import pathlib
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..tasks import evaluate, make
from .ppo import RunningNorm, mlp


class ReplayBuffer:
    def __init__(self, obs_dim: int, act_dim: int, capacity: int):
        self.cap = int(capacity)
        self.o = np.zeros((self.cap, obs_dim), np.float32)
        self.a = np.zeros((self.cap, act_dim), np.float32)
        self.r = np.zeros(self.cap, np.float32)
        self.o2 = np.zeros((self.cap, obs_dim), np.float32)
        self.d = np.zeros(self.cap, np.float32)
        self.i = 0
        self.n = 0

    def add(self, o, a, r, o2, d):
        k = len(o)
        idx = (self.i + np.arange(k)) % self.cap
        self.o[idx], self.a[idx], self.r[idx], self.o2[idx], self.d[idx] = o, a, r, o2, d
        self.i = int((self.i + k) % self.cap)
        self.n = min(self.n + k, self.cap)

    def sample(self, rng, b: int):
        idx = rng.integers(0, self.n, b)
        return self.o[idx], self.a[idx], self.r[idx], self.o2[idx], self.d[idx]


class SACActor(nn.Module):
    """Tanh-squashed Gaussian policy."""

    def __init__(self, obs_dim, act_dim, hidden):
        super().__init__()
        self.net = mlp(obs_dim, 2 * act_dim, hidden, nn.ReLU)

    def forward(self, o, deterministic: bool = False):
        mu, log_std = self.net(o).chunk(2, -1)
        log_std = log_std.clamp(-5.0, 2.0)
        std = log_std.exp()
        u = mu if deterministic else mu + std * torch.randn_like(mu)
        a = torch.tanh(u)
        logp = (torch.distributions.Normal(mu, std).log_prob(u)
                - 2.0 * (math.log(2.0) - u - F.softplus(-2.0 * u))).sum(-1)
        return a, logp, torch.tanh(mu)


class TD3Actor(nn.Module):
    def __init__(self, obs_dim, act_dim, hidden):
        super().__init__()
        self.net = mlp(obs_dim, act_dim, hidden, nn.ReLU)

    def forward(self, o):
        return torch.tanh(self.net(o))


class Critic(nn.Module):
    """Twin Q networks."""

    def __init__(self, obs_dim, act_dim, hidden):
        super().__init__()
        self.q1 = mlp(obs_dim + act_dim, 1, hidden, nn.ReLU)
        self.q2 = mlp(obs_dim + act_dim, 1, hidden, nn.ReLU)

    def forward(self, o, a):
        x = torch.cat([o, a], -1)
        return self.q1(x).squeeze(-1), self.q2(x).squeeze(-1)


class OffPolicyAgent:
    """Policy wrapper usable by ``tasks.evaluate`` (``act(obs)``)."""

    def __init__(self, actor: nn.Module, norm: RunningNorm, algo: str, expl_noise: float = 0.1):
        self.actor, self.norm, self.algo, self.expl_noise = actor, norm, algo, expl_noise

    @torch.no_grad()
    def act(self, obs, deterministic: bool = True):
        o = torch.as_tensor(self.norm(obs), dtype=torch.float32)
        if self.algo == "sac":
            a, _, a_det = self.actor(o, deterministic=deterministic)
            a = a_det if deterministic else a
        else:
            a = self.actor(o)
            if not deterministic:
                a = a + self.expl_noise * torch.randn_like(a)
        return a.clamp(-1, 1).numpy()

    @classmethod
    def load(cls, path, device="cpu"):
        ck = torch.load(path, map_location=device, weights_only=False)
        hidden = tuple(ck.get("hidden", (256, 256)))
        Actor = SACActor if ck["method"] == "sac" else TD3Actor
        actor = Actor(ck["obs_dim"], ck["act_dim"], hidden)
        actor.load_state_dict(ck["actor"])
        norm = RunningNorm(ck["obs_dim"])
        norm.load(ck["norm"])
        agent = cls(actor, norm, ck["method"], ck.get("expl_noise", 0.1))
        agent.meta = ck
        return agent


def record_demos(task_name, preset, config, n_steps: int, num_envs: int, seed: int):
    """Transitions of the baseline autopilot through the action interface."""
    from .imitation import expert_actions
    task = make(task_name, num_envs=num_envs, seed=seed, preset=preset, config=config)
    if task.name not in ("recovery", "landing"):
        raise ValueError("demonstrations need a recovery or landing task (expert_actions)")
    pilot = task.baseline()
    obs, _ = task.reset(seed=seed)
    pilot.reset(np.ones(task.N, dtype=bool))
    buf = ReplayBuffer(task.obs_dim, task.act_dim, n_steps + num_envs)
    succ = []
    while buf.n < n_steps:
        a = expert_actions(task, pilot)
        obs2, r, te, tr, info = task.step(a)
        nxt = obs2.copy()
        if "final_obs" in info:
            fin = te | tr
            nxt[fin] = info["final_obs"][fin]
        buf.add(obs, a, r, nxt, te.astype(np.float32))
        if "episode" in info:
            m = np.zeros(task.N, dtype=bool)
            m[info["episode"]["env"]] = True
            pilot.reset(m)
            succ += [o == "success" for o in info["episode"]["outcome_name"]]
        obs = obs2
    return buf, (float(np.mean(succ)) if succ else float("nan"))


def train(task_name: str, preset: str | None, out: str, algo: str = "sac", steps: float = 1e6,
          num_envs: int = 32, seed: int = 0, config: dict | None = None, hidden=(256, 256), lr: float = 3e-4,
          gamma: float = 0.99, tau: float = 0.005, batch: int = 256, utd: float = 0.25, start_steps: int = 10000,
          buffer: int = 1_000_000, demos: int = 0, demo_frac: float = 0.25, bc_coef: float = 0.0,
          expl_noise: float = 0.1, policy_noise: float = 0.2, noise_clip: float = 0.5, policy_delay: int = 2,
          eval_every: float = 2e5, eval_episodes: int = 32, threads: int = 4, verbose: bool = True) -> dict:
    if algo not in ("sac", "td3"):
        raise ValueError(f"algo must be sac or td3, not {algo!r}")
    torch.manual_seed(seed)
    torch.set_num_threads(threads)
    rng = np.random.default_rng(seed)
    outp = pathlib.Path(out)
    outp.mkdir(parents=True, exist_ok=True)
    task = make(task_name, num_envs=num_envs, seed=seed, preset=preset, config=config)
    od, ad, N = task.obs_dim, task.act_dim, task.N
    actor = SACActor(od, ad, hidden) if algo == "sac" else TD3Actor(od, ad, hidden)
    actor_t = copy.deepcopy(actor).requires_grad_(False)
    critic = Critic(od, ad, hidden)
    critic_t = copy.deepcopy(critic).requires_grad_(False)
    opt_a = torch.optim.Adam(actor.parameters(), lr=lr)
    opt_c = torch.optim.Adam(critic.parameters(), lr=lr)
    log_alpha = torch.zeros(1, requires_grad=True)
    opt_al = torch.optim.Adam([log_alpha], lr=lr)
    target_entropy = -float(ad)
    norm = RunningNorm(od)
    rb = ReplayBuffer(od, ad, buffer)
    demo, demo_success = None, None
    if demos > 0:
        demo, demo_success = record_demos(task_name, preset, config, demos, num_envs, seed + 1)
        norm.update(demo.o[:demo.n])
    meta = {"method": algo, "task": task_name, "preset": preset, "config": config, "obs_dim": od, "act_dim": ad,
            "hidden": list(hidden), "seed": seed, "gamma": gamma, "lr": lr, "utd": utd, "batch": batch,
            "demos": demos, "demo_frac": demo_frac, "demo_success": demo_success, "bc_coef": bc_coef,
            "expl_noise": expl_noise, "num_envs": num_envs}
    (outp / "meta.json").write_text(json.dumps(meta, indent=1, default=str))
    log = open(outp / "progress.csv", "w", newline="")
    writer = csv.writer(log)
    writer.writerow(["steps", "updates", "time_s", "ep_return", "success_rate", "episodes", "eval_success",
                     "eval_return", "std"])

    def tens(*xs):
        return [torch.as_tensor(x, dtype=torch.float32) for x in xs]

    def batch_sample():
        nd = int(round(batch * demo_frac)) if demo is not None else 0
        o, a, r, o2, d = rb.sample(rng, batch - nd)
        is_demo = np.zeros(batch, dtype=bool)
        if nd:
            do, da, dr, do2, dd = demo.sample(rng, nd)
            o, a, r, o2, d = (np.concatenate(p) for p in ((o, do), (a, da), (r, dr), (o2, do2), (d, dd)))
            is_demo[batch - nd:] = True
        o, o2 = norm(o), norm(o2)
        return (*tens(o, a, r, o2, d), torch.as_tensor(is_demo))

    n_upd = 0

    def update():
        nonlocal n_upd
        o, a, r, o2, d, is_demo = batch_sample()
        alpha = log_alpha.exp().detach()
        with torch.no_grad():
            if algo == "sac":
                a2, logp2, _ = actor(o2)
                q1t, q2t = critic_t(o2, a2)
                y = r + gamma * (1 - d) * (torch.min(q1t, q2t) - alpha * logp2)
            else:
                eps = (policy_noise * torch.randn_like(a)).clamp(-noise_clip, noise_clip)
                a2 = (actor_t(o2) + eps).clamp(-1, 1)
                q1t, q2t = critic_t(o2, a2)
                y = r + gamma * (1 - d) * torch.min(q1t, q2t)
        q1, q2 = critic(o, a)
        lc = F.mse_loss(q1, y) + F.mse_loss(q2, y)
        opt_c.zero_grad()
        lc.backward()
        opt_c.step()
        n_upd += 1
        if algo == "td3" and n_upd % policy_delay:
            return
        if algo == "sac":
            a_pi, logp, a_mean = actor(o)
            q = torch.min(*critic(o, a_pi))
            la = (alpha * logp - q).mean()
        else:
            a_pi = actor(o)
            a_mean = a_pi
            q = critic(o, a_pi)[0]
            la = -q.mean()
        if bc_coef > 0 and is_demo.any():
            la = la + bc_coef * q.abs().mean().detach() * (a_mean[is_demo] - a[is_demo]).pow(2).sum(-1).mean()
        opt_a.zero_grad()
        la.backward()
        opt_a.step()
        if algo == "sac":
            lal = -(log_alpha * (logp.detach() + target_entropy)).mean()
            opt_al.zero_grad()
            lal.backward()
            opt_al.step()
        with torch.no_grad():
            for net, tgt in ((critic, critic_t), (actor, actor_t)):
                for p, pt in zip(net.parameters(), tgt.parameters()):
                    pt.mul_(1 - tau).add_(tau * p)

    agent = OffPolicyAgent(actor, norm, algo, expl_noise)
    obs, _ = task.reset(seed=seed)
    total = int(steps)
    done_steps = 0
    owed = 0.0
    ep_returns, ep_success = [], []
    next_eval, next_log = eval_every, 0
    best = -1e9
    history = []
    t_start = time.time()
    frozen = False
    while done_steps < total:
        learning = done_steps >= start_steps or demo is not None
        if done_steps < start_steps and demo is None:
            act = rng.uniform(-1, 1, (N, ad))
        else:
            act = agent.act(obs, deterministic=False)
        obs2, r, te, tr, info = task.step(act)
        nxt = obs2.copy()
        if "final_obs" in info:
            fin = te | tr
            nxt[fin] = info["final_obs"][fin]
        rb.add(obs, act, r, nxt, te.astype(np.float32))
        if not frozen:
            norm.update(obs)
            frozen = done_steps + N >= start_steps
        if "episode" in info:
            ep_returns += list(info["episode"]["return"])
            ep_success += [o == "success" for o in info["episode"]["outcome_name"]]
        obs = obs2
        done_steps += N
        if learning and rb.n >= batch:
            owed += utd * N
            while owed >= 1.0:
                update()
                owed -= 1.0
        e_succ = e_ret = float("nan")
        if done_steps >= next_eval or done_steps >= total:
            next_eval += eval_every
            et = make(task_name, num_envs=min(num_envs, eval_episodes), seed=10_000 + seed, preset=preset,
                      config=config)
            res = evaluate(et, agent, episodes=eval_episodes, seed=10_000 + seed)
            e_succ, e_ret = res["summary"]["success_rate"], res["summary"]["mean_return"]
            ck = {"actor": actor.state_dict(), "norm": norm.state_dict(), **meta, "steps": done_steps,
                  "eval": res["summary"]}
            torch.save(ck, outp / "last.pt")
            score = e_succ * 1000 + e_ret
            if score > best:
                best = score
                torch.save(ck, outp / "best.pt")
            history.append({"steps": done_steps, **res["summary"]})
        if done_steps >= next_log or not np.isnan(e_succ):
            next_log = done_steps + 20 * N
            r_mean = float(np.mean(ep_returns[-200:])) if ep_returns else float("nan")
            s_mean = float(np.mean(ep_success[-200:])) if ep_success else float("nan")
            noise = log_alpha.exp().item() if algo == "sac" else expl_noise
            writer.writerow([done_steps, n_upd, round(time.time() - t_start, 1), r_mean, s_mean, len(ep_returns),
                             e_succ, e_ret, noise])
            log.flush()
            if verbose:
                print(f"[{algo} {done_steps / 1e6:6.3f}M] return {r_mean:8.2f} success {s_mean:5.2f} "
                      f"eval_success {e_succ:5.2f} updates {n_upd} "
                      f"({done_steps / (time.time() - t_start):.0f} steps/s)", flush=True)
    log.close()
    (outp / "history.json").write_text(json.dumps(history, indent=1, default=float))
    return {"out": str(outp), "history": history}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", required=True)
    ap.add_argument("--preset")
    ap.add_argument("--out", required=True)
    ap.add_argument("--algo", default="sac", choices=["sac", "td3"])
    ap.add_argument("--steps", type=float, default=1e6)
    ap.add_argument("--envs", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--utd", type=float, default=0.25)
    ap.add_argument("--demos", type=int, default=0)
    ap.add_argument("--demo-frac", type=float, default=0.25)
    ap.add_argument("--bc-coef", type=float, default=0.0)
    ap.add_argument("--eval-every", type=float, default=2e5)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--config")
    a = ap.parse_args(argv)
    train(a.task, a.preset, a.out, a.algo, a.steps, a.envs, a.seed, json.loads(a.config) if a.config else None,
          lr=a.lr, gamma=a.gamma, utd=a.utd, demos=a.demos, demo_frac=a.demo_frac, bc_coef=a.bc_coef,
          eval_every=a.eval_every, threads=a.threads)


if __name__ == "__main__":
    main()
