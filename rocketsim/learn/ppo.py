# SPDX-License-Identifier: BSD-3-Clause
"""Compact PPO for the batched rocket tasks (PyTorch, CPU by default).

    python -m rocketsim.learn.ppo --task recovery --preset terminal --steps 2e6 --out runs/rec_terminal

Gaussian policy with a learned state-independent log-std, separate value
network, running observation normalisation, GAE, clipped surrogate, value
bootstrapping on time-limit truncation (from ``info["final_obs"]``). The
saved checkpoint holds the weights, the normaliser and the task config, and
loads into ``PPOAgent`` for evaluation with ``tasks.evaluate``.
"""
from __future__ import annotations

import argparse
import csv
import json
import pathlib
import time

import numpy as np
import torch
import torch.nn as nn

from ..tasks import evaluate, make


class RunningNorm:
    def __init__(self, dim: int, clip: float = 10.0):
        self.mean = np.zeros(dim)
        self.var = np.ones(dim)
        self.count = 1e-4
        self.clip = clip

    def update(self, x: np.ndarray):
        b_mean, b_var, n = x.mean(0), x.var(0), x.shape[0]
        delta = b_mean - self.mean
        tot = self.count + n
        self.mean = self.mean + delta * n / tot
        self.var = (self.var * self.count + b_var * n + delta ** 2 * self.count * n / tot) / tot
        self.count = tot

    def __call__(self, x: np.ndarray) -> np.ndarray:
        return np.clip((x - self.mean) / np.sqrt(self.var + 1e-8), -self.clip, self.clip)

    def state_dict(self):
        return {"mean": self.mean.tolist(), "var": self.var.tolist(), "count": self.count}

    def load(self, d):
        self.mean, self.var, self.count = np.array(d["mean"]), np.array(d["var"]), d["count"]


def mlp(i, o, h=(256, 256), act=nn.Tanh):
    layers, d = [], i
    for k in h:
        layers += [nn.Linear(d, k), act()]
        d = k
    layers.append(nn.Linear(d, o))
    return nn.Sequential(*layers)


class ActorCritic(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int, hidden=(256, 256), log_std0: float = -0.5):
        super().__init__()
        self.pi = mlp(obs_dim, act_dim, hidden)
        self.v = mlp(obs_dim, 1, hidden)
        self.log_std = nn.Parameter(torch.full((act_dim,), log_std0))
        nn.init.orthogonal_(self.pi[-1].weight, 0.01)
        nn.init.zeros_(self.pi[-1].bias)

    def dist(self, obs):
        mu = self.pi(obs)
        return torch.distributions.Normal(mu, self.log_std.exp().expand_as(mu))

    def value(self, obs):
        return self.v(obs).squeeze(-1)


class PPOAgent:
    """Policy wrapper usable by ``tasks.evaluate`` (``act(obs)``)."""

    def __init__(self, model: ActorCritic, norm: RunningNorm, device="cpu"):
        self.model = model
        self.norm = norm
        self.device = device

    @torch.no_grad()
    def act(self, obs, deterministic: bool = True):
        o = torch.as_tensor(self.norm(obs), dtype=torch.float32, device=self.device)
        d = self.model.dist(o)
        a = d.mean if deterministic else d.sample()
        return a.clamp(-1, 1).cpu().numpy()

    @classmethod
    def load(cls, path: str | pathlib.Path, device="cpu"):
        ck = torch.load(path, map_location=device, weights_only=False)
        model = ActorCritic(ck["obs_dim"], ck["act_dim"], tuple(ck.get("hidden", (256, 256))))
        model.load_state_dict(ck["model"])
        norm = RunningNorm(ck["obs_dim"])
        norm.load(ck["norm"])
        agent = cls(model, norm, device)
        agent.meta = ck
        return agent


def train(task_name: str, preset: str | None, out: str, steps: float = 2e6, num_envs: int = 64,
          rollout: int = 64, epochs: int = 5, minibatches: int = 8, lr: float = 3e-4, gamma: float = 0.99,
          lam: float = 0.95, clip: float = 0.2, ent: float = 0.0, vf: float = 0.5, seed: int = 0,
          hidden=(256, 256), config: dict | None = None, eval_every: float = 5e5, eval_episodes: int = 32,
          threads: int = 4, log_std0: float = -0.5, verbose: bool = True, init: str | None = None,
          vf_warmup: int | None = None, init_std: float | None = None, target_kl: float | None = None,
          bc_coef: float = 0.0, freeze_norm: bool | None = None) -> dict:
    """``init``: start from a checkpoint (e.g. a DAgger student) — policy and
    observation normaliser; ``init_std`` resets its exploration noise (a
    landing policy that lands 81 % of the time lands 19 % with sigma 0.22 and
    75 % with 0.05, scripts/noise_sensitivity.py). The first ``vf_warmup``
    updates (default 10 with ``init``) fit only the value function, so the
    untrained critic does not wreck the imitated policy. ``target_kl`` stops an
    update's epochs once the policy has moved that far; ``bc_coef`` adds a
    squared pull of the policy mean toward the ``init`` policy (fine-tuning
    without forgetting). ``freeze_norm`` (default: with ``init``) keeps the
    observation normaliser the policy was trained with: updating it with the
    states the fine-tuned policy visits shifts every input of the network."""
    torch.manual_seed(seed)
    torch.set_num_threads(threads)
    outp = pathlib.Path(out)
    outp.mkdir(parents=True, exist_ok=True)
    task = make(task_name, num_envs=num_envs, seed=seed, preset=preset, config=config)
    obs_dim, act_dim = task.obs_dim, task.act_dim
    norm = RunningNorm(obs_dim)
    if init:
        ck0 = torch.load(init, map_location="cpu", weights_only=False)
        if (ck0["obs_dim"], ck0["act_dim"]) != (obs_dim, act_dim):
            raise ValueError(f"{init}: checkpoint is for obs/act {ck0['obs_dim']}/{ck0['act_dim']}, "
                             f"task has {obs_dim}/{act_dim}")
        hidden = tuple(ck0.get("hidden", hidden))
        model = ActorCritic(obs_dim, act_dim, hidden, log_std0)
        model.load_state_dict(ck0["model"])
        norm.load(ck0["norm"])
        if init_std is not None:
            with torch.no_grad():
                model.log_std.fill_(float(np.log(init_std)))
    else:
        model = ActorCritic(obs_dim, act_dim, hidden, log_std0)
    vf_warmup = (10 if init else 0) if vf_warmup is None else vf_warmup
    freeze_norm = bool(init) if freeze_norm is None else freeze_norm
    pi0 = None
    if init and bc_coef > 0:
        import copy
        pi0 = copy.deepcopy(model.pi).requires_grad_(False)
    opt = torch.optim.Adam(model.parameters(), lr=lr, eps=1e-5)
    obs, _ = task.reset(seed=seed)
    if not freeze_norm:
        norm.update(obs)
    meta = {"task": task_name, "preset": preset, "config": config, "obs_dim": obs_dim, "act_dim": act_dim,
            "hidden": list(hidden), "seed": seed, "init": init, "init_std": init_std, "gamma": gamma, "lr": lr,
            "vf_warmup": vf_warmup, "target_kl": target_kl, "bc_coef": bc_coef, "freeze_norm": freeze_norm}
    (outp / "meta.json").write_text(json.dumps(meta, indent=1, default=str))
    log = open(outp / "progress.csv", "w", newline="")
    writer = csv.writer(log)
    writer.writerow(["steps", "updates", "time_s", "ep_return", "success_rate", "episodes", "eval_success",
                     "eval_return", "std"])
    total = int(steps)
    n_updates = total // (num_envs * rollout)
    t_start = time.time()
    ep_returns, ep_success = [], []
    next_eval = 0 if init else eval_every        # with init: evaluate the starting policy too
    best = -1e9
    history = []
    for upd in range(1, n_updates + 1):
        frac = 1.0 - (upd - 1) / n_updates
        for g in opt.param_groups:
            g["lr"] = lr * frac
        B_obs = np.zeros((rollout, num_envs, obs_dim), np.float32)
        B_act = np.zeros((rollout, num_envs, act_dim), np.float32)
        B_logp = np.zeros((rollout, num_envs), np.float32)
        B_rew = np.zeros((rollout, num_envs), np.float32)
        B_done = np.zeros((rollout, num_envs), np.float32)
        B_val = np.zeros((rollout + 1, num_envs), np.float32)
        B_boot = np.zeros((rollout, num_envs), np.float32)
        for t in range(rollout):
            o_n = norm(obs)
            with torch.no_grad():
                ot = torch.as_tensor(o_n, dtype=torch.float32)
                d = model.dist(ot)
                a = d.sample()
                logp = d.log_prob(a).sum(-1)
                v = model.value(ot)
            act = a.numpy()
            obs2, rew, term, trunc, info = task.step(act)
            B_obs[t], B_act[t], B_logp[t], B_val[t] = o_n, act, logp.numpy(), v.numpy()
            B_rew[t] = rew
            B_done[t] = (term | trunc).astype(np.float32)
            if trunc.any() and "final_obs" in info:
                with torch.no_grad():
                    fv = model.value(torch.as_tensor(norm(info["final_obs"]), dtype=torch.float32)).numpy()
                B_boot[t] = np.where(trunc, fv, 0.0)
            if "episode" in info:
                ep = info["episode"]
                ep_returns += list(ep["return"])
                ep_success += [o == "success" for o in ep["outcome_name"]]
            obs = obs2
            if not freeze_norm:
                norm.update(obs)
        with torch.no_grad():
            B_val[rollout] = model.value(torch.as_tensor(norm(obs), dtype=torch.float32)).numpy()
        # GAE (truncation: bootstrap the final observation's value).
        adv = np.zeros((rollout, num_envs), np.float32)
        last = np.zeros(num_envs, np.float32)
        for t in reversed(range(rollout)):
            nonterm = 1.0 - B_done[t]
            next_v = B_val[t + 1] * nonterm + B_boot[t]
            delta = B_rew[t] + gamma * next_v - B_val[t]
            last = delta + gamma * lam * nonterm * last
            adv[t] = last
        ret = adv + B_val[:-1]
        bo = torch.as_tensor(B_obs.reshape(-1, obs_dim))
        ba = torch.as_tensor(B_act.reshape(-1, act_dim))
        blp = torch.as_tensor(B_logp.reshape(-1))
        badv = torch.as_tensor(adv.reshape(-1))
        bret = torch.as_tensor(ret.reshape(-1))
        n = bo.shape[0]
        mb = n // minibatches
        for _ in range(epochs):
            perm = torch.randperm(n)
            kls = []
            for k in range(minibatches):
                idx = perm[k * mb:(k + 1) * mb]
                d = model.dist(bo[idx])
                lp = d.log_prob(ba[idx]).sum(-1)
                ratio = (lp - blp[idx]).exp()
                a_ = badv[idx]
                a_ = (a_ - a_.mean()) / (a_.std() + 1e-8)
                pg = -torch.min(ratio * a_, ratio.clamp(1 - clip, 1 + clip) * a_).mean()
                vl = 0.5 * (model.value(bo[idx]) - bret[idx]).pow(2).mean()
                pw = 0.0 if upd <= vf_warmup else 1.0
                loss = pw * pg + vf * vl - pw * ent * d.entropy().sum(-1).mean()
                if pi0 is not None:
                    loss = loss + bc_coef * (d.mean - pi0(bo[idx])).pow(2).sum(-1).mean()
                kls.append(float((blp[idx] - lp).mean().detach()))
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 0.5)
                opt.step()
            if target_kl is not None and upd > vf_warmup and np.mean(kls) > 1.5 * target_kl:
                break
        steps_done = upd * num_envs * rollout
        r_mean = float(np.mean(ep_returns[-200:])) if ep_returns else float("nan")
        s_mean = float(np.mean(ep_success[-200:])) if ep_success else float("nan")
        e_succ = e_ret = float("nan")
        if steps_done >= next_eval or upd == n_updates:
            next_eval += eval_every
            agent = PPOAgent(model, norm)
            et = make(task_name, num_envs=min(num_envs, eval_episodes), seed=10_000 + seed, preset=preset, config=config)
            res = evaluate(et, agent, episodes=eval_episodes, seed=10_000 + seed)
            e_succ, e_ret = res["summary"]["success_rate"], res["summary"]["mean_return"]
            ck = {"model": model.state_dict(), "norm": norm.state_dict(), **meta, "steps": steps_done,
                  "eval": res["summary"]}
            torch.save(ck, outp / "last.pt")
            score = e_succ * 1000 + e_ret
            if score > best:
                best = score
                torch.save(ck, outp / "best.pt")
            history.append({"steps": steps_done, **res["summary"]})
        writer.writerow([steps_done, upd, round(time.time() - t_start, 1), r_mean, s_mean, len(ep_returns),
                         e_succ, e_ret, float(model.log_std.detach().exp().mean())])
        log.flush()
        if verbose and (upd % 10 == 0 or upd == n_updates or not np.isnan(e_succ)):
            print(f"[{steps_done / 1e6:6.2f}M] return {r_mean:8.2f} success {s_mean:5.2f} "
                  f"eval_success {e_succ:5.2f} std {float(model.log_std.detach().exp().mean()):.3f} "
                  f"({steps_done / (time.time() - t_start):.0f} steps/s)", flush=True)
    log.close()
    (outp / "history.json").write_text(json.dumps(history, indent=1, default=float))
    return {"out": str(outp), "history": history}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--task", required=True)
    ap.add_argument("--preset", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=float, default=2e6)
    ap.add_argument("--envs", type=int, default=64)
    ap.add_argument("--rollout", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--eval-every", type=float, default=5e5)
    ap.add_argument("--config", default=None, help="JSON overrides of the task config")
    ap.add_argument("--init", default=None, help="start from this checkpoint (PPO or DAgger)")
    ap.add_argument("--init-std", type=float, default=None, help="exploration std when starting from --init")
    ap.add_argument("--vf-warmup", type=int, default=None, help="critic-only updates first (default 10 with --init)")
    ap.add_argument("--target-kl", type=float, default=None)
    ap.add_argument("--bc-coef", type=float, default=0.0)
    a = ap.parse_args(argv)
    train(a.task, a.preset, a.out, a.steps, a.envs, a.rollout, lr=a.lr, gamma=a.gamma, seed=a.seed,
          threads=a.threads, eval_every=a.eval_every, config=json.loads(a.config) if a.config else None,
          init=a.init, init_std=a.init_std, vf_warmup=a.vf_warmup, target_kl=a.target_kl, bc_coef=a.bc_coef)


if __name__ == "__main__":
    main()
