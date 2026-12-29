# SPDX-License-Identifier: BSD-3-Clause
"""Mission 5 — Multi-body route planning.

A sequential decision problem on top of the patched-conic model of
``planning.route``: at every body the agent picks the next body, the time of
flight and the departure time (or stay time), and pays the delta-v of the
resulting Lambert leg out of the vehicle's staged propellant budget (from the
rocket description). Episodes end when every required target is visited (and
home reached if required), when the propellant is gone, or when the mission
time runs out.

Presets span the Solar System (a Voyager-like outer-planet grand tour in the
1977 window, a Mars round trip, an inner-planet and asteroid tour) and another
star: TRAPPIST-1, whose seven planets orbit within 19 days.
"""
from __future__ import annotations

import numpy as np

from ..celestial.ephemeris import get as get_system, t_from_date
from ..constants import DAY
from ..planning.route import (Evaluator, RouteProblem, Target, VehicleBudget, hohmann_tof, leg_grid, plan_beam,
                              plan_greedy)
from .base import Box, RocketTask


class RouteTask(RocketTask):
    name = "route"
    OUTCOMES = ["running", "success", "partial", "timeout", "out_of_propellant", "infeasible_leg"]
    DEFAULTS = {
        "rocket": "nezha_probe",
        "system": "solar_system",
        "start": "earth",
        "park_altitude": 300e3,
        "window": ["2030-01-01", "2031-12-31"],
        "targets": [{"body": "venus", "mode": "flyby"}, {"body": "mars", "mode": "orbit", "required": True}],
        "return_home": False,
        "max_duration_days": 3650,
        "max_legs": 5,
        "planner": {"beam": 24, "n_dep": 36, "n_tof": 24, "refine": True},
        "reward": {"visit": 10.0, "required": 20.0, "dv": 1.0 / 1000.0, "success": 50.0, "failure": -20.0},
        "tof_range": [0.1, 2.0],
    }
    PRESETS = {
        "mars_orbit": {},
        "mars_round_trip": {"targets": [{"body": "mars", "mode": "orbit", "required": True, "stay_days": [300, 550]}],
                            "return_home": True, "max_duration_days": 1300, "max_legs": 2,
                            "window": ["2030-06-01", "2031-06-30"]},
        "grand_tour": {"window": ["1976-06-01", "1978-12-31"],
                       "targets": [{"body": b, "mode": "flyby", "required": True}
                                   for b in ("jupiter", "saturn", "uranus", "neptune")],
                       "max_duration_days": 15 * 365, "max_legs": 4, "tof_range": [0.04, 1.5],
                       "planner": {"beam": 32, "n_dep": 60, "n_tof": 40}},
        "outer_orbiter": {"window": ["2031-01-01", "2034-12-31"],
                          "targets": [{"body": "jupiter", "mode": "flyby"},
                                      {"body": "saturn", "mode": "orbit", "required": True, "orbit_altitude": 2.0e7,
                                       "apo_altitude": 9.0e9}],
                          "max_duration_days": 10 * 365, "max_legs": 3},
        "inner_tour": {"window": ["2032-01-01", "2033-12-31"],
                       "targets": [{"body": "venus", "mode": "flyby"}, {"body": "mars", "mode": "flyby"},
                                   {"body": "vesta", "mode": "flyby"}, {"body": "ceres", "mode": "flyby"}],
                       "max_duration_days": 8 * 365, "max_legs": 5},
        "trappist": {"system": "trappist1", "start": "trappist1e", "window": [0.0, 20.0],
                     "targets": [{"body": f"trappist1{c}", "mode": "flyby"} for c in "bcdfgh"],
                     "max_duration_days": 120, "max_legs": 6, "park_altitude": 300e3,
                     "planner": {"beam": 32, "n_dep": 40, "n_tof": 24}},
    }

    def _build(self):
        c = self.cfg
        self.system = get_system(c["system"])
        w = c["window"]
        if isinstance(w[0], str):
            window = (t_from_date(w[0]), t_from_date(w[1]))
        else:
            window = (float(w[0]) * DAY, float(w[1]) * DAY)
        self.budget = VehicleBudget.from_rocket(c["rocket"])
        tg = [Target(**t) for t in c["targets"]]
        self.problem = RouteProblem(self.system, c["start"], c["park_altitude"], window, tg, c["return_home"],
                                    max_duration=c["max_duration_days"] * DAY, max_legs=c["max_legs"],
                                    budget=self.budget)
        self.ev = Evaluator(self.problem)
        self.cands = [t.body for t in tg] + ([c["start"]] if c["return_home"] else [])
        K = len(self.cands)
        self.K = K
        # (next body, time of flight, departure/stay time, end-the-mission flag)
        self.action_space = Box(-np.ones(4), np.ones(4))
        self.observation_space = Box(-np.full(2 * K + 6, 10.0), np.full(2 * K + 6, 10.0))
        N = self.N
        self.cur = [c["start"]] * N
        self.mode = ["start"] * N
        self.t = np.zeros(N)
        self.vinf = [None] * N
        self.state = [self.budget.initial()] * N
        self.visited = np.zeros((N, K), dtype=bool)
        self.legs: list[list] = [[] for _ in range(N)]
        self.dv0 = self.budget.dv_left(self.budget.initial())
        self.sim = None

    def _reset_envs(self, mask):
        for i in np.nonzero(mask)[0]:
            self.cur[i] = self.cfg["start"]
            self.mode[i] = "start"
            self.t[i] = self.problem.window[0]
            self.vinf[i] = None
            self.state[i] = self.budget.initial()
            self.visited[i] = False
            self.legs[i] = []

    # ------------------------------------------------------------ actions
    def decode(self, i: int, a: np.ndarray):
        """Action -> (next body, departure time, time of flight)."""
        K = self.K
        k = int(np.clip(np.floor((a[0] + 1.0) / 2.0 * K), 0, K - 1))
        nxt = self.cands[k]
        here = self.cur[i]
        lo, hi = self.cfg["tof_range"]
        th = hohmann_tof(self.system, here, nxt) if nxt != here else 30 * DAY
        tof = th * lo * (hi / lo) ** ((a[1] + 1.0) / 2.0)
        f = (a[2] + 1.0) / 2.0
        if self.mode[i] == "start":
            t_dep = self.problem.window[0] + f * (self.problem.window[1] - self.problem.window[0])
        elif self.mode[i] in ("orbit", "land"):
            tg = self.problem.target(here)
            t_dep = self.t[i] + (tg.stay_days[0] + f * (tg.stay_days[1] - tg.stay_days[0])) * DAY
        else:
            t_dep = self.t[i]
        return nxt, t_dep, tof

    def encode(self, i: int, nxt: str, t_dep: float, tof: float) -> np.ndarray:
        """Inverse of decode (for planners that execute through the env)."""
        K = self.K
        k = self.cands.index(nxt)
        a0 = (k + 0.5) / K * 2.0 - 1.0
        lo, hi = self.cfg["tof_range"]
        th = hohmann_tof(self.system, self.cur[i], nxt)
        a1 = 2.0 * np.log(max(tof / (th * lo), 1e-9)) / np.log(hi / lo) - 1.0
        if self.mode[i] == "start":
            w0, w1 = self.problem.window
            a2 = 2.0 * (t_dep - w0) / max(w1 - w0, 1.0) - 1.0
        elif self.mode[i] in ("orbit", "land"):
            tg = self.problem.target(self.cur[i])
            s = (t_dep - self.t[i]) / DAY
            a2 = 2.0 * (s - tg.stay_days[0]) / max(tg.stay_days[1] - tg.stay_days[0], 1e-9) - 1.0
        else:
            a2 = 0.0
        return np.clip([a0, a1, a2, -1.0], -1, 1)

    def step(self, action):
        a = np.clip(np.asarray(action, float).reshape(self.N, -1), -1.0, 1.0)
        c = self.cfg
        rw = c["reward"]
        N = self.N
        reward = np.zeros(N)
        term = np.zeros(N, dtype=bool)
        trunc = np.zeros(N, dtype=bool)
        outc = np.zeros(N, dtype=int)
        t_end = self.problem.window[0] + self.problem.max_duration
        for i in range(N):
            if self.done[i]:
                continue
            if a[i, 3] > 0.5 and self.legs[i]:
                req_done = all(self.visited[i, self.cands.index(t.body)] for t in self.problem.targets if t.required)
                ok = req_done and (not c["return_home"] or self.mode[i] == "home")
                reward[i] += rw["success"] if ok else 0.0
                term[i] = True
                outc[i] = 1 if ok else 2
                continue
            nxt, t_dep, tof = self.decode(i, a[i])
            tgt = self.problem.target(nxt)
            home = nxt == c["start"] and c["return_home"]
            mode = "home" if home else (tgt.mode if tgt else "flyby")
            bad = nxt == self.cur[i]
            if not bad:
                g = leg_grid(self.system, self.cur[i], nxt, np.array([t_dep]), np.array([tof]))
                bad = not bool(g["ok"][0])
            if bad:
                reward[i] += rw["failure"]
                term[i] = True
                outc[i] = 5
                continue
            vin = None if self.vinf[i] is None else self.vinf[i][None]
            dv_d, rp = self.ev.departure_cost(self.cur[i], g["vinf_out"], vin, self.mode[i])
            dv_a = self.ev.arrival_cost(nxt, g["vinf_in"], mode)
            st, f1 = self.budget.apply(self.state[i], float(dv_d[0]))
            st, f2 = self.budget.apply(st, float(dv_a[0]))
            dv = float(dv_d[0] + dv_a[0])
            reward[i] -= rw["dv"] * dv
            if not (f1 and f2):
                reward[i] += rw["failure"]
                term[i] = True
                outc[i] = 4
                self.state[i] = st
                continue
            from ..planning.route import Leg
            self.legs[i].append(Leg(self.cur[i], nxt, float(t_dep), float(t_dep + tof), g["v1"][0], g["v2"][0],
                                    g["vinf_out"][0], g["vinf_in"][0], float(dv_d[0]), float(dv_a[0]),
                                    float(np.ravel(rp)[0]) if np.ndim(rp) else 0.0, note=f"{self.mode[i]}->{mode}"))
            k = self.cands.index(nxt)
            if not self.visited[i, k] and not home:
                reward[i] += rw["required"] if (tgt and tgt.required) else rw["visit"]
            self.visited[i, k] = True
            self.state[i] = st
            self.cur[i] = nxt
            self.mode[i] = mode
            self.t[i] = t_dep + tof
            self.vinf[i] = None if mode in ("orbit", "land", "home") else g["vinf_in"][0]
            req_done = all(self.visited[i, self.cands.index(t.body)] for t in self.problem.targets if t.required)
            all_done = self.visited[i, :len(self.problem.targets)].all()
            finished = (req_done and (not c["return_home"] or home)) and (all_done or c["return_home"] or
                                                                           len(self.legs[i]) >= c["max_legs"])
            if finished:
                reward[i] += rw["success"]
                term[i] = True
                outc[i] = 1
            elif self.t[i] > t_end or len(self.legs[i]) >= c["max_legs"] or home:
                term[i] = True
                outc[i] = 2 if self.visited[i].any() else 3
        self.ep.ret += reward
        self.ep.length += 1
        finished = term | trunc
        info = {"outcome": outc}
        if finished.any():
            info["final_obs"] = self._observe()
            info["episode"] = {"return": self.ep.ret[finished].copy(), "length": self.ep.length[finished].copy(),
                               "outcome": outc[finished], "outcome_name": [self.OUTCOMES[o] for o in outc[finished]],
                               "env": np.nonzero(finished)[0], **self._episode_extra(finished)}
            self.outcome[finished] = outc[finished]
            if self.autoreset:
                self.reset(mask=finished)
            else:
                self.done |= finished
        return self._observe(), reward, term, trunc, info

    def step_command(self, cmd):
        raise TypeError("the route task is driven by (target, time-of-flight, departure) actions: use step()")

    def _episode_extra(self, mask):
        idx = np.nonzero(mask)[0]
        return {"visited": np.array([int(self.visited[i, :len(self.problem.targets)].sum()) for i in idx]),
                "dv_used_ms": np.array([sum(l.dv_dep + l.dv_arr for l in self.legs[i]) for i in idx]),
                "dv_left_ms": np.array([self.budget.dv_left(self.state[i]) for i in idx]),
                "duration_days": np.array([(self.legs[i][-1].t_arr - self.legs[i][0].t_dep) / DAY if self.legs[i] else 0.0
                                           for i in idx]),
                "route": ["-".join([self.cfg["start"]] + [l.to for l in self.legs[i]]) for i in idx]}

    # -------------------------------------------------------------- obs
    def _observe(self):
        N, K = self.N, self.K
        obs = np.zeros((N, 2 * K + 6), dtype=np.float32)
        span = self.problem.max_duration
        for i in range(N):
            if self.cur[i] in self.cands:
                obs[i, self.cands.index(self.cur[i])] = 1.0
            obs[i, K:2 * K] = self.visited[i]
            obs[i, 2 * K] = (self.t[i] - self.problem.window[0]) / span
            obs[i, 2 * K + 1] = self.budget.dv_left(self.state[i]) / max(self.dv0, 1.0)
            obs[i, 2 * K + 2] = 0.0 if self.vinf[i] is None else np.linalg.norm(self.vinf[i]) / 1e4
            obs[i, 2 * K + 3] = {"start": 0.0, "flyby": 1.0, "orbit": 2.0, "land": 3.0, "home": 4.0}[self.mode[i]] / 4
            obs[i, 2 * K + 4] = len(self.legs[i]) / self.cfg["max_legs"]
            obs[i, 2 * K + 5] = 1.0 if self.cfg["return_home"] else 0.0
        return obs

    def baseline(self):
        return RoutePilot(self)

    def plan(self, kind: str = "beam", verbose: bool = False):
        p = self.cfg["planner"]
        if kind == "greedy":
            return plan_greedy(self.problem, n_dep=p.get("n_dep", 36), n_tof=p.get("n_tof", 24), verbose=verbose)
        return plan_beam(self.problem, beam=p.get("beam", 24), n_dep=p.get("n_dep", 36), n_tof=p.get("n_tof", 24),
                         refine=p.get("refine", True), verbose=verbose, tof_range=tuple(self.cfg["tof_range"]))


class RoutePilot:
    """Baseline: beam-search (+ epoch refinement) plan, executed leg by leg."""

    def __init__(self, task: RouteTask, kind: str = "beam"):
        self.task = task
        self.plan = task.plan(kind)
        self.k = np.zeros(task.N, dtype=int)

    def reset(self, mask):
        self.k[mask] = 0

    def act(self, obs, deterministic=True):
        t = self.task
        acts = np.zeros((t.N, 4))
        acts[:, 3] = 1.0
        for i in range(t.N):
            k = int(self.k[i])
            if k < len(self.plan.legs):
                l = self.plan.legs[k]
                acts[i] = t.encode(i, l.to, l.t_dep, l.t_arr - l.t_dep)
            self.k[i] += 1
        return acts
