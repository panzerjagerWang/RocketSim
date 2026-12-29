# SPDX-License-Identifier: BSD-3-Clause
"""Mission 2 — Satellite deployment in orbit.

A restartable stage starts in a parking orbit with a stack of satellites and
must place each one into its slot: circular orbits at the target altitude,
equally spaced in argument of latitude (a phased constellation plane), or
one satellite per altitude ("multi_altitude").

The decision interval is a manoeuvre, not a physics tick (deployments last
hours): each step the agent may release the next satellite, then commands an
impulse (radial / along-track / normal, flown as a finite burn by the 6-DOF
vehicle with closed-loop delta-v cut-off), then a coast that is propagated
analytically. Slot quality is judged on all satellites propagated to the end
of the episode.

Mode "dispense" (Starship flight 15's 26 Starlink V3): the stage stays in its orbit
and pushes the satellites out one by one, every "interval" seconds, out of a
dispenser that points along "release_dir_rtn" (radial, along-track, normal); the
satellites raise themselves later. Success: every satellite out, and no two objects
(the stage and each satellite, from "grace" seconds after their releases) closer than
"safe_distance" over the deployment and "check_orbits" orbits after it (two-body
propagation). A push straight along the normal or the radius brings a satellite
back to the stage within an orbit; part of it along-track makes it drift away.
"""
from __future__ import annotations

import numpy as np

from ..control.orbital import BurnExecutor, circularize_dv, hohmann_plan, phasing_plan, rtn_basis
from ..mathx import unit
from ..orbits import kepler
from ..sim.placement import attitude_from_axes
from ..sim.simulator import Command, RocketSim
from .base import Box, RocketTask
from .common import make_world, vehicle

TWO_PI = 2 * np.pi


def wrap(a):
    return (a + np.pi) % TWO_PI - np.pi


class DeployTask(RocketTask):
    name = "deploy"
    OUTCOMES = ["running", "success", "missed_slots", "timeout", "out_of_propellant", "reentry", "recontact"]
    DEFAULTS = {
        "rocket": "nezha_kick",
        "stage": None,                     # one stage of the rocket alone (None: the whole rocket)
        "world": {"body": "earth", "use_j2": False},
        "parking": {"altitude": 300e3, "inclination_deg": 53.0, "raan_deg": 0.0, "u_deg": 0.0,
                    "altitude_jitter": 2e3, "u_jitter_deg": 180.0},
        "target": {"mode": "constellation", "altitude": 550e3, "altitudes": None, "count": None,
                   "tol_alt": 5e3, "tol_ecc": 0.002, "tol_phase_deg": 3.0,
                   # dispense: release interval [s], dispenser direction (None: along the orbit
                   # normal, body x), minimum separation [m], window after the last release
                   # [orbits], and the time after each release before it counts [s]
                   "interval": 0.0, "release_dir_rtn": None, "safe_distance": 10.0,
                   "check_orbits": 2.0, "grace": 60.0},
        "dt": 0.2,
        "max_decisions": 60,
        "max_time": 5 * 86400.0,
        "min_perigee_alt": 180e3,
        "action": {"dv_max": 250.0, "dv_normal_max": 50.0, "coast_max_orbits": 12.0},
        "reward": {"release": 10.0, "dv": 1.0 / 100.0, "success": 50.0, "failure": -30.0},
    }
    PRESETS = {
        "constellation": {},
        "multi_altitude": {"target": {"mode": "multi_altitude", "altitudes": [400e3, 500e3, 600e3, 700e3, 800e3, 900e3]}},
        # Starship flight 15's deployment: the ship in its 276 x 278 km, 30.5 deg orbit pushes
        # its 26 Starlink V3 out sideways (the bay's slot, body y, 0.5 m/s) one by one, 26 over
        # ~42 min (flight 15: T+2101 to T+4660 s, every ~98 s). The dispenser points 60 deg from
        # the orbit normal toward retrograde: each satellite drops below the ship and drifts
        # ahead. (The ship's attitude during flight 15's deployment is not published.)
        "starship_starlink": {"rocket": "nezha_starship", "stage": "ship",
                              # (~100 t of propellant left after the insertion: the launch preset's
                              # ship cuts off with 98 t.)
                              "parking": {"altitude": 277e3, "inclination_deg": 30.5, "altitude_jitter": 1e3,
                                          "propellant": [80e3, 120e3]},
                              "target": {"mode": "dispense", "interval": 98.0,
                                         "release_dir_rtn": [0.0, -0.866, 0.5], "safe_distance": 10.0},
                              "max_time": 6 * 3600.0},
        "dense_plane": {"target": {"altitude": 450e3, "tol_phase_deg": 2.0}, "parking": {"altitude": 250e3}},
    }

    def _build(self):
        c = self.cfg
        self.vm = vehicle(c["rocket"], [c["stage"]] if c.get("stage") else None)
        self.world = make_world(c["world"], self.seed_value)
        self.sim = RocketSim(self.vm, self.world, self.N, dt=c["dt"], seed=self.seed_value, physics=c.get("physics"))
        self.mu = self.world.body.mu
        self.R = self.world.body.radius
        self.n_sat = c["target"]["count"] or self.vm.n_pay
        if self.n_sat > self.vm.n_pay:
            raise ValueError("more slots than satellites on board")
        self.burn = BurnExecutor(self.sim)
        self.action_space = Box(-np.ones(5), np.ones(5))
        self.observation_space = Box(-np.full(16, 10.0), np.full(16, 10.0))
        N = self.N
        self.released = np.zeros((N, self.vm.n_pay), dtype=bool)
        self.sat_r = np.zeros((N, self.vm.n_pay, 3))
        self.sat_v = np.zeros((N, self.vm.n_pay, 3))
        self.sat_t = np.zeros((N, self.vm.n_pay))
        # (dispense) the stage's state just after each release, for its trajectory between them
        self.ship_r = np.zeros((N, self.vm.n_pay, 3))
        self.ship_v = np.zeros((N, self.vm.n_pay, 3))
        self.ship_t = np.zeros((N, self.vm.n_pay))   # (the end of the release step, not the release)
        self.min_sep = np.full(N, np.inf)
        self.decisions = np.zeros(N, dtype=int)
        self.dv_used = np.zeros(N)
        self.t0 = np.zeros(N)

    # ------------------------------------------------------------- targets
    def slot_altitude(self, k: np.ndarray) -> np.ndarray:
        t = self.cfg["target"]
        if t["mode"] == "multi_altitude":
            return np.asarray(t["altitudes"], float)[np.minimum(k, len(t["altitudes"]) - 1)]
        return np.full(np.shape(k), float(t["altitude"]))

    @property
    def spacing(self) -> float:
        return TWO_PI / self.n_sat

    def next_index(self) -> np.ndarray:
        return self.released.sum(1)

    # --------------------------------------------------------------- reset
    def _reset_envs(self, mask):
        c, sim, rng = self.cfg, self.sim, self.rng
        n = int(mask.sum())
        p = c["parking"]
        a = self.R + p["altitude"] + rng.uniform(-1, 1, n) * p["altitude_jitter"]
        u = np.radians(p["u_deg"] + rng.uniform(-1, 1, n) * p["u_jitter_deg"])
        r, v = kepler.elements_to_state(a, 0.0, np.radians(p["inclination_deg"]), np.radians(p["raan_deg"]),
                                        0.0, u, self.mu)
        q = self.coast_attitude(r, v)
        kw = {}
        if p.get("propellant") is not None:          # [kg] in the stage's tank (None: full)
            prop = np.zeros((n, self.vm.n_el))
            prop[:, self.vm.bottom[0]] = rng.uniform(p["propellant"][0], p["propellant"][1], n)
            kw["prop"] = prop
        sim.reset(mask, r=r, v=v, q=q, t=0.0, fairing_on=False, **kw)
        self.released[mask] = False
        self.sat_t[mask] = 0.0
        self.min_sep[mask] = np.inf
        self.decisions[mask] = 0
        self.dv_used[mask] = 0.0
        self.t0[mask] = 0.0
        self.burn.active[mask] = False
        self.burn.firing[mask] = False

    # ----------------------------------------------------------------- step
    def step(self, action):
        a = np.clip(np.asarray(action, float).reshape(self.N, -1), -1.0, 1.0)
        return self._macro(a)

    def step_command(self, cmd):
        raise TypeError("the deployment task is driven by manoeuvre actions: use step(actions)")

    def _macro(self, a: np.ndarray):
        sim, c = self.sim, self.cfg
        N = self.N
        alive = ~self.done
        ac = c["action"]
        # 1) release
        rel = alive & (a[:, 4] > 0.0) & (self.next_index() < self.n_sat)
        if rel.any():
            q_rel = self.release_attitude(sim.r, sim.v)
            sim.q = np.where(rel[:, None], q_rel, sim.q)
            sim.w = np.where(rel[:, None], 0.0, sim.w)
            sim._diagnose()
            cmd = Command.zeros(N)
            cmd.release = np.where(rel, self.next_index(), -1)
            sim.step(cmd)
            self._record()
            for r_ in sim.releases:
                if r_.kind == "payload" and not self.released[r_.env, r_.index]:
                    self.released[r_.env, r_.index] = True
                    self.sat_r[r_.env, r_.index] = r_.r
                    self.sat_v[r_.env, r_.index] = r_.v
                    self.sat_t[r_.env, r_.index] = r_.t
                    self.ship_r[r_.env, r_.index] = sim.r[r_.env]
                    self.ship_v[r_.env, r_.index] = sim.v[r_.env]
                    self.ship_t[r_.env, r_.index] = sim.t[r_.env]
            sim.releases = []
        # 2) burn
        R, T, Nn = rtn_basis(sim.r, sim.v)
        dv = (a[:, 0:1] * ac["dv_max"] * R + a[:, 1:2] * ac["dv_max"] * T + a[:, 2:3] * ac["dv_normal_max"] * Nn)
        dv *= alive[:, None]
        self.burn.start(alive, dv)
        steps = 0
        while self.burn.active.any() and steps < 20000:
            sim.step(self.burn.command())
            self.burn.update()
            self._record()
            steps += 1
        self.dv_used += self.burn.dv_done * alive
        # 3) coast (analytic), attitude held in the local orbital frame (coast_attitude)
        period = kepler.period(np.maximum(kepler.state_to_elements(sim.r, sim.v, self.mu).a, self.R), self.mu)
        coast = 0.5 * (a[:, 3] + 1.0) * ac["coast_max_orbits"] * np.where(np.isfinite(period), period, 0.0)
        coast *= alive
        if (coast > 0).any():
            r2, v2 = kepler.propagate(sim.r, sim.v, coast, self.mu)
            if self.recorders:
                self._record_coast(coast)
            sim.r, sim.v = r2, v2
            sim.t = sim.t + coast
            sim.q = self.coast_attitude(r2, v2)
            sim.w[:] = 0.0
            sim.throttle[:] = 0.0
            sim.lit[:] = False
            sim._mass_dirty = True
            sim._diagnose()
        self.decisions += alive
        reward, term, trunc, outc = self._judge(alive)
        self.ep.ret += reward
        self.ep.length += alive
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

    # ------------------------------------------------------- attitude
    def release_attitude(self, r, v):
        """The stage's attitude for a release. The dispenser pushes along the orbit normal
        (no change of the satellites' semi-major axis): turn the stack before the release.
        (dispense with a release_dir_rtn: the dispenser's axis along that direction.)"""
        h = unit(np.cross(r, v))
        q = attitude_from_axes(h, -r)
        dr = self.cfg["target"].get("release_dir_rtn")
        if dr is not None:
            Rr, Tr, Nr = rtn_basis(r, v)
            d = unit(dr[0] * Rr + dr[1] * Tr + dr[2] * Nr)
            ax = "xyz"[int(np.argmax(np.abs(self.vm.pay_eject)))] if np.any(self.vm.pay_eject) else "x"
            if ax == "x":
                q = attitude_from_axes(d, -r)
            else:
                # (The nose as prograde as the dispenser's direction allows; along the
                # normal when that direction is along-track.)
                xt = Tr - np.einsum("ni,ni->n", Tr, d)[:, None] * d
                xn = Nr - np.einsum("ni,ni->n", Nr, d)[:, None] * d
                xa = unit(np.where((np.linalg.norm(xt, axis=1) > 1e-3)[:, None], xt, xn))
                q = attitude_from_axes(xa, d if ax == "y" else np.cross(d, xa))
        return q

    def coast_attitude(self, r, v):
        """The stage's attitude through the coasts, held in the local orbital frame: prograde,
        or (dispense) the release attitude, so the stage holds one attitude through the
        deployment instead of turning back and forth for every release."""
        if self.cfg["target"]["mode"] == "dispense":
            return self.release_attitude(r, v)
        return attitude_from_axes(v, -r)

    # ------------------------------------------------------- recording
    coast_frame_dt = 2.0          # [s] between the frames a recorder gets through a coast

    def _record(self):
        for f in self.recorders:
            f(self, "step", None)

    def _record_coast(self, coast: np.ndarray):
        """Frames through an analytic coast for the recorders (viz.record): the state put at
        each sample time by two-body propagation from the coast's start, then the start put
        back (the coast itself is the single propagation that follows, as without them)."""
        sim = self.sim
        r0, v0, t0 = sim.r.copy(), sim.v.copy(), sim.t.copy()
        for tau in np.arange(self.coast_frame_dt, float(coast.max()), self.coast_frame_dt):
            tt = np.minimum(tau, coast)
            r_, v_ = kepler.propagate(r0, v0, tt, self.mu)
            sim.r, sim.v, sim.t = r_, v_, t0 + tt
            sim.q = self.coast_attitude(r_, v_)
            sim.w[:] = 0.0
            sim.throttle[:] = 0.0
            sim.lit[:] = False
            sim._mass_dirty = True
            sim._diagnose()
            self._record()
        sim.r, sim.v, sim.t = r0, v0, t0

    # ---------------------------------------------------------- judging
    def slot_errors(self, env_mask: np.ndarray, t_eval: np.ndarray | None = None):
        """Per released satellite: altitude error, eccentricity, phase error
        [rad] relative to the first satellite, propagated to t_eval."""
        sim = self.sim
        idx = np.nonzero(env_mask)[0]
        out = []
        for i in idx:
            ks = np.nonzero(self.released[i])[0]
            if len(ks) == 0:
                out.append(None)
                continue
            te = sim.t[i] if t_eval is None else t_eval[i]
            r, v = kepler.propagate(self.sat_r[i, ks], self.sat_v[i, ks], te - self.sat_t[i, ks], self.mu)
            el = kepler.state_to_elements(r, v, self.mu)
            alt_err = el.a - self.R - self.slot_altitude(ks)
            u = kepler.argument_of_latitude(r, v)
            if self.cfg["target"]["mode"] == "constellation":
                ph = wrap(u - u[0] - ks * self.spacing)
            else:
                ph = np.zeros_like(u)
            out.append({"k": ks, "alt_err": alt_err, "ecc": el.e, "phase_err": ph,
                        "inc_deg": np.degrees(el.i)})
        return out

    def _judge(self, alive):
        c, sim = self.cfg, self.sim
        N = self.N
        rw = c["reward"]
        t = c["target"]
        reward = -rw["dv"] * self.burn.dv_done * alive
        rp, _ = kepler.apsides(sim.r, sim.v, self.mu)
        reentry = alive & (rp - self.R < 120e3)
        all_out = alive & (self.next_index() >= self.n_sat)
        top = self.vm.bottom[sim.cfg]
        no_prop = alive & (sim.prop[np.arange(N), top] <= 1.0) & ~all_out
        timeout = alive & ((self.decisions >= c["max_decisions"]) | (sim.t - self.t0 >= c["max_time"]))
        if t["mode"] == "dispense":
            return self._judge_dispense(alive, reentry, all_out, no_prop, timeout)
        success = np.zeros(N, dtype=bool)
        quality_now = np.zeros(N)
        errs = self.slot_errors(all_out | (alive & (self.released.any(1))))
        idx = np.nonzero(all_out | (alive & (self.released.any(1))))[0]
        for i, e in zip(idx, errs):
            if e is None:
                continue
            q = np.exp(-(e["alt_err"] / t["tol_alt"]) ** 2 - (e["ecc"] / t["tol_ecc"]) ** 2
                       - (np.degrees(e["phase_err"]) / t["tol_phase_deg"]) ** 2)
            quality_now[i] = q.sum()
            if all_out[i]:
                ok = (np.abs(e["alt_err"]) < t["tol_alt"]) & (e["ecc"] < t["tol_ecc"]) & \
                     (np.abs(np.degrees(e["phase_err"])) < t["tol_phase_deg"])
                success[i] = bool(ok.all())
        # Release reward as the change in summed slot quality (potential-based).
        self.q_prev = getattr(self, "q_prev", np.zeros(N))
        reward += rw["release"] * (quality_now - self.q_prev) * alive
        self.q_prev = np.where(alive, quality_now, self.q_prev)
        term = reentry | all_out | no_prop
        reward += np.where(all_out & success, rw["success"], 0.0)
        reward += np.where((reentry | no_prop | (all_out & ~success)), rw["failure"], 0.0)
        outc = np.select([reentry, all_out & success, all_out & ~success, no_prop, timeout & ~term],
                         [5, 1, 2, 4, 3], 0)
        return reward, term, timeout & ~term, outc

    def separation(self, i: int, step: float = 10.0) -> float:
        """(dispense) Closest approach of any two objects of environment i -- the stage and
        each released satellite, from grace seconds after their releases -- from the first
        release to check_orbits orbits after now (two-body)."""
        t = self.cfg["target"]
        sim = self.sim
        ks = np.nonzero(self.released[i])[0]
        if len(ks) == 0:
            return np.inf
        period = float(kepler.period(max(kepler.state_to_elements(sim.r[i:i + 1], sim.v[i:i + 1], self.mu).a[0],
                                          self.R), self.mu))
        t_rel = self.sat_t[i, ks]
        order = np.argsort(t_rel)
        ks, t_rel = ks[order], t_rel[order]
        t_end = float(sim.t[i]) + t["check_orbits"] * period
        best = np.inf
        for tau in np.arange(t_rel[0] + t["grace"], t_end, step):
            on = t_rel <= tau - t["grace"]
            if not on.any():
                continue
            j = int(np.nonzero(t_rel <= tau)[0][-1])           # the stage: from its last release before tau
            # (from its state at the end of that release step: placed at the release time
            # instead, one 0.2 s step put it 1.5 km ahead along the track)
            rs, _ = kepler.propagate(self.ship_r[i, ks[j]][None], self.ship_v[i, ks[j]][None],
                                     np.array([tau - self.ship_t[i, ks[j]]]), self.mu)
            rk, _ = kepler.propagate(self.sat_r[i, ks[on]], self.sat_v[i, ks[on]], tau - t_rel[on], self.mu)
            pts = np.vstack([rs, rk])
            dmat = np.linalg.norm(pts[:, None, :] - pts[None, :, :], axis=2)
            dmat[np.diag_indices(len(pts))] = np.inf
            best = min(best, float(dmat.min()))
        return best

    def _judge_dispense(self, alive, reentry, all_out, no_prop, timeout):
        c = self.cfg
        rw = c["reward"]
        N = self.N
        reward = rw["release"] * self.released.sum(1) * 0.0
        sep_ok = np.ones(N, dtype=bool)
        for i in np.nonzero(all_out)[0]:
            self.min_sep[i] = self.separation(i)
            sep_ok[i] = self.min_sep[i] >= c["target"]["safe_distance"]
        success = all_out & sep_ok
        recontact = all_out & ~sep_ok
        term = reentry | all_out | no_prop
        reward = reward + np.where(success, rw["success"], 0.0) + np.where(reentry | no_prop | recontact, rw["failure"], 0.0)
        outc = np.select([reentry, success, recontact, no_prop, timeout & ~term], [5, 1, 6, 4, 3], 0)
        return reward, term, timeout & ~term, outc

    def reset(self, seed=None, mask=None):
        m = np.ones(self.N, dtype=bool) if mask is None else mask
        self.q_prev = getattr(self, "q_prev", np.zeros(self.N))
        self.q_prev[m] = 0.0
        return super().reset(seed=seed, mask=mask)

    # -------------------------------------------------------------- obs
    def _observe(self):
        sim, c = self.sim, self.cfg
        N = self.N
        el = kepler.state_to_elements(sim.r, sim.v, self.mu)
        k = np.minimum(self.next_index(), self.n_sat - 1)
        a_t = self.R + self.slot_altitude(k)
        u = kepler.argument_of_latitude(sim.r, sim.v)
        # Phase of the next slot = first satellite's argument of latitude + k * spacing.
        du = np.zeros(N)
        have = self.released[:, 0]
        if have.any() and c["target"]["mode"] == "constellation":
            i = np.nonzero(have)[0]
            r0, v0 = kepler.propagate(self.sat_r[i, 0], self.sat_v[i, 0], sim.t[i] - self.sat_t[i, 0], self.mu)
            u0 = kepler.argument_of_latitude(r0, v0)
            du[i] = wrap(u[i] - (u0 + k[i] * self.spacing))
        rp, ra = kepler.apsides(sim.r, sim.v, self.mu)
        ra = np.where(np.isfinite(ra), ra, rp)
        bot = self.vm.bottom[sim.cfg]
        prop = sim.prop[np.arange(N), bot] / max(self.vm.el_prop0[self.vm.serial[0]], 1.0)
        ign = sim.ign_left[:, 0] / max(self.vm.engines.restarts[0], 1)
        obs = np.stack([
            (el.a - a_t) / 1e5, el.e * 10.0, (rp - a_t) / 1e5, (ra - a_t) / 1e5,
            np.sin(u), np.cos(u), du / np.pi, have.astype(float),
            (self.n_sat - self.next_index()) / self.n_sat, prop, ign,
            (sim.t - self.t0) / c["max_time"], self.decisions / c["max_decisions"],
            (rp - self.R - c["min_perigee_alt"]) / 1e5, np.radians(c["parking"]["inclination_deg"]) - el.i,
            (self.slot_altitude(k) - c["parking"]["altitude"]) / 1e6,
        ], 1)
        return obs.astype(np.float32)

    def _episode_extra(self, mask):
        errs = self.slot_errors(mask)
        alt, ecc, ph = [], [], []
        for e in errs:
            if e is None:
                alt.append(np.nan); ecc.append(np.nan); ph.append(np.nan)
            else:
                alt.append(float(np.max(np.abs(e["alt_err"]))) / 1e3)
                ecc.append(float(np.max(e["ecc"])))
                ph.append(float(np.max(np.abs(np.degrees(e["phase_err"])))))
        return {"max_alt_err_km": np.array(alt), "max_ecc": np.array(ecc), "max_phase_err_deg": np.array(ph),
                "dv_used_ms": self.dv_used[mask].copy(), "time_h": (self.sim.t[mask] - self.t0[mask]) / 3600.0,
                "satellites": self.released[mask].sum(1), "min_separation_m": self.min_sep[mask].copy()}

    def baseline(self):
        return DeployPilot(self)


class DeployPilot:
    """Baseline: Hohmann to the slot altitude, release, then for every further
    satellite a phasing orbit (fewest revolutions above the perigee limit) and
    a circularisation burn; impulses are recomputed from the actual state."""

    def __init__(self, task: DeployTask):
        self.task = task
        self.step_k = np.zeros(task.N, dtype=int)

    def reset(self, mask):
        self.step_k[mask] = 0

    def _action(self, dv_rtn, coast_s, release, period):
        t = self.task
        ac = t.cfg["action"]
        a = np.zeros(5)
        a[0] = dv_rtn[0] / ac["dv_max"]
        a[1] = dv_rtn[1] / ac["dv_max"]
        a[2] = dv_rtn[2] / ac["dv_normal_max"]
        a[3] = 2.0 * np.clip(coast_s / (ac["coast_max_orbits"] * period), 0.0, 1.0) - 1.0
        a[4] = 1.0 if release else -1.0
        return np.clip(a, -1, 1)

    def act(self, obs, deterministic=True):
        t = self.task
        sim = t.sim
        mu, R = t.mu, t.R
        acts = np.zeros((t.N, 5))
        if t.cfg["target"]["mode"] == "dispense":
            # Release now, coast the interval, no burn.
            for i in range(t.N):
                el = kepler.state_to_elements(sim.r[i], sim.v[i], mu)
                period = float(kepler.period(max(el.a, R), mu))
                acts[i] = self._action(np.zeros(3), t.cfg["target"]["interval"], int(t.next_index()[i]) < t.n_sat, period)
            return acts
        for i in range(t.N):
            r, v = sim.r[i], sim.v[i]
            el = kepler.state_to_elements(r, v, mu)
            period = float(kepler.period(max(el.a, R), mu))
            k = int(t.next_index()[i])
            kk = min(k, t.n_sat - 1)
            r_t = R + float(t.slot_altitude(np.array([kk]))[0])
            rn = np.linalg.norm(r)
            Rh, Th, Nh = (x[0] for x in rtn_basis(r[None], v[None]))
            circ = circularize_dv(r[None], v[None], mu)[0]
            circ_rtn = np.array([circ @ Rh, circ @ Th, circ @ Nh])
            on_slot_orbit = abs(el.a - r_t) < 300.0 and el.e < 0.0003
            if k >= t.n_sat:
                acts[i] = self._action(np.zeros(3), 0.0, False, period)
                continue
            if not on_slot_orbit:
                n_mean = 2 * np.pi / period
                M = float(kepler.true_to_mean(el.nu, el.e))
                rp_, ra_ = el.a * (1 - el.e), el.a * (1 + el.e)
                target_M = np.pi if abs(ra_ - r_t) < abs(rp_ - r_t) else 2 * np.pi
                dt_apsis = ((target_M - M) % (2 * np.pi)) / n_mean
                at_apsis = el.e < 0.0003 or dt_apsis < 30.0 or dt_apsis > period - 30.0
                if abs(rn - r_t) < 4e3 and el.e > 0.0003:
                    # On the slot radius on an ellipse: circularise here.
                    acts[i] = self._action(circ_rtn, 0.0, False, period)
                elif not at_apsis:
                    acts[i] = self._action(np.zeros(3), dt_apsis, False, period)
                else:
                    # Transfer from here: radial and normal velocity to zero, opposite
                    # apsis on the slot radius (a Hohmann impulse from any apsis).
                    v_r, v_t, v_n = float(v @ Rh), float(v @ Th), float(v @ Nh)
                    v_need = np.sqrt(mu * (2.0 / rn - 2.0 / (rn + r_t)))
                    a_tr = 0.5 * (rn + r_t)
                    acts[i] = self._action(np.array([-v_r, v_need - v_t, -v_n]),
                                           np.pi * np.sqrt(a_tr ** 3 / mu), False, period)
                continue
            # On the slot orbit.
            multi = t.cfg["target"]["mode"] == "multi_altitude"
            du = float(obs[i, 6]) * np.pi
            if multi or k == 0 or abs(np.degrees(du)) < 0.5 * t.cfg["target"]["tol_phase_deg"]:
                # Release, and start the way to the next slot in the same manoeuvre.
                dvv, coast = np.zeros(3), 0.0
                if k + 1 < t.n_sat:
                    if multi:
                        r_n = R + float(t.slot_altitude(np.array([k + 1]))[0])
                        dv1, _, t_tr = hohmann_plan(mu, rn, r_n)
                        dvv = circ_rtn.copy()
                        dvv[1] += dv1
                        coast = t_tr
                    else:
                        try:
                            dvp, revs, Tp = phasing_plan(mu, rn, t.spacing, R + t.cfg["min_perigee_alt"])
                            dvv = np.array([0.0, dvp, 0.0]) + circ_rtn
                            coast = revs * Tp
                        except ValueError:
                            pass
                acts[i] = self._action(dvv, coast, True, period)
                continue
            # Move ahead by -du (wrap to [0, 2pi)).
            need = (-du) % TWO_PI
            try:
                dvp, revs, Tp = phasing_plan(mu, rn, need, R + t.cfg["min_perigee_alt"])
            except ValueError:
                dvp, revs, Tp = 0.0, 1, period
            acts[i] = self._action(np.array([0.0, dvp, 0.0]) + circ_rtn, revs * Tp, False, period)
        return acts
