# SPDX-License-Identifier: BSD-3-Clause
"""Mission 6 — Asteroid-belt traverse.

The rocket crosses a slab of drifting rocks (a dense collisional family in the
main belt, or a planetary ring with Keplerian shear) inside a corridor, from
the entry face to the exit face, without hitting anything and without leaving
the corridor; propellant and time are costs. Rocks move on free Hill
(Clohessy-Wiltshire) trajectories; the ship is the full 6-DOF vehicle in the
same frame, steered by its main engine (attitude) and RCS translation.

Sensing is a radar/lidar "threat token" list: the K most urgent rocks within
range (relative position and velocity, radius, time and distance of closest
approach), optionally noisy. Collisions use the swept ship capsule against
each rock's sphere over every physics step.
"""
from __future__ import annotations

import numpy as np

from ..celestial import bodies
from ..celestial.belt import BeltParams, RockField, cw_accel, segment_segment_distance
from ..constants import AU
from ..control.attitude import AttitudeController
from ..mathx import quat_rotate, quat_rotate_inv, unit
from ..sim.placement import attitude_from_axes
from ..sim.simulator import Command, RocketSim
from ..sim.world import World
from .base import Box, RocketTask, rng_range
from .common import apply_dispersions, body_axes_in, vehicle

TOKEN_DIM = 11


class BeltTask(RocketTask):
    name = "belt"
    OUTCOMES = ["running", "success", "collision", "timeout", "corridor"]
    DEFAULTS = {
        "rocket": "nezha_belt_runner",
        "stage": None,
        "frame": {"central": "sun", "a_au": 2.7, "n": None},
        # Calibrated so that coasting straight through hits a rock ~85 % of the time.
        "belt": {"length": 15000.0, "corridor": 1500.0, "entry_gap": 1000.0, "density_per_km3": 60.0,
                 "r_min": 8.0, "r_max": 150.0, "slope": 2.0, "v_sigma": 2.0, "max_rocks": 12000},
        "density_scale": [0.8, 1.2],
        "start": {"speed": [60.0, 110.0], "lateral": 300.0, "attitude_jitter_deg": 2.0, "propellant": [0.7, 1.0]},
        "dt": 0.1,
        "decimation": 2,
        "max_time": 600.0,
        "sensor": {"range": 2500.0, "tokens": 12, "horizon": 40.0, "time_weight": 10.0,
                   "pos_noise": 0.0, "vel_noise": 0.0},
        "action": {"mode": "thrust_vector"},
        "dispersions": {"thrust": 0.01, "isp": 0.003},
        "reward": {"progress": 1.0 / 100.0, "collision": -50.0, "corridor": -50.0, "fuel": 0.2, "success": 50.0},
        # kind "token_mpc": sampling look-ahead on the threat tokens (what a policy
        # sees); "apf": reactive potential field on the tokens; "planner": the same
        # look-ahead on the true tracks of every nearby rock (privileged); "coast":
        # engines off (how dense the field is).
        "baseline": {"kind": "token_mpc", "cruise": 80.0, "safe": 40.0, "gain": 0.6,
                     "horizon": 20.0, "replan": 1.0, "a_max": 2.5, "margin": 15.0},
    }
    PRESETS = {
        "main_belt": {},
        "sparse": {"belt": {"density_per_km3": 25.0}},
        "dense": {"belt": {"density_per_km3": 100.0, "max_rocks": 19000}},
        "fast_rocks": {"belt": {"v_sigma": 6.0}},
        "noisy_radar": {"sensor": {"pos_noise": 5.0, "vel_noise": 0.5}},
        "saturn_ring": {"frame": {"central": "saturn", "a_au": 1.0e8 / AU},
                        "belt": {"length": 10000.0, "density_per_km3": 120.0, "r_min": 4.0, "r_max": 60.0,
                                 "v_sigma": 0.3, "max_rocks": 16000}},
    }

    def _build(self):
        c = self.cfg
        f = c["frame"]
        n = f.get("n")
        if n is None:
            mu = bodies.get(f["central"]).mu
            a = float(f["a_au"]) * AU
            n = float(np.sqrt(mu / a ** 3))
        self.n = n
        bp = BeltParams(n=n, **c["belt"])
        self.bp = bp
        self.vm = vehicle(c["rocket"], [c["stage"]] if c.get("stage") else None)
        self.world = World(None, extra_accel=cw_accel(n))
        self.sim = RocketSim(self.vm, self.world, self.N, dt=c["dt"], seed=self.seed_value, physics=c.get("physics"))
        self.field = RockField(bp, self.N)
        g = self.vm.aero
        self.ship_R = 0.5 * float(g.D_ref[0])
        self.ship_lo = float(g.s_bot[0]) + self.ship_R
        self.ship_hi = float(g.s_top[0]) - self.ship_R
        self.K = int(c["sensor"]["tokens"])
        self.att = AttitudeController(k_att=1.5, k_rate=3.0, max_rate=0.35, use_fins=False)
        self.action_space = Box(-np.ones(6), np.ones(6))
        self.observation_space = Box(-np.full(17 + self.K * TOKEN_DIM, 20.0), np.full(17 + self.K * TOKEN_DIM, 20.0))
        N = self.N
        self.x_exit = bp.entry_gap + bp.length + 200.0
        self.prev_x = np.zeros(N)
        self.prop0 = np.ones(N)
        self.min_clear = np.full(N, 1e9)
        self.t0 = np.zeros(N)
        self.tokens = np.zeros((N, self.K, TOKEN_DIM))
        self.collided = np.zeros(N, dtype=bool)
        self._prev_rel = None

    # --------------------------------------------------------------- reset
    def _reset_envs(self, mask):
        c, sim, rng = self.cfg, self.sim, self.rng
        n = int(mask.sum())
        st = c["start"]
        speed = rng_range(rng, st["speed"], n)
        lat = st["lateral"]
        pos = np.c_[np.zeros(n), rng.uniform(-lat, lat, n), rng.uniform(-lat, lat, n)]
        vel = np.c_[speed, rng.normal(0, 1.0, n), rng.normal(0, 1.0, n)]
        jit = np.radians(st["attitude_jitter_deg"])
        axis = unit(np.tile([1.0, 0, 0], (n, 1)) + rng.normal(0, jit, (n, 3)))
        q = attitude_from_axes(axis, np.tile([0.0, 0.0, 1.0], (n, 1)))
        prop = np.tile(self.vm.el_prop0, (n, 1)) * rng_range(rng, st["propellant"], n)[:, None]
        sim.reset(mask, r=pos, v=vel, q=q, t=0.0, prop=prop)
        apply_dispersions(sim, rng, mask, c)
        dens = rng_range(rng, c["density_scale"], n)
        self.field.generate(mask, rng, dens, t0=0.0)
        self.prev_x[mask] = pos[:, 0]
        self.prop0[mask] = np.maximum(prop.sum(1), 1.0)
        self.min_clear[mask] = 1e9
        self.t0[mask] = 0.0
        self.collided[mask] = False

    # ------------------------------------------------------------ geometry
    def _capsule(self):
        sim = self.sim
        cm = sim.diag["cm"][:, 0]
        xb = quat_rotate(sim.q, np.tile([1.0, 0.0, 0.0], (sim.N, 1)))
        a = sim.r + (self.ship_lo - cm)[:, None] * xb
        b = sim.r + (self.ship_hi - cm)[:, None] * xb
        return a, b

    def _threats(self):
        """Relative rock states, closest approach and the K-token list."""
        sim, c = self.sim, self.cfg
        s = c["sensor"]
        P, V = self.field.state(sim.t)
        rel = P - sim.r[:, None, :]
        relv = V - sim.v[:, None, :]
        valid = self.field.r > 0
        R = self.field.r + self.ship_R
        d_now = np.linalg.norm(rel, axis=2) - R
        vv = np.maximum(np.einsum("nmi,nmi->nm", relv, relv), 1e-9)
        t_cpa = np.clip(-np.einsum("nmi,nmi->nm", rel, relv) / vv, 0.0, s["horizon"])
        d_cpa = np.linalg.norm(rel + relv * t_cpa[..., None], axis=2) - R
        in_range = valid & (d_now < s["range"])
        key = np.where(in_range, np.maximum(d_cpa, 0.0) + s["time_weight"] * t_cpa, np.inf)
        K = min(self.K, key.shape[1])
        idx = np.argpartition(key, K - 1, axis=1)[:, :K]
        kk = np.take_along_axis(key, idx, 1)
        order = np.argsort(kk, axis=1)
        idx = np.take_along_axis(idx, order, 1)
        take = lambda a: np.take_along_axis(a, idx[..., None] if a.ndim == 3 else idx, 1)
        tr, tv = take(rel), take(relv)
        if s["pos_noise"] > 0 or s["vel_noise"] > 0:
            tr = tr + self.rng.normal(0, s["pos_noise"], tr.shape)
            tv = tv + self.rng.normal(0, s["vel_noise"], tv.shape)
        ok = np.isfinite(np.take_along_axis(key, idx, 1))
        tok = np.concatenate([tr / 1000.0, tv / 100.0, (take(self.field.r) / 100.0)[..., None],
                              (take(t_cpa) / s["horizon"])[..., None], (np.clip(take(d_cpa), -100, 2000) / 500.0)[..., None],
                              (np.clip(take(d_now), -100, 5000) / 1000.0)[..., None], ok[..., None].astype(float)], 2)
        tok = np.where(ok[..., None], tok, 0.0)
        tokens = np.zeros((sim.N, self.K, TOKEN_DIM))
        tokens[:, :K] = tok
        self.tokens = tokens
        self._threat_raw = {"rel": tr, "relv": tv, "t_cpa": take(t_cpa), "d_cpa": take(d_cpa), "ok": ok, "id": idx,
                            "t": sim.t.copy(), "ship_r": sim.r.copy(), "ship_v": sim.v.copy(),
                            "radius": take(self.field.r)}
        return rel, relv, valid, R, d_now

    # -------------------------------------------------------------- action
    def _decode(self, a):
        sim = self.sim
        d = unit(a[:, 1:4] + np.array([1e-3, 0.0, 0.0]))
        cmd = Command.zeros(sim.N)
        cmd.throttle[:, 0] = 0.5 * (a[:, 0] + 1.0)
        g, f, r = self.att(sim, d)
        cmd.gimbal, cmd.rcs = g, r
        cmd.rcs[:, 3] = a[:, 4]
        cmd.rcs[:, 4] = a[:, 5]
        return cmd

    # ----------------------------------------------------------------- obs
    def _observe(self):
        sim, c = self.sim, self.cfg
        self._threats()
        bp = self.bp
        axes = body_axes_in(sim, np.tile(np.eye(3), (sim.N, 1, 1)))
        prop_frac = sim.prop.sum(1) / self.prop0
        own = np.concatenate([sim.v / 100.0, ((sim.r[:, 0] - bp.entry_gap) / bp.length)[:, None],
                              (sim.r[:, 1:3] / bp.corridor), axes, sim.w, prop_frac[:, None],
                              ((sim.t - self.t0) / c["max_time"])[:, None]], 1)
        return np.clip(np.concatenate([own, self.tokens.reshape(sim.N, -1)], 1), -20, 20).astype(np.float32)

    # -------------------------------------------------------------- reward
    def _evaluate(self):
        sim, c = self.sim, self.cfg
        rw = c["reward"]
        rel, relv, valid, R, d_now = self._threats()
        # Swept capsule test over the last step: the rock's relative path vs the ship axis.
        a, b = self._capsule()
        near = valid & (d_now < np.linalg.norm(relv, axis=2) * sim.dt + 2 * (self.ship_hi - self.ship_lo) + 5.0)
        hit = np.zeros(sim.N, dtype=bool)
        clear = np.full(sim.N, 1e9)
        if near.any():
            ni, mi = np.nonzero(near)
            P = sim.r[ni] + rel[ni, mi]
            P0 = P - relv[ni, mi] * sim.dt
            dist = segment_segment_distance(a[ni], b[ni], P0, P) - R[ni, mi]
            hit_pairs = dist <= 0.0
            np.logical_or.at(hit, ni[hit_pairs], True)
            np.minimum.at(clear, ni, dist)
        clear = np.minimum(clear, np.where(valid, d_now, 1e9).min(1))
        self.min_clear = np.minimum(self.min_clear, clear)
        self.collided |= hit
        x = sim.r[:, 0]
        r = rw["progress"] * (x - self.prev_x)
        self.prev_x = x.copy()
        r -= rw["fuel"] * (sim.diag["mdot"].sum(1) + sim.diag["mdot_rcs"]) * sim.dt / self.prop0 * 10.0
        corridor = (np.abs(sim.r[:, 1:3]) > self.bp.corridor).any(1)
        success = (x >= self.x_exit) & ~hit
        timeout = (sim.t - self.t0) >= c["max_time"]
        term = hit | corridor | success
        r += np.where(success, rw["success"], 0.0) + np.where(hit, rw["collision"], 0.0) \
            + np.where(corridor & ~hit, rw["corridor"], 0.0)
        outcome = np.select([hit, success, corridor, timeout], [2, 1, 4, 3], 0)
        return r, term, timeout & ~term, outcome

    def _episode_extra(self, mask):
        sim = self.sim
        return {"progress_km": (sim.r[mask, 0] - self.bp.entry_gap) / 1e3,
                "min_clearance_m": self.min_clear[mask].copy(), "time_s": (sim.t - self.t0)[mask],
                "prop_used_kg": self.prop0[mask] - sim.prop[mask].sum(1),
                "speed_ms": np.linalg.norm(sim.v[mask], axis=1)}

    def baseline(self):
        kind = self.cfg["baseline"].get("kind", "token_mpc")
        if kind == "planner":
            return BeltPlannerPilot(self)
        if kind == "apf":
            return BeltPilot(self)
        if kind == "coast":
            return BeltCoastPilot()
        return BeltTokenMPCPilot(self)


class BeltCoastPilot:
    """Reference: engines off, coast straight through (how dense the field is)."""

    def reset(self, mask):
        pass

    def command(self, task) -> Command:
        return Command.zeros(task.sim.N)


class BeltPilot:
    """Baseline: reactive artificial-potential-field avoidance on the threat
    tokens (repulsion from each rock's predicted closest-approach point,
    attraction to the cruise velocity and the corridor centre), flown with the
    main engine (attitude) for the bulk and RCS translation for fast sideways
    corrections."""

    def __init__(self, task: BeltTask):
        self.task = task
        b = task.cfg["baseline"]
        self.cruise = b["cruise"]
        self.safe = b["safe"]
        self.gain = b["gain"]

    def reset(self, mask):
        pass

    def desired_accel(self):
        t = self.task
        sim = t.sim
        tr = t._threat_raw
        v = sim.v
        v_des = np.zeros_like(v)
        v_des[:, 0] = self.cruise
        v_des[:, 1:] = -0.02 * sim.r[:, 1:]
        a = self.gain * (v_des - v)
        rel, relv, tc, dc, ok = tr["rel"], tr["relv"], tr["t_cpa"], tr["d_cpa"], tr["ok"]
        miss = rel + relv * tc[..., None]                     # rock - ship at closest approach
        mn = np.linalg.norm(miss, axis=2, keepdims=True)
        away = -miss / np.maximum(mn, 1e-6)
        # Head-on: no miss direction -> push sideways (perpendicular to relative velocity).
        side = np.cross(unit(relv), np.array([0.0, 0.0, 1.0]))
        away = np.where(mn < 1.0, unit(side + 1e-6), away)
        threat = ok & (dc < self.safe) & (tc < 30.0)
        mag = np.where(threat, (self.safe - dc) / self.safe * 4.0 / np.maximum(tc, 1.0), 0.0)
        a = a + (mag[..., None] * away).sum(1)
        return a

    def command(self, task) -> Command:
        t = self.task
        sim = t.sim
        N = sim.N
        a = self.desired_accel()
        e = sim.vm.engines
        F = float((e.thrust_vac * e.max_throttle).sum())
        amax = F / sim.diag["mass"]
        an = np.linalg.norm(a, axis=1)
        d = unit(np.where(an[:, None] > 1e-6, a, np.tile([1.0, 0, 0], (N, 1))))
        xb = quat_rotate(sim.q, np.tile([1.0, 0, 0], (N, 1)))
        along = np.einsum("ni,ni->n", a, xb)
        thr = np.clip(along / amax, 0.0, 1.0)
        thr = np.where(thr < 0.3 * e.min_throttle[0], 0.0, np.maximum(thr, e.min_throttle[0]) * (thr > 0))
        b = t.cfg["baseline"]
        cmd = Command.zeros(N)
        cmd.throttle[:, 0] = thr
        g, f, r = t.att(sim, d)
        cmd.gimbal, cmd.rcs = g, r
        # Lateral (body y, z) part through RCS translation.
        a_b = quat_rotate_inv(sim.q, a)
        el = sim.vm.rcs_el[sim.cfg]
        Frcs = sim.vm.rcs_F[np.maximum(el, 0)] * 2 * 2
        a_rcs = Frcs / sim.diag["mass"]
        cmd.rcs[:, 3] = np.clip(a_b[:, 1] / np.maximum(a_rcs, 1e-6), -1, 1)
        cmd.rcs[:, 4] = np.clip(a_b[:, 2] / np.maximum(a_rcs, 1e-6), -1, 1)
        return cmd


class BeltPlannerPilot(BeltPilot):
    """Privileged look-ahead planner: every ``replan`` seconds it scores a grid of
    constant-acceleration manoeuvres over ``horizon`` seconds against the true
    future rock tracks (straight-line prediction) and keeps the one with the
    largest clearance, preferring small accelerations and the corridor centre.
    The chosen acceleration is then flown like the APF command."""

    def __init__(self, task: BeltTask):
        super().__init__(task)
        b = task.cfg["baseline"]
        self.H = b["horizon"]
        self.replan = b["replan"]
        self.a_max = b["a_max"]
        self.margin = b["margin"]
        g = np.linspace(-1.0, 1.0, 7)
        A = np.array([(ax, ay, az) for ax in (-0.5, -0.2, 0.0, 0.2, 0.5) for ay in g for az in g])
        self.cands = A * self.a_max                                  # (K,3)
        self.ts = np.arange(1.0, self.H + 1e-9, 1.0)                # (T,)
        self.a_cmd = np.zeros((task.N, 3))
        self.t_next = np.zeros(task.N)
        # Prediction error of a noisy track grows along the horizon (1 sigma of the
        # relative position: sqrt(sigma_p^2 + (sigma_v t)^2)) on top of the margin.
        s = task.cfg["sensor"]
        self.grow = np.hypot(s.get("pos_noise", 0.0), s.get("vel_noise", 0.0) * self.ts)       # (T,)

    def reset(self, mask):
        self.a_cmd[mask] = 0.0
        self.t_next[mask] = 0.0

    def _plan(self, idx):
        t = self.task
        sim = t.sim
        fld = t.field
        P, V = fld.state(sim.t)
        for i in idx:
            m = fld.r[i] > 0
            rel = P[i][m] - sim.r[i]
            relv = V[i][m] - sim.v[i]
            reach = np.linalg.norm(sim.v[i]) * self.H + 400.0
            near = np.linalg.norm(rel, axis=1) < reach
            if not near.any():
                self.a_cmd[i] = self.gain * (np.array([self.cruise, 0, 0]) - sim.v[i])
                continue
            rr, vv, R = rel[near], relv[near], fld.r[i][m][near] + t.ship_R + self.margin
            self.a_cmd[i] = self._best(i, rr, vv, R)

    def _best(self, i, rr, vv, R):
        """Best constant acceleration against straight-line rock tracks (rr, vv, radii R)."""
        t = self.task
        sim = t.sim
        # Ship displacement for each candidate and time, 0.5 a t^2; rocks move rr + vv t.
        disp = 0.5 * self.cands[:, None, :] * (self.ts ** 2)[None, :, None]               # (K,T,3)
        d = rr[None, None, :, :] + vv[None, None, :, :] * self.ts[None, :, None, None] - disp[:, :, None, :]
        clear = (np.linalg.norm(d, axis=3) - R[None, None, :] - self.grow[None, :, None]).min(axis=(1, 2))   # (K,)
        # Within the corridor over the whole horizon, not only at its end.
        pos_t = sim.r[i][None, None] + sim.v[i][None, None] * self.ts[None, :, None] + disp           # (K,T,3)
        lateral = np.abs(pos_t[..., 1:]).max(axis=(1, 2)) / t.bp.corridor
        v_end = sim.v[i][0] + self.cands[:, 0] * self.H
        score = (np.minimum(clear, 60.0) - 15.0 * np.linalg.norm(self.cands, axis=1) / self.a_max
                 - 80.0 * np.maximum(lateral - 0.7, 0.0) - 0.2 * np.abs(v_end - self.cruise))
        return self.cands[int(np.argmax(score))]

    def desired_accel(self):
        t = self.task
        sim = t.sim
        due = sim.t >= self.t_next
        if due.any():
            self._plan(np.nonzero(due)[0])
            self.t_next[due] = sim.t[due] + self.replan
        return self.a_cmd


class BeltTokenMPCPilot(BeltPlannerPilot):
    """Sensor-based baseline: the planner's sampling look-ahead, scored only
    against what the radar has reported (the threat tokens the policy also
    observes, noisy in ``noisy_radar``), re-planned every ``replan`` seconds.

    The radar reports track ids, so the pilot keeps a track of every rock it
    has seen: the last report (noise-free radar), or an alpha-beta filter on
    position and velocity (gains ALPHA, BETA), which cuts the noise by
    sqrt(g / (2 - g)). The planner uses every track refreshed within MEMORY
    seconds, carried forward on its velocity: a rock that drops out of the 12
    most urgent tokens is not forgotten."""
    ALPHA, BETA, MEMORY = 0.25, 0.15, 8.0

    def __init__(self, task: BeltTask):
        super().__init__(task)
        s = task.cfg["sensor"]
        self.noisy = s.get("pos_noise", 0.0) > 0 or s.get("vel_noise", 0.0) > 0
        self.gains = (self.ALPHA, self.BETA) if self.noisy else (1.0, 1.0)
        M = task.field.r.shape[1]
        self.trk_x = np.zeros((task.N, M, 3))
        self.trk_v = np.zeros((task.N, M, 3))
        self.trk_r = np.zeros((task.N, M))
        self.trk_t = np.full((task.N, M), -np.inf)
        if self.noisy:
            fp = s.get("pos_noise", 0.0) * np.sqrt(self.ALPHA / (2.0 - self.ALPHA))
            fv = s.get("vel_noise", 0.0) * np.sqrt(self.BETA / (2.0 - self.BETA))
            self.grow = np.hypot(fp, fv * self.ts)

    def reset(self, mask):
        super().reset(mask)
        self.trk_t[mask] = -np.inf

    def _track(self):
        t = self.task
        sim = t.sim
        tr = t._threat_raw
        if np.array_equal(tr["t"], getattr(self, "_seen_t", None)):
            return                                   # no new radar sweep since the last update
        self._seen_t = tr["t"]
        ar = np.arange(sim.N)[:, None]
        ids = tr["id"]
        z = tr["ship_r"][:, None, :] + tr["rel"]
        zv = tr["ship_v"][:, None, :] + tr["relv"]
        dt = tr["t"][:, None] - self.trk_t[ar, ids]
        fresh = ~(dt < 3.0)
        a, b = self.gains
        xp = self.trk_x[ar, ids] + self.trk_v[ar, ids] * np.where(fresh, 0.0, dt)[..., None]
        x1 = np.where(fresh[..., None], z, xp + a * (z - xp))
        v1 = np.where(fresh[..., None], zv, self.trk_v[ar, ids] + b * (zv - self.trk_v[ar, ids]))
        okm = tr["ok"]
        self.trk_x[ar, ids] = np.where(okm[..., None], x1, self.trk_x[ar, ids])
        self.trk_v[ar, ids] = np.where(okm[..., None], v1, self.trk_v[ar, ids])
        self.trk_r[ar, ids] = np.where(okm, tr["radius"], self.trk_r[ar, ids])
        self.trk_t[ar, ids] = np.where(okm, tr["t"][:, None], self.trk_t[ar, ids])

    def desired_accel(self):
        if getattr(self.task, "_threat_raw", None) is not None:
            self._track()
        return super().desired_accel()

    def _plan(self, idx):
        t = self.task
        sim = t.sim
        for i in idx:
            live = sim.t[i] - self.trk_t[i] < self.MEMORY
            if not live.any():
                self.a_cmd[i] = self.gain * (np.array([self.cruise, 0, 0]) - sim.v[i])
                continue
            age = (sim.t[i] - self.trk_t[i][live])[:, None]
            rel = self.trk_x[i][live] + self.trk_v[i][live] * age - sim.r[i]
            relv = self.trk_v[i][live] - sim.v[i]
            R = self.trk_r[i][live] + t.ship_R + self.margin
            self.a_cmd[i] = self._best(i, rel, relv, R)
