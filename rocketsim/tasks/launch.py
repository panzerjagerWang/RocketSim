# SPDX-License-Identifier: BSD-3-Clause
"""Mission 1 — Launch: from the pad to a target orbit.

The rocket stands on the pad held by clamps; engines ignite at t = 0 and the
clamps release automatically once thrust exceeds 1.2x weight. The agent
flies throttle and thrust direction (pitch from the local vertical, yaw from
the launch heading) and decides when to separate stages; the fairing goes
automatically above 110 km.

Success: perigee and apogee within the tolerance of the target (and the
inclination, if one is set) — the episode ends as soon as that holds with the
engines cut, or when the propellant runs out. Failure: falling back to the
ground, dynamic pressure above the structural limit, or the time limit.
"""
from __future__ import annotations

import numpy as np

from ..control.ascent import AscentAutopilot, AscentParams
from ..mathx import cross, quat_rotate, unit
from ..orbits import kepler
from ..sim.placement import on_pad
from ..sim.simulator import BASE_T_MAX, Command, RocketSim
from .base import Box, RocketTask
from .common import ThrustVectorDecoder, apply_dispersions, body_axes_in, make_world, vehicle


class LaunchTask(RocketTask):
    name = "launch"
    OUTCOMES = ["running", "success", "crash", "timeout", "structural", "out_of_propellant", "overheat"]
    DEFAULTS = {
        "rocket": "nezha_9r",
        "world": {"body": "earth", "site": {"name": "nezha_lc", "lat_deg": 28.5, "lon_deg": -80.6}},
        "target": {"perigee_alt": 200e3, "apogee_alt": 200e3, "inclination_deg": None, "southbound": False,
                   "tolerance": 15e3, "inclination_tolerance_deg": 0.5},
        "dt": 0.05,
        "decimation": 4,
        "max_time": 900.0,
        "q_limit": 45e3,
        "meco_reserve": 0.0,
        "payload_kg": None,         # replace the rocket's payload stack by this mass
        "dispersions": {"thrust": 0.01, "isp": 0.003, "aero": 0.05},
        "reward": {"energy": 1.0, "success": 100.0, "failure": -50.0, "propellant": 50.0},
        "baseline": {},             # AscentParams overrides, e.g. {"kick_angle_deg": 12}
    }
    PRESETS = {
        "leo": {},
        "leo_reusable": {"meco_reserve": 0.08, "baseline": {"kick_base_deg": 4.5, "post_bucket_throttle": 0.96}},
        "sso": {"target": {"perigee_alt": 550e3, "apogee_alt": 550e3, "inclination_deg": 97.6},
                "world": {"site": {"lat_deg": 34.6, "lon_deg": -120.6}}, "payload_kg": 7000.0,
                # Pitch kick and post-max-Q throttle fitted per orbit to Falcon 9
                # telemetry:
                # SSO flights climb steeply, GTO flights turn over early; LEO and SSO
                # flights run the booster at ~96 % after max-Q.
                "baseline": {"kick_base_deg": 3.5, "post_bucket_throttle": 0.96}},
        "gto": {"target": {"perigee_alt": 250e3, "apogee_alt": 35786e3, "tolerance": 200e3},
                "payload_kg": 5000.0, "baseline": {"kick_base_deg": 7.0}},
        # Three cores: the T/W-scaled pitch kick lofts the trajectory (core MECO at
        # 180 km, upper stage out of propellant); 14 deg found by scripts/sweep_kick.py.
        "heavy_leo": {"rocket": "nezha_heavy", "baseline": {"kick_angle_deg": 14.0}},
        "windy": {"world": {"wind": {"surface_speed": 8.0, "peak_speed": 55.0, "gust_sigma": 3.0, "veer_deg_per_km": 4.0}},
                  "dispersions": {"wind_direction_deg": [0, 360], "wind_scale": [0.3, 1.0]}},
        # An outer first-stage engine fails between 30 s and 120 s (CRS-1: T+79 s): the
        # thrust drops by a ninth, its offset pitches the vehicle, the base takes the
        # part-shutdown heat spike, and the burn runs longer.
        "engine_out": {"dispersions": {"engine_out": {"prob": 1.0, "t": [30.0, 120.0]}}},
        # Starship-class stack from a Gulf-coast site into the orbit of Starship flight 15
        # (13 Nov 2026: 276 x 278 km at 30.5 deg, flown south of east), the booster keeping
        # the propellant of its flight back to the tower (11 %, ~400 t).
        "starship": {"rocket": "nezha_starship",
                     "world": {"site": {"name": "nezha_starbase_olp2", "lat_deg": 25.9967, "lon_deg": -97.1543}},
                     "target": {"perigee_alt": 277e3, "apogee_alt": 277e3, "inclination_deg": 30.5, "southbound": True},
                     "meco_reserve": 0.11, "max_time": 1200.0,
                     # Hot staging: the centre three keep burning, the ship lights its six
                     # engines on the booster's dome and leaves two seconds after cutoff.
                     "baseline": {"hot_staging": True, "hot_stage_group": "center", "rcs_with_engines": False}},
    }

    def _build(self):
        c = self.cfg
        rocket = c["rocket"]
        if c.get("payload_kg") is not None:
            # Replace the payload stack by one item of the requested mass.
            from ..vehicle.spec import load
            raw = load(rocket).to_dict()
            pay = raw.setdefault("payload", {})
            pay["items"] = [{"name": "payload", "mass": float(c["payload_kg"]), "length": 3.0, "diameter": 2.5}]
            rocket = raw
        self.vm = vehicle(rocket)
        self.world = make_world(c["world"], self.seed_value)
        self.sim = RocketSim(self.vm, self.world, self.N, dt=c["dt"], seed=self.seed_value, physics=c.get("physics"))
        t = c["target"]
        mu, R = self.world.body.mu, self.world.body.radius
        self.rp_t = R + t["perigee_alt"]
        self.ra_t = R + t["apogee_alt"]
        self.eps_t = -mu / (self.rp_t + self.ra_t)
        self.mu, self.R = mu, R
        self.dec = ThrustVectorDecoder(group=0, max_tilt_deg=90.0, gains=(1.0, 2.5, 0.15), use_fins=False)
        self.action_space = Box(-np.ones(4), np.ones(4))
        self.observation_space = Box(-np.full(18, 10.0), np.full(18, 10.0))
        self._heading = None
        self._energy_prev = np.zeros(self.N)

    def _reset_envs(self, mask):
        on_pad(self.sim, mask)
        apply_dispersions(self.sim, self.rng, mask, self.cfg)
        self._energy_prev[mask] = self._energy()[mask]
        if self._heading is None:
            self._heading = np.zeros((self.N, 3))
        sim = self.sim
        ap = AscentAutopilot.__new__(AscentAutopilot)
        ap.sim, ap.p = sim, AscentParams(inclination_deg=self.cfg["target"]["inclination_deg"],
                                         southbound=self.cfg["target"]["southbound"])
        ap.mu, ap.R = self.mu, self.R
        ap.v_target = np.sqrt(self.mu / self.rp_t)
        lat = np.radians(self.world.site.lat_deg) if self.world.site else 0.0
        az = ap.launch_azimuth(lat)
        up = unit(sim.r[mask])
        east = unit(cross(np.array([0.0, 0.0, 1.0]), up))
        north = cross(up, east)
        self._heading[mask] = np.cos(az) * north + np.sin(az) * east

    # ---------------------------------------------------------- frames
    def _local(self):
        sim = self.sim
        up = unit(sim.r)
        h = unit(self._heading - np.einsum("ni,ni->n", self._heading, up)[:, None] * up)
        side = cross(up, h)
        return up, h, side

    def _energy(self):
        return kepler.specific_energy(self.sim.r, self.sim.v, self.mu)

    # ---------------------------------------------------------- action
    def _decode(self, a):
        sim = self.sim
        up, h, side = self._local()
        thr = 0.5 * (a[:, 0] + 1.0)
        pitch = 0.5 * (a[:, 1] + 1.0) * (np.pi / 2)          # from vertical toward the heading
        yaw = a[:, 2] * np.radians(20.0)
        d = unit(np.cos(pitch)[:, None] * up + np.sin(pitch)[:, None] * (np.cos(yaw)[:, None] * h
                                                                            + np.sin(yaw)[:, None] * side))
        cmd = Command.zeros(sim.N)
        grp = 0
        cmd = self.dec(sim, thr, d, cmd)
        cmd.throttle[:, grp] = thr
        cmd.separate = a[:, 3] > 0.5
        d_ = sim.diag
        cmd.release_clamp = d_["thrust"] > 1.2 * d_["mass"] * np.linalg.norm(d_["gravity"], axis=1)
        cmd.jettison_fairing = (d_["altitude"] > 110e3) & (sim.fairing_on > 0)
        return cmd

    # ------------------------------------------------------------- obs
    def _observe(self):
        sim, d = self.sim, self.sim.diag
        up, h, side = self._local()
        v = sim.v
        vr = np.einsum("ni,ni->n", v, up)
        vh = np.einsum("ni,ni->n", v, h)
        vs = np.einsum("ni,ni->n", v, side)
        rp, ra = kepler.apsides(sim.r, sim.v, self.mu)
        ra = np.where(np.isfinite(ra), ra, self.R + 1e8)
        M = np.stack([up, h, side], axis=1)
        axes = body_axes_in(sim, M)[:, :3]
        act = self.vm.active[sim.cfg]
        prop_frac = (sim.prop * act).sum(1) / np.maximum((self.vm.el_prop0 * act).sum(1), 1.0)
        obs = np.concatenate([
            (d["altitude"] / 1e5)[:, None], (vr / 1e3)[:, None], (vh / 1e3)[:, None], (vs / 1e3)[:, None],
            np.clip((rp - self.rp_t) / 1e5, -10, 10)[:, None], np.clip((ra - self.ra_t) / 1e5, -10, 10)[:, None],
            axes, sim.w, prop_frac[:, None], (sim.cfg / max(self.vm.n_cfg - 1, 1))[:, None],
            (d["q"] / 1e4)[:, None], (d["mass"] / self.vm.wet_mass(0))[:, None],
            (sim.t / self.cfg["max_time"])[:, None], (d["thrust"] / max(self.vm.max_thrust(0), 1.0))[:, None],
        ], 1)
        return obs.astype(np.float32)

    # ----------------------------------------------------------- reward
    def _evaluate(self):
        sim, d, c = self.sim, self.sim.diag, self.cfg
        rw = c["reward"]
        e = self._energy()
        r = rw["energy"] * (e - self._energy_prev) / 1e6
        self._energy_prev = e
        rp, ra = kepler.apsides(sim.r, sim.v, self.mu)
        tol = c["target"]["tolerance"]
        ok = (np.abs(rp - self.rp_t) < tol) & (np.abs(ra - self.ra_t) < tol)
        inc = c["target"]["inclination_deg"]
        if inc is not None:
            el = kepler.state_to_elements(sim.r, sim.v, self.mu)
            ok &= np.abs(np.degrees(el.i) - inc) < c["target"]["inclination_tolerance_deg"]
        coasting = d["thrust"] <= 0
        success = ok & coasting & (sim.t > 60)
        crash = (d["altitude"] < 0.0) & (sim.t > 5.0)
        structural = d["q"] > c["q_limit"]
        top = self.vm.n_cfg - 1
        empty = (sim.cfg == top) & (sim.prop[:, self.vm.serial[-1]] <= 0) & coasting
        timeout = sim.t >= c["max_time"]
        overheat = d.get("base_temp", np.zeros(self.N)) > BASE_T_MAX    # the engine section burnt through
        term = success | crash | structural | empty | overheat
        outcome = np.select([success, crash, structural, overheat, empty, timeout], [1, 2, 4, 6, 5, 3], 0)
        prop_left = sim.prop[:, self.vm.serial[-1]] / max(self.vm.el_prop0[self.vm.serial[-1]], 1.0)
        r = r + np.where(success, rw["success"] + rw["propellant"] * prop_left, 0.0)
        r = r + np.where(crash | structural | overheat | (empty & ~success), rw["failure"], 0.0)
        return r, term, timeout & ~term, outcome

    def _episode_extra(self, mask):
        sim = self.sim
        rp, ra = kepler.apsides(sim.r[mask], sim.v[mask], self.mu)
        el = kepler.state_to_elements(sim.r[mask], sim.v[mask], self.mu)
        return {"perigee_km": ((rp - self.R) / 1e3), "apogee_km": ((np.where(np.isfinite(ra), ra, np.nan) - self.R) / 1e3),
                "inclination_deg": np.degrees(el.i), "time_s": sim.t[mask].copy(),
                "upper_prop_left_kg": sim.prop[mask, self.vm.serial[-1]].copy(),
                "max_q_kpa": sim.max_q[mask] / 1e3}

    def baseline(self):
        return LaunchPilot(self)


class LaunchPilot:
    """Baseline: ascent autopilot (gravity turn + PEG-lite upper-stage guidance)."""

    def __init__(self, task: LaunchTask):
        self.task = task
        t = task.cfg["target"]
        b = dict(task.cfg.get("baseline", {}))
        names = task.vm.group_names_global
        for k in ("upper_group", "booster_group", "hot_stage_group"):
            if isinstance(b.get(k), str):          # a throttle-group name of the rocket
                b[k] = names.index(b[k])
        self.params = AscentParams(perigee_alt=t["perigee_alt"], apogee_alt=t["apogee_alt"],
                                   inclination_deg=t["inclination_deg"], southbound=t["southbound"],
                                   meco_reserve=task.cfg["meco_reserve"], **b)
        self.ap = AscentAutopilot(task.sim, self.params)

    def reset(self, mask):
        self.ap.reset(mask)

    def command(self, task) -> Command:
        return self.ap()
