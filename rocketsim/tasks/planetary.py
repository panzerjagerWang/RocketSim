# SPDX-License-Identifier: BSD-3-Clause
"""Mission 4 — Landing on other worlds.

Same touchdown physics and success rule as the recovery mission, on other
bodies, with procedural terrain (craters, boulders, slopes) and, for the
airless bodies, a hazard-avoidance problem: the nominal site may be unsafe and
a lidar-like terrain patch is part of the observation.

    moon_braking   late braking phase: 10 km up, 60 km uprange, 600 m/s
    moon_terminal  Apollo-style high gate over rough highland terrain
    ceres          low-gravity landing on rubble (g = 0.28 m/s^2)
    mars_srp       Starship-class ship, supersonic retro-propulsion from 8 km
    titan          parachute descent through Titan's thick air, then powered touchdown
    venus          Venera-13 passive entry, parachute and aerobraking-disk fall
    mars_edl       InSight-class entry, supersonic parachute and powered touchdown
"""
from __future__ import annotations

import numpy as np

from ..control.attitude import AttitudeController
from ..control.landing import LandingParams, RecoveryAutopilot
from ..control.planetary import DescentAutopilot, DescentParams
from ..mathx import unit
from ..sim.placement import at_local
from ..sim.simulator import Command, RocketSim
from .base import Box, rng_range
from .common import (ThrustVectorDecoder, apply_dispersions, body_axes_in, group_lit, group_min_throttle,
                     make_world, throttle_from_action, vehicle)
from .recovery import RecoveryTask


class PlanetaryLandingTask(RecoveryTask):
    name = "landing"
    DEFAULTS = {
        "rocket": "nezha_lunar_lander",
        "stage": None,
        "world": {"body": "moon",
                  "site": {"name": "mare_site", "lat_deg": 0.67, "lon_deg": 23.47, "pad_radius": 400.0,
                           "terrain": "lunar_mare", "tiles": 4}},
        "dt": 0.05,
        "decimation": 4,
        "max_time": 400.0,
        "start": {"mode": "local", "pos_e": [-62000, -58000], "pos_n": [-1000, 1000], "alt": [9500, 10500],
                  "vel_e": [580, 620], "vel_n": [-5, 5], "vel_u": [-25, -15], "propellant": [3600, 4200],
                  "attitude": "retrograde", "attitude_jitter_deg": 2.0},
        "action": {"mode": "thrust_vector", "max_tilt_deg": 80.0},
        "bounds": 120000.0,
        "q_limit": 80e3,
        "lidar": {"enabled": False, "grid": 8, "spacing": 12.0},
        "dispersions": {"thrust": 0.01, "isp": 0.003, "aero": 0.05},
        "reward": {"shaping": 1.0, "fuel": 0.3, "success": 100.0, "accuracy": 20.0, "failure": -50.0},
        "baseline": {"kind": "descent", "start_phase": 0},
    }
    PRESETS = {
        "moon_braking": {},
        "moon_terminal": {
            "world": {"site": {"terrain": "lunar_highland", "pad_radius": 350.0}},
            "start": {"pos_e": [-1700, -1300], "pos_n": [-200, 200], "alt": [1900, 2100], "vel_e": [35, 45],
                      "vel_n": [-3, 3], "vel_u": [-28, -22], "propellant": [600, 900]},
            "max_time": 150.0, "decimation": 2, "lidar": {"enabled": True},
            "action": {"mode": "thrust_vector", "max_tilt_deg": 30.0},
            # Divert no further than 250 m from the nominal site: the terminal hover
            # can drift tens of metres and the pad counts 350 (300 m: 46/48, 250: 95/96).
            "baseline": {"kind": "descent", "start_phase": 1, "divert_radius": 250.0}},
        "ceres": {
            "rocket": "nezha_ceres_hopper",
            "world": {"body": "ceres", "site": {"name": "ceres_site", "lat_deg": -10.0, "lon_deg": 30.0,
                                                "terrain": "asteroid_rubble", "pad_radius": 300.0}},
            "start": {"pos_e": [-2500, -1500], "pos_n": [-300, 300], "alt": [2500, 3500], "vel_e": [20, 40],
                      "vel_n": [-3, 3], "vel_u": [-10, -5], "propellant": [450, 550]},
            "max_time": 500.0, "lidar": {"enabled": True},
            "action": {"mode": "thrust_vector", "max_tilt_deg": 30.0},
            # Low gravity: 45 deg of tilt buys only 0.3 m/s^2 sideways, too little to
            # null the approach at the low gate (the lander circled it).
            "baseline": {"kind": "descent", "start_phase": 1, "approach_tilt_deg": 60.0}},
        "mars_srp": {
            "rocket": "nezha_mars_ship",
            "world": {"body": "mars", "site": {"name": "arcadia", "lat_deg": 40.0, "lon_deg": -150.0,
                                               "terrain": "mars_plain", "pad_radius": 150.0},
                      "wind": {"surface_speed": 5.0, "peak_speed": 25.0, "jet_altitude": 15000.0,
                               "jet_width": 10000.0, "gust_sigma": 1.5}},
            "start": {"pos_e": [-1500, 1500], "pos_n": [-1500, 1500], "alt": [7500, 8500], "vel_e": [-20, 20],
                      "vel_n": [-20, 20], "vel_u": [-420, -360], "propellant": [70000, 90000],
                      "attitude": "retrograde"},
            "dt": 0.02, "decimation": 5, "max_time": 120.0, "bounds": 30000.0,
            "dispersions": {"thrust": 0.02, "isp": 0.005, "aero": 0.1, "wind_direction_deg": [0, 360]},
            "action": {"mode": "thrust_vector", "max_tilt_deg": 30.0},
            "baseline": {"kind": "retro", "landing_group": 0, "entry_group": 0, "ignition_margin": 0.7,
                         "leg_deploy_altitude": 1500.0, "terminal_group": 2, "terminal_height": 30.0}},
        "titan": {
            "rocket": "nezha_titan_lander",
            "world": {"body": "titan", "site": {"name": "shangri_la", "lat_deg": -10.0, "lon_deg": 160.0,
                                                "terrain": "titan_dunes", "pad_radius": 2000.0},
                      "wind": {"surface_speed": 0.5, "peak_speed": 3.0, "jet_altitude": 20000.0,
                               "jet_width": 15000.0, "gust_sigma": 0.3}},
            "start": {"pos_e": [-300, 300], "pos_n": [-300, 300], "alt": [4000, 6000], "vel_e": [-3, 3],
                      "vel_n": [-3, 3], "vel_u": [-25, -15], "propellant": [240, 260], "attitude": "retrograde"},
            "dt": 0.1, "decimation": 2, "max_time": 1800.0, "bounds": 40000.0,
            "action": {"mode": "thrust_vector", "max_tilt_deg": 30.0},
            # Fall to 1.5 km before opening the parachute (14 m/s, 0.5 kPa in Titan's
            # dense air): half the time under the canopy, a third less wind drift
            # (deploying at once left 2 of 16 landers outside the 2 km zone).
            "baseline": {"kind": "chute", "landing_group": 0, "cut_altitude": 40.0, "chute_altitude": 1500.0}},
        # Venera 13 (1 March 1982, 7.5 S 303 E): entry at ~11 km/s, the heat shield
        # dropped under a parachute, the canopy released ~50 km up, an hour's fall on
        # the aerobraking disk through the 92 bar air, 7-8 m/s onto the landing ring.
        # The cloud deck superrotates westward at ~100 m/s near 65 km and drifts the
        # probe hundreds of kilometres, so any intact upright landing counts. Near the
        # ground the air is nearly still: 0.3-0.5 m/s from Venera 14's microphone,
        # Doppler variations under 0.3-0.5 m/s below 45 km on Venera 13/14, ~1 m/s or
        # less on the Pioneer Venus probes (1 m/s gusts per axis had been assumed, and
        # in the 65 kg/m^3 air the probe drifted 2.3 m/s sideways onto the ground).
        "venus": {
            "rocket": "nezha_venus_lander",
            "world": {"body": "venus", "site": {"name": "venera13_site", "lat_deg": -7.5, "lon_deg": -57.0,
                                                "terrain": "venus_plains", "pad_radius": 4.0e5},
                      "wind": {"surface_speed": 0.5, "peak_speed": 100.0, "jet_altitude": 65000.0,
                               "jet_width": 30000.0, "direction_deg": 270.0, "gust_sigma": 0.3}},
            "start": {"pos_e": [-420000, -380000], "pos_n": [-5000, 5000], "alt": [124000, 126000],
                      "speed": [10800, 11200], "path_angle_deg": [-21, -19], "heading_deg": [88, 92],
                      "propellant": [0, 0], "attitude": "retrograde", "attitude_jitter_deg": 2.0},
            # Entry at 11 km/s wants 10 ms steps; the hour under the canopy and the disk 50 ms;
            # the touchdown on the stiff landing ring 5 ms.
            "dt": 0.01, "dt_schedule": [[300.0, 0.05]], "dt_ground": [50.0, 0.005], "decimation": 5, "max_time": 6000.0,
            "bounds": 2.0e6, "q_limit": 1.0e8, "dispersions": {"aero": 0.05},
            "action": {"mode": "thrust_vector", "max_tilt_deg": 30.0},
            "baseline": {"kind": "venera", "chute_mach": 0.9, "shield_delay": 5.0, "cut_altitude": 50000.0}},
        # InSight (26 November 2018, Elysium Planitia 4.50 N 135.62 E, 2.6 km below the
        # datum): entry 125 km up at 5.5 km/s and -12 deg, unguided, peak heating and
        # ~7.5 g in the second minute, the parachute at Mach ~1.7 ~11 km up, the heat
        # shield 15 s later, the legs 10 s after, the backshell let go ~1.1 km up at
        # ~60 m/s, touchdown six and a half minutes after entry at 2.4 m/s. An
        # unguided entry scatters along the track: the landing ellipse was 130 x 27 km.
        "mars_edl": {
            "rocket": "nezha_mars_lander",
            "world": {"body": "mars", "site": {"name": "elysium_planitia", "lat_deg": 4.50, "lon_deg": 135.62,
                                               "altitude": -2600.0, "terrain": "mars_plain", "pad_radius": 65000.0},
                      "wind": {"surface_speed": 4.0, "peak_speed": 20.0, "jet_altitude": 15000.0,
                               "jet_width": 10000.0, "gust_sigma": 1.0}},
            "start": {"pos_e": [-655000, -645000], "pos_n": [-2000, 2000], "alt": [124500, 125500],
                      "speed": [5350, 5450], "path_angle_deg": [-12.2, -11.8], "heading_deg": [88, 92],
                      "propellant": [64, 67], "attitude": "retrograde", "attitude_jitter_deg": 2.0},
            "dt": 0.02, "decimation": 5, "max_time": 700.0, "bounds": 1.5e6, "q_limit": 1.0e8,
            "dispersions": {"thrust": 0.01, "isp": 0.003, "aero": 0.05, "wind_direction_deg": [0, 360]},
            "action": {"mode": "thrust_vector", "max_tilt_deg": 30.0},
            "baseline": {"kind": "edl", "chute_mach": 1.8, "shield_delay": 15.0, "legs_delay": 10.0,
                         "cut_altitude": 1100.0}},
    }

    def _build(self):
        c = self.cfg
        self.sep = None
        self.full = False
        self.vm = vehicle(c["rocket"], [c["stage"]] if c.get("stage") else None)
        self.world = make_world(c["world"], self.seed_value)
        self.sim = RocketSim(self.vm, self.world, self.N, dt=c["dt"], seed=self.seed_value, physics=c.get("physics"))
        a = c["action"]
        self.group = int(c["baseline"].get("landing_group", 0))
        self.landing_group = self.aux_group = self.group
        self.min_thr = group_min_throttle(self.vm, self.group)
        self.dec = ThrustVectorDecoder(group=self.group, max_tilt_deg=a.get("max_tilt_deg", 30.0),
                                       gains=(1.2, 2.5, 0.2))
        self.action_mode = a["mode"]
        act_dim = 5 if self.action_mode == "thrust_vector" else 11
        self.action_space = Box(-np.ones(act_dim), np.ones(act_dim))
        self.lidar_cfg = c["lidar"]
        nl = self.lidar_cfg["grid"] ** 2 if self.lidar_cfg.get("enabled") else 0
        self.observation_space = Box(-np.full(22 + nl, 20.0), np.full(22 + nl, 20.0))
        N = self.N
        self.touched = np.zeros(N, dtype=bool)
        self.touch_speed = np.zeros(N)
        self.touch_vz = np.zeros(N)
        self.touch_lat = np.zeros(N)
        self.rest_time = np.zeros(N)
        self.max_leg = np.zeros(N)
        self.phi_prev = np.zeros(N)
        self.prop0 = np.ones(N)
        # The propellant goes to the lowest stage with tanks (an entry vehicle's
        # bottom stage is its heat shield).
        self.prop_el = next((e for e in self.vm.serial if self.vm.el_prop0[e] > 0), self.vm.serial[0])

    def _reset_envs(self, mask):
        c, sim, rng = self.cfg, self.sim, self.rng
        n = int(mask.sum())
        st = c["start"]
        pos = np.c_[rng_range(rng, st["pos_e"], n), rng_range(rng, st["pos_n"], n), rng_range(rng, st["alt"], n)]
        if "speed" in st:
            # An entry state, on the sphere: pos_e / pos_n the great-circle offset from
            # the site (arc length), alt the height over the site's sphere; speed,
            # flight-path angle (negative: descending) and heading (degrees east of
            # north) relative to the ground, in the site's axes carried along the great
            # circle to that point. (Read in the site's tangent plane, an entry 600 km
            # uprange of a Mars site would start 53 km higher and 10 deg steeper.)
            sp = rng_range(rng, st["speed"], n)
            gam = np.radians(rng_range(rng, st["path_angle_deg"], n))
            hdg = np.radians(rng_range(rng, st["heading_deg"], n))
            vel = np.c_[sp * np.cos(gam) * np.sin(hdg), sp * np.cos(gam) * np.cos(hdg), sp * np.sin(gam)]
            Rs = float(np.linalg.norm(self.world.site_F))
            rho = np.hypot(pos[:, 0], pos[:, 1])
            th = rho / Rs
            b = np.where(rho[:, None] > 1e-9, pos[:, :2] / np.maximum(rho, 1e-9)[:, None], [1.0, 0.0])
            u = np.c_[np.sin(th) * b[:, 0], np.sin(th) * b[:, 1], np.cos(th)]
            k = np.c_[-b[:, 1], b[:, 0], np.zeros(n)]                 # unit(z x u): turns z onto u
            ct, st_ = np.cos(th)[:, None], np.sin(th)[:, None]
            vel = vel * ct + np.cross(k, vel) * st_ + k * np.einsum("ni,ni->n", k, vel)[:, None] * (1.0 - ct)
            pos = (Rs + pos[:, 2:3]) * u - np.array([0.0, 0.0, Rs])
        else:
            vel = np.c_[rng_range(rng, st["vel_e"], n), rng_range(rng, st["vel_n"], n), rng_range(rng, st["vel_u"], n)]
        prop = self.vm.el_prop0[None].repeat(n, 0) * 0.0
        prop[:, self.prop_el] = rng_range(rng, st["propellant"], n)
        jit = np.radians(st.get("attitude_jitter_deg", 0.0))
        axis = -unit(vel) if st.get("attitude", "retrograde") == "retrograde" else np.tile([0, 0, 1.0], (n, 1))
        axis = unit(axis + rng.normal(0, jit, (n, 3)))
        tiles = rng.integers(0, self.world.site.terrain.tiles if self.world.site.terrain else 1, n)
        at_local(sim, pos, vel, axis, mask=mask, prop=prop, t=0.0, tile=tiles)
        apply_dispersions(sim, rng, mask, c)
        for arr in (self.touch_speed, self.touch_vz, self.touch_lat, self.rest_time, self.max_leg):
            arr[mask] = 0.0
        self.touched[mask] = False
        self.t0 = getattr(self, "t0", np.zeros(self.N))
        self.t0[mask] = sim.t[mask]
        self.prop0[mask] = np.maximum(sim.prop[mask, self.prop_el], 1.0)
        self.phi_prev[mask] = self._potential()[mask]
        if self.cfg.get("dt_schedule"):
            sim.dt = c["dt"]

    def _ground(self, pe):
        terr = self.world.site.terrain
        if terr is None:
            return np.zeros(len(pe))
        h, _, _ = terr.height(pe[:, 0], pe[:, 1], self.sim.tile)
        return h

    def _h_td(self):
        vm = self.vm
        pe, _, _ = self.sim.local_state()
        return self.sim.diag["cm"][:, 0] - vm.legs.foot_deployed[:, 0].min() + self._ground(pe)

    def _decode(self, a):
        sim = self.sim
        Menu = self.world.enu_matrix_inertial(sim.t)
        thr = throttle_from_action(a[:, 0], self.min_thr, group_lit(sim, self.group))
        if self.action_mode == "thrust_vector":
            d = self.dec.direction(Menu[:, 2], Menu[:, 0], Menu[:, 1], a[:, 2], a[:, 3])
            cmd = self.dec(sim, thr, d)
            cmd.deploy_legs = a[:, 4] > 0.0
            cmd.deploy_chute = a[:, 1] > 0.5
            cmd.cut_chute = a[:, 1] < -0.5
        else:
            cmd = Command.zeros(sim.N)
            cmd.throttle[:, self.group] = thr
            cmd.deploy_chute = a[:, 1] > 0.5
            cmd.cut_chute = a[:, 1] < -0.5
            cmd.gimbal[:, :2] = a[:, 2:4]
            cmd.fins = a[:, 4:7]
            cmd.rcs[:, :3] = a[:, 7:10]
            cmd.deploy_legs = a[:, 10] > 0.0
        cmd.throttle[self.touched] = 0.0
        return cmd

    def _observe(self):
        obs = super()._observe()
        if not self.lidar_cfg.get("enabled"):
            return obs
        pe, _, _ = self.sim.local_state()
        g, sp = self.lidar_cfg["grid"], self.lidar_cfg["spacing"]
        off = (np.arange(g) - (g - 1) / 2) * sp
        E, Nn = np.meshgrid(off, off, indexing="xy")
        terr = self.world.site.terrain
        if terr is None:
            patch = np.zeros((self.N, g * g))
        else:
            e = pe[:, 0:1] + E.ravel()[None]
            n = pe[:, 1:2] + Nn.ravel()[None]
            h, _, _ = terr.height(e, n, self.sim.tile[:, None])
            tau = self.sim.diag.get("dust_tau")
            if tau is not None and (tau > 0).any():
                # Dust raised by the plume: a beam crossing the sheet at slant
                # optical depth tau sec(angle) returns from it (up to a few
                # degrees above the ground) instead of from the ground.
                rb = np.hypot(E.ravel(), Nn.ravel())[None]
                hv = np.maximum(pe[:, 2:3] - h.mean(1, keepdims=True), 1.0)
                p = 1.0 - np.exp(-tau[:, None] * np.sqrt(1.0 + (rb / hv) ** 2))
                hit = self.rng.random(p.shape) < p
                h = h + hit * self.rng.random(p.shape) * (1.0 + 0.05 * rb)
            patch = h - h.mean(1, keepdims=True)
        return np.concatenate([obs, np.clip(patch / 5.0, -20, 20).astype(np.float32)], 1)

    def _rel(self):
        pe, ve, Renu = self.sim.local_state()
        return pe, ve, Renu

    def _evaluate(self):
        # A step schedule ([[time, dt], ...] from the episode start): an entry wants
        # short steps, a long parachute descent long ones. Only once every running
        # environment is past the switch (the batch shares one step).
        sch, gnd = self.cfg.get("dt_schedule"), self.cfg.get("dt_ground")
        if sch or gnd:
            live = ~self.done if (~self.done).any() else np.ones(self.N, dtype=bool)
            t_ep = (self.sim.t - self.t0)[live]
            dt = self.cfg["dt"]
            for t_sw, dt_sw in sch or []:
                if t_ep.min() >= t_sw:
                    dt = dt_sw
            # ([height, dt]: below that radar height the legs' contact wants short steps.
            # The Venus lander's eight feet ring at ~40 rad/s and a bottomed-out foot at
            # ~100: at 50 ms the touchdown went unstable, a 7 m/s fall ended in a "crash"
            # at 0 m/s or a 197 kN leg; at 5 ms it lands with 35 kN.)
            if gnd:
                pe, _, _ = self.sim.local_state()
                h = self.sim.diag["altitude"] - self.world.site.altitude - self._ground(pe)
                if (h[live] < gnd[0]).any():
                    dt = min(dt, gnd[1])
            self.sim.dt = dt
        return super()._evaluate()

    def baseline(self):
        kind = self.cfg["baseline"].get("kind", "descent")
        if kind == "descent":
            return DescentPilot(self)
        if kind == "venera":
            return VeneraPilot(self)
        if kind == "edl":
            return EDLPilot(self.sim, self.cfg["baseline"])
        return RetroPilot(self)


class DescentPilot:
    """Baseline for airless bodies: gated E-guidance with hazard avoidance."""

    def __init__(self, task: PlanetaryLandingTask):
        b = dict(task.cfg["baseline"])
        start = int(b.pop("start_phase", 0))
        b.pop("kind", None)
        b.pop("landing_group", None)
        self.ap = DescentAutopilot(task.sim, DescentParams(**b), start_phase=start)

    def reset(self, mask):
        self.ap.reset(mask)

    def command(self, task) -> Command:
        return self.ap()


class RetroPilot:
    """Baseline for bodies with an atmosphere: glide/parachute, then the
    retro-propulsive landing burn of the recovery autopilot."""

    def __init__(self, task: PlanetaryLandingTask):
        b = dict(task.cfg["baseline"])
        self.kind = b.pop("kind")
        self.cut_alt = b.pop("cut_altitude", 250.0)
        self.chute_alt = b.pop("chute_altitude", None)
        params = LandingParams(boostback=False, **{k: v for k, v in b.items() if k in LandingParams.__dataclass_fields__})
        self.ap = RecoveryAutopilot(task.sim, params, start_phase=RecoveryAutopilot.AERO)
        self.task = task

    def reset(self, mask):
        ap = self.ap
        ap.phase[mask] = RecoveryAutopilot.AERO
        ap.t_phase[mask] = 0.0
        ap.ignited[mask] = False
        ap.beta_est[mask] = 0.0
        ap._iip_t[mask] = -1e9
        if hasattr(ap, "switched"):
            ap.switched[mask] = False

    def command(self, task) -> Command:
        sim = task.sim
        cmd = self.ap()
        if self.kind == "chute":
            d = sim.diag
            pe, ve, _ = sim.local_state()
            h = pe[:, 2] - task._ground(pe)
            # Deploy once the parachute can survive it (and, if set, below
            # ``chute_altitude``: every minute under the canopy drifts with the wind);
            # cut it low and land on the engine.
            cmd.deploy_chute = (sim.chute_state == 0) & (d["mach"] < 1.4) & (d["q"] < 2000.0)
            if self.chute_alt is not None:
                cmd.deploy_chute &= h < self.chute_alt
            under_chute = sim.chute_state == 1
            # Cut the canopy and light the engine at the same moment, low over the
            # ground: the parachute keeps the lander upright until then.
            cut = under_chute & (h < self.cut_alt)
            cmd.cut_chute = cut
            ap = self.ap
            hold = under_chute & ~cut
            cmd.throttle[hold] = 0.0
            ap.phase[hold & (ap.phase == RecoveryAutopilot.LANDING)] = RecoveryAutopilot.AERO
            if cut.any():
                ap.target[cut, :2] = pe[cut, :2]   # land where the canopy left us
            ap._goto(cut & (ap.phase != RecoveryAutopilot.LANDING), RecoveryAutopilot.LANDING)
        return cmd


class VeneraPilot:
    """Baseline of a passive entry probe (Venera): nothing to steer. The parachute
    opens once the probe is subsonic and the canopy can take the dynamic pressure,
    the heat shield drops shield_delay seconds later (the landing ring then
    unfolds), and the canopy is released at cut_altitude for the fall on the
    aerobraking disk."""

    def __init__(self, task: PlanetaryLandingTask):
        b = task.cfg["baseline"]
        self.mach = float(b.get("chute_mach", 0.9))
        self.delay = float(b.get("shield_delay", 5.0))
        self.cut_alt = float(b.get("cut_altitude", 50000.0))
        vm = task.vm
        self.q_max = min((c["max_q"] for c in vm.chute.values()), default=np.inf) if vm.chute else np.inf
        self.t_chute = np.full(task.N, np.inf)

    def reset(self, mask):
        self.t_chute[mask] = np.inf

    def command(self, task) -> Command:
        sim = task.sim
        d = sim.diag
        cmd = Command.zeros(sim.N)
        cmd.deploy_legs[:] = True
        # (Altitude over the reference sphere: hundreds of kilometres from the site the
        # local tangent plane lies kilometres above the ground.)
        h = d["altitude"] - (task.world.site.altitude if task.world.site is not None else 0.0)
        dep = (sim.chute_state == 0) & (d["mach"] < self.mach) & (d["q"] < 0.9 * self.q_max) & (h > self.cut_alt)
        cmd.deploy_chute = dep
        self.t_chute = np.where(dep & np.isinf(self.t_chute), sim.t, self.t_chute)
        cmd.separate = (sim.cfg == 0) & (sim.t - self.t_chute > self.delay)
        cmd.cut_chute = (sim.chute_state == 1) & (h < self.cut_alt)
        return cmd


class EDLPilot:
    """Baseline of a Mars lander of the Phoenix / InSight kind, on the clock and the
    radar altitude: the heat shield held into the wind on the thrusters through
    entry (unguided: nothing steers the lift); the parachute opened below
    chute_mach once the canopy can take the dynamic pressure; the heat shield
    dropped shield_delay later and the legs legs_delay after that; the backshell
    let go (with the canopy) cut_altitude above the ground; then powered descent
    on the airless-body autopilot from its approach phase (E-guidance to a low gate
    over the spot ahead, then the vertical descent to touchdown). Used by the
    mars_edl preset and by the Earth-Mars mission."""

    def __init__(self, sim, b: dict, group: int = 0):
        self.sim = sim
        self.mach = float(b.get("chute_mach", 1.8))
        self.delay = float(b.get("shield_delay", 15.0))
        self.legs_delay = float(b.get("legs_delay", 10.0))
        self.cut_alt = float(b.get("cut_altitude", 1100.0))
        vm = sim.vm
        self.q_max = min((c["max_q"] for c in vm.chute.values()), default=np.inf) if vm.chute else np.inf
        self.att = AttitudeController(k_att=0.8, k_rate=2.0, max_rate=0.1, use_fins=False)
        p = DescentParams(group=group, hazard_avoidance=False, low_gate_height=30.0, low_gate_speed=2.4,
                          touchdown_speed=1.5, approach_tilt_deg=45.0, leg_deploy_height=1e9)
        self.descent = DescentAutopilot(sim, p, start_phase=DescentAutopilot.APPROACH)
        N = sim.N
        self.t_chute = np.full(N, np.inf)
        self.t_shield = np.full(N, np.inf)
        self.powered = np.zeros(N, dtype=bool)

    def reset(self, mask):
        self.t_chute[mask] = np.inf
        self.t_shield[mask] = np.inf
        self.powered[mask] = False
        self.descent.reset(mask)

    def command(self, task=None) -> Command:
        sim = self.sim
        d = sim.diag
        vm = sim.vm
        cmd = Command.zeros(sim.N)
        pe, ve, _ = sim.local_state()
        site = sim.world.site
        terr = site.terrain
        hz = terr.height(pe[:, 0], pe[:, 1], sim.tile)[0] if terr is not None else np.zeros(sim.N)
        # Radar altitude: over the sphere (tens of kilometres from the site the tangent
        # plane is hundreds of metres above the ground) and the terrain.
        h = d["altitude"] - site.altitude - hz
        state = sim.chute_state
        entry = state == 0
        _, _, rcs = self.att(sim, -unit(sim.v - d["v_air"]))
        cmd.rcs[entry] = rcs[entry]
        dep = entry & (d["mach"] < self.mach) & (d["q"] < 0.9 * self.q_max) & (h > self.cut_alt + 2000.0)
        cmd.deploy_chute = dep
        self.t_chute = np.where(dep & np.isinf(self.t_chute), sim.t, self.t_chute)
        shield_on = vm.el_heat_shield[vm.bottom[sim.cfg]]
        cmd.separate = shield_on & (sim.t - self.t_chute > self.delay)
        self.t_shield = np.where(cmd.separate & np.isinf(self.t_shield), sim.t, self.t_shield)
        cmd.deploy_legs = (sim.t - self.t_shield > self.legs_delay) | self.powered
        cmd.cut_chute = (state == 1) & ~shield_on & (h < self.cut_alt)
        new = (state == 3) & ~self.powered
        if new.any():
            # Aim at the ground ~15 s ahead along the drift (the spot straight below
            # would make the lander turn back against the wind it rode down).
            Rs = float(np.linalg.norm(sim.world.site_F))
            tgt = pe.copy()
            tgt[:, :2] += 15.0 * ve[:, :2]
            hz_t = terr.height(tgt[:, 0], tgt[:, 1], sim.tile)[0] if terr is not None else np.zeros(sim.N)
            tgt[:, 2] = np.sqrt((Rs + hz_t) ** 2 - tgt[:, 0] ** 2 - tgt[:, 1] ** 2) - Rs
            self.descent.reset(new)
            self.descent.target[new] = tgt[new]
            self.powered |= new
        if self.powered.any():
            c2 = self.descent()
            m = self.powered
            cmd.throttle[m], cmd.gimbal[m], cmd.rcs[m], cmd.fins[m] = c2.throttle[m], c2.gimbal[m], c2.rcs[m], c2.fins[m]
        return cmd
