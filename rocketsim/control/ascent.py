# SPDX-License-Identifier: BSD-3-Clause
"""Ascent autopilot: lift-off, pitch kick, gravity turn with max-Q throttling,
staging, and closed-loop upper-stage guidance to a target orbit.

The upper-stage law is a linear-terminal ("PEG-lite") guidance: with the
time-to-go from the rocket equation, the radial (and out-of-plane) thrust
acceleration is the minimum-energy profile that brings radius and radial
velocity (plane offset and rate) to their targets at cutoff; the rest of the
thrust goes downrange. Cutoff happens when the orbital energy reaches the
target's.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..constants import G0
from ..mathx import cross, unit
from ..orbits import kepler
from ..sim.simulator import Command
from .attitude import AttitudeController

HOLD, VERTICAL, KICK, TURN, MECO, SEPARATED, UPPER, DONE = range(8)
PHASES = ["hold", "vertical", "kick", "gravity_turn", "meco", "separated", "upper", "done"]


def _toward(a: np.ndarray, b: np.ndarray, max_angle: float) -> np.ndarray:
    """Unit vector rotated from unit a toward unit b by at most max_angle."""
    c = np.clip(np.einsum("ni,ni->n", a, b), -1.0, 1.0)
    ang = np.arccos(c)
    perp = b - c[:, None] * a
    pn = np.linalg.norm(perp, axis=1)
    use = np.minimum(ang, max_angle)
    perp = np.where(pn[:, None] > 1e-9, perp / np.maximum(pn, 1e-9)[:, None], 0.0)
    return np.cos(use)[:, None] * a + np.sin(use)[:, None] * perp


@dataclass
class AscentParams:
    perigee_alt: float = 200e3
    apogee_alt: float = 200e3
    inclination_deg: float | None = None   # None: launch due east
    southbound: bool = False               # fly the south-of-east azimuth of the inclination (descending leg)
    kick_speed: float = 60.0               # start the pitch-over at this airspeed [m/s]
    kick_angle_deg: float | None = None    # None: kick_base_deg scaled with lift-off T/W
    kick_base_deg: float = 6.0             # kick at T/W 1.32; Falcon 9 telemetry: 3.5 SSO, 5 LEO, 7 GTO (6 overall)
    kick_duration: float = 8.0
    q_max: float = 32e3                    # max dynamic pressure [Pa]
    accel_max_g: float = 4.5
    meco_reserve: float = 0.0              # booster propellant fraction kept for recovery
    sep_delay: float = 2.0
    ignition_delay: float = 3.0
    fairing_altitude: float = 110e3
    fine_dv: float = 40.0                  # finish the burn at minimum throttle [m/s]
    upper_group: int = 0
    booster_group: int = 0
    core_throttle_with_sides: float = 0.65  # core throttle while side boosters burn
    turn_alpha_max_deg: float = 5.0        # gravity turn: max angle between thrust and the air-relative velocity
    # Transonic throttle bucket of the booster, fitted to seven Falcon 9 Block 5
    # flights (webcast telemetry); 1: none.
    bucket_throttle: float = 0.9
    bucket_mach: tuple = (0.9, 1.3)
    post_bucket_throttle: float = 1.0      # booster throttle from the end of the bucket to MECO (0.96 fits LEO, SSO flights)
    # Hot staging: at cutoff the booster keeps hot_stage_group burning at
    # hot_stage_throttle, the upper stage lights its engines hot_stage_ignition
    # seconds later, still attached, and the stages part at sep_delay.
    hot_staging: bool = False
    hot_stage_group: int = 0
    hot_stage_throttle: float = 0.5
    hot_stage_ignition: float = 1.0
    # Reaction control while the engines burn (False: the gimbals alone steer, and
    # the stage keeps its gas for the coast and the flip after separation).
    rcs_with_engines: bool = True


class AscentAutopilot:
    def __init__(self, sim, params: AscentParams | None = None):
        self.sim = sim
        self.p = params or AscentParams()
        N = sim.N
        self.phase = np.full(N, HOLD)
        self.t_phase = np.zeros(N)
        self.att = AttitudeController(k_att=1.0, k_rate=2.5, max_rate=0.15, use_fins=False)
        body = sim.world.body
        self.mu = body.mu
        self.R = body.radius
        p = self.p
        rp = self.R + p.perigee_alt
        ra = self.R + p.apogee_alt
        self.r_target = rp
        self.a_target = 0.5 * (rp + ra)
        self.v_target = np.sqrt(self.mu * (2.0 / rp - 1.0 / self.a_target))
        self.energy_target = -self.mu / (2.0 * self.a_target)
        self.plane_normal = None
        self.heading = None
        self.plane = None
        self.last_dir = None
        self.fine = None
        self.booster_el = sim.vm.serial[0]
        if self.p.kick_angle_deg is None:
            from ..vehicle.report import performance_report
            twr = performance_report(sim.vm)["liftoff_twr"]
            self.p.kick_angle_deg = float(np.clip(self.p.kick_base_deg * (max(twr, 1.0) / 1.32) ** 2, 3.0, 20.0))
        vm = sim.vm
        self.side_els = list(vm.side)
        self.side_group = None
        if vm.side:
            g = vm.spec.stages[vm.side[0]].groups
            self.side_group = vm.group_names_global.index(next(iter(g)))

    # --------------------------------------------------------------- setup
    def launch_azimuth(self, lat: float, inertial: bool = False) -> float:
        """Launch azimuth from north [rad]: the inertial azimuth of the target
        plane, or (default) the ground-relative azimuth flown through the
        atmosphere (corrected for the body's rotation)."""
        p = self.p
        if p.inclination_deg is None:
            return np.pi / 2
        i = np.radians(p.inclination_deg)
        s = np.cos(i) / max(np.cos(lat), 1e-6)
        if abs(s) > 1.0:
            return np.pi / 2
        beta = np.arcsin(s)
        if p.southbound:
            beta = np.pi - beta
        if inertial:
            return float(beta)
        v_orb = self.v_target
        v_eq = self.sim.world.omega * self.R * np.cos(lat)
        return float(np.arctan2(v_orb * np.sin(beta) - v_eq, v_orb * np.cos(beta)))

    def init_plane(self, mask: np.ndarray | None = None):
        """Launch heading and target plane normal for the environments in mask
        (computed from their current, on-pad positions)."""
        sim = self.sim
        N = sim.N
        m = np.ones(N, dtype=bool) if mask is None else mask
        if self.heading is None:
            self.heading = np.zeros((N, 3))
            self.plane = np.zeros((N, 3))
        site = sim.world.site
        lat = np.radians(site.lat_deg) if site is not None else 0.0
        az = self.launch_azimuth(lat)
        up = unit(sim.r[m])
        east = unit(cross(np.array([0.0, 0.0, 1.0]), up))
        north = cross(up, east)
        self.heading[m] = np.cos(az) * north + np.sin(az) * east
        beta = self.launch_azimuth(lat, inertial=True)
        h_inertial = np.cos(beta) * north + np.sin(beta) * east
        self.plane[m] = unit(cross(up, h_inertial))
        self.plane_normal = None if self.p.inclination_deg is None else self.plane

    def reset(self, mask: np.ndarray):
        self.phase[mask] = HOLD
        self.t_phase[mask] = 0.0
        if self.fine is not None:
            self.fine[mask] = False
        if self.last_dir is not None:
            self.last_dir[mask] = 0.0
        if self.heading is not None:
            self.init_plane(mask)

    # ---------------------------------------------------------------- step
    def __call__(self) -> Command:
        sim, p = self.sim, self.p
        N = sim.N
        if self.heading is None:
            self.init_plane()
        d = sim.diag
        cmd = Command.zeros(N)
        self.t_phase += sim.dt
        up = unit(sim.r)
        v_rel = sim.v - d["v_air"]
        speed = np.linalg.norm(v_rel, axis=1)
        d_des = up.copy()
        thr = np.zeros(N)
        ph = self.phase

        # HOLD: ignite, release once thrust exceeds weight by 20 %.
        m = ph == HOLD
        if m.any():
            thr[m] = 1.0
            W = d["mass"] * np.linalg.norm(d["gravity"], axis=1)
            go = m & (d["thrust"] > 1.2 * W)
            cmd.release_clamp |= go
            self._goto(go, VERTICAL)
        m = ph == VERTICAL
        if m.any():
            thr[m] = 1.0
            d_des[m] = up[m]
            self._goto(m & (speed > p.kick_speed), KICK)
        m = ph == KICK
        if m.any():
            frac = np.clip(self.t_phase / p.kick_duration, 0.0, 1.0)
            ang = np.radians(p.kick_angle_deg) * frac
            h = unit(self.heading - np.einsum("ni,ni->n", self.heading, up)[:, None] * up)
            d_des[m] = (np.cos(ang)[:, None] * up + np.sin(ang)[:, None] * h)[m]
            thr[m] = 1.0
            vang = np.arccos(np.clip(np.einsum("ni,ni->n", unit(v_rel), up), -1, 1))
            self._goto(m & (frac >= 1.0) & (vang > np.radians(p.kick_angle_deg) * 0.9), TURN)
            self._goto(m & (self.t_phase > p.kick_duration + 6.0), TURN)
        m = ph == TURN
        if m.any():
            # Turn along the ground-relative velocity (the trajectory does not
            # follow the wind) within a bounded angle of attack (loads).
            v_gnd = sim.v - sim.world.corotation(sim.r)
            d_des[m] = _toward(unit(v_rel), unit(v_gnd), np.radians(p.turn_alpha_max_deg))[m]
            q = d["q"]
            th = np.clip(1.0 - np.maximum(q - 0.85 * p.q_max, 0.0) / (0.3 * p.q_max), 0.4, 1.0)
            Fmax = np.maximum(self._max_thrust(), 1.0)
            th = np.minimum(th, p.accel_max_g * G0 * d["mass"] / Fmax)
            if p.bucket_throttle < 1.0:
                # Transonic throttle bucket (as flown by Falcon 9): lower loads
                # through Mach ~0.7-1.5, full thrust again afterwards.
                mach = d["mach"]
                inb = (mach > p.bucket_mach[0]) & (mach < p.bucket_mach[1]) & (sim.cfg == 0)
                th = np.where(inb, np.minimum(th, p.bucket_throttle), th)
            if p.post_bucket_throttle < 1.0:
                past = (d["mach"] >= p.bucket_mach[1]) & (sim.cfg == 0)
                th = np.where(past, np.minimum(th, p.post_bucket_throttle), th)
            thr[m] = th[m]
            frac = sim.prop[:, self.booster_el] / max(sim.vm.el_prop0[self.booster_el], 1.0)
            if self.side_els:
                with_sides = sim.cfg == 0
                side_dry = (sim.prop[:, self.side_els] <= 0).all(1)
                cmd.separate |= m & with_sides & side_dry
                thr = np.where(m & with_sides & ~side_dry, np.minimum(thr, p.core_throttle_with_sides), thr)
            out = m & ((frac <= p.meco_reserve + 1e-4) | ((d["thrust"] <= 0) & (self.t_phase > 5.0)))
            out &= ~(np.isin(sim.cfg, [0]) & bool(self.side_els))
            self._goto(out, MECO)
        m = ph == MECO
        if m.any():
            d_des[m] = unit(v_rel)[m]
            sep = m & (self.t_phase >= p.sep_delay)
            cmd.separate |= sep
            if p.hot_staging:
                thr[m] = p.hot_stage_throttle
                cmd.hot_stage = np.where(m & (self.t_phase >= p.hot_stage_ignition), 1.0, 0.0)
                self._goto(sep, UPPER)         # its engines already burn: no coast
                thr[sep] = 1.0
            else:
                self._goto(sep, SEPARATED)
        m = ph == SEPARATED
        if m.any():
            d_des[m] = unit(sim.v)[m]
            go = m & (self.t_phase >= p.ignition_delay)
            self._goto(go, UPPER)
            thr[go] = 1.0
        m = ph == UPPER
        if m.any():
            dirn, cut, T = self._upper_guidance()
            d_des[m] = dirn[m]
            # Final metres per second at minimum throttle for an accurate cutoff.
            thr[m] = np.where(self.fine, 0.02, 1.0)[m]
            cmd.jettison_fairing |= m & (d["altitude"] > p.fairing_altitude) & (sim.fairing_on > 0)
            done = m & (cut | ((d["thrust"] <= 0) & (self.t_phase > 5.0)))
            self._goto(done, DONE)
            thr[done] = 0.0
        m = ph == DONE
        if m.any():
            d_des[m] = unit(sim.v)[m]
            thr[m] = 0.0
        gim, fins, rcs = self.att(sim, d_des)
        if not p.rcs_with_engines:
            rcs[d["thrust"] > 0] = 0.0
        grp = np.where(np.isin(ph, [UPPER, SEPARATED, DONE]), p.upper_group, p.booster_group)
        if p.hot_staging:
            grp = np.where(ph == MECO, p.hot_stage_group, grp)
        cmd.throttle[np.arange(N), grp] = thr
        if self.side_group is not None:
            boost = np.isin(ph, [HOLD, VERTICAL, KICK, TURN]) & (sim.cfg == 0)
            cmd.throttle[boost, self.side_group] = 1.0
        cmd.gimbal = gim
        cmd.fins = fins
        cmd.rcs = rcs
        return cmd

    def _goto(self, mask, phase):
        if np.any(mask):
            self.phase[mask] = phase
            self.t_phase[mask] = 0.0

    def _max_thrust(self):
        sim = self.sim
        e = sim.vm.engines
        act = sim.vm.eng_active[sim.cfg]
        p = sim.diag["p_amb"]
        return np.maximum(e.thrust_vac * e.max_throttle - p[:, None] * e.exit_area, 0.0).__mul__(act).sum(1)

    def _upper_guidance(self):
        sim = self.sim
        d = sim.diag
        r, v = sim.r, sim.v
        rn = np.linalg.norm(r, axis=1)
        rh = r / rn[:, None]
        h = cross(r, v)
        hh = unit(h)
        th = cross(hh, rh)
        vr = np.einsum("ni,ni->n", v, rh)
        vt = np.einsum("ni,ni->n", v, th)
        M = d["mass"]
        e = sim.vm.engines
        act = sim.vm.eng_active[sim.cfg]
        dv = np.sqrt((self.v_target - vt) ** 2 + vr ** 2)
        if self.fine is None:
            self.fine = np.zeros(sim.N, dtype=bool)
        self.fine |= dv < self.p.fine_dv
        lvl = np.where(self.fine, np.max(np.where(act, e.min_throttle, 0.0), axis=1), 1.0)
        F = np.maximum(self._max_thrust(), 1.0) * lvl
        aT = F / M
        mdot = np.maximum((e.mdot_max * e.max_throttle * act).sum(1), 1e-6) * lvl
        ve = F / mdot
        tau = ve / aT
        T = np.maximum(tau * (1.0 - np.exp(-dv / ve)), 0.5)
        g_eff = self.mu / rn ** 2 - vt ** 2 / rn
        a_r = 6.0 * (self.r_target - rn - vr * T) / T ** 2 + 2.0 * vr / T + g_eff
        if self.plane_normal is not None:
            n = self.plane_normal
            z = np.einsum("ni,ni->n", r, n)
            zd = np.einsum("ni,ni->n", v, n)
            a_z = 6.0 * (-z - zd * T) / T ** 2 + 2.0 * zd / T
            nz = n
        else:
            a_z = np.zeros_like(a_r)
            nz = hh
        a_r = np.clip(a_r, -0.85 * aT, 0.85 * aT)
        a_z = np.clip(a_z, -0.3 * aT, 0.3 * aT)
        a_t = np.sqrt(np.maximum(aT ** 2 - a_r ** 2 - a_z ** 2, 0.0))
        dirn = unit(a_r[:, None] * rh + a_t[:, None] * th + a_z[:, None] * nz)
        if self.last_dir is None:
            self.last_dir = dirn.copy()
        self.last_dir = np.where((np.linalg.norm(self.last_dir, axis=1) < 0.5)[:, None], dirn, self.last_dir)
        freeze = T < 1.5
        dirn = np.where(freeze[:, None], self.last_dir, dirn)
        self.last_dir = dirn
        energy = kepler.specific_energy(r, v, self.mu)
        # Impulse still delivered while the engine spools down after cutoff.
        tau_spool = float(np.max(e.tau))
        a_now = d["thrust"] / M
        dv_tail = a_now * tau_spool
        cut = energy + np.linalg.norm(v, axis=1) * dv_tail >= self.energy_target
        return dirn, cut, T

    def orbit_report(self) -> dict:
        sim = self.sim
        el = kepler.state_to_elements(sim.r, sim.v, self.mu)
        rp, ra = kepler.apsides(sim.r, sim.v, self.mu)
        return {"perigee_alt": (rp - self.R).tolist(), "apogee_alt": (ra - self.R).tolist(),
                "inclination_deg": np.degrees(el.i).tolist(), "eccentricity": el.e.tolist()}
