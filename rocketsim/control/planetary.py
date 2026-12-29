# SPDX-License-Identifier: BSD-3-Clause
"""Powered-descent autopilot for airless worlds (Moon, Ceres, Europa ...) with
Apollo-style gates and hazard avoidance, plus hazard-map site selection.

Phases (vectorised):  BRAKE -> APPROACH -> TERMINAL -> DONE

    BRAKE     E-guidance from powered-descent initiation to the high gate
              (time-to-go searched so that the thrust stays in its range)
    APPROACH  E-guidance from the high gate to the low gate above the site;
              on entry the lander "scans" the terrain (hazard map of the tile)
              and re-targets the safest reachable cell near the nominal site
    TERMINAL  vertical-speed-hold descent with lateral position hold
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..mathx import quat_rotate, unit
from ..sim.simulator import Command
from .attitude import AttitudeController
from .landing import LandingGuidance, LandingParams, eguidance, select_tgo


@dataclass
class DescentParams:
    high_gate: tuple = (-1500.0, 0.0, 2000.0)      # ENU offset from the site [m]
    high_gate_vel: tuple = (40.0, 0.0, -25.0)      # ENU velocity at the high gate [m/s]
    low_gate_height: float = 60.0                  # above the (re-targeted) site
    low_gate_speed: float = 3.0                    # descent rate at the low gate
    touchdown_speed: float = 1.0
    divert_radius: float = 300.0                   # hazard re-targeting search radius [m]
    lander_footprint: float = 10.0
    max_slope_deg: float = 8.0
    max_roughness: float = 0.4
    hazard_avoidance: bool = True
    group: int = 0
    leg_deploy_height: float = 3000.0
    max_tilt_deg: float = 88.0                     # thrust tilt limit during braking
    approach_tilt_deg: float = 45.0
    hover_wait_max: float = 20.0                   # longest low hover waiting for lateral calm [s]
    curved_brake: bool = True                      # brake in the site's spherical frame (see _curvilinear)


def select_safe_site(terrain, tile: int, nominal_en: np.ndarray, radius: float, footprint: float,
                     max_slope_deg: float, max_roughness: float) -> np.ndarray:
    """Safest cell (lowest slope + roughness, safe flag first) within ``radius``
    of the nominal site; returns its ENU (e, n, height)."""
    if terrain is None or terrain.flat:
        return np.array([nominal_en[0], nominal_en[1], 0.0])
    hz = terrain.hazard_map(tile, footprint, max_slope_deg, max_roughness)
    res, half = hz["res"], hz["half"]
    n = hz["safe"].shape[0]
    ax = np.linspace(-half, half, n)
    E, Nn = np.meshgrid(ax, ax, indexing="xy")
    d = np.hypot(E - nominal_en[0], Nn - nominal_en[1])
    inside = d <= radius
    score = hz["slope_deg"] / max_slope_deg + hz["roughness"] / max_roughness + 0.3 * d / max(radius, 1.0)
    score = np.where(hz["safe"], score, score + 100.0)
    score = np.where(inside, score, np.inf)
    i, j = np.unravel_index(np.argmin(score), score.shape)
    h, _, _ = terrain.height(np.array([E[i, j]]), np.array([Nn[i, j]]), tile)
    return np.array([E[i, j], Nn[i, j], float(h[0])])


class DescentAutopilot:
    BRAKE, APPROACH, TERMINAL, DONE = range(4)
    NAMES = ["brake", "approach", "terminal", "done"]

    def __init__(self, sim, params: DescentParams | None = None, start_phase: int = 0):
        self.sim = sim
        self.p = params or DescentParams()
        N = sim.N
        self.start = start_phase
        self.phase = np.full(N, start_phase)
        self.t_phase = np.zeros(N)
        lp = LandingParams(touchdown_speed=self.p.touchdown_speed, landing_group=self.p.group,
                           terminal_height=self.p.low_gate_height + 5.0, max_tilt_deg=20.0,
                           hover_wait_max=self.p.hover_wait_max)
        self.g = LandingGuidance(sim, lp)
        self.att = AttitudeController(k_att=1.2, k_rate=2.5, max_rate=0.15)
        self.target = np.zeros((N, 3))         # ENU, z = terrain height at the target
        self.retargeted = np.zeros(N, dtype=bool)
        self.coasting = np.zeros(N, dtype=bool)  # braking coast (engine off)
        self.low_t = np.zeros(N)                 # time the braking thrust demand has been below the minimum

    def reset(self, mask):
        self.phase[mask] = self.start
        self.t_phase[mask] = 0.0
        self.target[mask] = 0.0
        self.retargeted[mask] = False
        self.coasting[mask] = False
        self.low_t[mask] = 0.0

    def _goto(self, m, ph):
        if np.any(m):
            self.phase[m] = ph
            self.t_phase[m] = 0.0

    def _throttle(self, a_i, xb, amin, amax):
        e = self.sim.vm.engines
        along = np.maximum(np.einsum("ni,ni->n", a_i, xb), 0.0)
        frac = np.clip((along - amin) / np.maximum(amax - amin, 1e-6), 0.0, 1.0)
        emin = e.min_throttle[e.groups[:, self.p.group]].min()
        th = emin + (1.0 - emin) * frac
        # Only braking may coast (engine off); below the high gate the engine stays
        # lit. Engines have a few ignitions: coast only after the demand has stayed
        # below half the minimum thrust for 2 s, relight above 0.8 of it, and never
        # spend the last ignition on a coast (an attitude wobble near a 90 deg
        # tilt once cycled the engine until no ignition was left).
        sim = self.sim
        grp = e.groups[:, self.p.group]
        ign = np.where(grp[None, :], sim.ign_left, 99).min(1)
        brake = self.phase == self.BRAKE
        self.low_t = np.where(brake & (along < 0.5 * amin), self.low_t + sim.dt, 0.0)
        start = brake & ~self.coasting & (self.low_t > 2.0) & (ign > 1)
        stop = self.coasting & ((along > 0.8 * amin) | ~brake)
        self.coasting = (self.coasting | start) & ~stop
        return np.where(self.coasting, 0.0, th)

    def _curvilinear(self, pe, ve, g):
        """The site-ENU state on the sphere: height over the site's sphere and the
        great-circle offset from the site (arc length, along its bearing), the
        velocity in the vehicle's own local frame turned into the site's, and the
        apparent gravity of that frame (the centrifugal v_h^2/r of the curved path
        and the -2 v_r v_h/r of the conserved angular momentum). Powered descent
        starts ~500 km uprange of a lunar site, where the flat frame puts the lander
        60-70 km below the site's horizon: E-guidance there climbed 35 km during
        braking and spent ~400 m/s. Returns the position, velocity, gravity without
        the centrifugal term, the horizontal speed and radius (for that term, see
        _brake_tgo) and a function taking a thrust acceleration from that frame
        back to site ENU."""
        Rs = float(np.linalg.norm(self.sim.world.site_F))
        rc = pe.copy()
        rc[:, 2] += Rs
        rn = np.linalg.norm(rc, axis=1)
        u = rc / rn[:, None]
        th = np.arccos(np.clip(u[:, 2], -1.0, 1.0))
        s = np.hypot(u[:, 0], u[:, 1])
        k = np.stack([u[:, 1], -u[:, 0], np.zeros_like(th)], 1) / np.maximum(s, 1e-12)[:, None]
        ct, st = np.cos(th)[:, None], np.sin(th)[:, None]

        def rot(x, sgn=1.0):
            # Rodrigues: the turn about u x z that takes the vehicle's vertical to the site's.
            return x * ct + sgn * np.cross(k, x) * st + k * np.einsum("ni,ni->n", k, x)[:, None] * (1.0 - ct)
        arc = np.where(s > 1e-9, th / np.maximum(s, 1e-12), 1.0)
        pc = np.stack([Rs * arc * u[:, 0], Rs * arc * u[:, 1], rn - Rs], 1)
        vr = np.einsum("ni,ni->n", ve, u)
        vh = ve - vr[:, None] * u
        f = Rs / rn
        vc = rot(vh) * f[:, None]
        vc[:, 2] = vr
        gl = rot(g)
        gc = np.empty_like(gl)
        gc[:, :2] = f[:, None] * gl[:, :2] - 2.0 * vr[:, None] * vc[:, :2] / rn[:, None]
        gc[:, 2] = gl[:, 2]

        def back(a):
            a = a.copy()
            a[:, :2] /= f[:, None]
            return rot(a, -1.0)
        return pc, vc, gc, np.linalg.norm(vh, axis=1), rn, back

    @staticmethod
    def _brake_tgo(r, v, r_f, v_f, g, vh, rn, amin, amax, T_lo=5.0, T_hi=1200.0, K=128, margin=0.9,
                   min_margin=1.02):
        """Shortest feasible time to go of the braking E-guidance in the spherical
        frame, and its initial thrust acceleration. The centrifugal relief v_h^2/r
        that holds an orbiting lander up fades as it brakes: it enters the gravity
        integrals with the horizontal speed falling linearly from vh to the high
        gate's (held at its current value, E-guidance at orbital speed sees no
        gravity at all and pushes the lander down)."""
        N = r.shape[0]
        Ts = np.geomspace(T_lo, T_hi, K)
        T = Ts[None, :, None]
        v0 = vh[:, None]
        vf = np.linalg.norm(v_f[:, :2], axis=1)[:, None]
        Dv = vf - v0
        c1 = (v0 ** 2 + v0 * vf + vf ** 2) / 3.0 / rn[:, None]                  # mean v_h^2 / r
        c2 = (v0 ** 2 / 2.0 + v0 * Dv / 3.0 + Dv ** 2 / 12.0) / rn[:, None]     # its (1 - t/T)-weighted integral / T^2
        G1 = g[:, None, :] * T
        G1[..., 2] += c1 * Ts[None, :]
        G2 = 0.5 * g[:, None, :] * T ** 2
        G2[..., 2] += c2 * Ts[None, :] ** 2
        dr = r_f[:, None, :] - r[:, None, :] - v[:, None, :] * T - G2
        dv = v_f[:, None, :] - v[:, None, :] - G1
        a0 = 6.0 * dr / T ** 2 - 2.0 * dv / T
        aT = -6.0 * dr / T ** 2 + 4.0 * dv / T
        n0, nT = np.linalg.norm(a0, axis=2), np.linalg.norm(aT, axis=2)
        hi, lo = margin * amax[:, None], min_margin * amin[:, None]
        viol = (np.maximum(n0 - hi, 0) + np.maximum(nT - hi, 0) + np.maximum(lo - n0, 0) + np.maximum(lo - nT, 0))
        # Not below the high gate's height halfway (gravity of the first half).
        tm = 0.5 * Ts[None, :]
        vm = 0.5 * (v0 + vf)
        gz = g[:, 2:3] + (v0 ** 2 + v0 * vm + vm ** 2) / 3.0 / rn[:, None]
        z_mid = (r[:, 2:3] + v[:, 2:3] * tm + 0.5 * a0[..., 2] * tm ** 2
                 + (aT[..., 2] - a0[..., 2]) / Ts[None, :] * tm ** 3 / 6.0 + 0.5 * gz * tm ** 2)
        viol = viol + 0.05 * np.maximum(r_f[:, 2:3] - z_mid - 1.0, 0.0)
        feasible = viol <= 1e-9
        first = np.where(feasible.any(1), feasible.argmax(1), viol.argmin(1))
        return Ts[first], a0[np.arange(N), first]

    def __call__(self) -> Command:
        sim, p = self.sim, self.p
        N = sim.N
        d = sim.diag
        cmd = Command.zeros(N)
        self.t_phase += sim.dt
        pe, ve, Renu = sim.local_state()
        Menu = sim.world.enu_matrix_inertial(sim.t)
        up_i = Menu[:, 2]
        xb = quat_rotate(sim.q, np.tile([1.0, 0, 0], (N, 1)))
        g_enu = self.g.gravity_enu()
        amin, amax = self.g.thrust_bounds(p.group)
        # The CoM's height over the feet only: the targets carry their ground's own
        # height (terrain and the sphere's fall, below), and touchdown_height adds the
        # terrain under the vehicle for a target on the datum. Counted twice, a Mars
        # lander over ground 46 m below the datum aimed 46 m under it and struck at
        # 12 m/s; over ground 14 m above, it stopped 14 m early and landed.
        terr = sim.world.site.terrain if sim.world.site is not None else None
        h_td = self.g.touchdown_height()
        if terr is not None and not terr.flat:
            h_td = h_td - terr.height(pe[:, 0], pe[:, 1], sim.tile)[0]
        a_thr = np.zeros((N, 3))
        a_thr[:, 2] = -g_enu[:, 2]
        thr = np.zeros(N)
        ph = self.phase

        m = ph == self.BRAKE
        back = None
        curv = np.zeros(N, dtype=bool)
        if m.any():
            r_f = self.target + np.asarray(p.high_gate)
            v_f = np.broadcast_to(np.asarray(p.high_gate_vel, float), (N, 3))
            if p.curved_brake:
                pb, vb, gb, vh, rn, back = self._curvilinear(pe, ve, g_enu)
                T, a = self._brake_tgo(pb, vb, r_f, v_f, gb, vh, rn, amin, amax)
            else:
                pb, vb = pe, ve
                T, _ = select_tgo(pb, vb, r_f, v_f, g_enu, amin, amax, T_lo=5.0, T_hi=1200.0, K=128, margin=0.9,
                                  min_margin=1.02)
                a0, _ = eguidance(pb, vb, r_f, v_f, T)
                a = a0 - g_enu
            a_thr[m] = a[m]
            near = np.linalg.norm(pb - r_f, axis=1) < 150.0
            curv = m.copy() if back is not None else curv
            self._goto(m & ((T < 3.0) | near), self.APPROACH)
        m = self.phase == self.APPROACH
        if m.any():
            new = m & ~self.retargeted
            if new.any() and p.hazard_avoidance and sim.world.site is not None:
                for i in np.nonzero(new)[0]:
                    self.target[i] = select_safe_site(terr, int(sim.tile[i]), self.target[i, :2], p.divert_radius,
                                                      p.lander_footprint, p.max_slope_deg, p.max_roughness)
            if new.any() and sim.world.site is not None:
                # The target's ground in the site's tangent plane: its terrain on the
                # site's sphere (kilometres out the sphere falls away from the plane).
                Rs = float(np.linalg.norm(sim.world.site_F))
                hz = terr.height(self.target[:, 0], self.target[:, 1], sim.tile)[0] if terr is not None else np.zeros(N)
                zg = np.sqrt(np.maximum((Rs + hz) ** 2 - self.target[:, 0] ** 2 - self.target[:, 1] ** 2, 0.0)) - Rs
                self.target[new, 2] = zg[new]
            self.retargeted |= new
            r_f = self.target.copy()
            r_f[:, 2] += h_td + p.low_gate_height
            v_f = np.zeros((N, 3))
            v_f[:, 2] = -p.low_gate_speed
            T, _ = select_tgo(pe, ve, r_f, v_f, g_enu, amin, amax, T_lo=2.0, T_hi=300.0, K=96, margin=0.8,
                              min_margin=1.02)
            a0, _ = eguidance(pe, ve, r_f, v_f, T)
            a_thr[m] = (a0 - g_enu)[m]
            h_rel = pe[:, 2] - self.target[:, 2] - h_td
            self._goto(m & ((T < 2.0) | (h_rel < p.low_gate_height + 2.0)), self.TERMINAL)
        m = self.phase == self.TERMINAL
        if m.any():
            h_rel = pe[:, 2] - self.target[:, 2] - h_td
            a_t = self.g.terminal_command(pe, ve, self.target, h_td, h_rel, p.group)
            a_thr[m] = a_t[m]
            c = d["contact"]
            touch = (c["pen"] > 0).any(1)
            self._goto(m & touch, self.DONE)
        # Tilt limit (braking can lean far; near the ground it cannot).
        hz = np.maximum(a_thr[:, 2], 1e-3)
        hn = np.linalg.norm(a_thr[:, :2], axis=1)
        tilt_lim = np.where(self.phase == self.BRAKE, p.max_tilt_deg, p.approach_tilt_deg)
        lim = hz * np.tan(np.radians(tilt_lim))
        # (Braking at orbital speed in the spherical frame may thrust a little below
        # the horizon: little gravity is left to lean against.)
        lim = np.where(curv, np.inf, lim)
        a_thr[:, :2] *= np.minimum(1.0, lim / np.maximum(hn, 1e-9))[:, None]
        if curv.any():
            a_thr[curv] = back(a_thr)[curv]
        a_i = np.einsum("ni,nij->nj", a_thr, Menu)
        d_des = unit(a_i)
        thr = self._throttle(a_i, xb, amin, amax)
        h_rel = pe[:, 2] - self.target[:, 2] - h_td
        cmd.deploy_legs = h_rel < p.leg_deploy_height
        done = self.phase == self.DONE
        thr[done] = 0.0
        d_des[done] = up_i[done]
        self.last_d_des = d_des.copy()
        gim, fins, rcs = self.att(sim, d_des)
        gim[done] = 0.0
        rcs[done] = 0.0
        cmd.throttle[:, p.group] = thr
        cmd.gimbal, cmd.fins, cmd.rcs = gim, fins, rcs
        return cmd
