# SPDX-License-Identifier: BSD-3-Clause
"""Attitude control and actuator allocation (the rocket's joint-level controller).

``AttitudeController`` points the body +x axis (thrust axis) along a desired
inertial direction, optionally holds roll, and turns the required body torque
into normalised gimbal, aerosurface and RCS commands. Allocation is by
priority with saturation: gimbal first (if engines fire), then aerosurfaces
(if the dynamic pressure gives them authority), then RCS for what is left.
Effectiveness matrices are computed analytically from the current state, so
the same controller works nose-first, tail-first, in air and in vacuum.
"""
from __future__ import annotations

import numpy as np

from ..mathx import cross, quat_rotate, quat_rotate_inv, unit
from ..vehicle import aero


def _damped_pinv(B: np.ndarray, eps: float) -> np.ndarray:
    """B^T (B B^T + eps^2 I)^-1 for a batch of 3x3 matrices."""
    BBt = np.einsum("nij,nkj->nik", B, B)
    scale = np.maximum(np.einsum("nii->n", BBt) / 3.0, 1e-12)
    reg = (eps ** 2) * scale[:, None, None] * np.eye(3)
    return np.einsum("nji,njk->nik", B, np.linalg.inv(BBt + reg))


def effectiveness(sim, flap_normal: bool = False) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Torque per unit normalised command for gimbal (N,3,3), fins (N,3,3),
    and RCS axis capability (N,3)."""
    vm, d = sim.vm, sim.diag
    N = sim.N
    cm = d["cm"]
    e = vm.engines
    F = np.maximum(sim.throttle * e.thrust_vac - d["p_amb"][:, None] * e.exit_area, 0.0)
    F = F * (sim.throttle > 0) * e.gimbaled * vm.eng_active[sim.cfg]
    g = F * e.gimbal_max                                             # (N,E)
    r = e.pos[None] - cm[:, None, :]                                  # (N,E,3)
    ey = np.array([0.0, 1.0, 0.0])
    ez = np.array([0.0, 0.0, 1.0])
    Bg = np.zeros((N, 3, 3))
    Bg[:, :, 0] = (g[..., None] * cross(r, ey)).sum(1)
    Bg[:, :, 1] = (g[..., None] * cross(r, ez)).sum(1)
    Bg[:, :, 2] = (g[..., None] * cross(r, np.broadcast_to(e.roll_dir, r.shape))).sum(1)
    Bf = np.zeros((N, 3, 3))
    if vm.fins.count and sim.world.body is not None and sim.world.body.has_atmosphere:
        f = vm.fins
        rf = f.pos[None] - cm[:, None, :]
        u = d["airspeed_body"]
        uf = u[:, None, :] + cross(sim.w[:, None, :], rf)
        un = np.maximum(np.linalg.norm(uf, axis=2), 1e-6)
        qf = 0.5 * d["rho"][:, None] * un * un
        mach = un / np.maximum(d["sound"][:, None], 1e-6)
        mfac = np.stack([np.interp(mach[:, j], f.mach_tab, f.mach_fac[j]) for j in range(f.count)], 1)
        is_flap = f.kind == aero.FIN_KIND["flap"]
        # dF/d(delta) for plates: q S cna (w_x/|w|) e_norm with w = -u.
        sens = qf * f.area * f.cna * mfac * (-uf[..., 0] / un)
        dF = sens[..., None] * f.e_norm[None]
        # Flaps: more opening -> more drag along the flow (flap_normal False), or the
        # plate's own force grown with its opening, as the aerodynamics have it: normal
        # force along the plate's normal plus drag along the flow. (Along the flow alone
        # the flaps can give no torque about the flow's axis, and a banked lifting entry
        # left all of that to the reaction control.)
        wh = -uf / un[..., None]
        k_open = qf * f.area * 0.8 * 0.5 / np.maximum(f.dmax, 1e-9)
        if flap_normal:
            s_af = np.einsum("nfi,fi->nf", wh, f.e_norm)
            c_af = np.sqrt(np.maximum(1.0 - s_af * s_af, 0.0))
            cn = f.cna * mfac * s_af * c_af + 1.2 * s_af * np.abs(s_af)
            dF_flap = k_open[..., None] * (cn[..., None] * f.e_norm[None] + f.cd0[None, :, None] * wh)
        else:
            dF_flap = (k_open * 1.2)[..., None] * wh
        dF = np.where(is_flap[None, :, None], dF_flap, dF)
        t = cross(rf, dF) * vm.fin_attached[sim.cfg][..., None] * f.movable[None, :, None]  # per radian
        mix = vm.fin_mix[sim.cfg] * f.dmax[None, :, None]                # rad per unit command
        Bf = np.einsum("nfi,nfk->nik", t, mix)
    Br = np.zeros((N, 3))
    el = vm.rcs_el[sim.cfg]
    has = (el >= 0) & (sim.rcs_prop[np.arange(N), np.maximum(el, 0)] > 0)
    elc = np.maximum(el, 0)
    st = vm.rcs_st[elc]
    valid = ~np.isnan(st)
    x = np.abs(np.where(valid, st - cm[:, 0:1], 0.0))
    Fth = vm.rcs_F[elc]
    Br[:, 0] = 4 * Fth * vm.rcs_R[elc] * valid.sum(1)
    Br[:, 1] = 2 * Fth * x.sum(1)
    Br[:, 2] = 2 * Fth * x.sum(1)
    Br *= has[:, None]
    return Bg, Bf, Br


class AttitudeController:
    """Body-x pointing with roll hold.

    Parameters are bandwidths: ``k_att`` [1/s] maps attitude error to a rate
    set point (saturated at ``max_rate``), ``k_rate`` [1/s] maps rate error to
    angular acceleration.
    """

    def __init__(self, k_att: float = 1.2, k_rate: float = 3.0, max_rate: float = 0.25,
                 use_gimbal: bool = True, use_fins: bool = True, use_rcs: bool = True,
                 fin_min_q: float = 500.0, rcs_deadband: float = 0.0, single_engine_roll: bool = True,
                 alpha_brake: float | None = None, rates_from: "AttitudeController | None" = None,
                 roll_gains: tuple | None = None, fin_damping: float = 0.1, flap_normal: bool = False):
        self.k_att = k_att
        self.k_rate = k_rate
        self.max_rate = max_rate
        self.use_gimbal = use_gimbal
        self.use_fins = use_fins
        self.use_rcs = use_rcs
        self.fin_min_q = fin_min_q
        self.rcs_deadband = rcs_deadband
        # False: with at most one gimbaled engine lit, the gimbal takes no roll demand
        # (an engine off the axis rolls the vehicle only by tilting sideways, which also
        # pitches it and pushes it; fins and RCS roll it instead).
        self.single_engine_roll = single_engine_roll
        # Braking curve [rad/s^2]: the rate set point never exceeds sqrt(2 alpha_brake
        # angle), so a slew whose torque is short (a flip on one engine at minimum
        # thrust) can always stop on the target instead of swinging past it (None: off).
        self.alpha_brake = alpha_brake
        self._wf = None          # bending-filter state (two first-order sections)
        self._t_last = None
        # Another controller whose filtered rates this one uses: flight software filters the
        # gyros once. (Each controller of a batch with its own filter, run only on the steps
        # some environment used it, made one environment's rates depend on when the others
        # entered that phase.)
        self.rates_from = rates_from
        # (k_att, k_rate) of the roll channel alone (None: k_att, k_rate): a banked lifting
        # entry needs a stiff pointing loop to hold its angle of attack but a slow roll loop,
        # or the flaps at their rate limit and the reaction control cycle in roll.
        self.roll_gains = roll_gains
        # Damping of the fins' pseudo-inverse, relative to the mean effectiveness: where one
        # channel (a belly-first ship's pitch) dwarfs another (its roll), the default leaves
        # the weak one to the reaction control.
        self.fin_damping = fin_damping
        self.flap_normal = flap_normal      # the flaps' effectiveness from their plate force (see effectiveness)

    def measured_rates(self, sim) -> np.ndarray:
        """Body rates from the gyros through a bending filter. The gyros also
        feel the slope rate of the bent airframe at their station; flight
        software low-passes them below the first bending frequency (scheduled
        on its predicted value) so the attitude loop does not drive the
        structure. Second order, cutoff half the bending frequency."""
        if self.rates_from is not None:
            return self.rates_from.measured_rates(sim)
        w_m = sim.diag.get("imu_w", sim.w)
        f_b = sim.diag.get("bending_freq")
        if f_b is None or not np.any(f_b > 0):
            return w_m
        N = sim.N
        if self._wf is not None and self._wf[0].shape[0] == N and np.array_equal(sim.t, self._t_last):
            return self._wf[1]                                   # already filtered at this time
        if self._wf is None or self._wf[0].shape[0] != N:
            self._wf = [w_m.copy(), w_m.copy()]
            self._t_last = sim.t.copy()
            return w_m
        dt = sim.t - self._t_last
        self._t_last = sim.t.copy()
        fresh = (dt <= 0.0) | (dt > 5.0)                         # new episode: restart the filter
        fc = np.clip(0.5 * f_b, 0.8, 5.0)
        a = (1.0 - np.exp(-2.0 * np.pi * fc * np.clip(dt, 0.0, 5.0)))[:, None]
        self._wf[0] = np.where(fresh[:, None], w_m, self._wf[0] + a * (w_m - self._wf[0]))
        self._wf[1] = np.where(fresh[:, None], w_m, self._wf[1] + a * (self._wf[0] - self._wf[1]))
        return self._wf[1]

    def torque_demand(self, sim, d_des: np.ndarray, roll_ref: np.ndarray | None = None,
                      w_ff: np.ndarray | None = None) -> np.ndarray:
        I = sim.diag["inertia"]
        q, w = sim.q, self.measured_rates(sim)
        d_b = quat_rotate_inv(q, unit(d_des))                              # desired axis in body
        x = np.array([1.0, 0.0, 0.0])
        axis = cross(np.broadcast_to(x, d_b.shape), d_b)
        s = np.linalg.norm(axis, axis=1)
        c = d_b[:, 0]
        ang = np.arctan2(s, c)
        axis_u = np.where((s > 1e-9)[:, None], axis / np.maximum(s, 1e-12)[:, None], 0.0)
        # Antiparallel: rotate about body z.
        axis_u = np.where(((s <= 1e-9) & (c < 0))[:, None], np.array([0.0, 0.0, 1.0]), axis_u)
        w_des = self.k_att * ang[:, None] * axis_u
        if self.alpha_brake is not None:
            cap = np.sqrt(2.0 * self.alpha_brake * ang)
            w_des = w_des * np.minimum(1.0, cap / np.maximum(self.k_att * ang, 1e-12))[:, None]
        if roll_ref is not None:
            r_b = quat_rotate_inv(q, roll_ref)
            # roll error: angle of the reference's projection in the body y-z plane from +y.
            roll_err = np.arctan2(r_b[:, 2], r_b[:, 1])
            w_des[:, 0] = (self.k_att if self.roll_gains is None else self.roll_gains[0]) * roll_err
        nrm = np.linalg.norm(w_des, axis=1)
        w_des *= np.minimum(1.0, self.max_rate / np.maximum(nrm, 1e-12))[:, None]
        if w_ff is not None:
            w_des = w_des + w_ff
        alpha = self.k_rate * (w_des - w)
        if self.roll_gains is not None:
            alpha[:, 0] = self.roll_gains[1] * (w_des[:, 0] - w[:, 0])
        Iw = np.einsum("nij,nj->ni", I, w)
        return np.einsum("nij,nj->ni", I, alpha) + cross(w, Iw)

    def allocate(self, sim, tau: np.ndarray):
        N = sim.N
        Bg, Bf, Br = effectiveness(sim, self.flap_normal)
        gim = np.zeros((N, 3))
        fins = np.zeros((N, 3))
        rcs = np.zeros((N, 6))
        rem = tau.copy()
        if self.use_gimbal:
            ok = np.abs(Bg).sum((1, 2)) > 1e-6
            if ok.any():
                want, Bu = rem, Bg
                if not self.single_engine_roll:
                    # (Its "roll" channel tilts the same engine: a column that mixes the other
                    # two, through which the pseudo-inverse spread the pitch and yaw demand, the
                    # clip then pinned all three and the engine stayed tilted one way.)
                    e = sim.vm.engines
                    single = ((sim.throttle > 0) & e.gimbaled & sim.vm.eng_active[sim.cfg]).sum(1) <= 1
                    want = rem.copy()
                    want[:, 0] = np.where(single, 0.0, want[:, 0])
                    Bu = Bg.copy()
                    Bu[single, :, 2] = 0.0
                u = np.einsum("nij,nj->ni", _damped_pinv(Bu[ok], 0.05), want[ok])
                u = np.clip(u, -1.0, 1.0)
                gim[ok] = u
                rem[ok] -= np.einsum("nij,nj->ni", Bg[ok], u)
        if self.use_fins and sim.vm.fins.count:
            ok = (sim.diag["q"] > self.fin_min_q) & (np.abs(Bf).sum((1, 2)) > 1e-6)
            if ok.any():
                u = np.einsum("nij,nj->ni", _damped_pinv(Bf[ok], self.fin_damping), rem[ok])
                u = np.clip(u, -1.0, 1.0)
                fins[ok] = u
                rem[ok] -= np.einsum("nij,nj->ni", Bf[ok], u)
        if self.use_rcs:
            u = np.where(Br > 1e-9, rem / np.maximum(Br, 1e-9), 0.0)
            if self.rcs_deadband > 0:
                u = np.where(np.abs(u) < self.rcs_deadband, 0.0, u)
            rcs[:, :3] = np.clip(u, -1.0, 1.0)
        return gim, fins, rcs

    def __call__(self, sim, d_des, roll_ref=None, w_ff=None):
        tau = self.torque_demand(sim, d_des, roll_ref, w_ff)
        return self.allocate(sim, tau)


def pointing_error(sim, d_des: np.ndarray) -> np.ndarray:
    """Angle between body +x and the desired inertial direction [rad]."""
    x = quat_rotate(sim.q, np.broadcast_to([1.0, 0.0, 0.0], (sim.N, 3)))
    return np.arccos(np.clip(np.einsum("ni,ni->n", x, unit(d_des)), -1.0, 1.0))
