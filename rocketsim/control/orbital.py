# SPDX-License-Identifier: BSD-3-Clause
"""Orbital manoeuvre execution and planning helpers.

``BurnExecutor`` flies a commanded delta-v with the 6-DOF vehicle: RCS turns
the thrust axis onto the burn direction, the engine fires, the direction keeps
tracking the remaining delta-v (closed loop on the sensed specific force) and
the engine is throttled down and cut when it is achieved. Batched: every
environment carries its own burn.

``hohmann_plan`` / ``phasing_plan`` produce the impulsive plans of the
deployment baseline.
"""
from __future__ import annotations

import numpy as np

from ..mathx import quat_rotate, unit
from ..orbits import kepler
from ..orbits.lambert import lambert
from ..sim.simulator import Command
from .attitude import AttitudeController, pointing_error


def v_for_asymptote(r: np.ndarray, V: np.ndarray, mu: float) -> np.ndarray:
    """Velocity at r on the hyperbola that leaves along the excess velocity V.
    In the plane of r and V, with theta the angle from r to the asymptote and
    s = sqrt(e^2 - 1), the orbit equation r (1 + e cos(nu_inf - theta)) = p,
    p = mu s^2 / v_inf^2 is a quadratic in s:
    (mu / v_inf^2) s^2 - r sin(theta) s - r (1 - cos(theta)) = 0."""
    vinf = np.linalg.norm(V, axis=-1)
    S = V / vinf[..., None]
    rn = np.linalg.norm(r, axis=-1)
    u = r / rn[..., None]
    c = np.einsum("...i,...i->...", u, S)
    t = unit(S - c[..., None] * u)
    sn = np.einsum("...i,...i->...", t, S)
    k = mu / vinf ** 2
    s = (rn * sn + np.sqrt((rn * sn) ** 2 + 4.0 * k * rn * (1.0 - c))) / (2.0 * k)
    w = np.sqrt(mu / (k * s * s))                                       # sqrt(mu / p)
    return (w * (s * c + sn))[..., None] * u + (w * (1.0 - c + s * sn))[..., None] * t


def v_on_conic(r: np.ndarray, h: np.ndarray, e: np.ndarray, mu: float) -> np.ndarray:
    """Velocity at r on the conic of angular momentum h and eccentricity vector e:
    from e = v x h / mu - r/|r|, v = (mu / h^2) h x (e + r/|r|) (r taken in the
    conic's plane). Regular everywhere, unlike Lambert's problem near 180 deg."""
    u = r / np.linalg.norm(r, axis=-1, keepdims=True)
    h2 = np.einsum("...i,...i->...", h, h)
    return (mu / h2)[..., None] * np.cross(h, e + u)


def v_for_apse(r: np.ndarray, h: np.ndarray, e: np.ndarray, mu: float) -> np.ndarray:
    """Velocity at r for the orbit with the energy, plane and apse line of the
    conic (h, e), wherever r lies: the plane turned about r to hold it, nu the
    angle from the apse line to r, and e from the orbit equation and the energy,
    mu e^2 - 2 eps r cos(nu) e - (mu + 2 eps r) = 0. (Driving onto the conic itself,
    a burn that ends 20-30 km off it keeps the conic's direction but not its
    size: 20 % of a trans-lunar apogee.)"""
    rn = np.linalg.norm(r, axis=-1)
    u = r / rn[..., None]
    h2 = np.einsum("...i,...i->...", h, h)
    en = np.linalg.norm(e, axis=-1)
    eps = -mu * mu * (1.0 - en * en) / (2.0 * h2)
    nh = h / np.sqrt(h2)[..., None]
    n = unit(nh - np.einsum("...i,...i->...", nh, u)[..., None] * u)
    P = unit(e - np.einsum("...i,...i->...", e, n)[..., None] * n)
    cnu = np.einsum("...i,...i->...", P, u)
    snu = np.einsum("...i,...i->...", np.cross(P, u), n)
    ecc = (2 * eps * rn * cnu + np.sqrt(np.maximum((2 * eps * rn * cnu) ** 2 + 4 * mu * (mu + 2 * eps * rn), 0.0))) / (2 * mu)
    hh = np.sqrt(mu * rn * (1.0 + ecc * cnu))
    return ((mu / hh) * ecc * snu)[..., None] * u + (hh / rn)[..., None] * np.cross(n, u)


def asymptote(r: np.ndarray, v: np.ndarray, mu: float) -> np.ndarray:
    """Excess velocity vector (outgoing asymptote) of a hyperbolic state."""
    rn = np.linalg.norm(r, axis=-1)
    h = np.cross(r, v)
    ev = np.cross(v, h) / mu - r / rn[..., None]
    e = np.linalg.norm(ev, axis=-1)
    P, Q = unit(ev), unit(np.cross(h, ev))
    vinf = np.sqrt(np.maximum(np.einsum("...i,...i->...", v, v) - 2 * mu / rn, 0.0))
    S = (-P + np.sqrt(np.maximum(e * e - 1.0, 0.0))[..., None] * Q) / e[..., None]
    return vinf[..., None] * S


def rtn_basis(r: np.ndarray, v: np.ndarray):
    """Radial, along-track (transverse) and orbit-normal unit vectors."""
    R = unit(r)
    Nn = unit(np.cross(r, v))
    T = np.cross(Nn, R)
    return R, T, Nn


class BurnExecutor:
    def __init__(self, sim, group: int = 0, align_tol_deg: float = 3.0, max_align_time: float = 300.0,
                 rcs_dv_max: float = 2.0):
        self.sim = sim
        self.group = group
        self.align_tol = np.radians(align_tol_deg)
        self.max_align = max_align_time
        self.rcs_dv_max = rcs_dv_max   # burns below this are flown on RCS (axial translation)
        self.att = AttitudeController(k_att=0.6, k_rate=1.5, max_rate=0.08, use_fins=False)
        N = sim.N
        self.dv_rem = np.zeros((N, 3))
        self.active = np.zeros(N, dtype=bool)
        self.firing = np.zeros(N, dtype=bool)
        self.t_align = np.zeros(N)
        self.dv_done = np.zeros(N)

    def start(self, mask: np.ndarray, dv_inertial: np.ndarray, t_fire: np.ndarray | None = None,
              rtn: bool = False, energy: np.ndarray | None = None, mu: float | None = None,
              dv_rtn: np.ndarray | None = None, aim: tuple | None = None):
        """Arm burns of dv_inertial for the environments in mask. t_fire: earliest
        ignition time (the engine waits, pointed, until then: a finite burn
        centred on its impulsive point). rtn: hold the remaining delta-v fixed in
        the radial / along-track / normal frame of the orbit, which turns with the
        vehicle during a long burn (an inertially fixed direction drifts off the
        impulsive manoeuvre: ~2 % of a trans-lunar injection). energy (with mu):
        cut off when the orbit's specific energy reaches it instead of on the
        delta-v (a long burn climbs as it goes and gives less energy per m/s than
        the impulse: injection guidance cuts on the energy, C3; or a capture burn
        down to it). dv_rtn: the burn's RTN components at its impulsive point (with
        rtn; the frame there, not at arming time, half a long burn earlier).
        aim (r_aim (N, 3), t_aim (N,), mu): velocity-to-be-gained guidance onto the
        two-body arc through r_aim at t_aim (the impulsive solution's own arc, hours
        to days on): the burn steers along, throttles on and cuts off on
        v_req(r, t) - v (Lambert), so a long finite burn ends on the trajectory the
        impulse would have given. (Held in the orbit frame and cut on the energy, a
        trans-lunar injection still left ~70 m/s for the first correction.)
        aim ("asymptote", V (N, 3), mu): the same onto the hyperbola leaving along
        the excess velocity V (an escape: what the far target sees is the
        asymptote; an arc aimed two days out turns ~170 deg, where Lambert's plane
        is ill-defined, and left a trans-Mars injection ~45 m/s off). aim ("conic",
        h (N, 3), e (N, 3), mu): onto the conic of that angular momentum and
        eccentricity vector (v_on_conic): the impulsive solution's own conic, its
        shape and orientation, wherever along it the burn ends; ("apse", h, e, mu):
        its energy, plane and apse line from wherever the burn ends (v_for_apse)."""
        N = self.sim.N
        self.dv_rem[mask] = dv_inertial[mask]
        self.dir0 = getattr(self, "dir0", np.zeros_like(self.dv_rem))
        self.dir0[mask] = unit(dv_inertial[mask])
        self.active[mask] = np.linalg.norm(dv_inertial[mask], axis=1) > 0.05
        self.firing[mask] = False
        self.t_align[mask] = 0.0
        self.dv_done[mask] = 0.0
        self.t_fire = getattr(self, "t_fire", np.full(N, -np.inf))
        self.t_fire[mask] = -np.inf if t_fire is None else np.broadcast_to(t_fire, (N,))[mask]
        self.rtn = getattr(self, "rtn", np.zeros(N, dtype=bool))
        self.rtn[mask] = rtn
        self.dv_rtn = getattr(self, "dv_rtn", np.zeros((N, 3)))
        R, T, Nn = rtn_basis(self.sim.r, self.sim.v)
        B = np.stack([R, T, Nn], 1)                                   # rows: R, T, N
        self.dv_rtn[mask] = (np.einsum("nij,nj->ni", B, dv_inertial) if dv_rtn is None else dv_rtn)[mask]
        if rtn:
            self.dv_rem[mask] = np.einsum("nji,nj->ni", B, self.dv_rtn)[mask]
            self.dir0[mask] = unit(self.dv_rem[mask])
        self.e_tgt = getattr(self, "e_tgt", np.full(N, np.nan))
        self.e_tgt[mask] = np.nan if energy is None else np.broadcast_to(energy, (N,))[mask]
        self.mu = mu                                                  # None: the current world's body
        self.e_dir = getattr(self, "e_dir", np.ones(N))
        if energy is not None:
            self.e_dir[mask] = np.sign(np.broadcast_to(energy, (N,)) - self._energy())[mask]
        self.aim_on = getattr(self, "aim_on", np.zeros(N, dtype=bool))
        self.aim_on[mask] = aim is not None
        if aim is not None:
            self.r_aim = getattr(self, "r_aim", np.zeros((N, 3)))
            self.t_aim = getattr(self, "t_aim", np.zeros(N))
            self.aim_vinf = getattr(self, "aim_vinf", np.zeros(N, dtype=bool))
            self.aim_kind = getattr(self, "aim_kind", np.zeros(N, dtype=int))
            self.e_aim = getattr(self, "e_aim", np.zeros((N, 3)))
            if isinstance(aim[0], str) and aim[0] in ("conic", "apse"):   # (kind, h, e, mu)
                self.r_aim[mask] = aim[1][mask]
                self.e_aim[mask] = aim[2][mask]
                self.aim_vinf[mask] = False
                self.aim_kind[mask] = 2 if aim[0] == "conic" else 3
                self.mu_aim = float(aim[3])
            elif isinstance(aim[0], str):                    # ("asymptote", V, mu)
                self.r_aim[mask] = aim[1][mask]
                self.aim_vinf[mask] = True
                self.aim_kind[mask] = 1
                self.mu_aim = float(aim[2])
            else:
                self.r_aim[mask] = aim[0][mask]
                self.t_aim[mask] = np.broadcast_to(aim[1], (N,))[mask]
                self.aim_vinf[mask] = False
                self.aim_kind[mask] = 0
                self.mu_aim = float(aim[2])
            self._sync_aim()
            self.dir0[mask] = unit(self.dv_rem[mask])
        self.use_rcs = getattr(self, "use_rcs", np.zeros(len(self.active), dtype=bool))
        has_rcs = self.sim.vm.rcs_el[self.sim.cfg] >= 0
        self.use_rcs[mask] = (np.linalg.norm(dv_inertial[mask], axis=1) < self.rcs_dv_max) & has_rcs[mask]

    def _sync_aim(self):
        """Velocity still to be gained of the aimed burns: the Lambert velocity at the
        current position for the arc through the aim point, minus the velocity."""
        am = getattr(self, "aim_on", None)
        if am is None or not (am & self.active).any():
            return
        sim = self.sim
        m = am & self.active
        kind = self.aim_kind[m]
        r, ra = sim.r[m], self.r_aim[m]
        v_req, ok = np.zeros_like(r), np.ones(len(r), dtype=bool)
        lam, hyp, con = kind == 0, kind == 1, kind == 2
        if lam.any():
            v_req[lam], _, ok[lam] = lambert(r[lam], ra[lam], np.maximum(self.t_aim[m][lam] - sim.t[m][lam], 1.0),
                                             self.mu_aim)
        if hyp.any():
            v_req[hyp] = v_for_asymptote(r[hyp], ra[hyp], self.mu_aim)
        if con.any():
            v_req[con] = v_on_conic(r[con], ra[con], self.e_aim[m][con], self.mu_aim)
        aps = kind == 3
        if aps.any():
            v_req[aps] = v_for_apse(r[aps], ra[aps], self.e_aim[m][aps], self.mu_aim)
        dv = self.dv_rem[m]
        dv[ok] = (v_req - sim.v[m])[ok]
        self.dv_rem[m] = dv

    def _energy(self):
        sim = self.sim
        mu = getattr(self, "mu", None) or sim.world.body.mu
        return 0.5 * np.einsum("ni,ni->n", sim.v, sim.v) - mu / np.linalg.norm(sim.r, axis=1)

    def _sync_rtn(self):
        """Remaining delta-v of the orbit-fixed burns, in inertial axes now."""
        rt = getattr(self, "rtn", None)
        if rt is None or not rt.any():
            return
        R, T, Nn = rtn_basis(self.sim.r, self.sim.v)
        B = np.stack([R, T, Nn], 1)
        self.dv_rem[rt] = np.einsum("nji,nj->ni", B, self.dv_rtn)[rt]

    def command(self) -> Command:
        sim = self.sim
        N = sim.N
        d = sim.diag
        cmd = Command.zeros(N)
        self._sync_rtn()
        self._sync_aim()
        d_des = np.where(self.active[:, None], unit(self.dv_rem), unit(sim.v))
        err = pointing_error(sim, d_des)
        self.t_align += sim.dt * (self.active & ~self.firing)
        go = self.active & ~self.firing & ((err < self.align_tol) | (self.t_align > self.max_align))
        go &= sim.t >= getattr(self, "t_fire", np.full(N, -np.inf))
        self.firing |= go
        # Throttle down for the last metres per second.
        e = sim.vm.engines
        act = sim.vm.eng_active[sim.cfg] & e.groups[None, :, self.group]
        F = (e.thrust_vac * act).sum(1)
        a_full = F / d["mass"]
        dvn = np.linalg.norm(self.dv_rem, axis=1)
        e_t = getattr(self, "e_tgt", np.full(N, np.nan))
        if np.isfinite(e_t).any():
            # (An energy cut-off throttles down on the energy still to gain.)
            dvn = np.where(np.isfinite(e_t), np.maximum((e_t - self._energy()) * self.e_dir, 0.0) / np.maximum(np.linalg.norm(sim.v, axis=1), 1.0), dvn)
        thr = np.clip(dvn / np.maximum(a_full * 1.0, 1e-6), 0.02, 1.0)
        use_rcs = getattr(self, "use_rcs", np.zeros(N, dtype=bool))
        cmd.throttle[:, self.group] = np.where(self.firing & ~use_rcs, thr, 0.0)
        gim, fins, rcs = self.att(sim, d_des)
        rcs[:, 5] = np.where(self.firing & use_rcs, 1.0, 0.0)
        cmd.gimbal, cmd.rcs = gim, rcs
        return cmd

    def update(self):
        """After a sim step: integrate the sensed delta-v and close finished burns."""
        sim = self.sim
        d = sim.diag
        f_body = d["specific_force_body"]
        f_i = quat_rotate(sim.q, f_body)
        dv = f_i * sim.dt * self.firing[:, None]
        self.dv_rem -= dv
        rt = getattr(self, "rtn", None)
        if rt is not None and rt.any():
            R, T, Nn = rtn_basis(sim.r, sim.v)
            self.dv_rtn -= np.einsum("nij,nj->ni", np.stack([R, T, Nn], 1), dv) * rt[:, None]
            self._sync_rtn()
        self._sync_aim()
        self.dv_done += np.linalg.norm(dv, axis=1)
        # Cut early by the impulse the engine still delivers while spooling down.
        e = sim.vm.engines
        a_now = d["thrust"] / d["mass"]
        # (The spool-down of the engines that burn: the slowest engine of the whole
        # vehicle, a first stage long gone, cut injections ~10 m/s short.)
        act = sim.vm.eng_active[sim.cfg] & e.groups[None, :, self.group]
        tau = np.where(act, e.tau[None, :], 0.0).max(1, initial=0.0)
        tail = np.where(getattr(self, "use_rcs", False), 0.0, a_now * tau)
        rem = np.linalg.norm(self.dv_rem, axis=1)
        overshoot = np.einsum("ni,ni->n", self.dv_rem, self.dir0) < 0
        am = getattr(self, "aim_on", None)
        if am is not None and am.any():
            # (An aimed burn's v_g turns with the arc: past it once it lies behind the thrust axis.)
            xb = quat_rotate(sim.q, np.tile([1.0, 0.0, 0.0], (sim.N, 1)))
            overshoot = np.where(am, np.einsum("ni,ni->n", self.dv_rem, xb) < 0, overshoot)
        dry = sim.prop[np.arange(sim.N), sim.vm.bottom[sim.cfg]] <= 0
        rcs_dry = sim.rcs_prop[np.arange(sim.N), np.maximum(sim.vm.rcs_el[sim.cfg], 0)] <= 0
        dry = np.where(getattr(self, "use_rcs", False), rcs_dry, dry)
        e_t = getattr(self, "e_tgt", np.full(sim.N, np.nan))
        by_e = np.isfinite(e_t)
        e_dir = getattr(self, "e_dir", np.ones(sim.N))
        cut = np.where(by_e, (self._energy() + e_dir * np.linalg.norm(sim.v, axis=1) * tail - e_t) * e_dir >= 0.0,
                       (rem < np.maximum(0.02, tail)) | overshoot)
        done = self.firing & (cut | dry)
        self.active &= ~done
        self.firing &= ~done
        return done


def hohmann_plan(mu: float, r1: float, r2: float):
    """Two prograde impulses (m/s) and the transfer time."""
    at = 0.5 * (r1 + r2)
    dv1 = np.sqrt(mu * (2 / r1 - 1 / at)) - np.sqrt(mu / r1)
    dv2 = np.sqrt(mu / r2) - np.sqrt(mu * (2 / r2 - 1 / at))
    return dv1, dv2, np.pi * np.sqrt(at ** 3 / mu)


def phasing_plan(mu: float, r: float, dphase: float, min_perigee: float, max_revs: int = 30):
    """Fewest-revolution phasing orbit (perigee >= min_perigee) that moves a
    vehicle ``dphase`` rad ahead along its circular orbit. Returns
    (retrograde dv [m/s, negative], revs, phasing period)."""
    T = 2 * np.pi * np.sqrt(r ** 3 / mu)
    for revs in range(1, max_revs + 1):
        Tp = T * (1.0 - dphase / (2 * np.pi * revs))
        ap = (mu * (Tp / (2 * np.pi)) ** 2) ** (1 / 3)
        rp = 2 * ap - r
        if rp >= min_perigee:
            dv = np.sqrt(mu * (2 / r - 1 / ap)) - np.sqrt(mu / r)
            return float(dv), revs, float(Tp)
    raise ValueError("no phasing orbit with an acceptable perigee")


def circularize_dv(r: np.ndarray, v: np.ndarray, mu: float) -> np.ndarray:
    """Impulse that makes the orbit circular at the current radius (in-plane)."""
    R, T, Nn = rtn_basis(r, v)
    vc = np.sqrt(mu / np.linalg.norm(r, axis=-1))
    return vc[..., None] * T - v


def propagate_states(r, v, dt, mu):
    return kepler.propagate(r, v, dt, mu)
