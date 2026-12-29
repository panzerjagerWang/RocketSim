# SPDX-License-Identifier: BSD-3-Clause
"""Unpowered flight between the burns of a mission: point masses of the Solar
System (ephemerides of ``celestial.ephemeris``) plus the J2 of the body the
state is centred on, integrated with fourth-order Runge-Kutta at a step set by
the nearest body (a fraction of the local orbital time scale), every
environment at its own time.

States are kept relative to a centre body (an index into ``NBody.names``) in the
J2000 ecliptic frame; the equations are those of the accelerating, non-rotating
frame on that body (the indirect term), so re-centring is a change of
coordinates, not of dynamics. The centre follows the spheres of influence.

The Standish elements of ``earth`` are those of the Earth-Moon barycentre: the
Earth and the Moon are placed about it in proportion to their masses.
"""
from __future__ import annotations

import numpy as np

from ..celestial import ephemeris
from ..celestial.orientation import to_ecliptic


class NBody:
    def __init__(self, names=("sun", "venus", "earth", "moon", "mars", "jupiter", "saturn")):
        self.sys = ephemeris.solar_system()
        self.names = list(names)
        self.bodies = [self.sys.body(n) for n in self.names]
        self.mu = np.array([b.mu for b in self.bodies])
        self.R = np.array([b.radius for b in self.bodies])
        self.idx = {n: i for i, n in enumerate(self.names)}
        mu_e, mu_m = self.sys.body("earth").mu, self.sys.body("moon").mu
        self.f_moon = mu_m / (mu_e + mu_m)
        # Spheres of influence (Laplace), about the parent: the Moon's about the Earth.
        self.soi = np.array([np.inf if n == "sun" else self.sys.soi(n) for n in self.names])
        self.C = [to_ecliptic(n) if n in ("earth", "moon", "mars", "venus") else None for n in self.names]
        self.j2 = np.array([b.j2 if n in ("earth", "moon", "mars") else 0.0 for n, b in zip(self.names, self.bodies)])

    def positions(self, t):
        """Heliocentric positions and velocities of every body, (N, K, 3) each."""
        t = np.atleast_1d(np.asarray(t, float))
        P = np.zeros(t.shape + (len(self.names), 3))
        V = np.zeros_like(P)
        for k, n in enumerate(self.names):
            if n == "sun" or n == "moon":
                continue
            P[:, k], V[:, k] = self.sys.state(n, t) if n != "earth" else self.sys.members["earth"].orbit.state(t, self.sys.central.mu)
        if "earth" in self.idx:
            ke = self.idx["earth"]
            rm, vm = self.sys.members["moon"].orbit.state(t, self.sys.body("earth").mu)
            bar_r, bar_v = P[:, ke].copy(), V[:, ke].copy()
            P[:, ke], V[:, ke] = bar_r - self.f_moon * rm, bar_v - self.f_moon * vm
            if "moon" in self.idx:
                km = self.idx["moon"]
                P[:, km], V[:, km] = bar_r + (1 - self.f_moon) * rm, bar_v + (1 - self.f_moon) * vm
        return P, V

    def accel(self, r, t, c):
        """Acceleration of states r (N, 3) relative to centre bodies c (N,) at times t."""
        P, _ = self.positions(t)
        N = r.shape[0]
        i = np.arange(N)
        Pc = P[i, c]
        D = (P - Pc[:, None, :]) - r[:, None, :]                  # body minus state
        d = np.linalg.norm(D, axis=2)
        a = np.einsum("k,nk,nkj->nj", self.mu, 1.0 / np.maximum(d, 1.0) ** 3, D)
        Dc = P - Pc[:, None, :]                                   # bodies about the centre
        dc = np.linalg.norm(Dc, axis=2)
        own = np.arange(len(self.names))[None, :] == c[:, None]
        a -= np.einsum("k,nk,nkj->nj", self.mu, np.where(own, 0.0, 1.0 / np.maximum(dc, 1.0) ** 3), Dc)
        # J2 of the centre body (its pole from the IAU orientation).
        for k, Ck in enumerate(self.C):
            m = (c == k) & (self.j2[k] > 0)
            if Ck is None or not m.any():
                continue
            rb = r[m] @ Ck                                        # into body axes (C orthonormal)
            rn = np.linalg.norm(rb, axis=1, keepdims=True)
            z = rb[:, 2:3]
            f = 1.5 * self.j2[k] * self.mu[k] * self.R[k] ** 2 / rn ** 5
            ab = f * rb * (5 * z * z / rn ** 2 - 1.0)
            ab[:, 2:3] -= 2.0 * f * z
            a[m] += ab @ Ck.T
        return a

    def recentre(self, r, v, t, c):
        """Move each state to the body whose sphere of influence it is deepest in."""
        P, V = self.positions(t)
        i = np.arange(len(c))
        rh, vh = r + P[i, c], v + V[i, c]
        d = np.linalg.norm(P - rh[:, None, :], axis=2)
        ratio = d / self.soi[None, :]
        ratio[:, self.idx["sun"]] = np.inf             # (the Sun when in no planet's sphere)
        c_new = np.where(ratio.min(1) < 1.0, ratio.argmin(1), self.idx["sun"])
        return rh - P[i, c_new], vh - V[i, c_new], c_new

    def change_centre(self, r, v, t, c, c_new):
        P, V = self.positions(t)
        i = np.arange(len(c))
        return r + P[i, c] - P[i, c_new], v + V[i, c] - V[i, c_new]

    def step_size(self, r, t, c, eta=0.004, h_min=0.5, h_max=21600.0):
        P, _ = self.positions(t)
        i = np.arange(r.shape[0])
        d = np.linalg.norm((P - P[i, c][:, None, :]) - r[:, None, :], axis=2)
        tau = np.min(d ** 1.5 / np.sqrt(self.mu)[None, :], axis=1)
        return np.clip(eta * 2 * np.pi * tau, h_min, h_max)

    def propagate(self, r, v, t, c, t_end, stop=None, eta=0.004, max_steps=200000):
        """Integrate each state to t_end (N,), or until stop(r, v, t, c) (N bool) turns
        true (the step is then bisected to ~1 s). Returns r, v, t, c, stopped."""
        r, v, t, c = r.copy(), v.copy(), np.asarray(t, float).copy(), np.asarray(c).copy()
        N = r.shape[0]
        active = t < t_end
        stopped = np.zeros(N, dtype=bool)
        for _ in range(max_steps):
            if not active.any():
                break
            a = np.nonzero(active)[0]
            ra, va, ta, ca = r[a], v[a], t[a], c[a]
            h = np.minimum(self.step_size(ra, ta, ca, eta), t_end[a] - ta)
            r1, v1 = self._rk4(ra, va, ta, ca, h)
            if stop is not None:
                hit = stop(r1, v1, ta + h, ca)
                if hit.any():
                    # Bisect the step onto the event.
                    lo, hi = np.zeros(hit.sum()), h[hit]
                    for _ in range(40):
                        mid = 0.5 * (lo + hi)
                        rm, vm = self._rk4(ra[hit], va[hit], ta[hit], ca[hit], mid)
                        s = stop(rm, vm, ta[hit] + mid, ca[hit])
                        hi = np.where(s, mid, hi)
                        lo = np.where(s, lo, mid)
                        if (hi - lo).max() < 0.5:
                            break
                    rh_, vh_ = self._rk4(ra[hit], va[hit], ta[hit], ca[hit], hi)
                    r1[hit], v1[hit] = rh_, vh_
                    h = h.copy()
                    h[hit] = hi
                    stopped[a[hit]] = True
            r[a], v[a], t[a] = r1, v1, ta + h
            r[a], v[a], c[a] = self.recentre(r[a], v[a], t[a], c[a])
            active = (t < t_end - 1e-6) & ~stopped
        return r, v, t, c, stopped

    def _rk4(self, r, v, t, c, h):
        hh = h[:, None]
        k1v = self.accel(r, t, c)
        k1r = v
        k2v = self.accel(r + 0.5 * hh * k1r, t + 0.5 * h, c)
        k2r = v + 0.5 * hh * k1v
        k3v = self.accel(r + 0.5 * hh * k2r, t + 0.5 * h, c)
        k3r = v + 0.5 * hh * k2v
        k4v = self.accel(r + hh * k3r, t + h, c)
        k4r = v + hh * k3v
        return (r + hh / 6.0 * (k1r + 2 * k2r + 2 * k3r + k4r),
                v + hh / 6.0 * (k1v + 2 * k2v + 2 * k3v + k4v))
