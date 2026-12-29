# SPDX-License-Identifier: BSD-3-Clause
"""Elastic modes of the vehicle: bending in each lateral plane and torsion.

The stack is an Euler-Bernoulli beam (bending stiffness EI) and a torsion bar
(GJ) along the body x axis with the mass distribution of the moment
(structure, engines, liquid columns, payload, fairing). Bending: the first
N_BASIS (14) uniform free-free shapes

    phi_n(xi) = cosh(b_n xi) + cos(b_n xi) - s_n (sinh(b_n xi) + sin(b_n xi)),
    cosh b_n cos b_n = 1,  s_n = (cosh b_n - cos b_n) / (sinh b_n - sin b_n)
    (b = 4.7300, 7.8532, 10.9956, 14.1372, 17.2788, 20.4204, 23.5619, ...)

are made orthogonal to the rigid translation and rotation of the current mass
distribution and used as a Rayleigh-Ritz basis: the problem
K v = w^2 M v (K_ij = int EI phi_i'' phi_j'' dx, M_ij = int m phi_i phi_j dx)
gives upper bounds on the frequencies, close for the lowest six. Torsion: the
free-free shapes cos(n pi xi), n = 1..5, made orthogonal to rigid roll, the
same way with K_ij = int GJ psi_i' psi_j' dx and M_ij = int j psi_i psi_j dx
(j: polar mass moment per length; liquids do not spin with the tanks).

Each modal coordinate (peak deflection [m] or twist [rad]) obeys
M_g (eta'' + 2 zeta w eta' + w^2 eta) = Q with Q the generalised force of the
lateral forces (bending) or roll torques (torsion). The lowest N_BEND bending
and N_TORS torsion modes are advanced exactly over a step with Q held (stable
for any frequency). The rest of the basis (bending 7-14 at 20-200 Hz, torsion
4-5) is kept as residual modes that follow their load quasi-statically,
eta = Q / (M_g w^2) (the mode-acceleration / residual-flexibility method of
structural dynamics): they add the static flexibility the truncated modes
carry -- the stack's deflection and the slope at the rate gyros under the
gimbal and aerodynamic loads -- without resolving frequencies no step can.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


def _free_free_roots(n):
    """Roots of cosh(b) cos(b) = 1 (free-free beam), by Newton from (k + 1/2) pi."""
    out = []
    for k in range(1, n + 1):
        b = (k + 0.5) * np.pi
        for _ in range(50):
            f = np.cos(b) - 1.0 / np.cosh(b)                 # cos b - sech b = 0, well scaled
            df = -np.sin(b) + np.tanh(b) / np.cosh(b)
            b -= f / df
        out.append(b)
    return tuple(out)


N_BASIS = 14                # uniform free-free shapes in the Rayleigh-Ritz basis
N_MODES = N_BASIS + 1       # ... plus the gimbal Ritz vector = bending modes kept
N_BEND = 6                  # bending modes integrated in time (the rest: residual, quasi-static)
N_TBASIS = 5                # torsion basis cos(n pi xi) = torsion modes kept
N_TORS = 3                  # torsion modes integrated in time
BETAS = _free_free_roots(20)                 # (enough for a basis of up to 20 shapes)
SIGMAS = tuple((np.cosh(b) - np.cos(b)) / (np.sinh(b) - np.sin(b)) for b in BETAS)
# 1 - s_n without cancellation (the higher shapes multiply it by e^b ~ 1e10).
ONE_M_S = tuple((np.cos(b) - np.sin(b) - np.exp(-b)) / (np.sinh(b) - np.sin(b)) for b in BETAS)
BETA = BETAS[0]
E_AL, G_AL, RHO_AL = 70e9, 27e9, 2800.0     # aluminium-lithium skin
K_STRIPS = 48


def _ch_m_ssh(b, s, oms):   # cosh b - s sinh b without cancellation (s ~ 1; oms = 1 - s)
    return 0.5 * (oms * np.exp(b) + (1.0 + s) * np.exp(-b))


def _sh_m_sch(b, s, oms):   # sinh b - s cosh b
    return 0.5 * (oms * np.exp(b) - (1.0 + s) * np.exp(-b))


def phi_u(xi, k=0):
    b, s = BETAS[k] * xi, SIGMAS[k]
    return _ch_m_ssh(b, s, ONE_M_S[k]) + np.cos(b) - s * np.sin(b)


def dphi_u(xi, k=0):      # d/dxi
    b, s = BETAS[k] * xi, SIGMAS[k]
    return BETAS[k] * (_sh_m_sch(b, s, ONE_M_S[k]) - np.sin(b) - s * np.cos(b))


def ddphi_u(xi, k=0):     # d2/dxi2
    b, s = BETAS[k] * xi, SIGMAS[k]
    return BETAS[k] ** 2 * (_ch_m_ssh(b, s, ONE_M_S[k]) - np.cos(b) + s * np.sin(b))


def lowest_modes(K, M, n):
    """Lowest n eigenpairs of K v = lam M v for a batch of symmetric K and
    positive definite M (..., B, B): lam (..., n) and vectors (..., n, B)."""
    B = M.shape[-1]
    M = 0.5 * (M + np.swapaxes(M, -1, -2)) + 1e-12 * np.trace(M, axis1=-2, axis2=-1)[..., None, None] * np.eye(B)
    Li = np.linalg.inv(np.linalg.cholesky(M))
    LiT = np.swapaxes(Li, -1, -2)
    A = Li @ K @ LiT
    lam, Y = np.linalg.eigh(0.5 * (A + np.swapaxes(A, -1, -2)))
    V = LiT @ Y[..., :n]
    return np.maximum(lam[..., :n], 0.0), np.swapaxes(V, -1, -2)


@dataclass
class FlexState:
    """Modes of a batch at one instant. phi/dphi evaluate the bending modes at
    stations x (N, n) -> (N, n, N_MODES) (the first N_BEND integrated in time);
    psi the torsion modes -> (N, n, N_TBASIS) (the first N_TORS in time)."""
    s_bot: np.ndarray
    L: np.ndarray
    xc: np.ndarray
    a: np.ndarray          # (N, N_BASIS) rigid translation removed from each basis shape
    b: np.ndarray          # (N, N_BASIS) rigid rotation removed
    C: np.ndarray          # (N, N_MODES, N_MODES): mode = sum_j C[m, j] basis_j
    omega: np.ndarray      # (N, N_MODES)
    M_g: np.ndarray        # (N, N_MODES)
    t_a: np.ndarray        # (N, N_TBASIS) rigid roll removed
    Ct: np.ndarray         # (N, N_TBASIS, N_TBASIS)
    omega_t: np.ndarray    # (N, N_TBASIS)
    M_t: np.ndarray        # (N, N_TBASIS) generalised polar inertia
    rw: np.ndarray         # (N, K + 1) gimbal Ritz vector at the strip edges (rigid motion removed)
    rs: np.ndarray         # (N, K + 1) its slope
    cache: dict = field(default_factory=dict)   # uniform shapes at recurring stations (shared by the model)
    # The modes at stations already asked for at this instant (this state's own: the
    # integrator's four stages and the diagnosis ask for the same body-fixed stations).
    memo: dict = field(default_factory=dict)

    def _ritz(self, x, xc_, deriv):
        """The gimbal Ritz vector at stations: cubic Hermite between strip edges."""
        K = self.rw.shape[1] - 1
        h = self.L[:, None] / K
        u = (xc_ - self.s_bot[:, None]) / h
        j = np.clip(np.floor(u).astype(int), 0, K - 1)
        t = u - j
        w0, w1 = np.take_along_axis(self.rw, j, 1), np.take_along_axis(self.rw, j + 1, 1)
        s0, s1 = np.take_along_axis(self.rs, j, 1) * h, np.take_along_axis(self.rs, j + 1, 1) * h
        slope = ((6 * t * t - 6 * t) * (w0 - w1) + (3 * t * t - 4 * t + 1) * s0 + (3 * t * t - 2 * t) * s1) / h
        if deriv:
            return slope
        p = ((2 * t ** 3 - 3 * t * t + 1) * w0 + (t ** 3 - 2 * t * t + t) * s0 + (-2 * t ** 3 + 3 * t * t) * w1
             + (t ** 3 - t * t) * s1)
        return p + slope * (x - xc_)

    def _uniform(self, x):
        """The uniform free-free shapes and slopes at stations x (N, n), clipped to
        the beam: they depend on the stations and the beam only, so the stations
        that recur every step (aerodynamic strips, engines, fins) are cached."""
        x = np.ascontiguousarray(x, dtype=float)
        key = (x.shape, x.tobytes(), self.s_bot.tobytes(), self.L.tobytes())
        hit = self.cache.get(key)
        if hit is None:
            xc_ = np.clip(x, self.s_bot[:, None], (self.s_bot + self.L)[:, None])
            xi = (xc_ - self.s_bot[:, None]) / self.L[:, None]
            pu = np.stack([phi_u(xi, j) for j in range(N_BASIS)], -1)
            dpu = np.stack([dphi_u(xi, j) for j in range(N_BASIS)], -1) / self.L[:, None, None]
            if len(self.cache) > 64:
                self.cache.clear()
            hit = self.cache[key] = (xc_, pu, dpu)
        return hit

    def _basis(self, x, deriv=False):
        xc_, pu, dpu = self._uniform(x)
        slope = dpu - self.b[:, None, :]
        ritz = self._ritz(x, xc_, deriv)[..., None]
        if deriv:
            return np.concatenate([slope, ritz], -1)                   # (N, n, basis)
        p = pu - self.a[:, None, :] - self.b[:, None, :] * (xc_ - self.xc[:, None])[..., None]
        # Points beyond the beam ends (nozzles, a parachute) move rigidly with the end.
        return np.concatenate([p + slope * (x - xc_)[..., None], ritz], -1)

    def _memo(self, x, deriv):
        x = np.ascontiguousarray(x, dtype=float)
        key = (deriv, x.shape, x.tobytes())
        hit = self.memo.get(key)
        if hit is None:
            if len(self.memo) > 64:
                self.memo.clear()
            hit = self.memo[key] = np.einsum("nkj,nmj->nkm", self._basis(x, deriv), self.C)
            hit.setflags(write=False)
        return hit

    def phi(self, x):
        return self._memo(x, False)

    def dphi(self, x):
        return self._memo(x, True)

    def psi(self, x):
        xi = np.clip((x - self.s_bot[:, None]) / self.L[:, None], 0.0, 1.0)
        basis = np.stack([np.cos((j + 1) * np.pi * xi) for j in range(N_TBASIS)], -1) - self.t_a[:, None, :]
        return np.einsum("nkj,nmj->nkm", basis, self.Ct)


def _normalise(V, shapes):
    """Scale mode vectors V (N, n, B) so that each shape (N, K, n) peaks at 1
    and is positive at the aft end."""
    peak = np.abs(shapes).max(1)                                       # (N, n)
    first = shapes[:, 0, :]
    sgn = np.sign(np.where(first != 0, first, 1.0))
    return V * (sgn / np.maximum(peak, 1e-12))[..., None]


class FlexModel:
    def __init__(self, vm):
        self.vm = vm
        self._cache = {}                 # uniform shapes at recurring stations (FlexState._uniform)
        geom = vm.aero
        C, K = vm.n_cfg, K_STRIPS
        self.s_bot = np.array(geom.s_bot, float)
        self.L = np.array(geom.s_top, float) - self.s_bot
        self.edges = self.s_bot[:, None] + self.L[:, None] * np.linspace(0.0, 1.0, K + 1)[None, :]
        self.x = 0.5 * (self.edges[:, 1:] + self.edges[:, :-1])
        self.dx = np.diff(self.edges, axis=1)
        xi = (self.x - self.s_bot[:, None]) / self.L[:, None]
        self.phiu = np.stack([phi_u(xi, k) for k in range(N_BASIS)], -1)                      # (C,K,B)
        self.d2 = np.stack([ddphi_u(xi, k) for k in range(N_BASIS)], -1) / (self.L[:, None, None] ** 2)
        n_pi = np.pi * np.arange(1, N_TBASIS + 1)
        self.psiu = np.cos(n_pi * xi[..., None])                                              # (C,K,T)
        self.dpsi = -n_pi * np.sin(n_pi * xi[..., None]) / self.L[:, None, None]
        spec = vm.spec
        # Stiffness per stage: given, or half the structure mass as an
        # aluminium skin of the stage's radius (EI = E pi R^3 t, GJ = G 2 pi R^3 t).
        ei, gj = [], []
        for st in spec.stages:
            t = max(0.5 * st.structure_mass / (RHO_AL * 2 * np.pi * st.radius * max(st.length, 0.1)), 5e-4)
            ei.append(st.bending_stiffness if st.bending_stiffness > 0 else E_AL * np.pi * st.radius ** 3 * t)
            gj.append(G_AL * 2 * np.pi * st.radius ** 3 * t)
        self.el_EI, self.el_GJ = np.array(ei), np.array(gj)
        self.EI = np.zeros((C, K))
        self.GJ = np.zeros((C, K))
        self.m_static = np.zeros((C, K))
        self.j_static = np.zeros((C, K))
        top = vm.serial[-1]
        for c in range(C):
            for el in vm.configs[c]:
                st = spec.stages[el]
                cover = self._overlap(c, st.s0, st.s0 + st.length) > 0
                self.EI[c] += np.where(cover, self.el_EI[el] * st.count, 0.0)
                self.GJ[c] += np.where(cover, self.el_GJ[el] * st.count, 0.0)
                for m, x0, x1 in vm.el_parts[el]:
                    dep = self._deposit(c, x0, x1)
                    self.m_static[c] += m * dep
                    # Polar moment: shells and rings at the stage radius.
                    self.j_static[c] += m * st.radius ** 2 * dep
            self.EI[c] = np.where(self.EI[c] > 0, self.EI[c], self.el_EI[top])
            self.GJ[c] = np.where(self.GJ[c] > 0, self.GJ[c], self.el_GJ[top])
            self.j_static[c] = np.maximum(self.j_static[c], 1e-3 * self.j_static[c].mean())
        # Torsion depends on the structure only (liquids do not spin): per configuration.
        jt = self.j_static
        self.t_a = np.einsum("ck,ckj->cj", jt, self.psiu) / jt.sum(1)[:, None]
        Bt = self.psiu - self.t_a[:, None, :]
        Kt = np.einsum("ck,cki,ckj->cij", self.GJ * self.dx, self.dpsi, self.dpsi)
        Mt = np.einsum("ck,cki,ckj->cij", jt, Bt, Bt)
        lam_t, Vt = lowest_modes(Kt, Mt, N_TBASIS)
        Vt = _normalise(Vt, np.einsum("ckj,cmj->ckm", Bt, Vt))
        self.Ct = Vt
        self.M_t = np.einsum("cmi,cij,cmj->cm", Vt, Mt, Vt)
        self.omega_t = np.sqrt(np.einsum("cmi,cij,cmj->cm", Vt, Kt, Vt) / np.maximum(self.M_t, 1e-9))

    def _overlap(self, c, x0, x1):
        e = self.edges[c]
        return np.clip(np.minimum(x1, e[1:]) - np.maximum(x0, e[:-1]), 0.0, None)

    def _deposit(self, c, x0, x1):
        """Distribution (sums to 1) of a uniform segment [x0, x1] (or a point)."""
        e = self.edges[c]
        if x1 - x0 < 1e-6:
            k = int(np.clip(np.searchsorted(e, x0) - 1, 0, K_STRIPS - 1))
            out = np.zeros(K_STRIPS)
            out[k] = 1.0
            return out
        ov = self._overlap(c, x0, x1)
        tot = ov.sum()
        if tot <= 0:
            mid = float(np.clip(0.5 * (x0 + x1), e[0], e[-1]))
            return self._deposit(c, mid, mid)
        return ov / tot

    def mass_distribution(self, cfg, prop, rcs_prop, pay_on, fairing_on):
        vm = self.vm
        N = cfg.shape[0]
        m = self.m_static[cfg].copy()
        e = self.edges[cfg]                                   # (N,K+1)
        lo, hi = e[:, None, :-1], e[:, None, 1:]
        att = vm.attached[cfg]
        if vm.t_el.size:
            mt = np.clip(prop[:, vm.t_el], 0.0, None) * vm.t_frac * att[:, vm.t_el]
            h = mt / (vm.t_rho * vm.t_area)
            b0 = vm.t_bottom[None, :, None]
            ov = np.clip(np.minimum(b0 + h[..., None], hi) - np.maximum(b0, lo), 0.0, None)   # (N,T,K)
            m += np.einsum("nt,ntk->nk", mt / np.maximum(h, 1e-9), ov)

        def point(x, w):                                      # x (P,), w (N,P)
            for j in range(len(x)):
                kk = np.clip(((x[j] - e[:, 0]) / ((e[:, -1] - e[:, 0]) / K_STRIPS)).astype(int), 0, K_STRIPS - 1)
                m[np.arange(N), kk] += w[:, j]
        point(vm.rcs_station, np.clip(rcs_prop, 0.0, None) * att)
        top_att = att[:, vm.serial[-1]]
        if vm.n_pay:
            pm = (pay_on if pay_on is not None else np.ones((N, vm.n_pay))) * vm.pay_m * top_att[:, None]
            point(vm.pay_s, pm)
        if vm.fair_m > 0:
            fo = (fairing_on if fairing_on is not None else np.ones(N)) * top_att * vm.fair_m
            point(np.array([vm.fair_s]), fo[:, None])
        return m

    def state(self, cfg, prop, rcs_prop, pay_on, fairing_on) -> FlexState:
        m = self.mass_distribution(cfg, prop, rcs_prop, pay_on, fairing_on)
        x, pu, d2 = self.x[cfg], self.phiu[cfg], self.d2[cfg]
        M = m.sum(1)
        xc = (m * x).sum(1) / M
        dxc = x - xc[:, None]
        a = np.einsum("nk,nkj->nj", m, pu) / M[:, None]
        b = np.einsum("nk,nkj->nj", m * dxc, pu) / np.maximum((m * dxc * dxc).sum(1), 1e-9)[:, None]
        B = pu - a[:, None, :] - b[:, None, :] * dxc[..., None]                         # (N,K,basis)
        rw, rs, rc, rk = self._gimbal_ritz(cfg, m, x, xc)
        B = np.concatenate([B, rc[..., None]], -1)
        d2 = np.concatenate([np.broadcast_to(d2, B[..., :-1].shape), rk[..., None]], -1)
        Kmat = np.einsum("nk,nki,nkj->nij", self.EI[cfg] * self.dx[cfg], d2, d2)
        Mmat = np.einsum("nk,nki,nkj->nij", m, B, B)
        _, V = lowest_modes(Kmat, Mmat, N_MODES)
        Cm = _normalise(V, np.einsum("nkj,nmj->nkm", B, V))
        M_g = np.einsum("nmi,nij,nmj->nm", Cm, Mmat, Cm)
        K_g = np.einsum("nmi,nij,nmj->nm", Cm, Kmat, Cm)
        omega = np.sqrt(np.maximum(K_g, 0.0) / np.maximum(M_g, 1e-9))
        return FlexState(self.s_bot[cfg], self.L[cfg], xc, a, b, Cm, omega, M_g,
                         self.t_a[cfg], self.Ct[cfg], self.omega_t[cfg], self.M_t[cfg], rw, rs, self._cache)

    def _gimbal_ritz(self, cfg, m, x, xc):
        """Static elastic deflection of the free stack under a unit side force at its
        aft end (the gimbal), held by its own inertia (inertia relief): a
        load-dependent Ritz vector (Wilson, Yuan & Dickens 1982). The free-free
        shapes have no shear at the ends and converge slowly on the response to an
        end force; with this vector in the basis the static response to the gimbal
        load is exact (on the strips). Shear and moment by summing the loads aft of
        each point, curvature M / EI, slope and deflection by integration, then the
        rigid translation and rotation removed. Returns the deflection and slope at
        the strip edges, the deflection and curvature at the strip centres."""
        e, dx, EI = self.edges[cfg], self.dx[cfg], self.EI[cfg]
        N = m.shape[0]
        M = m.sum(1)
        dxc = x - xc[:, None]
        I = np.maximum((m * dxc * dxc).sum(1), 1e-9)
        x0 = e[:, 0]
        q = -m * (1.0 / M[:, None] + ((x0 - xc) / I)[:, None] * dxc)      # inertia relief per strip
        Q0 = np.cumsum(q, 1) - q                                           # loads aft of each centre
        Q1 = np.cumsum(q * x, 1) - q * x
        kap = ((x - x0[:, None]) + Q0 * x - Q1) / EI                       # bending moment / EI
        th = np.concatenate([np.zeros((N, 1)), np.cumsum(kap * dx, 1)], 1)
        w = np.concatenate([np.zeros((N, 1)), np.cumsum(0.5 * (th[:, 1:] + th[:, :-1]) * dx, 1)], 1)
        wc = w[:, :-1] + th[:, :-1] * dx / 2 + kap * dx * dx / 8
        a = (m * wc).sum(1) / M
        b = (m * wc * dxc).sum(1) / I
        wc = wc - a[:, None] - b[:, None] * dxc
        w = w - a[:, None] - b[:, None] * (e - xc[:, None])
        th = th - b[:, None]
        s = 1.0 / np.maximum(np.abs(w).max(1), 1e-30)                       # peak 1
        return w * s[:, None], th * s[:, None], wc * s[:, None], kap * s[:, None]


def advance(eta, eta_d, Q, M_g, omega, zeta, dt, n_dyn=None):
    """Exact step of eta'' + 2 zeta w eta' + w^2 eta = Q / M_g with Q held
    (arrays broadcast: modal coordinates, forces, masses and frequencies; modes
    along axis 1). Modes from n_dyn on are integrated too while the step resolves
    them (w dt < pi / 3: six steps or more per period); above that they are
    residual, eta = Q / (M_g w^2), its rate the change over the step (a mode the
    step samples at an arbitrary phase of its oscillation would only alias into
    the gyros and the loads). With the default steps (0.02-0.05 s) every mode
    above the sixth is residual; a 1 ms step integrates them up to ~160 Hz."""
    w = omega
    ss = Q / (M_g * w * w)
    e0, v0 = eta - ss, eta_d
    wd = w * np.sqrt(max(1.0 - zeta * zeta, 1e-9))
    dec = np.exp(-zeta * w * dt)
    c, s = np.cos(wd * dt), np.sin(wd * dt)
    e1 = dec * (e0 * c + (v0 + zeta * w * e0) / wd * s)
    v1 = dec * (v0 * c - (zeta * w * v0 + w * w * e0) / wd * s)
    eta1 = ss + e1
    if n_dyn is not None:
        res = np.zeros(np.broadcast(eta1, w).shape, dtype=bool)
        res[:, n_dyn:] = True
        res &= np.broadcast_to(w * dt > np.pi / 3.0, res.shape)
        v1 = np.where(res, (ss - eta) / dt, v1)
        eta1 = np.where(res, ss, eta1)
    return eta1, v1
