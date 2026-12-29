# SPDX-License-Identifier: BSD-3-Clause
"""Two-body orbital mechanics, vectorised over leading dimensions.

* classical elements <-> Cartesian state (elliptic and hyperbolic);
* Kepler's equation (elliptic and hyperbolic);
* universal-variable propagation (Curtis, *Orbital Mechanics for Engineering
  Students*, Alg. 3.3/3.4) that handles any conic and any time step.

Angles in radians. Elements: a [m] (negative for hyperbolae), e, i, raan,
argp, nu (true anomaly).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

TWO_PI = 2.0 * np.pi


# ------------------------------------------------------------------ Stumpff
def stumpff_c(z: np.ndarray) -> np.ndarray:
    z = np.asarray(z, dtype=float)
    out = np.empty_like(z)
    pos = z > 1e-6
    neg = z < -1e-6
    mid = ~(pos | neg)
    sz = np.sqrt(z[pos])
    out[pos] = (1.0 - np.cos(sz)) / z[pos]
    sn = np.sqrt(-z[neg])
    out[neg] = (np.cosh(sn) - 1.0) / (-z[neg])
    zm = z[mid]
    out[mid] = 0.5 - zm / 24.0 + zm * zm / 720.0
    return out


def stumpff_s(z: np.ndarray) -> np.ndarray:
    z = np.asarray(z, dtype=float)
    out = np.empty_like(z)
    pos = z > 1e-6
    neg = z < -1e-6
    mid = ~(pos | neg)
    sz = np.sqrt(z[pos])
    out[pos] = (sz - np.sin(sz)) / sz ** 3
    sn = np.sqrt(-z[neg])
    out[neg] = (np.sinh(sn) - sn) / sn ** 3
    zm = z[mid]
    out[mid] = 1.0 / 6.0 - zm / 120.0 + zm * zm / 5040.0
    return out


# ------------------------------------------------------------- elements
@dataclass
class Elements:
    a: np.ndarray
    e: np.ndarray
    i: np.ndarray
    raan: np.ndarray
    argp: np.ndarray
    nu: np.ndarray

    def as_dict(self) -> dict:
        return {k: np.asarray(getattr(self, k)).tolist() for k in
                ("a", "e", "i", "raan", "argp", "nu")}


def state_to_elements(r: np.ndarray, v: np.ndarray, mu: float) -> Elements:
    r = np.asarray(r, dtype=float)
    v = np.asarray(v, dtype=float)
    rn = np.linalg.norm(r, axis=-1)
    vn2 = np.einsum("...i,...i->...", v, v)
    h = np.cross(r, v)
    hn = np.linalg.norm(h, axis=-1)
    k = np.zeros_like(h)
    k[..., 2] = 1.0
    n = np.cross(k, h)
    nn = np.linalg.norm(n, axis=-1)
    rv = np.einsum("...i,...i->...", r, v)
    e_vec = ((vn2 - mu / rn)[..., None] * r - rv[..., None] * v) / mu
    e = np.linalg.norm(e_vec, axis=-1)
    energy = 0.5 * vn2 - mu / rn
    with np.errstate(divide="ignore"):
        a = np.where(np.abs(energy) > 1e-12, -mu / (2.0 * energy), np.inf)
    i = np.arccos(np.clip(h[..., 2] / np.maximum(hn, 1e-30), -1.0, 1.0))
    equatorial = nn < 1e-11 * np.maximum(hn, 1e-30)
    circular = e < 1e-10
    raan = np.where(equatorial, 0.0, np.arctan2(n[..., 1], n[..., 0])) % TWO_PI
    # Reference direction in the orbit plane: node line, or +x when equatorial.
    node_dir = np.where(equatorial[..., None], np.array([1.0, 0.0, 0.0]) * np.ones_like(n),
                        n / np.maximum(nn, 1e-30)[..., None])
    hhat = h / np.maximum(hn, 1e-30)[..., None]
    q_dir = np.cross(hhat, node_dir)

    def angle_in_plane(vec):
        return np.arctan2(np.einsum("...i,...i->...", vec, q_dir),
                          np.einsum("...i,...i->...", vec, node_dir)) % TWO_PI

    u = angle_in_plane(r)                          # argument of latitude
    argp = np.where(circular, 0.0, angle_in_plane(e_vec))
    nu = (u - argp) % TWO_PI
    return Elements(a, e, i, raan, argp, nu)


def perifocal_rotation(i, raan, argp) -> np.ndarray:
    """Matrix taking perifocal (P, Q, W) coordinates to the reference frame."""
    ci, si = np.cos(i), np.sin(i)
    cO, sO = np.cos(raan), np.sin(raan)
    cw, sw = np.cos(argp), np.sin(argp)
    R = np.empty(np.broadcast(ci, cO, cw).shape + (3, 3))
    R[..., 0, 0] = cO * cw - sO * sw * ci
    R[..., 0, 1] = -cO * sw - sO * cw * ci
    R[..., 0, 2] = sO * si
    R[..., 1, 0] = sO * cw + cO * sw * ci
    R[..., 1, 1] = -sO * sw + cO * cw * ci
    R[..., 1, 2] = -cO * si
    R[..., 2, 0] = sw * si
    R[..., 2, 1] = cw * si
    R[..., 2, 2] = ci
    return R


def elements_to_state(a, e, i, raan, argp, nu, mu: float) -> tuple[np.ndarray, np.ndarray]:
    a, e, i, raan, argp, nu = np.broadcast_arrays(*(np.asarray(x, dtype=float)
                                                     for x in (a, e, i, raan, argp, nu)))
    p = a * (1.0 - e * e)
    cnu, snu = np.cos(nu), np.sin(nu)
    rmag = p / (1.0 + e * cnu)
    r_pf = np.stack([rmag * cnu, rmag * snu, np.zeros_like(rmag)], axis=-1)
    k = np.sqrt(mu / p)
    v_pf = np.stack([-k * snu, k * (e + cnu), np.zeros_like(rmag)], axis=-1)
    R = perifocal_rotation(i, raan, argp)
    return np.einsum("...ij,...j->...i", R, r_pf), np.einsum("...ij,...j->...i", R, v_pf)


def circular_state(radius, i, raan, u, mu: float):
    """State on a circular orbit at argument of latitude u."""
    return elements_to_state(radius, 0.0, i, raan, 0.0, u, mu)


# ------------------------------------------------------- Kepler equation
def mean_to_eccentric(M: np.ndarray, e: np.ndarray, tol: float = 1e-13) -> np.ndarray:
    M = np.asarray(M, dtype=float) % TWO_PI
    e = np.asarray(e, dtype=float)
    E = np.where(e < 0.8, M, np.pi * np.ones_like(M))
    for _ in range(50):
        f = E - e * np.sin(E) - M
        dE = f / (1.0 - e * np.cos(E))
        E = E - dE
        if np.all(np.abs(dE) < tol):
            break
    return E


def mean_to_hyperbolic(M: np.ndarray, e: np.ndarray, tol: float = 1e-13) -> np.ndarray:
    M = np.asarray(M, dtype=float)
    e = np.asarray(e, dtype=float)
    H = np.arcsinh(M / e)
    for _ in range(80):
        f = e * np.sinh(H) - H - M
        dH = f / (e * np.cosh(H) - 1.0)
        H = H - dH
        if np.all(np.abs(dH) < tol):
            break
    return H


def true_to_mean(nu, e):
    nu = np.asarray(nu, dtype=float)
    e = np.asarray(e, dtype=float)
    ell = e < 1.0
    E = 2.0 * np.arctan2(np.sqrt(np.abs(1.0 - e)) * np.sin(nu / 2), np.sqrt(1.0 + e) * np.cos(nu / 2))
    M_ell = (E - e * np.sin(E)) % TWO_PI
    with np.errstate(invalid="ignore"):
        H = 2.0 * np.arctanh(np.sqrt(np.abs(e - 1.0) / (e + 1.0)) * np.tan(nu / 2))
    M_hyp = e * np.sinh(H) - H
    return np.where(ell, M_ell, M_hyp)


def mean_to_true(M, e):
    M = np.asarray(M, dtype=float)
    e = np.asarray(e, dtype=float)
    ell = e < 1.0
    E = mean_to_eccentric(np.where(ell, M, 0.0), np.where(ell, e, 0.5))
    nu_e = 2.0 * np.arctan2(np.sqrt(1.0 + e) * np.sin(E / 2), np.sqrt(np.abs(1.0 - e)) * np.cos(E / 2))
    H = mean_to_hyperbolic(np.where(ell, 0.0, M), np.where(ell, 2.0, e))
    nu_h = 2.0 * np.arctan(np.sqrt((e + 1.0) / np.abs(e - 1.0)) * np.tanh(H / 2))
    return np.where(ell, nu_e % TWO_PI, nu_h)


# ------------------------------------------------- universal propagation
def propagate(r0: np.ndarray, v0: np.ndarray, dt, mu: float,
              tol: float = 1e-10, max_iter: int = 60) -> tuple[np.ndarray, np.ndarray]:
    """Two-body propagation of state(s) by dt (scalar or array) seconds."""
    r0 = np.asarray(r0, dtype=float)
    v0 = np.asarray(v0, dtype=float)
    lead = np.broadcast_shapes(r0.shape[:-1], np.shape(dt))
    r0 = np.broadcast_to(r0, lead + (3,)).reshape(-1, 3)
    v0 = np.broadcast_to(v0, lead + (3,)).reshape(-1, 3)
    dt = np.broadcast_to(np.asarray(dt, dtype=float), lead).reshape(-1).copy()
    sqmu = np.sqrt(mu)
    r0n = np.linalg.norm(r0, axis=1)
    v0n2 = np.einsum("ij,ij->i", v0, v0)
    vr0 = np.einsum("ij,ij->i", r0, v0) / r0n
    alpha = 2.0 / r0n - v0n2 / mu
    # Elliptic orbits: reduce dt modulo the period to keep chi moderate.
    ell = alpha > 1e-12
    period = np.where(ell, TWO_PI / np.sqrt(mu * np.abs(alpha) ** 3 + 1e-300), np.inf)
    dt_red = np.where(ell, np.fmod(dt, np.where(ell, period, 1.0)), dt)
    chi = np.where(ell, sqmu * alpha * dt_red, 0.0)
    hyp = alpha < -1e-12
    if np.any(hyp):
        a = 1.0 / alpha[hyp]
        s = np.sign(dt_red[hyp])
        s = np.where(s == 0, 1.0, s)
        arg = (-2.0 * mu * alpha[hyp] * dt_red[hyp]) / (
            np.einsum("ij,ij->i", r0[hyp], v0[hyp]) + s * np.sqrt(-mu * a) * (1.0 - r0n[hyp] * alpha[hyp]))
        chi[hyp] = s * np.sqrt(-a) * np.log(np.maximum(np.abs(arg), 1e-12))
    par = ~(ell | hyp)
    chi[par] = sqmu * dt_red[par] / r0n[par]
    for _ in range(max_iter):
        z = alpha * chi * chi
        C = stumpff_c(z)
        S = stumpff_s(z)
        F = (r0n * vr0 / sqmu * chi * chi * C + (1.0 - alpha * r0n) * chi ** 3 * S
             + r0n * chi - sqmu * dt_red)
        dF = (r0n * vr0 / sqmu * chi * (1.0 - alpha * chi * chi * S)
              + (1.0 - alpha * r0n) * chi * chi * C + r0n)
        step = F / dF
        chi = chi - step
        if np.all(np.abs(step) <= tol * np.maximum(1.0, np.abs(chi))):
            break
    z = alpha * chi * chi
    C = stumpff_c(z)
    S = stumpff_s(z)
    f = 1.0 - chi * chi / r0n * C
    g = dt_red - chi ** 3 / sqmu * S
    r = f[:, None] * r0 + g[:, None] * v0
    rn = np.linalg.norm(r, axis=1)
    fdot = sqmu / (rn * r0n) * (alpha * chi ** 3 * S - chi)
    gdot = 1.0 - chi * chi / rn * C
    v = fdot[:, None] * r0 + gdot[:, None] * v0
    return r.reshape(lead + (3,)), v.reshape(lead + (3,))


# ---------------------------------------------------------- utilities
def period(a, mu: float):
    return TWO_PI * np.sqrt(np.asarray(a, dtype=float) ** 3 / mu)


def apsides(r: np.ndarray, v: np.ndarray, mu: float) -> tuple[np.ndarray, np.ndarray]:
    """Periapsis and apoapsis radii (apoapsis = inf for unbound orbits)."""
    el = state_to_elements(r, v, mu)
    rp = el.a * (1.0 - el.e)
    ra = np.where(el.e < 1.0, el.a * (1.0 + el.e), np.inf)
    rp = np.where(np.isfinite(el.a), rp, np.nan)
    # Parabolic/hyperbolic periapsis from h^2/mu/(1+e).
    h = np.linalg.norm(np.cross(r, v), axis=-1)
    rp = np.where(el.e >= 1.0, h * h / mu / (1.0 + el.e), rp)
    return rp, ra


def specific_energy(r, v, mu: float):
    return 0.5 * np.einsum("...i,...i->...", v, v) - mu / np.linalg.norm(r, axis=-1)


def argument_of_latitude(r, v):
    """Angle from the ascending node to r, in the orbit plane."""
    el_raan_node = np.cross(np.array([0.0, 0.0, 1.0]), np.cross(r, v))
    nn = np.linalg.norm(el_raan_node, axis=-1)
    h = np.cross(r, v)
    hhat = h / np.linalg.norm(h, axis=-1)[..., None]
    node = np.where((nn < 1e-9)[..., None], np.array([1.0, 0.0, 0.0]), el_raan_node / np.maximum(nn, 1e-30)[..., None])
    q = np.cross(hhat, node)
    return np.arctan2(np.einsum("...i,...i->...", r, q), np.einsum("...i,...i->...", r, node)) % TWO_PI


def sample_orbit(r: np.ndarray, v: np.ndarray, mu: float, n: int = 256,
                 span: float | None = None) -> np.ndarray:
    """Points along the conic through (r, v), for plotting. span in seconds
    (default: one period for ellipses, +-2 h-scale for hyperbolae)."""
    el = state_to_elements(r, v, mu)
    if span is None:
        span = float(period(el.a, mu)) if el.e < 1.0 else 4.0 * np.linalg.norm(r) / np.linalg.norm(v)
    ts = np.linspace(0.0, span, n)
    pts, _ = propagate(np.broadcast_to(r, (n, 3)), np.broadcast_to(v, (n, 3)), ts, mu)
    return pts
