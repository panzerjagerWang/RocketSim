# SPDX-License-Identifier: BSD-3-Clause
"""Vectorised rotation helpers.

Quaternions are scalar-first ``[w, x, y, z]`` arrays of shape ``(..., 4)`` and
rotate BODY vectors into the WORLD (inertial) frame, the usual robotics
convention. Every function broadcasts over leading dimensions.
"""
from __future__ import annotations

import numpy as np


def cross(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Broadcasting cross product of (...,3) arrays (much faster than np.cross
    for the small arrays used here)."""
    out = np.empty(np.broadcast_shapes(np.shape(a), np.shape(b)))
    a0, a1, a2 = a[..., 0], a[..., 1], a[..., 2]
    b0, b1, b2 = b[..., 0], b[..., 1], b[..., 2]
    out[..., 0] = a1 * b2 - a2 * b1
    out[..., 1] = a2 * b0 - a0 * b2
    out[..., 2] = a0 * b1 - a1 * b0
    return out


def dot(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.einsum("...i,...i->...", a, b)


def norm(a: np.ndarray) -> np.ndarray:
    return np.sqrt(np.einsum("...i,...i->...", a, a))


def unit(a: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    return a / np.maximum(norm(a), eps)[..., None]


def quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    aw, ax, ay, az = a[..., 0], a[..., 1], a[..., 2], a[..., 3]
    bw, bx, by, bz = b[..., 0], b[..., 1], b[..., 2], b[..., 3]
    return np.stack([aw * bw - ax * bx - ay * by - az * bz,
                     aw * bx + ax * bw + ay * bz - az * by,
                     aw * by - ax * bz + ay * bw + az * bx,
                     aw * bz + ax * by - ay * bx + az * bw], axis=-1)


def quat_conj(q: np.ndarray) -> np.ndarray:
    return q * np.array([1.0, -1.0, -1.0, -1.0])


def quat_normalize(q: np.ndarray) -> np.ndarray:
    return q / np.maximum(norm(q), 1e-15)[..., None]


def quat_rotate(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Rotate body vector(s) v into the world frame."""
    w = q[..., :1]
    u = q[..., 1:]
    t = 2.0 * cross(u, v)
    return v + w * t + cross(u, t)


def quat_rotate_inv(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Rotate world vector(s) v into the body frame."""
    w = q[..., :1]
    u = -q[..., 1:]
    t = 2.0 * cross(u, v)
    return v + w * t + cross(u, t)


def quat_to_matrix(q: np.ndarray) -> np.ndarray:
    """Rotation matrix R (body -> world), shape (..., 3, 3)."""
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    R = np.empty(q.shape[:-1] + (3, 3))
    R[..., 0, 0] = 1 - 2 * (y * y + z * z)
    R[..., 0, 1] = 2 * (x * y - w * z)
    R[..., 0, 2] = 2 * (x * z + w * y)
    R[..., 1, 0] = 2 * (x * y + w * z)
    R[..., 1, 1] = 1 - 2 * (x * x + z * z)
    R[..., 1, 2] = 2 * (y * z - w * x)
    R[..., 2, 0] = 2 * (x * z - w * y)
    R[..., 2, 1] = 2 * (y * z + w * x)
    R[..., 2, 2] = 1 - 2 * (x * x + y * y)
    return R


def quat_from_matrix(R: np.ndarray) -> np.ndarray:
    """Quaternion from rotation matrix (Shepperd's method), shape (..., 4)."""
    R = np.asarray(R, dtype=float)
    lead = R.shape[:-2]
    Rf = R.reshape(-1, 3, 3)
    out = np.empty((Rf.shape[0], 4))
    tr = np.trace(Rf, axis1=1, axis2=2)
    diag = np.stack([Rf[:, 0, 0], Rf[:, 1, 1], Rf[:, 2, 2]], axis=1)
    choice = np.argmax(np.concatenate([tr[:, None], diag], axis=1), axis=1)
    for k in range(4):
        m = choice == k
        if not np.any(m):
            continue
        r = Rf[m]
        if k == 0:
            s = np.sqrt(1.0 + tr[m]) * 2.0
            out[m] = np.stack([0.25 * s, (r[:, 2, 1] - r[:, 1, 2]) / s,
                               (r[:, 0, 2] - r[:, 2, 0]) / s, (r[:, 1, 0] - r[:, 0, 1]) / s], 1)
        elif k == 1:
            s = np.sqrt(1.0 + r[:, 0, 0] - r[:, 1, 1] - r[:, 2, 2]) * 2.0
            out[m] = np.stack([(r[:, 2, 1] - r[:, 1, 2]) / s, 0.25 * s,
                               (r[:, 0, 1] + r[:, 1, 0]) / s, (r[:, 0, 2] + r[:, 2, 0]) / s], 1)
        elif k == 2:
            s = np.sqrt(1.0 + r[:, 1, 1] - r[:, 0, 0] - r[:, 2, 2]) * 2.0
            out[m] = np.stack([(r[:, 0, 2] - r[:, 2, 0]) / s, (r[:, 0, 1] + r[:, 1, 0]) / s,
                               0.25 * s, (r[:, 1, 2] + r[:, 2, 1]) / s], 1)
        else:
            s = np.sqrt(1.0 + r[:, 2, 2] - r[:, 0, 0] - r[:, 1, 1]) * 2.0
            out[m] = np.stack([(r[:, 1, 0] - r[:, 0, 1]) / s, (r[:, 0, 2] + r[:, 2, 0]) / s,
                               (r[:, 1, 2] + r[:, 2, 1]) / s, 0.25 * s], 1)
    out *= np.where(out[:, :1] < 0.0, -1.0, 1.0)
    return out.reshape(lead + (4,))


def quat_from_axis_angle(axis: np.ndarray, angle: np.ndarray) -> np.ndarray:
    axis = unit(np.asarray(axis, dtype=float))
    half = 0.5 * np.asarray(angle, dtype=float)
    return np.concatenate([np.cos(half)[..., None], np.sin(half)[..., None] * axis], axis=-1)


def quat_from_rotvec(rv: np.ndarray) -> np.ndarray:
    """Exponential map; well defined at zero rotation."""
    rv = np.asarray(rv, dtype=float)
    ang = norm(rv)
    half = 0.5 * ang
    small = ang < 1e-8
    k = np.where(small, 0.5 - ang * ang / 48.0, np.sin(half) / np.where(small, 1.0, ang))
    return np.concatenate([np.cos(half)[..., None], k[..., None] * rv], axis=-1)


def quat_to_rotvec(q: np.ndarray) -> np.ndarray:
    q = q * np.where(q[..., :1] < 0.0, -1.0, 1.0)
    s = norm(q[..., 1:])
    ang = 2.0 * np.arctan2(s, q[..., 0])
    k = np.where(s < 1e-12, 2.0, ang / np.maximum(s, 1e-12))
    return k[..., None] * q[..., 1:]


def quat_from_two_vectors(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Shortest rotation taking direction a onto direction b."""
    a = unit(np.asarray(a, dtype=float))
    b = unit(np.asarray(b, dtype=float))
    c = dot(a, b)
    axis = np.cross(a, b)
    # Antiparallel: rotate pi about any axis perpendicular to a.
    anti = c < -1.0 + 1e-10
    if np.any(anti):
        alt = np.cross(a, np.broadcast_to([1.0, 0.0, 0.0], a.shape))
        alt2 = np.cross(a, np.broadcast_to([0.0, 1.0, 0.0], a.shape))
        alt = np.where((norm(alt) < 1e-6)[..., None], alt2, alt)
        axis = np.where(anti[..., None], unit(alt), axis)
    q = np.concatenate([(1.0 + c)[..., None], axis], axis=-1)
    q = np.where(anti[..., None], np.concatenate([np.zeros_like(c)[..., None], axis], -1), q)
    return quat_normalize(q)


def quat_deriv(q: np.ndarray, w_body: np.ndarray) -> np.ndarray:
    """dq/dt for angular velocity expressed in the body frame."""
    wq = np.concatenate([np.zeros(w_body.shape[:-1] + (1,)), w_body], axis=-1)
    return 0.5 * quat_mul(q, wq)


def rot_z(theta: np.ndarray) -> np.ndarray:
    """Rotation matrices about +z, shape (..., 3, 3)."""
    theta = np.asarray(theta, dtype=float)
    c, s = np.cos(theta), np.sin(theta)
    R = np.zeros(theta.shape + (3, 3))
    R[..., 0, 0] = c
    R[..., 0, 1] = -s
    R[..., 1, 0] = s
    R[..., 1, 1] = c
    R[..., 2, 2] = 1.0
    return R


def enu_basis(lat: float, lon: float) -> np.ndarray:
    """Rows are East, North, Up unit vectors in the body-fixed frame."""
    sl, cl = np.sin(lat), np.cos(lat)
    so, co = np.sin(lon), np.cos(lon)
    return np.array([[-so, co, 0.0],
                     [-sl * co, -sl * so, cl],
                     [cl * co, cl * so, sl]])


def local_basis(r: np.ndarray, z_axis: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Local up / east / north unit vectors at position(s) r (world frame).

    ``z_axis`` is the planet's spin axis (default +z). At the poles the east
    direction falls back to world +y.
    """
    if z_axis is None:
        z_axis = np.array([0.0, 0.0, 1.0])
    up = unit(r)
    east = np.cross(z_axis, up)
    bad = norm(east) < 1e-9
    if np.any(bad):
        east = np.where(bad[..., None], np.cross(up, np.array([1.0, 0.0, 0.0])), east)
    east = unit(east)
    north = np.cross(up, east)
    return up, east, north


def skew(v: np.ndarray) -> np.ndarray:
    S = np.zeros(v.shape[:-1] + (3, 3))
    S[..., 0, 1] = -v[..., 2]
    S[..., 0, 2] = v[..., 1]
    S[..., 1, 0] = v[..., 2]
    S[..., 1, 2] = -v[..., 0]
    S[..., 2, 0] = -v[..., 1]
    S[..., 2, 1] = v[..., 0]
    return S


def interp_table(x: np.ndarray, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
    """np.interp that keeps the input shape (clamped at the ends)."""
    x = np.asarray(x, dtype=float)
    return np.interp(x.ravel(), xs, ys).reshape(x.shape)
