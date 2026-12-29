# SPDX-License-Identifier: BSD-3-Clause
"""Mission figures (matplotlib, CPU only)."""
from __future__ import annotations

import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from ..constants import AU, DAY  # noqa: E402
from ..orbits import kepler  # noqa: E402

plt.rcParams.update({"font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8, "legend.fontsize": 7,
                     "figure.dpi": 140, "savefig.bbox": "tight"})


def _save(fig, out):
    out = pathlib.Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)
    return out


def tilt_deg(q_enu: np.ndarray) -> np.ndarray:
    from ..mathx import quat_to_matrix
    R = quat_to_matrix(q_enu)
    return np.degrees(np.arccos(np.clip(R[:, 2, 0], -1, 1)))


def plot_launch(rec, out, title="Launch"):
    a = rec.arrays()
    t = a["t"]
    fig, ax = plt.subplots(2, 2, figsize=(9, 6))
    ax[0, 0].plot(t, a["alt"] / 1e3)
    ax[0, 0].set(xlabel="t [s]", ylabel="altitude [km]", title=title)
    ax[0, 1].plot(t, a["speed"] / 1e3, label="inertial speed [km/s]")
    ax[0, 1].plot(t, a["mach"], label="Mach")
    ax[0, 1].legend()
    ax[0, 1].set(xlabel="t [s]")
    ax[1, 0].plot(t, a["qdyn"] / 1e3, label="q [kPa]")
    ax[1, 0].plot(t, a["thrust"] / 1e6, label="thrust [MN]")
    ax[1, 0].legend()
    ax[1, 0].set(xlabel="t [s]")
    if "enu" in a:
        e = a["enu"]
        rng = np.hypot(e[:, 0], e[:, 1])
        ax[1, 1].plot(rng / 1e3, a["alt"] / 1e3)
        cfg = a["cfg"]
        for k in np.nonzero(np.diff(cfg))[0]:
            ax[1, 1].plot(rng[k] / 1e3, a["alt"][k] / 1e3, "ro")
            ax[1, 1].annotate("staging", (rng[k] / 1e3, a["alt"][k] / 1e3), fontsize=7)
        ax[1, 1].set(xlabel="downrange [km]", ylabel="altitude [km]", title="trajectory")
    for x in ax.flat:
        x.grid(alpha=0.3)
    return _save(fig, out)


def plot_landing(rec, out, title="Landing", pad_radius: float | None = None):
    a = rec.arrays()
    t = a["t"] - a["t"][0]
    e = a["enu"]
    ve = a["venu"]
    fig = plt.figure(figsize=(10, 6.5))
    ax3 = fig.add_subplot(2, 2, 1, projection="3d")
    ax3.plot(e[:, 0], e[:, 1], e[:, 2], lw=1.2)
    ax3.scatter([0], [0], [0], c="r", s=20)
    if pad_radius:
        th = np.linspace(0, 2 * np.pi, 60)
        ax3.plot(pad_radius * np.cos(th), pad_radius * np.sin(th), 0 * th, "r-", lw=0.8)
    ax3.set(xlabel="E [m]", ylabel="N [m]", zlabel="U [m]", title=title)
    ax = fig.add_subplot(2, 2, 2)
    ax.plot(t, e[:, 2], label="height [m]")
    ax.plot(t, -ve[:, 2], label="descent rate [m/s]")
    ax.plot(t, np.linalg.norm(ve[:, :2], axis=1), label="lateral speed [m/s]")
    ax.set_yscale("symlog", linthresh=10)
    ax.legend()
    ax.set(xlabel="t [s]")
    ax = fig.add_subplot(2, 2, 3)
    ax.plot(t, np.max(a["throttle"], axis=1), label="max throttle")
    ax.plot(t, a["legs"], label="legs deployed")
    ax.plot(t, tilt_deg(a["q_enu"]) / 90.0, label="tilt / 90 deg")
    ax.legend()
    ax.set(xlabel="t [s]")
    ax = fig.add_subplot(2, 2, 4)
    ax.plot(e[:, 0], e[:, 1])
    ax.plot(0, 0, "r+")
    if pad_radius:
        ax.add_patch(plt.Circle((0, 0), pad_radius, fill=False, color="r"))
    ax.set_aspect("equal")
    ax.set(xlabel="E [m]", ylabel="N [m]", title="ground track")
    for x in fig.axes[1:]:
        x.grid(alpha=0.3)
    return _save(fig, out)


def plot_belt(task, rec, out, title="Asteroid-belt traverse"):
    a = rec.arrays()
    r = a["r"]
    t = a["t"]
    i = rec.env
    fld = task.field
    m = fld.r[i] > 0
    P0, V0, R = fld.p0[i][m], fld.v0[i][m], fld.r[i][m]
    fig, ax = plt.subplots(2, 1, figsize=(11, 6), sharex=True)
    tm = t[len(t) // 2]
    P = P0 + V0 * tm
    for k, (ii, jj, lab) in enumerate(((0, 1, "y (along-track) [m]"), (0, 2, "z (normal) [m]"))):
        near = np.abs(P[:, 3 - jj] - np.interp(P[:, 0], r[:, 0], r[:, 3 - jj])) < 150
        for (pp, rr) in zip(P[near], R[near]):
            ax[k].add_patch(plt.Circle((pp[ii], pp[jj]), rr, color="#8d6e63", alpha=0.6, lw=0))
        ax[k].plot(r[:, ii], r[:, jj], "b-", lw=1.2, label="ship")
        ax[k].axvline(fld.p.entry_gap, color="k", ls=":", lw=0.8)
        ax[k].axvline(task.x_exit, color="g", ls=":", lw=0.8)
        ax[k].set(ylabel=lab)
        ax[k].set_ylim(-fld.p.corridor, fld.p.corridor)
        ax[k].set_aspect("auto")
    ax[0].set_title(title + " (rocks within 150 m of the path plane, at mid-traverse)")
    ax[1].set(xlabel="x (radial, traverse) [m]")
    return _save(fig, out)


def plot_route(task, plan, out, title=None):
    sys_ = task.system
    fig, ax = plt.subplots(figsize=(7.5, 7.5))
    t0 = plan.legs[0].t_dep if plan.legs else task.problem.window[0]
    t1 = plan.legs[-1].t_arr if plan.legs else t0 + 365 * DAY
    scale = AU if sys_.central.name == "sun" else 1e9
    unit = "AU" if scale == AU else "Gm"
    for name in sys_.primaries():
        T = sys_.period(name)
        ts = t0 + np.linspace(0, T, 300)
        p = sys_.position(name, ts) / scale
        ax.plot(p[:, 0], p[:, 1], color=sys_.body(name).color, lw=0.6, alpha=0.6)
    arcs = plan.trajectory(sys_)
    for k, (l, arc) in enumerate(zip(plan.legs, arcs)):
        ax.plot(arc[:, 0] / scale, arc[:, 1] / scale, "k-", lw=1.2)
        marks = ((l.frm, l.t_dep, "o"),) if k == 0 else ()
        for nm, tt, mk in marks + ((l.to, l.t_arr, "s"),):
            p = sys_.position(nm, tt) / scale
            ax.plot(p[0], p[1], mk, color=sys_.body(nm).color, ms=7, mec="k")
            ax.annotate(f"{nm}\n{_date(tt)}", (p[0], p[1]), fontsize=7, xytext=(4, 4), textcoords="offset points")
    ax.plot(0, 0, "*", color=sys_.central.color, ms=14, mec="k")
    ax.set_aspect("equal")
    ax.grid(alpha=0.3)
    s = plan.summary()
    ax.set(xlabel=f"x [{unit}]", ylabel=f"y [{unit}]",
           title=title or f"{' → '.join(plan.sequence)}  Δv {s['dv_total_ms'] / 1e3:.2f} km/s, "
                          f"{s['duration_days'] / 365.25:.1f} yr")
    return _save(fig, out)


def _date(t):
    from ..celestial.ephemeris import date_from_t
    return date_from_t(t)[:10]


def plot_deploy(task, out, env: int = 0, title="Constellation deployment"):
    sim = task.sim
    mu, R = task.mu, task.R
    i = env
    ks = np.nonzero(task.released[i])[0]
    fig, ax = plt.subplots(1, 2, figsize=(10, 4.8))
    th = np.linspace(0, 2 * np.pi, 200)
    ax[0].fill(R / 1e3 * np.cos(th), R / 1e3 * np.sin(th), color="#3b7dd8", alpha=0.3)
    te = sim.t[i]
    if len(ks):
        r, v = kepler.propagate(task.sat_r[i, ks], task.sat_v[i, ks], te - task.sat_t[i, ks], mu)
        # Orbit-plane coordinates of the first satellite's plane.
        h = np.cross(r[0], v[0])
        z = h / np.linalg.norm(h)
        x = r[0] / np.linalg.norm(r[0])
        y = np.cross(z, x)
        for k in range(len(ks)):
            pts = kepler.sample_orbit(r[k], v[k], mu, 200)
            ax[0].plot(pts @ x / 1e3, pts @ y / 1e3, lw=0.6)
            ax[0].plot(r[k] @ x / 1e3, r[k] @ y / 1e3, "o", ms=6)
            ax[0].annotate(f"sat {ks[k] + 1}", (r[k] @ x / 1e3, r[k] @ y / 1e3), fontsize=7)
        errs = task.slot_errors(np.eye(task.N, dtype=bool)[i])[0]
        ax[1].bar(ks + 1 - 0.2, errs["alt_err"] / 1e3, 0.4, label="altitude error [km]")
        ax[1].bar(ks + 1 + 0.2, np.degrees(errs["phase_err"]), 0.4, label="phase error [deg]")
        ax[1].axhline(0, color="k", lw=0.5)
        ax[1].legend()
        ax[1].set(xlabel="satellite", title="slot errors at the end of the episode")
    ax[0].set_aspect("equal")
    ax[0].set(xlabel="km", ylabel="km", title=title)
    return _save(fig, out)


def plot_training(runs: list[str], out, labels: list[str] | None = None, title="training"):
    """Learning curves from run directories: PPO runs (progress.csv: training
    success and return plus the periodic deterministic evaluations) and DAgger
    runs (history.json: evaluation after each iteration vs labelled samples)."""
    import csv
    import json
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    for k, run in enumerate(runs):
        lab = labels[k] if labels else pathlib.Path(run).name
        p = pathlib.Path(run) / "progress.csv"
        if not p.exists():
            h = json.loads((pathlib.Path(run) / "history.json").read_text())
            st = np.array([r["samples"] for r in h]) / 1e6
            l, = ax[0].plot(st, [r["success_rate"] for r in h], "s-", ms=4, lw=1.2, label=f"{lab} (eval)")
            ax[1].plot(st, [r["mean_return"] for r in h], "s-", ms=4, lw=1.2, color=l.get_color(), label=f"{lab} (eval)")
            continue
        rows = list(csv.DictReader(open(p)))
        if not rows:
            continue
        st = np.array([float(r["steps"]) for r in rows]) / 1e6
        ret = np.array([float(r["ep_return"]) for r in rows])
        suc = np.array([float(r["success_rate"]) for r in rows])
        ev = [(float(r["steps"]) / 1e6, float(r["eval_success"])) for r in rows if r["eval_success"] not in ("nan", "")]
        l, = ax[0].plot(st, suc, lw=1.2, label=f"{lab} (train)")
        if ev:
            e = np.array(ev)
            ax[0].plot(e[:, 0], e[:, 1], "o--", color=l.get_color(), ms=4, lw=0.8, label=f"{lab} (eval)")
        ax[1].plot(st, ret, lw=1.2, color=l.get_color(), label=lab)
    ax[0].set(xlabel="environment steps [M]", ylabel="success rate", title=title, ylim=(-0.02, 1.02))
    ax[1].set(xlabel="environment steps [M]", ylabel="episode return (mean of last 200)")
    for a in ax:
        a.grid(alpha=0.3)
        a.legend(fontsize=7)
    return _save(fig, out)
