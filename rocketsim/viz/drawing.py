# SPDX-License-Identifier: BSD-3-Clause
"""Side-profile drawing of a rocket design (the "robot model" figure):
outline per stage, propellant tanks, engines, aerosurfaces, legs, payload and
fairing, centre of mass and centre of pressure, plus the design table."""
from __future__ import annotations

import math
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Polygon, Rectangle  # noqa: E402

from ..vehicle import aero  # noqa: E402
from ..vehicle.model import VehicleModel  # noqa: E402
from ..vehicle.report import performance_report  # noqa: E402

C_OX, C_FUEL, C_ENG, C_FIN, C_LEG, C_PAY = "#4c78a8", "#f58518", "#5a5a5a", "#54a24b", "#9d755d", "#b279a2"


def _segment_profile(sg: aero.Segment, n: int = 24):
    s = np.linspace(sg.s0, sg.s1, n)
    if sg.kind in ("nose", "side_nose") and sg.shape == "ogive":
        r = aero.ogive_radius(sg.s1 - s, sg.r0, sg.s1 - sg.s0)
    else:
        r = sg.r0 + (sg.r1 - sg.r0) * (s - sg.s0) / max(sg.s1 - sg.s0, 1e-9)
    return s, r


def draw_rocket(vm: VehicleModel, ax=None, legs_deployed: bool = True, annotate: bool = True,
                horizontal: bool = True):
    """Draw configuration 0 of ``vm`` on ``ax`` (station along x if horizontal)."""
    if ax is None:
        _, ax = plt.subplots(figsize=(12, 3.2))
    spec = vm.spec
    segs = vm.aero.outlines[0]
    T = (lambda s, y: (s, y)) if horizontal else (lambda s, y: (y, s))
    for sg in segs:
        s, r = _segment_profile(sg)
        st_color = spec.stages[sg.element].color if sg.element >= 0 else "#f0f0f0"
        yc = sg.y
        pts = [T(si, yc + ri) for si, ri in zip(s, r)] + [T(si, yc - ri) for si, ri in zip(s[::-1], r[::-1])]
        ax.add_patch(Polygon(pts, closed=True, fc=st_color, ec="#333333", lw=0.8, zorder=2))
    # Tanks (propellant at load).
    M, cm, _ = vm.mass_properties(np.array([0]), vm.el_prop0[None], vm.el_rcs_cap[None])
    mt = vm.el_prop0[vm.t_el] * vm.t_frac
    h = mt / (vm.t_rho * vm.t_area)
    for k in range(len(vm.t_el)):
        is_ox = vm.t_rho[k] > 1000
        x0, w = vm.t_bottom[k], h[k]
        R = vm.t_R[k] * 0.92
        xy = T(x0, vm.t_y[k] - R) if horizontal else T(x0, vm.t_y[k] - R)
        if horizontal:
            ax.add_patch(Rectangle((x0, vm.t_y[k] - R), w, 2 * R, fc=C_OX if is_ox else C_FUEL, alpha=0.55,
                                   ec="none", zorder=3))
        else:
            ax.add_patch(Rectangle((vm.t_y[k] - R, x0), 2 * R, w, fc=C_OX if is_ox else C_FUEL, alpha=0.55,
                                   ec="none", zorder=3))
    # Engines: bell from gimbal point to exit.
    e = vm.engines
    for i in range(e.count):
        el = e.element[i]
        p, x = e.pos[i], e.exit_pos[i]
        re = 0.5 * max(math.sqrt(max(e.exit_area[i], 0.01) / math.pi) * 2, 0.3)
        rt = 0.25 * re
        y = p[1]
        pts = [T(p[0], y - rt), T(x[0], y - re), T(x[0], y + re), T(p[0], y + rt)]
        ax.add_patch(Polygon(pts, closed=True, fc=C_ENG, ec="#222", lw=0.5, zorder=1, alpha=0.9))
    # Fins.
    f = vm.fins
    for j in range(f.count):
        el = f.element[j]
        st = spec.stages[el]
        ey = f.e_span[j, 1]
        if abs(ey) < 0.3:
            continue  # out-of-plane fin
        fs = None
        for fsp in st.fins:
            if st.s0 + fsp.station == f.pos[j, 0] or abs(st.s0 + fsp.station - f.pos[j, 0]) < 1e-6:
                fs = fsp
        span = fs.span if fs else 1.0
        chord = fs.chord if fs else 1.0
        root = f.pos[j, 1] - np.sign(ey) * 0.5 * span
        col = {0: C_FIN, 1: "#2f2f2f", 2: "#7f7f7f"}[int(f.kind[j])]
        if horizontal:
            ax.add_patch(Rectangle((f.pos[j, 0] - 0.5 * chord, min(root, root + np.sign(ey) * span)), chord, span,
                                   fc=col, ec="#222", lw=0.5, zorder=4, alpha=0.85,
                                   hatch="xx" if f.kind[j] == 1 else None))
    # Legs.
    if vm.legs is not None:
        lg = vm.legs
        st = spec.stages[lg.element]
        attach_s = st.s0 + st.legs.attach_station
        feet = lg.foot_deployed if legs_deployed else lg.foot_stowed
        for k in range(lg.count):
            fy = feet[k, 1]
            if abs(fy) < 0.2 * abs(feet[:, 1]).max() + 1e-6:
                continue
            ry = np.sign(fy) * st.radius
            ax.plot(*zip(T(attach_s, ry), T(feet[k, 0], fy)), color=C_LEG, lw=2.2, zorder=5)
            ax.plot(*T(feet[k, 0], fy), marker="o", ms=4, color=C_LEG, zorder=5)
    # Payload items.
    for k in range(vm.n_pay):
        it = spec.payload.items[k]
        if horizontal:
            ax.add_patch(Rectangle((it.station - 0.5 * it.length, -0.5 * it.diameter), it.length, it.diameter,
                                   fc=C_PAY, alpha=0.35, ec=C_PAY, ls="--", lw=0.8, zorder=3))
    rep = performance_report(vm)
    s_cm = float(cm[0, 0])
    s_cp = rep["configs"][0]["cp_station_m"]
    if annotate:
        ax.plot(*T(s_cm, 0.0), marker="o", ms=9, mfc="white", mec="k", zorder=6)
        ax.plot(*T(s_cm, 0.0), marker="+", ms=9, color="k", zorder=7)
        if np.isfinite(s_cp):
            ax.plot(*T(s_cp, 0.0), marker="o", ms=7, mfc="#e45756", mec="k", zorder=6)
        ax.set_title(f"{spec.name}: {rep['gross_mass_kg'] / 1e3:.1f} t, {spec.length:.1f} m, "
                     f"total Δv {rep['total_dv_vac_ms']:.0f} m/s, lift-off T/W {rep['liftoff_twr']:.2f}  "
                     f"(○ CoM, ● CP)", fontsize=9)
    ax.set_aspect("equal")
    ax.autoscale_view()
    lo, hi = vm.aero.s_bot[0] - 3, spec.length + 2
    rmax = max(abs(vm.aero.strip_y[0]).max() + vm.aero.D_ref[0], vm.aero.D_ref[0]) + (
        float(np.abs(vm.legs.foot_deployed[:, 1:]).max()) if vm.legs is not None else 0)
    if horizontal:
        ax.set_xlim(lo, hi)
        ax.set_ylim(-rmax, rmax)
        ax.set_xlabel("station from the aft end [m]")
    ax.grid(alpha=0.2)
    return ax


def design_figure(rocket, out: str | pathlib.Path):
    """Profile + table of a rocket design."""
    vm = rocket if isinstance(rocket, VehicleModel) else VehicleModel(rocket)
    rep = performance_report(vm)
    fig = plt.figure(figsize=(13, 6.2))
    gs = fig.add_gridspec(2, 1, height_ratios=[1.3, 1.0], hspace=0.25)
    ax = fig.add_subplot(gs[0])
    draw_rocket(vm, ax)
    ax2 = fig.add_subplot(gs[1])
    ax2.axis("off")
    cols = ["configuration", "m0 [t]", "mf [t]", "burn [s]", "T/W", "Δv vac [m/s]", "CoM [m]", "CP [m]", "SM [cal]"]
    rows = []
    for c in rep["configs"]:
        twr = c["twr_sl"] if c["config"] == 0 and c["twr_sl"] > 0 else c["twr_vac"]
        rows.append([c["name"][:40], f"{c['mass_ignition_kg'] / 1e3:.1f}", f"{c['mass_burnout_kg'] / 1e3:.1f}",
                     f"{c['burn_time_s']:.0f}", f"{twr:.2f}", f"{c['dv_vac_ms']:.0f}", f"{c['cm_station_m']:.1f}",
                     f"{c['cp_station_m']:.1f}", f"{c['static_margin_cal']:.2f}"])
    tb = ax2.table(cellText=rows, colLabels=cols, loc="upper center", cellLoc="center")
    tb.auto_set_font_size(False)
    tb.set_fontsize(8)
    tb.scale(1, 1.3)
    txt = "\n".join(rep["warnings"][:3])
    if txt:
        ax2.text(0.0, 0.05, txt, fontsize=8, color="#b03030", transform=ax2.transAxes)
    out = pathlib.Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out
