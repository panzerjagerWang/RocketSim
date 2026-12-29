# SPDX-License-Identifier: BSD-3-Clause
"""Figure of a least-propellant route: only the bodies it touches, numbered encounters, one
colour per arc, and a zoom on the inner part when the route ends far beyond it."""
from __future__ import annotations

import numpy as np

from ..constants import AU, DAY
from .plots import _save, plt

LEG_COLOURS = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948")
SURFACE, INK, MUTED, ORBIT = "#fcfcfb", "#0b0b0b", "#52514e", "#c3c2b7"


def plot_flyto(problem, plan, out, title=None):
    """``plan`` from ``planning.min_fuel`` on the x-y plane of the system's frame."""
    from ..planning.min_fuel import _span, _stamp, propellant_used
    sys_ = problem.system
    scale, unit = (AU, "AU") if sys_.central.name == "sun" else (1e9, "Gm")
    arcs = [a / scale for a in plan.trajectory(sys_, n=500)]
    names = list(dict.fromkeys(plan.sequence))
    a_body = {n: float(sys_.members[n].orbit.a) / scale for n in names}
    reach = max(float(np.linalg.norm(a[:, :2], axis=1).max()) for a in arcs)
    near = [a_body[n] for n in names if a_body[n] < 0.4 * reach]
    zoom = 1.5 * max(near) if near and 1.5 * max(near) < 0.5 * reach else None

    fig, axes = plt.subplots(1, 2 if zoom else 1, figsize=(12.5, 7.4) if zoom else (7.5, 8.2), layout="constrained",
                             squeeze=False, facecolor=SURFACE, dpi=130)
    axes = axes[0]
    t0 = plan.legs[0].t_dep
    stops = [(plan.legs[0].frm, t0)] + [(l.to, l.t_arr) for l in plan.legs]
    for ax, lim in zip(axes, (1.08 * reach, zoom)):
        ax.set_facecolor(SURFACE)
        for n in names:
            p = sys_.position(n, t0 + np.linspace(0.0, sys_.period(n), 400)) / scale
            ax.plot(p[:, 0], p[:, 1], color=ORBIT, lw=0.8, zorder=1)
            if a_body[n] < lim:
                ax.annotate(n, (p[100, 0], p[100, 1]), fontsize=8, color=MUTED, xytext=(3, 3), textcoords="offset points")
        for k, arc in enumerate(arcs):
            ax.plot(arc[:, 0], arc[:, 1], color=LEG_COLOURS[k % len(LEG_COLOURS)], lw=1.6, zorder=2)
        for k, (n, t) in enumerate(stops):
            p = sys_.position(n, t) / scale
            if max(abs(p[0]), abs(p[1])) > lim:
                continue
            ax.plot(p[0], p[1], "o", ms=8, color=SURFACE, mec=INK, mew=1.2, zorder=3)
            ax.annotate(str(k), (p[0], p[1]), fontsize=8, color=INK, ha="left", va="bottom", xytext=(5, 4),
                        textcoords="offset points", zorder=4)
        ax.plot(0, 0, "*", color="#eda100", ms=11, mec=INK, mew=0.6, zorder=3)
        ax.set(xlim=(-lim, lim), ylim=(-lim, lim), xlabel=f"x [{unit}]", ylabel=f"y [{unit}]", aspect="equal")
        ax.grid(alpha=0.25, lw=0.5, color=ORBIT)
        ax.tick_params(colors=MUTED, labelsize=8)
        for s in ax.spines.values():
            s.set_color(ORBIT)
    if zoom:
        axes[1].set_title("inner part", fontsize=9, color=MUTED)
    handles = [plt.Line2D([], [], color=LEG_COLOURS[k % len(LEG_COLOURS)], lw=2.0) for k in range(len(arcs))]
    labels = [f"{k} → {k + 1}  {l.frm} → {l.to}   {_stamp(sys_, l.t_dep)} → {_stamp(sys_, l.t_arr)}   "
              f"{(l.t_arr - l.t_dep) / DAY:.0f} d, burn {l.dv_dep + l.dv_arr:.0f} m/s" for k, l in enumerate(plan.legs)]
    fig.legend(handles, labels, loc="outside lower center", ncol=2 if zoom else 1, frameon=False, fontsize=8, labelcolor=INK)
    fuel = propellant_used(problem.budget, plan.dv_total)
    burn = f"{fuel['total_kg']:.0f} kg of propellant" if fuel["feasible"] else f"{fuel['shortfall_ms']:.0f} m/s beyond the rocket"
    fig.suptitle(title or f"{' → '.join(plan.sequence)}\nΔv {plan.dv_total / 1e3:.2f} km/s, {burn}, {_span(sys_, plan.duration)}",
                 fontsize=11, color=INK)
    return _save(fig, out)
