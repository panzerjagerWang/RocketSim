# SPDX-License-Identifier: BSD-3-Clause
"""Design report of a rocket: masses, staging delta-v, thrust-to-weight,
burn times, centre of mass and static margin — the numbers a designer checks
before flying anything."""
from __future__ import annotations

import numpy as np

from ..constants import G0, P0


def _phase_dv(model, cfg: int, p_amb: float, fill: np.ndarray, rcs: np.ndarray, pay_on: np.ndarray,
              fairing_on: float):
    """Delta-v of one configuration burning all active engines at full throttle.

    Side boosters and the core burn together; the phase ends when the first of
    them runs dry (side boosters are then dropped by the next configuration).
    Returns (dv, burn time, propellant used per element, m0, mf, thrust0).
    """
    e = model.engines
    act = model.eng_active[cfg]
    thrust = np.maximum(e.thrust_vac * e.max_throttle - p_amb * e.exit_area, 0.0) * act
    mdot = e.mdot_max * e.max_throttle * act
    L = model.n_el
    mdot_el = np.zeros(L)
    np.add.at(mdot_el, e.element, mdot)
    burning = mdot_el > 0
    if not burning.any():
        # (A coasting configuration: an entry vehicle's heat shield at the bottom.)
        M0, _, _ = model.mass_properties(np.array([cfg]), fill[None], rcs[None], pay_on[None], np.array([fairing_on]))
        return 0.0, 0.0, np.zeros(L), float(M0[0]), float(M0[0]), 0.0
    t_dry = np.where(burning, fill / np.maximum(mdot_el, 1e-12), np.inf)
    tb = float(t_dry.min())
    used = mdot_el * tb
    M0, _, _ = model.mass_properties(np.array([cfg]), fill[None], rcs[None], pay_on[None], np.array([fairing_on]))
    m0 = float(M0[0])
    mf = m0 - float(used.sum())
    F = float(thrust.sum())
    isp = F / (float(mdot.sum()) * G0)
    dv = isp * G0 * np.log(m0 / mf)
    return float(dv), tb, used, m0, mf, F


def performance_report(model, payload_on: bool = True, fairing_jettison_cfg: int | None = None) -> dict:
    spec = model.spec
    fill = model.el_prop0.copy()
    rcs = model.el_rcs_cap.copy()
    pay_on = np.ones(model.n_pay) * (1.0 if payload_on else 0.0)
    fairing = 1.0
    stages = []
    total_dv_vac = 0.0
    total_dv_mix = 0.0
    for c in range(model.n_cfg):
        if fairing_jettison_cfg is not None and c >= fairing_jettison_cfg:
            fairing = 0.0
        p_amb = P0 if c == 0 else 0.0
        dv_vac, tb, used, m0, mf, F_vac = _phase_dv(model, c, 0.0, fill, rcs, pay_on, fairing)
        dv_sl, _, _, _, _, F_sl = _phase_dv(model, c, P0, fill, rcs, pay_on, fairing)
        M, cm, I = model.mass_properties(np.array([c]), fill[None], rcs[None], pay_on[None], np.array([fairing]))
        g = model.aero
        margin = g.static_margin(c, float(cm[0, 0]), fins=model.fins, fin_mask=model.fin_attached[c]) \
            if model.fins.count else g.static_margin(c, float(cm[0, 0]))
        act_names = [spec.stages[i].name for i in np.nonzero(model.active[c])[0]]
        stages.append({
            "config": c, "name": model.config_names[c], "burning": act_names,
            "mass_ignition_kg": m0, "mass_burnout_kg": mf, "burn_time_s": tb,
            "thrust_vac_kN": F_vac / 1e3, "thrust_sl_kN": F_sl / 1e3,
            "twr_vac": F_vac / (m0 * G0), "twr_sl": F_sl / (m0 * G0),
            "dv_vac_ms": dv_vac, "dv_sl_ms": dv_sl,
            "cm_station_m": float(cm[0, 0]), "inertia_kgm2": np.diag(I[0]).tolist(),
            "cp_station_m": margin["s_cp"], "static_margin_cal": margin["margin_cal"],
            "length_m": float(g.length[c]), "ref_diameter_m": float(g.D_ref[c]),
        })
        total_dv_vac += dv_vac
        total_dv_mix += dv_sl if c == 0 else dv_vac
        fill = fill - used
        # Elements dropped by the next configuration lose their propellant.
        if c + 1 < model.n_cfg:
            fill = fill * model.attached[c + 1]
    els = []
    for i, st in enumerate(spec.stages):
        els.append({"name": st.name, "mount": st.mount, "count": st.count, "length_m": st.length,
                    "diameter_m": st.diameter, "dry_mass_kg": st.dry_mass(),
                    "propellant_kg": st.propellant_mass,
                    "propellant": st.tanks.propellant.name if st.tanks else None,
                    "engines": st.num_engines * st.count,
                    "groups": st.groups, "fins": sum(len(f.angles()) for f in st.fins) * st.count,
                    "legs": st.legs.count if st.legs else 0, "rcs": bool(st.rcs)})
    return {
        "name": spec.name, "description": spec.description,
        "gross_mass_kg": model.wet_mass(0), "length_m": spec.length,
        "payload_kg": float(model.pay_m.sum()), "fairing_kg": float(model.fair_m),
        "elements": els, "configs": stages,
        "total_dv_vac_ms": total_dv_vac, "total_dv_sl_first_ms": total_dv_mix,
        "liftoff_twr": stages[0]["twr_sl"],
        "engines": model.engines.names,
        "warnings": _warnings(model, stages),
    }


def _warnings(model, stages) -> list[str]:
    w = []
    if 0.0 < stages[0]["twr_sl"] < 1.15:
        w.append(f"lift-off thrust-to-weight {stages[0]['twr_sl']:.2f} < 1.15: the rocket may not "
                 "clear the tower")
    for s in stages:
        if s["static_margin_cal"] < 0 and s["config"] == 0 and not np.isnan(s["static_margin_cal"])                 and stages[0]["twr_sl"] > 0:
            w.append(f"config {s['config']} is aerodynamically unstable (static margin "
                     f"{s['static_margin_cal']:.2f} cal) — it relies on thrust vectoring")
    e = model.engines
    if np.any(model.eng_active[0] & (e.p_max < 5e4)):
        w.append("vacuum-nozzle engines fire at lift-off (flow separation at sea level)")
    if model.legs is not None and e.count:
        m_land = model.legs_landing_mass
        c_land = int(np.nonzero(model.bottom == model.legs.element)[0][-1])
        act = model.eng_active[c_land]
        tmin = float(np.min(np.where(act, e.thrust_vac * e.min_throttle, np.inf)))
        if tmin / (m_land * G0) > 1.0:
            w.append(f"one engine at minimum throttle gives T/W {tmin / (m_land * G0):.2f} > 1 at landing "
                     "mass: the landing cannot hover (hoverslam required)")
    return w


def format_report(rep: dict) -> str:
    lines = [f"{rep['name']}  —  gross mass {rep['gross_mass_kg'] / 1e3:.1f} t, length {rep['length_m']:.1f} m, "
             f"payload {rep['payload_kg'] / 1e3:.2f} t"]
    if rep["description"]:
        lines.append("  " + rep["description"].strip().replace("\n", " ")[:160])
    lines.append("")
    lines.append(f"{'config':<34}{'m0 [t]':>9}{'mf [t]':>9}{'tb [s]':>8}{'T/W':>7}{'dv vac':>9}{'CoM':>7}{'SM cal':>8}")
    for s in rep["configs"]:
        twr = s["twr_sl"] if (s["config"] == 0 and s["twr_sl"] > 0) else s["twr_vac"]
        lines.append(f"{s['name'][:33]:<34}{s['mass_ignition_kg'] / 1e3:9.1f}{s['mass_burnout_kg'] / 1e3:9.1f}"
                     f"{s['burn_time_s']:8.1f}{twr:7.2f}{s['dv_vac_ms']:9.0f}{s['cm_station_m']:7.1f}"
                     f"{s['static_margin_cal']:8.2f}")
    if rep["liftoff_twr"] > 0:
        lines.append(f"total delta-v (vacuum) {rep['total_dv_vac_ms']:.0f} m/s; with sea-level first phase "
                     f"{rep['total_dv_sl_first_ms']:.0f} m/s; lift-off T/W {rep['liftoff_twr']:.2f}")
    else:
        lines.append(f"total delta-v (vacuum) {rep['total_dv_vac_ms']:.0f} m/s (space vehicle: its engines "
                     f"cannot run at sea-level pressure)")
    for w in rep["warnings"]:
        lines.append("WARNING: " + w)
    return "\n".join(lines)
