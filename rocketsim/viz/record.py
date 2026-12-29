# SPDX-License-Identifier: BSD-3-Clause
"""Episode recording for plots and the 3-D web viewer.

``Recorder`` attaches to a task and samples one environment every
``every`` physics steps; ``episode_json`` turns the record into the scene file
the web viewer replays (vehicle geometry + frames + mission scenery).
"""
from __future__ import annotations

import json
import pathlib

import numpy as np

from ..mathx import quat_from_matrix, quat_rotate_inv, quat_to_matrix


class Recorder:
    def __init__(self, task, env: int = 0, every: int = 1, forces: bool = True):
        self.task = task
        self.env = env
        self.every = every
        self.forces = forces          # itemised forces per frame, for the force arrows of the viewer
        self.k = 0
        self.frames: list[dict] = []
        self.events: list[dict] = []
        self.releases: list[dict] = []
        self.episode_done = False
        task.recorders.append(self)

    def __call__(self, task, kind, mask):
        if kind == "reset":
            if mask is None or mask[self.env]:
                if self.frames:
                    self.episode_done = True
                if not self.episode_done:
                    self._snap()
            return
        if self.episode_done:
            return
        self.k += 1
        if self.k % self.every == 0:
            self._snap()

    def _snap(self):
        t, i = self.task, self.env
        sim = t.sim
        d = sim.diag
        sf = d["specific_force_body"][i]
        f = {"t": float(sim.t[i]), "r": sim.r[i].tolist(), "v": sim.v[i].tolist(), "q": sim.q[i].tolist(),
             "w": sim.w[i].tolist(), "cfg": int(sim.cfg[i]), "alt": float(d["altitude"][i]),
             "speed": float(np.linalg.norm(sim.v[i])), "mach": float(d["mach"][i]), "qdyn": float(d["q"][i]),
             "thrust": float(d["thrust"][i]), "mass": float(d["mass"][i]),
             # The CoM's station above the base [m]: the viewer places the model by it (a
             # booster with its tanks drained sits ~6 m lower than the full-stack station).
             "cm": float(d["cm"][i, 0]),
             "throttle": sim.throttle[i].round(3).tolist(), "gimbal": sim.gimbal[i].round(3).tolist(),
             "fins": sim.fin[i].round(3).tolist(), "legs": float(sim.legs[i]), "chute": float(sim.chute[i]),
             "chute_state": int(sim.chute_state[i]),
             "prop": sim.prop[i].round(1).tolist(), "fairing": float(sim.fairing_on[i]),
             "pay": sim.pay_on[i].tolist(), "heat": float(d["heat_flux"][i]),
             "base_T": float(d["base_temp"][i]) if "base_temp" in d else 290.0,
             # For the renderer and the telemetry overlay: ambient pressure (plume
             # expansion), RCS firing, ullage, sensed acceleration, slosh, settling.
             "p_amb": float(d["p_amb"][i]), "alpha": float(d["alpha"][i]),
             "rcs": sim.cmd_rcs[i].round(2).tolist(), "ullage": bool(sim.ullage[i]),
             "g_load": float(np.linalg.norm(sf) / 9.80665), "ax_g": float(sf[0] / 9.80665),
             "slosh": float(np.abs(sim.slosh_s[i]).max()) if sim.K else 0.0,
             "unsettled": float(sim.unsettled[i].max()), "heat_load": float(sim.heat_load[i]),
             "bend": float(np.linalg.norm(sim.eta[i])), "bend_hz": float(d.get("bending_freq", np.zeros(sim.N))[i]),
             # Plume-surface interaction: dust optical depth, crater depth at its centre.
             "dust": float(sim.dust_tau[i]), "crater": float(sim.crater_d[i, 0])}
        if self.forces:
            # Forces on the vehicle in body axes [N], from the simulator's itemised diag: thrust, aerodynamics
            # (body and fins), RCS, gravity (mass times the gravitational acceleration), ground contact, slosh.
            qi = sim.q[i:i + 1]
            vec = lambda a: [round(float(x), 1) for x in a]  # noqa: E731
            fo = {"thrust": vec(d["F_thrust"][i]), "aero": vec(d["F_aero"][i]), "rcs": vec(d["F_rcs"][i]),
                  "gravity": vec(float(d["mass"][i]) * quat_rotate_inv(qi, d["gravity"][i:i + 1])[0])}
            if "F_contact" in d:
                fo["contact"] = vec(quat_rotate_inv(qi, d["F_contact"][i:i + 1])[0])
            if "F_slosh" in d:
                fo["slosh"] = vec(d["F_slosh"][i])
            f["forces"] = fo
        if sim.world.site is not None:
            pe, ve, Renu = sim.local_state()
            f["enu"] = pe[i].tolist()
            f["venu"] = ve[i].tolist()
            f["q_enu"] = quat_from_matrix(Renu[i]).tolist()
            f["speed_rel"] = float(np.linalg.norm(ve[i]))
        self.frames.append(f)
        self._grab_releases()

    def _grab_releases(self):
        """Stages, fairings and payloads that left the vehicle, in the frame of
        the scene, for the viewer to fly on ballistically."""
        sim, i = self.task.sim, self.env
        for rel in sim.releases:
            if rel.env != i or any(abs(o["t"] - rel.t) < 1e-9 and o["kind"] == rel.kind and o["index"] == rel.index
                                   for o in self.releases):
                continue
            o = {"t": rel.t, "kind": rel.kind, "index": rel.index, "mass": rel.mass, "w": rel.w.tolist()}
            if sim.world.site is not None:
                tt = np.array([rel.t])
                pe, ve = sim.world.inertial_to_enu(rel.r[None], rel.v[None], tt)
                Renu = sim.world.enu_matrix_inertial(tt)[0] @ quat_to_matrix(rel.q[None])[0]
                o.update(enu=pe[0].tolist(), venu=ve[0].tolist(), q_enu=quat_from_matrix(Renu[None])[0].tolist())
            else:
                o.update(r=rel.r.tolist(), v=rel.v.tolist(), q=rel.q.tolist())
            o.update(rel.extra if rel.kind != "stage" else {"elements": rel.extra.get("elements", [])})
            self.releases.append(o)

    def arrays(self) -> dict[str, np.ndarray]:
        keys = self.frames[0].keys() if self.frames else []
        out = {}
        for k in keys:
            try:
                out[k] = np.array([fr[k] for fr in self.frames])
            except (ValueError, TypeError):
                pass
        return out


def _rocket_geometry(vm) -> dict:
    """Vehicle description for the viewer: outline segments per configuration,
    engines, fins, legs, payload items (station coordinates, metres)."""
    segs = []
    for c, outline in enumerate(vm.aero.outlines):
        segs.append([{"s0": s.s0, "s1": s.s1, "r0": s.r0, "r1": s.r1, "y": s.y, "z": s.z, "kind": s.kind,
                      "shape": s.shape, "element": s.element,
                      "color": vm.spec.stages[s.element].color if s.element >= 0 else "#f2f2f2"} for s in outline])
    e = vm.engines
    # Engine types in the order of VehicleModel._build_engines (for the plume look).
    types = []
    for st in vm.spec.stages:
        for mnt in st.engines:
            for _ in mnt.layout_positions():
                types += [mnt.engine] * st.count
    eng = []
    for k in range(e.count):
        et = types[k] if k < len(types) else None
        vac = bool(et is not None and et.thrust_sl is None and et.max_ambient_pressure < 6e4)
        eng.append({"pos": e.pos[k].tolist(), "exit": e.exit_pos[k].tolist(),
                    "exit_r": float(0.5 * et.exit_diameter) if et is not None else
                    float(np.sqrt(max(e.exit_area[k], 0.02) / np.pi)),
                    "element": int(e.element[k]), "gimbaled": bool(e.gimbaled[k]), "gimbal_max": float(e.gimbal_max[k]),
                    "propellant": et.propellant if et is not None else "kerolox", "vacuum": vac,
                    # Nozzle exit pressure (sets the plume expansion against the ambient).
                    "p_exit": 7.0e3 if vac else 7.0e4,
                    # Exhaust velocity (the co-flowing air slows the jet's mixing layer).
                    "v_exit": float(et.isp_vac * 9.80665) if et is not None else 3000.0})
    tanks = []
    for i, st in enumerate(vm.spec.stages):
        if st.tanks is None:
            tanks.append(None)
            continue
        p = st.tanks.propellant
        tanks.append({"propellant": p.name, "oxidizer": p.oxidizer, "fuel": p.fuel, "mixture_ratio": p.mixture_ratio,
                      "capacity": float(vm.el_prop_cap[i]), "loaded": float(vm.el_prop0[i])})
    rcs = [{"element": i, "stations": [float(s) for s in vm.rcs_st[i] if np.isfinite(s)], "radius": float(vm.rcs_R[i]),
            "type": st.rcs.type} for i, st in enumerate(vm.spec.stages) if st.rcs]
    f = vm.fins
    fins = [{"pos": f.pos[k].tolist(), "span_dir": f.e_span[k].tolist(), "area": float(f.area[k]),
             "kind": int(f.kind[k]), "element": int(f.element[k])} for k in range(f.count)]
    legs = None
    if vm.legs is not None:
        lg = vm.legs
        st = vm.spec.stages[lg.element]
        legs = {"element": lg.element, "deployed": lg.foot_deployed.tolist(), "stowed": lg.foot_stowed.tolist(),
                "attach": float(st.s0 + st.legs.attach_station), "radius": st.radius}
    pay = [{"name": it.name, "station": it.station, "length": it.length, "diameter": it.diameter}
           for it in vm.spec.payload.items]
    fair = None
    if vm.spec.payload.fairing:
        fr = vm.spec.payload.fairing
        fair = {"base": vm.spec.payload.base, "length": fr.length, "diameter": fr.diameter}
    stages = [{"name": st.name, "s0": st.s0, "length": st.length, "radius": st.radius, "mount": st.mount,
               "heat_shield": {"cd": st.heat_shield.cd} if st.heat_shield is not None else None,
               "parachute": {"cd_area": st.parachute.cd_area, "station": st.s0 + (st.parachute.station if st.parachute.station >= 0 else st.length)} if st.parachute else None,
               "color": st.color} for st in vm.spec.stages]
    return {"name": vm.spec.name, "configs": vm.config_names, "outline": segs, "engines": eng, "fins": fins,
            "legs": legs, "payload": pay, "fairing": fair, "length": vm.spec.length,
            "tanks": tanks, "rcs": rcs, "stages": stages, "serial": [int(x) for x in vm.serial],
            "attached": vm.attached.tolist(), "cm_station": [float(x) for x in
                                                             vm.mass_properties(np.arange(vm.n_cfg), np.tile(vm.el_prop0, (vm.n_cfg, 1)),
                                                                                np.tile(vm.el_rcs_cap, (vm.n_cfg, 1)))[1][:, 0]]}


def mission_events(frames: list[dict], task_name: str) -> list[dict]:
    """Webcast-style timeline of an episode: liftoff, Mach 1, max-Q, engine
    cutoffs and ignitions, stage and fairing separation, payload deploy, the
    named burns of a return, leg deployment, parachute and touchdown."""
    ev: list[dict] = []
    if len(frames) < 2:
        return ev

    def add(t, label):
        ev.append({"t": float(t), "label": label})
    t0 = frames[0]["t"]
    firing = [f["thrust"] > 0 for f in frames]
    launch = task_name == "launch"
    if launch:
        for f in frames:
            if f["thrust"] > 0 and f.get("speed_rel", f["speed"]) > 0.5:
                add(f["t"], "LIFTOFF")
                break
        for f in frames:
            if f["mach"] >= 1.0 and f["alt"] > 1000:
                add(f["t"], "MACH 1")
                break
    q = [f["qdyn"] for f in frames]
    k = int(np.argmax(q))
    if q[k] > 2000 and launch:
        add(frames[k]["t"], "MAX-Q")
    ses = seco = 0
    burns = 0
    for a, b, fa, fb in zip(frames[:-1], frames[1:], firing[:-1], firing[1:]):
        if b["cfg"] > a["cfg"]:
            add(b["t"], "STAGE SEP")
        if a["fairing"] > 0 and b["fairing"] <= 0:
            add(b["t"], "FAIRING SEP")
        if sum(b["pay"]) < sum(a["pay"]):
            add(b["t"], "PAYLOAD DEPLOY")
        if a["legs"] <= 0 < b["legs"]:
            add(b["t"], "LEGS DEPLOY")
        if a["chute"] <= 0 < b["chute"]:
            add(b["t"], "CHUTE DEPLOY")
        if launch:
            if fa and not fb:
                if a["cfg"] == 0 and frames[0]["cfg"] == 0:
                    add(b["t"], "MECO")
                else:
                    seco += 1
                    add(b["t"], f"SECO-{seco}")
            if fb and not fa and b["cfg"] > 0:
                ses += 1
                add(b["t"], f"SES-{ses}")
        elif fb and not fa:
            burns += 1
            h = b["alt"]
            if task_name == "recovery":
                climbing = b.get("venu", [0, 0, 0])[2] > 0
                name = "BOOSTBACK BURN" if climbing else "ENTRY BURN" if h > 15e3 else "LANDING BURN"
            elif task_name == "landing":
                name = "DESCENT BURN" if h > 3000 else "LANDING BURN"
            else:
                name = f"BURN {burns}"
            add(b["t"], name)
        elif fa and not fb and task_name in ("recovery", "landing", "belt", "deploy"):
            add(b["t"], "ENGINE CUTOFF")
    if task_name in ("recovery", "landing"):
        last = frames[-1]
        if last.get("speed_rel", last["speed"]) < 3.0 and last["alt"] < 200.0:
            add(last["t"], "TOUCHDOWN")
    ev.sort(key=lambda e: e["t"])
    # Merge a cutoff immediately followed by an ignition (throttle chatter).
    out = []
    for e in ev:
        if out and e["label"] == out[-1]["label"] and e["t"] - out[-1]["t"] < 1.0:
            continue
        out.append(e)
    for e in out:
        e["t_rel"] = e["t"] - t0
    return out


def episode_json(task, rec: Recorder, path: str | pathlib.Path | None = None, extra: dict | None = None) -> dict:
    """Scene file for the web viewer."""
    sim = task.sim
    vm = sim.vm
    w = sim.world
    scene: dict = {"task": task.name, "preset": task.preset}
    if w.site is not None:
        scene["frame"] = "enu"
        site = w.site
        scene["site"] = site.describe()
        scene["body"] = w.body.name
        scene["body_radius"] = w.body.radius          # (the ground's curvature in the viewer)
        if site.terrain is not None and not site.terrain.flat:
            ter = site.terrain
            tile = int(sim.tile[rec.env])
            step = max(1, ter.n // 160)
            hz = ter.h[tile, ::step, ::step]
            scene["terrain"] = {"half": ter.half, "n": int(hz.shape[0]), "heights": np.round(hz, 2).tolist()}
            if rec.frames:
                # Full resolution within 100 m of where the vehicle ended (the ground its
                # legs stand on, with the boulders and small craters the coarse grid drops).
                e_end, n_end = rec.frames[-1]["enu"][0], rec.frames[-1]["enu"][1]
                j0 = int(np.clip(np.floor((e_end - 100.0 + ter.half) / ter.res), 0, ter.n - 2))
                i0 = int(np.clip(np.floor((n_end - 100.0 + ter.half) / ter.res), 0, ter.n - 2))
                m = int(np.ceil(200.0 / ter.res)) + 1
                loc = ter.h[tile, i0:i0 + m, j0:j0 + m]
                scene["terrain_local"] = {"e0": float(j0 * ter.res - ter.half), "n0": float(i0 * ter.res - ter.half),
                                          "res": float(ter.res), "heights": np.round(loc, 3).tolist()}
        reg = getattr(w.body, "regolith", None)
        if reg is not None and reg.rock_k:
            # The rocks the physics uses (cumulative area F(D) = k exp(-q D)), drawn
            # around the landing point by the viewer.
            scene["rocks_sfd"] = {"k": float(reg.rock_k), "q": float(reg.rock_q_of_k()), "d_min": float(reg.rock_dmin)}
    elif task.name == "belt":
        scene["frame"] = "hill"
        fld = task.field
        i = rec.env
        m = fld.r[i] > 0
        # Rocks near the flown path only (keeps the file small).
        keep = m.copy()
        if rec.frames:
            path_pts = np.array([f["r"] for f in rec.frames])
            dmin = np.full(m.sum(), np.inf)
            P = fld.p0[i][m]
            for pp in path_pts[:: max(1, len(path_pts) // 60)]:
                dmin = np.minimum(dmin, np.linalg.norm(P - pp, axis=1))
            kk = np.nonzero(m)[0][dmin < 900.0]
            keep = np.zeros_like(m)
            keep[kk] = True
        scene["rocks"] = {"p0": np.round(fld.p0[i][keep], 1).tolist(), "v": np.round(fld.v0[i][keep], 3).tolist(),
                          "r": np.round(fld.r[i][keep], 2).tolist(), "n": fld.p.n,
                          "corridor": fld.p.corridor, "x_exit": float(task.x_exit), "entry": fld.p.entry_gap}
    else:
        scene["frame"] = "inertial"
        if w.body is not None:
            scene["body"] = w.body.name
            scene["body_radius"] = w.body.radius
    if w.site is not None and w.site.platform is not None:
        pl = w.site.platform
        scene["site"]["platform"].update(
            deck_height=pl.deck_height, heave_amp=pl.heave_amp, heave_period=pl.heave_period,
            roll_amp_deg=pl.roll_amp_deg, roll_period=pl.roll_period,
            pitch_amp_deg=getattr(pl, "pitch_amp_deg", 0.0), pitch_period=pl.pitch_period,
            phase=float(sim.deck_phase[rec.env]))
    scene["g"] = float(w.body.surface_gravity()) if w.body is not None else 0.0
    if w.wind.active:
        # The steady wind of this environment (its dispersed direction and
        # strength), for the drift of the exhaust trail.
        wm = w.wind
        scene["wind"] = {"surface": wm.surface_speed * float(sim.wind_scale[rec.env]),
                         "peak": wm.peak_speed * float(sim.wind_scale[rec.env]),
                         "jet_alt": wm.jet_altitude, "jet_width": wm.jet_width,
                         "dir_deg": float(np.degrees(sim.wind_dir[rec.env])), "veer_deg_per_km": wm.veer_deg_per_km}
    cc = getattr(task, "catch", None)
    if cc:
        # A tower catch: the tower as [east, north, half width, height] [m] about the catch point,
        # the arms' height above the site, the catch points' station on the stage and the arms' reach.
        scene["catch"] = {"tower": [float(x) for x in cc["tower"]], "arm_height": float(cc["arm_height"]),
                          "station": float(task.catch_s), "radius": float(cc.get("radius", 3.0))}
    data = {"rocket": _rocket_geometry(vm), "scene": scene, "frames": rec.frames,
            "events": mission_events(rec.frames, task.name), "releases": rec.releases, **(extra or {})}
    if path is not None:
        p = pathlib.Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(data))
    return data
