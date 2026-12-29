"""Record environment ENV of a deployment episode (task "deploy") under its baseline and
write the scene file (OUT.json: inertial frame, the stage's frames through every coast and
the satellites as released objects) and the satellites' motion relative to the stage in
its local orbital frame (OUT_lvlh.png and OUT_lvlh.json: radial up, along-track ahead,
cross-track; two-body from each release to check_orbits orbits after the last).

    python scripts/record_deploy.py PRESET SEED OUT [--env I]
"""
import json
import pathlib
import sys

import numpy as np

from rocketsim.orbits import kepler
from rocketsim.tasks import make
from rocketsim.viz.record import Recorder, episode_json

args = sys.argv[1:]
env = 0
if "--env" in args:
    k = args.index("--env")
    env = int(args[k + 1])
    args = args[:k] + args[k + 2:]
preset, seed, out = args[0], int(args[1]), pathlib.Path(args[2])
out.parent.mkdir(parents=True, exist_ok=True)

task = make("deploy", num_envs=env + 1, seed=seed, preset=preset)
task.autoreset = False
obs, _ = task.reset(seed=seed)
pilot = task.baseline()
pilot.reset(np.ones(task.N, dtype=bool))
rec = Recorder(task, env=env, every=1)
ep = None
while not task.done[env]:
    obs, _, _, _, info = task.step(pilot.act(obs))
    if "episode" in info and env in info["episode"]["env"]:
        j = list(info["episode"]["env"]).index(env)
        ep = {k: (v[j] if hasattr(v, "__len__") and len(v) == len(info["episode"]["env"]) else v)
              for k, v in info["episode"].items()}
episode_json(task, rec, out.with_suffix(".json"))

# Relative motion in the stage's local orbital frame, from the episode's own records.
mu = task.mu
tgt = task.cfg["target"]
ks = np.nonzero(task.released[env])[0]
t_rel = task.sat_t[env, ks]
order = np.argsort(t_rel)
ks, t_rel = ks[order], t_rel[order]
a_ship = kepler.state_to_elements(task.sim.r[env:env + 1], task.sim.v[env:env + 1], mu).a[0]
period = float(kepler.period(a_ship, mu))
t_end = float(task.sim.t[env]) + tgt["check_orbits"] * period
times = np.arange(t_rel[0], t_end, 5.0)


def ship_state(tau):
    j = int(np.nonzero(t_rel <= tau)[0][-1])
    r, v = kepler.propagate(task.ship_r[env, ks[j]][None], task.ship_v[env, ks[j]][None],
                            np.array([tau - task.ship_t[env, ks[j]]]), mu)
    return r[0], v[0]


tracks = {int(k): [] for k in ks}
for tau in times:
    rs, vs = ship_state(tau)
    up = rs / np.linalg.norm(rs)
    cr = np.cross(rs, vs)
    cr /= np.linalg.norm(cr)
    al = np.cross(cr, up)
    on = t_rel <= tau
    if not on.any():
        continue
    rk, _ = kepler.propagate(task.sat_r[env, ks[on]], task.sat_v[env, ks[on]], tau - t_rel[on], mu)
    d = rk - rs
    for k, dd in zip(ks[on], d):
        tracks[int(k)].append([float(tau), float(dd @ up), float(dd @ al), float(dd @ cr)])
lv = {"preset": preset, "seed": seed, "env": env, "outcome": ep["outcome_name"] if ep else None,
      "min_separation_m": float(task.min_sep[env]) if np.isfinite(task.min_sep[env]) else None,
      "release_t": t_rel.tolist(), "period_s": period, "columns": ["t", "radial", "along", "cross"],
      "tracks": {str(k): v for k, v in tracks.items()}}
out.with_name(out.stem + "_lvlh.json").write_text(json.dumps(lv))

# Scene of kind "orbit_lvlh" for the orbit viewer (rocketsim/web/static/orbit.js, maintained
# by the Rocket_intouch session): the stage at the centre of its local orbital frame, x
# along-track, y = z x x (the orbit normal r x v), z radial up [m]; the stage's attitude
# (body to LVLH, w x y z), forces in LVLH and the station of its reference point (the
# centre of mass, metres from the tail along body x: it moves aft as the satellites
# leave) per frame; each satellite's track from its release (two-body from its
# release state, attitude at its release spin rate).
from rocketsim.celestial.ephemeris import jd_from_t, J2000_JD  # noqa: E402
from rocketsim.celestial.orientation import prime_meridian  # noqa: E402
from rocketsim.mathx import quat_from_matrix, quat_from_rotvec, quat_mul, quat_to_matrix  # noqa: E402


def lvlh_basis(r, v):
    z = r / np.linalg.norm(r)
    x = v - (v @ z) * z
    x /= np.linalg.norm(x)
    return np.stack([x, np.cross(z, x), z])          # rows: inertial -> LVLH


fr = rec.frames
M = [lvlh_basis(np.array(f["r"]), np.array(f["v"])) for f in fr]
frames = []
for f, Mi in zip(fr, M):
    Rb = quat_to_matrix(np.array(f["q"])[None])[0]
    o = {"t": round(f["t"], 3), "q": np.round(quat_from_matrix((Mi @ Rb)[None])[0], 6).tolist(),
         "ref_station": round(f["cm"], 3)}
    if "forces" in f:
        o["forces"] = {k: np.round(Mi @ Rb @ np.array(val), 1).tolist() for k, val in f["forces"].items()}
    frames.append(o)
r0, v0, t0 = np.array(fr[0]["r"]), np.array(fr[0]["v"]), fr[0]["t"]
w0, wdot = prime_meridian(task.world.body.name)
lat = np.degrees(np.arcsin(r0[2] / np.linalg.norm(r0)))
lon = np.degrees(np.arctan2(r0[1], r0[0]) - (w0 + wdot * (float(jd_from_t(t0)) - J2000_JD) * 86400.0))
lon = (lon + 180.0) % 360.0 - 180.0
east = np.cross([0.0, 0.0, 1.0], r0)
east /= np.linalg.norm(east)
north = np.cross(r0 / np.linalg.norm(r0), east)
heading = float(np.degrees(np.arctan2(v0 @ east, v0 @ north)) % 360.0)
spec = task.vm.spec
bodies = []
ft = np.array([f["t"] for f in fr])
for o in sorted([o for o in rec.releases if o["kind"] == "payload"], key=lambda o: o["t"]):
    item = spec.payload.items[o["index"]]
    sel = ft >= o["t"] - 1e-9
    tau = ft[sel] - o["t"]
    rk, _ = kepler.propagate(np.tile(o["r"], (len(tau), 1)), np.tile(o["v"], (len(tau), 1)), tau, mu)
    qk = quat_mul(np.tile(o["q"], (len(tau), 1)), quat_from_rotvec(np.outer(tau, o["w"])))
    track = []
    for j, (ti, rr, qq) in zip(np.nonzero(sel)[0], zip(tau, rk, qk)):
        Mi = M[j]
        p = Mi @ (rr - np.array(fr[j]["r"]))
        ql = quat_from_matrix((Mi @ quat_to_matrix(qq[None])[0])[None])[0]
        track.append([round(float(ft[j]), 3), round(float(p[2]), 3), round(float(p[0]), 3), round(float(p[1]), 3),
                      *np.round(ql, 6).tolist()])
    bodies.append({"name": item.name, "model": "starlink_v3", "dimensions": {"length": item.length,
                   "diameter": item.diameter}, "mass": item.mass, "t_release": round(o["t"], 3), "track": track})
scene = {"meta": {"kind": "orbit_lvlh", "task": "deploy", "preset": preset, "seed": seed, "env": env,
                  "geo0": [round(float(lat), 4), round(float(lon), 4), round(heading, 3)],
                  "earth_dir": [0.0, 0.0, -1.0],
                  "axes": "x along-track, y = z x x (orbit normal r x v), z radial up; metres",
                  "track_columns": ["t", "radial", "along", "cross", "qw", "qx", "qy", "qz"],
                  "ship": {"model": "starship_ship", "length": spec.stages[0].length,
                           "diameter": spec.stages[0].diameter, "bay_station": spec.payload.bay_station,
                           "ref_station": frames[0]["ref_station"]},
                  "frame_columns": {"ref_station": "the reference point (centre of mass) from the tail [m]"},
                  "altitude_km": round(float((np.linalg.norm(r0) - task.R) / 1e3), 2),
                  "period_s": round(period, 2), "interval_s": tgt["interval"],
                  "outcome": lv["outcome"], "min_separation_m": lv["min_separation_m"]},
         "frames": frames, "bodies": bodies}
out.with_name(out.stem + "_orbit_lvlh.json").write_text(json.dumps(scene))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

fig, axs = plt.subplots(1, 2, figsize=(10.5, 4.2), constrained_layout=True)
cmap = plt.get_cmap("viridis")
for n, k in enumerate(ks):
    tr = np.array(tracks[int(k)])
    if len(tr) == 0:
        continue
    c = cmap(n / max(len(ks) - 1, 1))
    axs[0].plot(tr[:, 2] / 1e3, tr[:, 1] / 1e3, color=c, lw=0.8)
    axs[1].plot(tr[:, 2] / 1e3, tr[:, 3] / 1e3, color=c, lw=0.8)
for ax, yl in zip(axs, ("radial [km] (up)", "cross-track [km]")):
    ax.plot(0, 0, marker="s", color="k", ms=5)
    ax.set_xlabel("along-track [km] (ahead of the stage)")
    ax.set_ylabel(yl)
    ax.grid(alpha=0.3)
sep = lv["min_separation_m"]
fig.suptitle(f"{preset}, seed {seed}: {len(ks)} satellites relative to the stage, to "
             f"{tgt['check_orbits']:g} orbits after the last release; closest approach "
             f"{sep:.1f} m" if sep is not None else preset, fontsize=10)
fig.savefig(out.with_name(out.stem + "_lvlh.png"), dpi=160)
print(f"{len(rec.frames)} frames, {len(rec.releases)} released objects, outcome {lv['outcome']}, "
      f"closest approach {sep} m -> {out.with_suffix('.json')}, {out.stem}_lvlh.png/.json")
