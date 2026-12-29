"""Trace chosen envs of an eval_once batch below a height: CoM and catch point from the arms'
centre, distance of the CoM from the tower's axis, velocity, tilt, phase, engines lit, the
lateral demand and the observer's estimate, wind and gust; 1 Hz above 300 m, 4 Hz below.
usage: RS_CONFIG=... trace_env.py PRESET SEED ENV[,ENV...] OUT.json [H0]"""
import json, os, sys
import numpy as np
from rocketsim.tasks import make
cfg = json.loads(os.environ.get("RS_CONFIG", "{}")) or None
preset, seed = sys.argv[1], int(sys.argv[2])
envs = [int(x) for x in sys.argv[3].split(",")]
out, h0 = sys.argv[4], float(sys.argv[5]) if len(sys.argv) > 5 else 3000.0
t = make("recovery", num_envs=16, seed=seed, preset=preset, config=cfg)
t.autoreset = False
t.reset(seed=seed)
p = t.baseline(); p.reset(np.ones(16, bool))
sim = t.sim
st = {}
for i, ap in enumerate(p.aps):
    lt = ap.g.lateral_tilt

    def lateral_tilt(a_lat, az, amin, amax, tilt_max, K=13, _lt=lt, _i=i):
        th, e = _lt(a_lat, az, amin, amax, tilt_max, K)
        st[_i] = a_lat.copy()
        return th, e
    ap.g.lateral_tilt = lateral_tilt
    tc = ap.g.terminal_command

    def terminal_command(*a, _tc=tc, _i=i, **k):
        acc = _tc(*a, **k)
        grp = a[5] if len(a) > 5 else k.get("group")
        st.setdefault(("cmd", _i), {})[int(grp)] = acc.copy()
        return acc
    ap.g.terminal_command = terminal_command
te, tn = t.catch["tower"][:2]
hist = {k: [] for k in envs}
recs = {}
last = np.full(16, -1e9)
while True:
    st.clear()
    obs, r, done_, tr, info = t.step_command(lambda: p.command(t))
    if "episode" in info:
        ep = info["episode"]
        for j, env in enumerate(ep["env"]):
            if int(env) in hist:
                recs[int(env)] = {key: (val[j].item() if hasattr(val[j], "item") else val[j]) for key, val in ep.items()
                                  if hasattr(val, "__len__") and len(val) == len(ep["env"])}
    pe, ve, Renu = sim.local_state()
    d = sim.diag
    axis = Renu[:, :, 0]
    hp = pe + axis * (t.catch_s - d["cm"][:, 0])[:, None]
    tilt = np.degrees(np.arccos(np.clip(axis[:, 2], -1, 1)))
    for k in envs:
        if k in recs and hist[k] and hist[k][-1].get("end"):
            continue
        dtk = 1.0 if pe[k, 2] > 300 or pe[k, 2] < -100 else 0.25
        if (pe[k, 2] < h0 and sim.t[k] - last[k] >= dtk) or k in recs:
            last[k] = sim.t[k]
            ap = p.aps[p.mode[k]]
            a = st.get(int(p.mode[k]))
            hist[k].append(dict(
                t=round(float(sim.t[k]), 2), ph=ap.NAMES[ap.phase[k]], h=round(float(pe[k, 2]), 1),
                cm=pe[k, :2].round(1).tolist(), hp=hp[k].round(2).tolist(),
                rt=round(float(np.hypot(pe[k, 0] - te, pe[k, 1] - tn)), 1),
                v=ve[k].round(2).tolist(), tilt=round(float(tilt[k]), 1),
                lit=int((sim.throttle[k] > 0).sum()), thr=round(float(sim.throttle[k].sum()), 2),
                a=None if a is None else a[k].round(2).tolist(),
                ld=ap.g.lat_dist[k].round(2).tolist(), gust=sim.gust[k, :2].round(1).tolist(),
                mode=int(p.mode[k]), end=k in recs,
                ct={g_: round(float(np.degrees(np.arctan2(np.linalg.norm(v_[k, :2]), v_[k, 2]))), 1) for g_, v_ in st.get(("cmd", int(p.mode[k])), {}).items()},
                cd={g_: v_[k, :2].round(2).tolist() for g_, v_ in st.get(("cmd", int(p.mode[k])), {}).items()},
                ax=Renu[k, :2, 0].round(3).tolist()))
    if t.done.all():
        break
json.dump({"hist": hist, "recs": recs}, open(out, "w"))
for k in envs:
    print(k, recs.get(k, {}).get("outcome_name"), len(hist[k]))
