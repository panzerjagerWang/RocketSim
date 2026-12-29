"""Nezha-9R baseline ascent against Falcon 9 webcast telemetry (SpaceXtract,
github.com/shahar603/Telemetry-Data): altitude and speed at the same times.

python scripts/compare_telemetry.py TELEMETRY.json EVENTS.json|- PAYLOAD_KG [JSON config] [JSON stage propellant] [PRESET]

TELEMETRY.json has time [s], velocity [m/s] and altitude [km] lists (the
"stage1 raw" or "analysed" files); EVENTS.json is the mission's events file or
"-"; the config overrides the launch task (target, meco_reserve, baseline).
The last line is a machine-readable summary (mean absolute relative errors)."""
import json
import os
import sys

import numpy as np

from rocketsim.tasks import make
from rocketsim.vehicle.spec import load

raw, evf, payload = sys.argv[1], sys.argv[2], float(sys.argv[3])
cfg = json.loads(sys.argv[4]) if len(sys.argv) > 4 and sys.argv[4] else None
props = json.loads(sys.argv[5]) if len(sys.argv) > 5 and sys.argv[5] else {}       # {"booster": kg, "upper": kg}
preset = sys.argv[6] if len(sys.argv) > 6 else "leo_reusable"
tel = json.load(open(raw))
t_r, v_r, h_r = (np.array(tel[k], float) for k in ("time", "velocity", "altitude"))
if v_r[0] > 3.0:
    # The file starts after lift-off (Es'hail 2): back-extrapolate the clock with
    # the initial acceleration.
    a0 = (v_r[3] - v_r[0]) / max(t_r[3] - t_r[0], 1e-6)
    t_r = t_r + v_r[0] / max(a0, 1.0)
ev = json.load(open(evf)) if evf != "-" else {}
rocket = load("nezha_9r").to_dict()
n = sum(int(it.get("count", 1)) for it in rocket["payload"]["items"])
for it in rocket["payload"]["items"]:
    it["mass"] = payload / n
for st in rocket["stages"]:
    if st["name"] in props:
        st["tanks"]["type"] = "kerolox_densified"
        st["tanks"]["mass"] = props[st["name"]]
        st["tanks"]["capacity"] = max(props[st["name"]], st["tanks"].get("capacity", 0))
cfg = dict(cfg or {})
cfg["payload_kg"] = payload            # the presets' own payload_kg would replace the rocket's items
task = make("launch", num_envs=1, seed=1, preset=preset, rocket=rocket, config=cfg, autoreset=False)
task.reset(seed=1)
pilot, sim = task.baseline(), task.sim
T, V, H, Q, TH, MS = [], [], [], [], [], []
t0 = None
while True:
    obs, r, te, tr, info = task.step_command(lambda: pilot.command(task))
    pe, ve, _ = sim.local_state()
    v = float(np.linalg.norm(ve[0]))
    if t0 is None and sim.diag["thrust"][0] > 0 and v > 0.5:
        t0 = float(sim.t[0])
    if t0 is not None:
        T.append(sim.t[0] - t0); V.append(v); H.append(float(sim.diag["altitude"][0])); Q.append(float(sim.diag["q"][0]))
        TH.append(float(np.max(sim.throttle[0]) if sim.diag["thrust"][0] > 0 else 0.0)); MS.append(float(sim.diag["mass"][0]))
    if "episode" in info or (t0 is not None and sim.cfg[0] > 0 and sim.t[0] - t0 > 170):
        break
T, V, H, Q = map(np.array, (T, V, H, Q))
if os.environ.get("RS_DUMP"):         # the model's time series, for a closer look
    json.dump({"t": T.tolist(), "v": V.tolist(), "h": H.tolist(), "q": Q.tolist(), "thr": TH, "mass": MS},
              open(os.environ["RS_DUMP"], "w"))
q_r = np.array(tel["q"], float) if "q" in tel else None
mq_real = ev.get("maxq") or (float(t_r[np.argmax(q_r[t_r < 120])]) if q_r is not None else float("nan"))
print(f"payload {payload:.0f} kg, preset {preset}; Falcon 9 max-Q T+{mq_real} s, MECO T+{ev.get('meco', '?')} s; "
      f"model max-Q T+{T[np.argmax(Q)]:.0f} s")
print(f"{'T+ s':>6} {'F9 alt km':>10} {'model':>8} {'F9 v km/h':>10} {'model':>8}")
eh, ev_ = [], []
for t in (20, 40, 60, 80, 100, 120, 140):
    if t > T[-1] or t > t_r[-1]:
        continue
    hr, hm = np.interp(t, t_r, h_r), np.interp(t, T, H) / 1e3
    vr, vm = np.interp(t, t_r, v_r) * 3.6, np.interp(t, T, V) * 3.6
    eh.append(abs(hm - hr) / hr)
    ev_.append(abs(vm - vr) / vr)
    print(f"{t:6d} {hr:10.1f} {hm:8.1f} {vr:10.0f} {vm:8.0f}")
print(json.dumps({"alt_err": float(np.mean(eh)), "speed_err": float(np.mean(ev_)), "maxq_real": mq_real,
                  "maxq_model": float(T[np.argmax(Q)])}))
