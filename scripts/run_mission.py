"""Fly a continuous mission (task "mission") under its baseline and print the
mission log as it goes: phases, burns, corrections, arrival, the powered descent
every 20 s and the outcome.
python scripts/run_mission.py PRESET SEED N [--until PHASE] [--dump PATH]
(--dump: pickle the simulation when phase --dump-phase (default powered_descent)
starts, for
scripts/run_mission.py --resume PATH)."""
import pickle
import sys
import time

import numpy as np

from rocketsim.celestial.ephemeris import date_from_t
from rocketsim.tasks import make
from rocketsim.tasks.mission import DESCENT, EDL

args = sys.argv[1:]
opts = {}
for key in ("--until", "--dump", "--resume", "--dump-phase"):
    if key in args:
        k = args.index(key)
        opts[key] = args[k + 1]
        args = args[:k] + args[k + 2:]
preset, seed, N = args[0], int(args[1]), int(args[2])
task = make("mission", num_envs=N, seed=seed, preset=preset, autoreset=False, config={"verbose": True})
task.reset(seed=seed)
pilot = task.baseline()
sim = task.sim
if "--resume" in opts:
    snap = pickle.load(open(opts["--resume"], "rb"))
    if snap["world"] != "earth":
        task.switch_world(task.w_target)
    for k, v in snap["sim"].items():
        setattr(sim, k, v)
    for k, v in snap["task"].items():
        setattr(task, k, v)
    task.phase = snap["phase"]
    if task.phase == DESCENT:
        sim.dt = task.cfg["dt_descent"]
        task._start_descent(~task.done)
    if task.phase == EDL:
        from rocketsim.tasks.planetary import EDLPilot
        sim.dt = task.cfg["dt_edl"]
        task.edl = EDLPilot(sim, task.cfg["edl"])
        task.edl.reset(np.ones(N, dtype=bool))
        task.release_due = ~task.done
    sim._mass_dirty = True
    sim.diag["mass"] = sim.mass_properties()[0]       # (diag is not in the dump)
shown, t0, last = 0, time.time(), -1e9
dumped = False
while not task.done.all():
    task.step_command(lambda: pilot.command(task))
    while shown < len(task.log):
        t, what, note = task.log[shown]
        print(f"[{time.time() - t0:7.1f} s wall] {date_from_t(t)}  {what:24s} {note}", flush=True)
        shown += 1
        if what == "parking_orbit":
            rp = (task._perigee() - task.w_earth.body.radius) / 1e3
            print(f"    parking orbit perigee {rp.round(1).tolist()} km, upper prop {sim.prop[:, task.upper_el].round(0).tolist()} kg", flush=True)
    if "--dump" in opts and not dumped and task.phase_name(task.phase) == opts.get("--dump-phase", "powered_descent"):
        keep = {k: v.copy() for k, v in vars(sim).items() if isinstance(v, np.ndarray)}
        pickle.dump({"phase": task.phase, "world": sim.world.body.name, "sim": keep,
                     "task": {k: getattr(task, k) for k in ("t0", "t_pdi", "t_arr", "t_ei", "max_leg", "rest_t", "_reported", "incl", "ref_inj", "tp_target")
                              if hasattr(task, k)}}, open(opts["--dump"], "wb"))
        dumped = True
    if task.phase == DESCENT:
        if sim.t[0] - last >= 20.0 or task.done.any():
            last = sim.t[0]
            pe, ve, Renu = sim.local_state()
            hz = task.w_target.site.terrain.height(pe[:, 0], pe[:, 1], sim.tile)[0]
            for i in range(N):
                tilt = np.degrees(np.arccos(np.clip(Renu[i, 2, 0], -1, 1)))
                print(f"    env {i} t+{sim.t[i] - task.t_pdi[i]:6.1f} {task.descent.NAMES[task.descent.phase[i]]:9s} "
                      f"h {pe[i, 2] - hz[i]:8.1f} m  range {np.hypot(pe[i, 0], pe[i, 1]) / 1e3:7.2f} km  "
                      f"vh {np.hypot(ve[i, 0], ve[i, 1]):7.1f} vz {ve[i, 2]:7.1f}  prop {sim.prop[i, task.lander_el]:6.0f}  "
                      f"thr {sim.throttle[i].max(initial=0):.2f} tilt {tilt:5.1f}", flush=True)
    if task.phase == EDL:
        if sim.t[0] - last >= 10.0 or task.done.any():
            last = sim.t[0]
            d = sim.diag
            pe, ve, _ = sim.local_state()
            for i in range(N):
                print(f"    env {i} E{sim.t[i] - task.t_ei[i]:+7.1f} h {(d['altitude'][i] - task.w_target.site.altitude) / 1e3:8.3f} km  "
                      f"v {np.linalg.norm(ve[i]):7.1f}  M {d['mach'][i]:5.2f}  q {d['q'][i] / 1e3:6.2f} kPa  cfg {sim.cfg[i]} "
                      f"chute {sim.chute_state[i]}  legs {sim.legs[i]:.1f}  range {np.hypot(pe[i, 0], pe[i, 1]) / 1e3:7.1f} km  "
                      f"prop {sim.prop[i, task.lander_el]:5.1f}  thr {sim.throttle[i].max(initial=0):.2f}", flush=True)
    if "--until" in opts and task.phase_name(task.phase) == opts["--until"]:
        break
print({i: task.OUTCOMES[task.outcome[i]] for i in range(N)})
