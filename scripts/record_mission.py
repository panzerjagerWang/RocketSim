"""Fly a continuous mission (task "mission") under its baseline with environment 0
recorded, and write the web viewer's scene files of its two ends: the launch
(the Earth's frame, pad to parking orbit) and the landing (the target's frame,
entry or powered descent to touchdown). The burns and coasts between are in
the scene's mission_log.
python scripts/record_mission.py PRESET SEED OUT_PREFIX [--every K]
(writes OUT_PREFIX_launch.json and OUT_PREFIX_landing.json)."""
import json
import pathlib
import sys
import time

from rocketsim.celestial.ephemeris import date_from_t
from rocketsim.tasks import make
from rocketsim.viz.record import Recorder, episode_json, mission_events

args = sys.argv[1:]
every = 10
if "--every" in args:
    k = args.index("--every")
    every = int(args[k + 1])
    args = args[:k] + args[k + 2:]
preset, seed, out = args[0], int(args[1]), args[2]
task = make("mission", num_envs=1, seed=seed, preset=preset, autoreset=False)
task.reset(seed=seed)
pilot = task.baseline()
rec = Recorder(task, env=0, every=every)
snap = rec._snap


def tagged_snap():
    # Each frame (and each object let go) remembers the world and phase it was taken in.
    n_rel = len(rec.releases)
    snap()
    tag = {"world": task.sim.world.body.name, "phase": task.phase_name(task.phase)}
    rec.frames[-1].update(tag)
    for o in rec.releases[n_rel:]:
        o.update(tag)


rec._snap = tagged_snap
shown, t0 = 0, time.time()
while not task.done.all():
    task.step_command(lambda: pilot.command(task))
    while shown < len(task.log):
        t, what, note = task.log[shown]
        print(f"[{time.time() - t0:7.1f} s wall] {date_from_t(t)}  {what:24s} {note}", flush=True)
        shown += 1
print("outcome", task.OUTCOMES[task.outcome[0]], flush=True)


class Segment:
    env = 0

    def __init__(self, keep):
        self.frames = [f for f in rec.frames if keep(f)]
        self.releases = [o for o in rec.releases if keep(o)]


sim = task.sim
target = task.cfg["target"]
for name, world, keep, kind in (
        ("launch", task.w_earth, lambda f: f.get("world") == "earth" and f.get("phase") == "ascent", "launch"),
        ("landing", task.w_target, lambda f: f.get("world") == target
         and f.get("phase") in ("powered_descent", "entry_descent_landing"), "landing")):
    seg = Segment(keep)
    if not seg.frames:
        print(f"no {name} frames")
        continue
    w_now = sim.world
    sim.world = world
    data = episode_json(task, seg)
    sim.world = w_now
    data["scene"]["task"] = kind
    data["scene"]["preset"] = f"{preset}_{name}"
    data["events"] = mission_events(seg.frames, kind)
    data["mission_log"] = [{"t": t, "date": date_from_t(t), "what": w, "note": n} for t, w, n in task.log]
    p = pathlib.Path(f"{out}_{name}.json")
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(data))
    print(f"wrote {p} ({len(seg.frames)} frames)")
