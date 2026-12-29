"""What the plume does to the ground in baseline landings: eroded mass,
crater depth, dust optical depth, height at which erosion starts, the largest
fragment the jet moves and the cover of the coarse lag it leaves.
psi_report.py [TASK:PRESET ...] (default: the landing presets). Ablations:
RS_CONFIG='{json}' overrides the task config (e.g. physics switches), RS_REGOLITH='{json}'
overrides fields of the body's regolith (e.g. {"grade": null})."""
import json
import os
import sys
from dataclasses import replace

import numpy as np

from rocketsim.tasks import make

for tp in sys.argv[1:] or ["landing:moon_terminal", "landing:moon_braking", "landing:ceres", "landing:mars_srp",
                           "landing:titan"]:
    name, preset = tp.split(":")
    cfg = json.loads(os.environ["RS_CONFIG"]) if os.environ.get("RS_CONFIG") else None
    task = make(name, num_envs=8, seed=1, preset=preset, config=cfg)
    if os.environ.get("RS_REGOLITH"):
        task.world.body.regolith = replace(task.world.body.regolith, **json.loads(os.environ["RS_REGOLITH"]))
    task.autoreset = False
    task.reset(seed=1)
    pilot = task.baseline()
    pilot.reset(np.ones(task.N, dtype=bool))
    sim = task.sim
    tau_max = np.zeros(task.N)
    h_on = np.full(task.N, np.nan)
    rate_max = np.zeros(task.N)
    cover_max = np.zeros(task.N)

    def watch(t, kind, _):
        d = sim.diag
        if "erosion_rate" not in d:
            return
        tau_max[:] = np.maximum(tau_max, d["dust_tau"])
        rate_max[:] = np.maximum(rate_max, d["erosion_rate"])
        cover_max[:] = np.maximum(cover_max, d["armour"])
        start = np.isnan(h_on) & (d["erosion_rate"] > 0)
        h_on[start] = (d["altitude"] - sim.world.site.altitude)[start]

    task.recorders.append(watch)
    for _ in range(100000):
        task.step_command(lambda: pilot.command(task))
        if task.done.all():
            break
    out = [task.OUTCOMES[o] for o in task.outcome]
    print(f"{tp:22s} success {out.count('success')}/{task.N}  eroded {np.mean(sim.eroded) / 1e3:8.2f} t "
          f"(max {sim.eroded.max() / 1e3:.2f})  crater depth {np.mean(sim.crater_d[:, 0]) * 100:6.1f} cm "
          f"(max {sim.crater_d[:, 0].max() * 100:.1f})  peak rate {np.mean(rate_max):8.1f} kg/s  "
          f"dust tau {np.mean(tau_max):.3f}  erosion from {np.nanmean(h_on):6.0f} m  pit {np.mean(sim.bcf_depth):.2f} m (max {sim.bcf_depth.max():.2f})  "
          f"gas eruption {np.mean(sim.dge_depth) * 100:.1f} cm (max {sim.dge_depth.max() * 100:.1f})  "
          f"rocks moved to {np.mean(sim.rock_moved) * 100:.1f} cm  lag cover {np.mean(cover_max) * 100:.2f} % at most (eroded {np.mean(sim.eroded):.1f} kg)  "
          f"surface rocks blown away {np.mean(sim.rocks_moved()[0]):.0f} ({np.mean(sim.rocks_moved()[1]) / 1e3:.1f} t), "
          f"the smallest at {np.mean(sim.ejecta_range()[0]):.0f} m/s to {np.mean(sim.ejecta_range()[1]):.0f} m (max {sim.ejecta_range()[1].max():.0f})", flush=True)
