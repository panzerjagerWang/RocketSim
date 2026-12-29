"""Jet-induced lift near the ground, as a fraction of thrust, against the base's
height: Wyatt's single-jet suck-down and Kuhn et al.'s two-jet method (fountain
lift + suck-down, NASA TM-102268) applied to the engine clusters that land on
more than one engine. fountain_check.py [ROCKET:GROUP ...]"""
import sys

import numpy as np

from rocketsim.sim.simulator import cluster_ground_lift
from rocketsim.vehicle.model import VehicleModel

for spec in sys.argv[1:] or ["nezha_hopper:all", "nezha_mars_ship:sl", "nezha_9r:three"]:
    rocket, group = spec.split(":")
    vm = VehicleModel(rocket)
    e = vm.engines
    names = vm.group_names_global
    gi = names.index(group) if group in names else 0
    lit = e.groups[:, gi] & (e.count_mask if hasattr(e, "count_mask") else True)
    D = vm.aero.D_ref[0]
    print(f"{spec}: base {D:.2f} m, {int(lit.sum())} jets, exit {2 * np.sqrt(e.exit_area[lit].mean() / np.pi):.2f} m, "
          f"e/d {cluster_ground_lift(0.5 * D, e.pos[lit, 1:], e.exit_area[lit], np.ones(int(lit.sum())), D, 6.0)[2]:.2f} "
          "(Kuhn from 3, the single-jet law below 1.5)")
    for hD in (0.25, 0.5, 1.0, 2.0, 4.0):
        h = hD * D
        wy = -0.012 * max(hD, 0.25) ** -2.3
        f, s, ed, _ = cluster_ground_lift(0.5 * D, e.pos[lit, 1:], e.exit_area[lit], np.full(int(lit.sum()), 1.0), h, 6.0)
        print(f"  h/D {hD:4.2f}: Wyatt {wy * 100:+6.2f} %   Kuhn fountain {f * 100:+6.2f} %  suck-down {s * 100:+6.2f} %  "
              f"net {(f + s) * 100:+6.2f} %", flush=True)
