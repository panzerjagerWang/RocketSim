"""Baseline success of one preset with each physics effect switched off in turn
(which effect does a controller struggle with?):
python scripts/physics_ablation.py TASK PRESET EPISODES SEED [effect ...]
effects: none slosh variable_mass gravity_gradient settling liquid_roll flex flex_sensing start_transient
ground_effect unsteady_aero added_mass plume_surface
(liquid_roll=1: liquids spin with the tanks)"""
import sys
import time

from rocketsim.tasks import evaluate, make

name, preset, eps, seed = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
effects = sys.argv[5:] or ["none", "slosh", "variable_mass", "gravity_gradient", "settling", "liquid_roll", "flex",
                           "flex_sensing", "start_transient", "ground_effect", "unsteady_aero", "added_mass", "plume_surface"]
for eff in effects:
    phys = {} if eff == "none" else {"liquid_roll": 1.0} if eff == "liquid_roll" else {eff: False}
    t0 = time.time()
    s = evaluate(make(name, num_envs=min(eps, 16), seed=seed, preset=preset, config={"physics": phys}),
                 episodes=eps, seed=seed)["summary"]
    print(f"{name}:{preset} without {eff:<16} {s['success_rate']:.3f} "
          f"{({k: v for k, v in s['outcomes'].items() if v})} ({time.time() - t0:.0f} s)", flush=True)
