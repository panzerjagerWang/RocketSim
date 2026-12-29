"""Profile RocketSim.step for the booster in the atmosphere."""
import cProfile, pstats, sys, time
import numpy as np
from rocketsim.celestial import bodies
from rocketsim.celestial.terrain import Site
from rocketsim.sim.simulator import Command, RocketSim
from rocketsim.sim.world import World
from rocketsim.vehicle.model import VehicleModel

N = int(sys.argv[1]) if len(sys.argv) > 1 else 1
vm = VehicleModel(VehicleModel("nezha_9r").spec.subset(["booster"]))
world = World(bodies.get("earth"), Site("lz", 28.5, -80.5))
sim = RocketSim(vm, world, N, dt=0.02)
r, v = world.enu_to_inertial(np.tile([[0, 0, 3000.0]], (N, 1)), np.tile([[0, 0, -200.0]], (N, 1)), np.zeros(N))
sim.reset(r=r, v=v, prop=vm.el_prop0 * 0.05)
cmd = Command.zeros(N); cmd.throttle[:, 2] = 0.7
for _ in range(5): sim.step(cmd)
t0 = time.perf_counter(); n = 200
pr = cProfile.Profile(); pr.enable()
for _ in range(n): sim.step(cmd)
pr.disable()
dt = (time.perf_counter() - t0) / n
print(f"N={N}: {dt*1e3:.2f} ms/step, {N/dt:.0f} env-steps/s")
pstats.Stats(pr).sort_stats("cumulative").print_stats(18)
