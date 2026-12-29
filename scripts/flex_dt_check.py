"""Do the bending modes the task step leaves residual matter? Flies the same
landings (same seed, same starts) at the task's step and at finer steps, where
more modes are integrated in time (a mode is dynamic while w dt < pi / 3), and
compares the touchdowns env by env with the first run. A step suffixed "r"
(e.g. 0.002r) keeps every mode above the sixth residual whatever the step:
against the plain step it isolates the dynamics of those modes (the autopilot
runs at the simulation step, so a finer step also samples the control faster).
flex_dt_check.py TASK:PRESET SEED DT [DT ...]   (e.g. recovery:terminal 1 0.02 0.002r 0.002)"""
import sys
import time

import numpy as np

import rocketsim.sim.simulator as simulator
from rocketsim.sim.flex import N_BEND, advance
from rocketsim.tasks import make


def advance_residual(eta, eta_d, Q, M_g, omega, zeta, dt, n_dyn=None):
    """flex.advance with the modes from n_dyn on residual at any step."""
    e1, v1 = advance(eta, eta_d, Q, M_g, omega, zeta, dt, n_dyn)
    if n_dyn is not None:
        ss = Q / (M_g * omega * omega)
        res = np.zeros(np.broadcast(e1, omega).shape, dtype=bool)
        res[:, n_dyn:] = True
        v1, e1 = np.where(res, (ss - eta) / dt, v1), np.where(res, ss, e1)
    return e1, v1


tp, seed, specs = sys.argv[1], int(sys.argv[2]), sys.argv[3:]
name, preset = tp.split(":")
res = {}
for spec in specs:
    t0, dt, forced = time.time(), float(spec.rstrip("r")), spec.endswith("r")
    simulator.advance = advance_residual if forced else advance
    task = make(name, num_envs=16, seed=seed, preset=preset,
                config={"dt": dt, "decimation": max(1, round(0.1 / dt))})
    task.autoreset = False
    task.reset(seed=seed)
    pilot = task.baseline()
    pilot.reset(np.ones(task.N, dtype=bool))
    sim = task.sim
    peak_lo, peak_hi = np.zeros(task.N), np.zeros(task.N)

    def watch(t, kind, _):
        e = np.abs(sim.eta)
        peak_lo[:] = np.maximum(peak_lo, e[:, :N_BEND].max((1, 2)))
        peak_hi[:] = np.maximum(peak_hi, e[:, N_BEND:].max((1, 2)))

    task.recorders.append(watch)
    for _ in range(10 ** 7):
        task.step_command(lambda: pilot.command(task))
        if task.done.all():
            break
    w = sim._fs.omega[0]
    n_dyn = N_BEND if forced else int(np.sum((np.arange(w.size) < N_BEND) | (w * dt < np.pi / 3)))
    ex = task._episode_extra(np.ones(task.N, dtype=bool))
    r = res[spec] = dict(out=[task.OUTCOMES[o] for o in task.outcome], vz=ex["touchdown_vz"], lat=ex["touchdown_lateral"],
                         leg=ex["max_leg_load_kN"], miss=ex["miss_m"], lo=peak_lo.copy(), hi=peak_hi.copy())
    print(f"{tp} seed {seed} dt {spec}: {n_dyn} of {w.size} bending modes dynamic (to {np.sort(w)[n_dyn - 1] / 2 / np.pi:.0f} Hz); "
          f"success {r['out'].count('success')}/16; touchdown vz {np.mean(r['vz']):.2f} m/s, lateral {np.mean(r['lat']):.2f} m/s, "
          f"leg load {np.mean(r['leg']):.0f} kN (max {np.max(r['leg']):.0f}), miss {np.mean(r['miss']):.2f} m; "
          f"peak modal amplitude: modes 1-{N_BEND} {np.mean(r['lo']) * 1e3:.2f} mm, above {np.mean(r['hi']) * 1e3:.4f} mm "
          f"({time.time() - t0:.0f} s)", flush=True)
for a, b in zip(specs[:-1], specs[1:]):
    ra, rb = res[a], res[b]
    same = sum(x == y for x, y in zip(ra["out"], rb["out"]))
    print(f"dt {b} vs {a}: same outcome {same}/16; |d vz| mean {np.mean(np.abs(rb['vz'] - ra['vz'])):.3f} m/s, "
          f"|d leg| mean {np.mean(np.abs(rb['leg'] - ra['leg'])):.1f} kN "
          f"({np.mean(np.abs(rb['leg'] - ra['leg']) / np.maximum(ra['leg'], 1.0)) * 100:.1f} %), "
          f"|d miss| mean {np.mean(np.abs(rb['miss'] - ra['miss'])):.3f} m, "
          f"peak amplitude above mode {N_BEND}: {np.mean(rb['hi']) / max(np.mean(ra['hi']), 1e-12):.2f} x", flush=True)
