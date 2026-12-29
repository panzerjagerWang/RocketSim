"""Per-control-step cost of the reference autopilot and of a learned policy, one environment, one thread.

    python time_onboard.py OUT.json FLIGHTS TASK:PRESET:POLICY.npz [TASK:PRESET:POLICY.npz ...]

Each task flies FLIGHTS episodes (seeds 101, 102, ...) with the reference autopilot, timing its command call on
every control step. The policy (a trainer checkpoint exported by export_policy.py) is timed on the observation of
the same steps: the running normaliser, two tanh layers of 256 and the linear output, in NumPy (float32). Run it
pinned to one core (taskset -c N).
"""
import json
import os
import sys
import time
from pathlib import Path

for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(k, "1")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402
import step_timing as st  # noqa: E402
from rocketsim.tasks import make  # noqa: E402


class NumpyPolicy:
    def __init__(self, path):
        z = np.load(path)
        self.mean, self.inv = z["mean"], 1.0 / np.sqrt(z["var"] + 1e-8)
        self.W = [z[f"W{i}"] for i in range(3)]
        self.b = [z[f"b{i}"] for i in range(3)]

    def act(self, obs):
        x = np.clip((obs - self.mean) * self.inv, -10.0, 10.0).astype(np.float32)
        x = np.tanh(x @ self.W[0] + self.b[0])
        x = np.tanh(x @ self.W[1] + self.b[1])
        return np.clip(x @ self.W[2] + self.b[2], -1.0, 1.0)


out, flights = Path(sys.argv[1]), int(sys.argv[2])
res = {"host": st.host(), "taskset": os.popen(f"taskset -p {os.getpid()} 2>/dev/null").read().strip(), "tasks": {}}
for spec in sys.argv[3:]:
    name, preset, pol = spec.split(":")
    policy = NumpyPolicy(pol)
    pilot_ns, pol_ns = [], []
    period = None
    for f in range(flights):
        task = make(name, num_envs=1, seed=101 + f, preset=preset)
        task.autoreset = False
        obs, _ = task.reset(seed=101 + f)
        pilot = task.baseline()
        pilot.reset(np.ones(1, dtype=bool))
        period = task.cfg["dt"] * task.cfg["decimation"] * 1e3
        while not task.done.all():
            t0 = time.perf_counter_ns()
            policy.act(obs)
            pol_ns.append(time.perf_counter_ns() - t0)

            def cmd():
                t1 = time.perf_counter_ns()
                c = pilot.command(task)
                pilot_ns.append(time.perf_counter_ns() - t1)
                return c
            obs, r, te, tr, info = task.step_command(cmd)
    # (The autopilot commands every physics step, dt; the policy every control step, dt x decimation.)
    res["tasks"][f"{name}:{preset}"] = {"flights": flights, "pilot": st.stats(pilot_ns, task.cfg["dt"] * 1e3),
                                        "policy": st.stats(pol_ns, period)}
    out.write_text(json.dumps(res, indent=1))
    print(spec, res["tasks"][f"{name}:{preset}"], flush=True)
