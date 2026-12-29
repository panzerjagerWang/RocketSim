"""Environment throughput against batch size, one process on one core, random actions.

    python throughput.py OUT.json SECONDS TASK:PRESET [TASK:PRESET ...]

For each task and batch size N in (1, 4, 16, 64, 256) the batch is stepped with uniform random actions in [-1, 1]
(auto-reset on) for about SECONDS of wall time after a warm-up; the result is control steps and physics steps per
second, summed over the batch.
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

out, secs = Path(sys.argv[1]), float(sys.argv[2])
res = {"host": st.host(), "tasks": {}}
for spec in sys.argv[3:]:
    name, preset = spec.split(":")
    rows = {}
    for N in (1, 4, 16, 64, 256):
        task = make(name, num_envs=N, seed=0, preset=preset)
        rng = np.random.default_rng(0)
        task.reset(seed=0)
        lo, hi = task.action_space.low, task.action_space.high
        for _ in range(5):
            task.step(rng.uniform(lo, hi, (N, len(lo))))
        n, t0 = 0, time.perf_counter()
        while time.perf_counter() - t0 < secs:
            task.step(rng.uniform(lo, hi, (N, len(lo))))
            n += 1
        dt = time.perf_counter() - t0
        dec = task.cfg.get("decimation", 1)
        rows[N] = {"control_steps_per_s": n * N / dt, "physics_steps_per_s": n * N * dec / dt, "decimation": dec,
                   "dt": task.cfg.get("dt")}
        print(spec, N, {k: round(v, 1) if isinstance(v, float) else v for k, v in rows[N].items()}, flush=True)
    res["tasks"][spec] = rows
    out.write_text(json.dumps(res, indent=1))
