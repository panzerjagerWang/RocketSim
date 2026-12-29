"""Timing of a controller per control step, for the computation table of a paper.

    import step_timing as st
    st.single_thread()                                  # before numpy is imported
    calls, parts = [], {}
    st.wrap(controller, "_update", parts.setdefault("_update", []))   # time a component inside the call
    ...
    t0 = time.perf_counter_ns(); u = controller(state); calls.append(time.perf_counter_ns() - t0)   # only while active
    ...
    result = {"host": st.host(), "laws": {"autopilot": st.stats(calls, period_ms=20.0)}}

Run the timing pinned to one core (taskset -c N) with the same flights for every law. stats() gives the count, median,
99th percentile, maximum and the share of calls over the control period in milliseconds. host() records what a
reviewer needs to reproduce the numbers: CPU model, board and power mode on a Jetson, core frequency, Python and NumPy.
kernel_us() times a plain-Python function per call, for the arithmetic of a component written on scalars.
"""
import os
import platform
import subprocess
import time
from pathlib import Path


def single_thread():
    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(k, "1")


def wrap(obj, name, sink, min_ns=2000):
    """Time every call of obj.name that takes longer than min_ns (to skip early returns) into sink, in ns."""
    f = getattr(obj, name)

    def g(*a, **k):
        t0 = time.perf_counter_ns()
        r = f(*a, **k)
        dt = time.perf_counter_ns() - t0
        if dt > min_ns:
            sink.append(dt)
        return r

    setattr(obj, name, g)
    return obj


def stats(ns, period_ms=20.0):
    a = sorted(x / 1e6 for x in ns)
    if not a:
        return None
    q = lambda p: a[min(len(a) - 1, int(round(p * (len(a) - 1))))]  # noqa: E731
    return dict(n=len(a), median_ms=q(0.5), p99_ms=q(0.99), max_ms=a[-1], over_period=sum(x > period_ms for x in a) / len(a),
                period_ms=period_ms)


def kernel_us(fn, n=200000):
    """Mean time of fn() in microseconds over n calls."""
    t0 = time.perf_counter_ns()
    for _ in range(n):
        fn()
    return (time.perf_counter_ns() - t0) / n / 1e3


def host():
    info = {"node": platform.node(), "machine": platform.machine(), "python": platform.python_version()}
    try:
        import numpy
        info["numpy"] = numpy.__version__
    except ImportError:
        pass
    try:
        info["cpu"] = next(line.split(":", 1)[1].strip() for line in open("/proc/cpuinfo")
                           if line.startswith(("model name", "Model")))
    except (OSError, StopIteration):
        info["cpu"] = platform.processor()
    model = Path("/proc/device-tree/model")
    if model.exists():
        info["board"] = model.read_text(errors="ignore").strip("\x00\n ")
        r = subprocess.run(["sudo", "-n", "nvpmodel", "-q"], capture_output=True, text=True)
        if r.returncode == 0 and r.stdout:
            info["power_mode"] = r.stdout.splitlines()[0].split(":")[-1].strip()
    try:
        core = os.sched_getaffinity(0)
        c = min(core)
        info["cores"] = sorted(core)
        info["core_max_khz"] = int(Path(f"/sys/devices/system/cpu/cpu{c}/cpufreq/scaling_max_freq").read_text())
    except (OSError, AttributeError, ValueError):
        pass
    return info
