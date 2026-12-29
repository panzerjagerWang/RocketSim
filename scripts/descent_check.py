"""The booster's unpowered descent against flight data: the Falcon-9-class booster started at the state of Iridium
NEXT 8's first stage after its entry burn (webcast telemetry, SpaceXtract), then flown by the reference autopilot of
recovery:landing_burn in still air with no dispersions, its engines held off down to the altitude at which the
flight lit its landing burn (the preset's ignition rule is made for starts at 3.5-5 km and lit at 15-24 km from here),
then free to land; and flown freely from the same start, with the default ignition rule and with
ignition_coast (LandingParams). Compares the ground-relative speed at the altitudes the
telemetry passes on the way down (drag of the body, grid fins and base, Mach-dependent, in the thickening air) and
the altitude and speed at which the landing burn starts. The stage's mass after the entry burn is not published: the
residual propellant is swept over the landing preset's start range.

    python scripts/descent_check.py TELEMETRY_JSON [OUT_JSON] [--t0 360] [--prop 9000,11500,14000]
        [--t-burn 404 | --burn-km 5] [--min-km 4.2] [--coast-only]

--t-burn: T+ of the flight's landing-burn start (Iridium NEXT 8: 404 s); --burn-km instead ends the coast where the
flight passes that altitude (for flights whose landing-burn start is not known, compared above it). --coast-only:
the coast alone (no landing from the ignition state, no free flight).

TELEMETRY_JSON: {"time": [s], "velocity": [m/s], "altitude": [km]}, or FILE::FLIGHT for one flight of
docs/data/falcon9_descents.json (seven SpaceXtract descents at 0.5 s, e.g. "docs/data/falcon9_descents.json::Iridium NEXT 8").
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

from rocketsim.tasks import make
from rocketsim.viz.record import Recorder

IN8_LANDING_BURN = 404.0          # T+ of Iridium NEXT 8's landing-burn start
CHECK_KM = (20.0, 15.0, 12.5, 10.0, 8.0, 6.0, 5.0, 4.2)


def telemetry(path, smooth_s=2.0):
    """Time, speed, altitude [m] and smoothed vertical speed; PATH::FLIGHT reads one flight of an excerpt file
    (docs/data/falcon9_descents.json)."""
    path, _, flight = str(path).partition("::")
    d = json.loads(Path(path).read_text())
    if flight:
        d = d["flights"][flight]
    t, v, h = (np.asarray(d[k], float) for k in ("time", "velocity", "altitude"))
    h = h * 1e3
    k = max(1, int(round(smooth_s / np.median(np.diff(t)))))
    ker = np.ones(k) / k
    hs = np.convolve(h, ker, mode="same")
    vz = np.gradient(hs, t)
    return t, v, h, vz


def state_at(t, v, h, vz, t0, span=3.0):
    """Altitude, speed and vertical speed at t0 from a straight-line fit over +-span s (the telemetry is quantised)."""
    m = np.abs(t - t0) <= span
    ph = np.polyfit(t[m] - t0, h[m], 1)
    pv = np.polyfit(t[m] - t0, v[m], 1)
    return float(ph[1]), float(pv[1]), float(ph[0])


def fly(h0, v0, vz0, prop, horiz_travel, h_coast, shift=(0.0, 0.0), baseline=None):
    vh0 = float(np.sqrt(max(v0 ** 2 - vz0 ** 2, 0.0)))
    e0, n0 = -horiz_travel + shift[0], shift[1]
    cfg = {"start": {"mode": "local", "pos_e": [e0, e0], "pos_n": [n0, n0],
                     "alt": [h0, h0], "vel_e": [vh0, vh0], "vel_n": [0.0, 0.0], "vel_u": [vz0, vz0],
                     "propellant": [prop, prop], "attitude_jitter_deg": 0.0},
           "dispersions": {"thrust": 0.0, "isp": 0.0, "aero": 0.0}, "max_time": 300.0, "bounds": 3e5,
           "baseline": dict(baseline or {})}
    task = make("recovery", num_envs=1, seed=1, preset="landing_burn", config=cfg)
    task.autoreset = False
    task.reset(seed=1)
    rec = Recorder(task, env=0, every=1, forces=False)
    pilot = task.baseline()
    pilot.reset(np.ones(1, dtype=bool))
    outcome = None
    for _ in range(10 ** 6):
        def cmd():
            c = pilot.command(task)
            if not rec.frames or rec.frames[-1]["alt"] > h_coast:   # the recorder's last frame (one step behind)
                c.throttle = np.zeros_like(c.throttle)
            return c
        _, _, _, _, info = task.step_command(cmd)
        if "episode" in info:
            on = info["episode"]["outcome_name"]
            outcome = on[0] if isinstance(on, (list, tuple, np.ndarray)) else on
        if bool(task.done[0]):
            break
    f = rec.frames
    tt = np.array([x["t"] for x in f])
    alt = np.array([x["alt"] for x in f])
    spd = np.array([x["speed_rel"] for x in f])
    lit = np.array([max(x["throttle"]) > 0.01 for x in f])
    i_ign = int(np.argmax(lit)) if lit.any() else None
    enu = np.array([x["enu"] for x in f])
    venu = np.array([x["venu"] for x in f])
    at = i_ign if i_ign is not None else len(f) - 1
    return dict(t=tt, alt=alt, speed=spd, ign=i_ign, outcome=outcome, mass0=float(f[0]["mass"]),
                ign_offset_m=float(np.hypot(*enu[at, :2])), ign_vh=float(np.hypot(*venu[at, :2])), ign_vz=float(venu[at, 2]),
                end_offset_m=float(np.hypot(*enu[-1, :2])), end_speed=float(np.linalg.norm(venu[-1])),
                ign_enu=enu[at, :2].tolist())


def at_alt(alt, x, km):
    """x where the descending altitude first passes km (linear interpolation)."""
    a = km * 1e3
    i = int(np.argmax(alt <= a))
    if i == 0:
        return float("nan")
    w = (alt[i - 1] - a) / max(alt[i - 1] - alt[i], 1e-9)
    return float(x[i - 1] + w * (x[i] - x[i - 1]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("telemetry"); ap.add_argument("out", nargs="?")
    ap.add_argument("--t0", type=float, default=360.0)
    ap.add_argument("--prop", default="9000,11500,14000")
    ap.add_argument("--t-burn", type=float, default=IN8_LANDING_BURN)
    ap.add_argument("--burn-km", type=float)
    ap.add_argument("--min-km", type=float, default=4.2)
    ap.add_argument("--coast-only", action="store_true")
    ap.add_argument("--free-baseline", default="{}", help="extra autopilot parameters for the ignition_coast free flight (JSON)")
    a = ap.parse_args()
    t, v, h, vz = telemetry(a.telemetry)
    h0, v0, vz0 = state_at(t, v, h, vz, a.t0)
    if a.burn_km is not None:
        a.t_burn = float(t[(t > a.t0) & (h <= a.burn_km * 1e3)][0])
    check_km = tuple(k for k in CHECK_KM if k >= a.min_km - 1e-9)
    m = (t >= a.t0) & (t <= a.t_burn)
    vh = np.sqrt(np.maximum(v[m] ** 2 - vz[m] ** 2, 0.0))
    travel = float(np.trapezoid(vh, t[m]))                    # horizontal distance to the landing-burn start
    md = t >= a.t0
    ref = {km: at_alt(h[md], v[md], km) for km in check_km}
    ib = int(np.searchsorted(t, a.t_burn))
    h_coast = float(h[ib])
    _, v_ib, vz_ib = state_at(t, v, h, vz, a.t_burn)
    print(f"flight at the end of the coast: vertical {vz_ib:.0f} m/s, horizontal "
          f"{np.sqrt(max(v_ib ** 2 - vz_ib ** 2, 0)):.0f} m/s (from the altitude's rate)")
    print(f"start T+{a.t0:.0f}: {h0 / 1e3:.2f} km, {v0:.0f} m/s, vertical {vz0:.0f} m/s; "
          f"coast to T+{a.t_burn:.0f}: {h[ib] / 1e3:.2f} km, {v[ib]:.0f} m/s")
    rows, runs = [], {}
    for prop in (float(x) for x in a.prop.split(",")):
        r = fly(h0, v0, vz0, prop, travel, h_coast)
        if a.coast_only:
            runs[prop] = r
            rows.append(dict(propellant_kg=prop, mass_kg=r["mass0"],
                             speed_at_km={km: at_alt(r["alt"], r["speed"], km) for km in check_km}))
            continue
        # the telemetry has no horizontal position: shift the start by the first pass's miss at ignition, so the
        # landing burn starts over the pad with the flight's speed and flight-path angle
        sh = (-r["ign_enu"][0], -r["ign_enu"][1])
        r = fly(h0, v0, vz0, prop, travel, h_coast, shift=sh)
        runs[prop] = r
        # ... and the autopilot left to choose its ignition, with the default rule and with ignition_coast
        free = {}
        extra = json.loads(a.free_baseline)
        for name, bl in (("default", {}), ("ignition_coast", dict({"ignition_coast": True}, **extra))):
            f = fly(h0, v0, vz0, prop, travel, 1e9, shift=sh, baseline=bl)
            k = f["ign"]
            free[name] = dict(outcome=f["outcome"], end_offset_m=f["end_offset_m"], end_speed=f["end_speed"],
                              first_lit_alt_m=float(f["alt"][k]) if k is not None else None,
                              first_lit_speed=float(f["speed"][k]) if k is not None else None,
                              first_lit_t=float(a.t0 + f["t"][k]) if k is not None else None)
        ign = r["ign"]
        rows.append(dict(propellant_kg=prop, mass_kg=r["mass0"], outcome=r["outcome"],
                         speed_at_km={km: at_alt(r["alt"], r["speed"], km) for km in check_km},
                         ignition_alt_m=float(r["alt"][ign]) if ign is not None else None,
                         ignition_speed=float(r["speed"][ign]) if ign is not None else None,
                         ignition_t=float(a.t0 + r["t"][ign]) if ign is not None else None,
                         ignition_offset_m=r["ign_offset_m"], ignition_vh=r["ign_vh"], ignition_vz=r["ign_vz"],
                         end_offset_m=r["end_offset_m"], end_speed=r["end_speed"], free=free))
    hdr = "  km  flight m/s " + " ".join(f"{int(p / 1e3):>4d} t" for p in runs)
    print(hdr)
    for km in check_km:
        print(f"{km:5.1f} {ref[km]:8.0f} " + " ".join(f"{row['speed_at_km'][km]:6.0f}" for row in rows))
    for row in ([] if a.coast_only else rows):
        print(f"  {row['propellant_kg'] / 1e3:.1f} t propellant (mass {row['mass_kg'] / 1e3:.1f} t): {row['outcome']}, "
              f"ignition at {row['ignition_alt_m'] / 1e3:.2f} km, {row['ignition_speed']:.0f} m/s, T+{row['ignition_t']:.0f}, "
              f"{row['ignition_offset_m']:.0f} m from the pad, {row['ignition_vh']:.0f} m/s horizontal, {row['ignition_vz']:.0f} vertical; "
              f"end {row['end_offset_m']:.0f} m off at {row['end_speed']:.1f} m/s")
        for name, fr in row["free"].items():
            lit = (f"first lit at {fr['first_lit_alt_m'] / 1e3:.2f} km, {fr['first_lit_speed']:.0f} m/s, T+{fr['first_lit_t']:.0f}"
                   if fr["first_lit_alt_m"] is not None else "never lit")
            print(f"      free flight, {name}: {fr['outcome']}, {lit}; end {fr['end_offset_m']:.0f} m off at {fr['end_speed']:.1f} m/s")
    if a.out:
        Path(a.out).write_text(json.dumps(dict(start=dict(t0=a.t0, alt_m=h0, speed=v0, vz=vz0, horiz_travel_m=travel,
                                                          t_coast_end=a.t_burn),
                                               telemetry_speed_at_km=ref, runs=rows), indent=1))


if __name__ == "__main__":
    sys.exit(main())
