"""Entry-interface state after a deorbit burn from flight 15's orbit, against the
assumptions of the ship_entry presets and flight 15's own times.

    python scripts/deorbit_check.py [ALT_KM]        (entry interface altitude, default 120)

From the circular orbit at flight 15's mean altitude (docs/data/starship_flight15.json),
an impulsive retrograde burn of dv; two-body to the interface. The ground-relative state
is taken at the interface point of ship_entry_f15 (5650 km up-range of the tower, coming in
on the orbit's azimuth there): speed and flight-path angle relative to the rotating Earth.
Prints dv, perigee, coast time to the interface, inertial and ground-relative speed and
angle, and the burn's lead in orbit arc; then flight 15's coast from the end of its
deorbit burn to its "ship entry" event."""
import json
import pathlib
import sys

import numpy as np

from rocketsim.orbits import kepler

ROOT = pathlib.Path(__file__).resolve().parents[1]
ref = json.loads((ROOT / "docs" / "data" / "starship_flight15.json").read_text())
alt_ei = (float(sys.argv[1]) if len(sys.argv) > 1 else 120.0) * 1e3
mu, R, w_e = 3.986004418e14, 6.371e6, 7.2921159e-5
orb = ref["orbit"]
r0 = R + 0.5 * (orb["perigee_km"] + orb["apogee_km"]) * 1e3
inc = np.radians(orb["inclination_deg"])
v0 = np.sqrt(mu / r0)

# The interface point of ship_entry_f15: 5650 km back along the approach from the tower.
lat_t = np.radians(ref["site"]["lat_deg"])
az_t = np.arcsin(np.clip(np.cos(inc) / np.cos(lat_t), -1.0, 1.0))   # ascending pass, from north
d = 5650e3 / R
lat_e = np.arcsin(np.sin(lat_t) * np.cos(d) - np.cos(lat_t) * np.sin(d) * np.cos(az_t))
az_e = np.arcsin(np.clip(np.cos(inc) / np.cos(lat_e), -1.0, 1.0))
v_rot = w_e * (R + alt_ei) * np.cos(lat_e)                          # eastward

print(f"orbit {r0/1e3 - R/1e3:.0f} km circular, {np.degrees(inc):.1f} deg: v {v0:.0f} m/s; interface "
      f"{alt_ei/1e3:.0f} km at {np.degrees(lat_e):.1f} deg N, orbit azimuth {np.degrees(az_e):.1f} deg "
      f"(at the tower {np.degrees(az_t):.1f}); Earth's rotation there {v_rot:.0f} m/s east")
print(" dv  perigee  coast   inertial v / gamma    ground-relative v / gamma   heading   arc")
print("m/s     km      s       m/s      deg            m/s      deg          deg      deg")
for dv in (50, 60, 70, 80, 90, 100, 120, 150, 200, 360):
    r = np.array([[r0, 0.0, 0.0]])
    v = np.array([[0.0, v0 - dv, 0.0]])
    el = kepler.state_to_elements(r, v, mu)
    rp = el.a[0] * (1.0 - el.e[0])
    if rp > R + alt_ei:
        print(f"{dv:3d}  {(rp - R)/1e3:7.0f}   (no entry)")
        continue
    lo, hi = 0.0, np.pi * np.sqrt(el.a[0] ** 3 / mu)
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        rr, _ = kepler.propagate(r, v, np.array([mid]), mu)
        lo, hi = (mid, hi) if np.linalg.norm(rr) > R + alt_ei else (lo, mid)
    rr, vv = kepler.propagate(r, v, np.array([hi]), mu)
    rn, vn = np.linalg.norm(rr), np.linalg.norm(vv)
    v_up = float(rr[0] @ vv[0]) / rn
    v_h = np.sqrt(max(vn ** 2 - v_up ** 2, 0.0))
    # Ground-relative: the horizontal velocity on the orbit's azimuth minus the rotation.
    ve, vnr = v_h * np.sin(az_e) - v_rot, v_h * np.cos(az_e)
    vg_h = np.hypot(ve, vnr)
    vg = np.hypot(vg_h, v_up)
    print(f"{dv:3d}  {(rp - R)/1e3:7.0f}  {hi:5.0f}    {vn:6.0f}   {np.degrees(np.arcsin(v_up / vn)):6.2f}"
          f"          {vg:6.0f}   {np.degrees(np.arcsin(v_up / vg)):6.2f}        {np.degrees(np.arctan2(ve, vnr)):5.1f}"
          f"    {np.degrees(np.arccos(rr[0] @ r[0] / (rn * r0))):5.1f}")
ev = ref["events_s"]
print(f"flight 15: deorbit burn {ev['deorbit_burn_end'] - ev['deorbit_burn_start']} s, its end to "
      f"\"ship entry\" {ev['ship_entry'] - ev['deorbit_burn_end']} s; ship_entry presets: 7280-7320 m/s, "
      f"-1.25 to -1.15 deg (ground-relative), heading 70-80 deg")
