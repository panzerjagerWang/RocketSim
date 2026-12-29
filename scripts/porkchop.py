"""Departure C3 and arrival v_inf over a grid of launch and arrival dates
(two-body heliocentric Lambert on the ephemerides of ``celestial.ephemeris``),
for picking an interplanetary mission's window.
python scripts/porkchop.py TARGET LAUNCH_FROM LAUNCH_TO ARRIVE_FROM ARRIVE_TO [max_vinf_arr]
e.g. python scripts/porkchop.py mars 2026-09-01 2027-01-31 2027-06-01 2028-03-01 3.6"""
import sys

import numpy as np

from rocketsim.celestial import ephemeris
from rocketsim.celestial.ephemeris import date_from_t, t_from_date
from rocketsim.orbits.lambert import lambert

target, l0, l1, a0, a1 = sys.argv[1:6]
vmax = float(sys.argv[6]) if len(sys.argv) > 6 else 99.0
sys_ = ephemeris.solar_system()
mu = sys_.central.mu
tl = np.arange(t_from_date(l0), t_from_date(l1), 2 * 86400.0)
ta = np.arange(t_from_date(a0), t_from_date(a1), 4 * 86400.0)
TL, TA = np.meshgrid(tl, ta, indexing="ij")
re, ve = sys_.state("earth", TL.ravel())
rt, vt = sys_.state(target, TA.ravel())
tof = (TA - TL).ravel()
v1, v2, ok = lambert(re, rt, np.maximum(tof, 1.0), mu)
c3 = np.sum((v1 - ve) ** 2, 1) / 1e6
vinf = np.linalg.norm(v2 - vt, axis=1) / 1e3
bad = ~ok | (tof < 60 * 86400.0)
c3 = np.where(bad, np.inf, c3).reshape(TL.shape)
vinf = np.where(bad, np.inf, vinf).reshape(TL.shape)
cost = np.where(vinf <= vmax, c3, np.inf)
print(f"{target}: lowest C3 with arrival v_inf <= {vmax} km/s")
for _ in range(8):
    i, j = np.unravel_index(np.argmin(cost), cost.shape)
    if not np.isfinite(cost[i, j]):
        break
    print(f"  launch {date_from_t(tl[i])}  arrive {date_from_t(ta[j])}  tof {(ta[j] - tl[i]) / 86400:5.0f} d  "
          f"C3 {c3[i, j]:6.2f} km2/s2  v_inf arr {vinf[i, j]:5.2f} km/s")
    cost[max(i - 5, 0):i + 6, :] = np.inf          # next: another week
# Launch period: for each launch day, the best arrival.
print("launch period (best arrival per launch date, every 6 days):")
for i in range(0, len(tl), 3):
    j = int(np.argmin(np.where(vinf[i] <= vmax, c3[i], np.inf)))
    if np.isfinite(c3[i, j]) and vinf[i, j] <= vmax:
        print(f"  {date_from_t(tl[i])[:10]}  C3 {c3[i, j]:6.2f}  arrive {date_from_t(ta[j])[:10]}  v_inf {vinf[i, j]:4.2f}")
