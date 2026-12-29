"""The base-heating model against the Saturn V S-IC flight data it is fitted to,
and the heat-shield temperature of the Nezha-9R booster along its flights.

AS-503: radiation calorimeters on the S-IC base heat shield between outboard
engines (Boeing D5-15796-1, Fig. 4-24, read off the plot; W/cm^2 against
altitude). The model is evaluated cold-wall (T_w = 300 K), as the asymptotic
calorimeters measure, with the S-IC's kerosene emissivity and mass flow per
base area (five F-1: ~13,000 kg/s over a 10.06 m base).

AS-506: the S-IC aft (engine) compartment's ambient temperature through the
burn (Saturn V Launch Vehicle Flight Evaluation Report AS-506, MPR-SAT-FE-69-9,
Fig. 18-2, read off the plot): three sensors between 285 and 304 K from lift-off
to cut-off, none rising (C107-115 302 -> 296 K, C203-115 295 -> 285 -> 290 K,
C205-115 300 +- 5 K). The heat-shield node and the bay node behind its blanket
are flown along the AS-506 burn (altitude 7.8 km (t / 66.3 s)^2.4: Mach 1 66.3 s
at 7.8 km, max-Q 83.0 s at 13.6 km, CECO 135.2 s at 44.0 km, OECO 161.6 s at
66.1 km, Table 4-1, all within 1.5 %), with the centre-engine cut-off and its
spike: base_heating_check.py"""
import numpy as np

from rocketsim.celestial.atmosphere import US1976
from rocketsim.sim.simulator import (BASE_BAY_C, BASE_BAY_H, BASE_C, BASE_PLUME_EPS, BASE_SPIKE, BASE_SPIKE_REF,
                                     BASE_SPIKE_TAU, SIGMA_SB, base_heat_flux)

AS503 = [(0, 9.5), (5, 7.5), (10, 5.0), (12, 5.0), (14, 7.0), (16, 11.0), (18, 15.0), (20, 19.0), (22, 17.0),
         (25, 15.0), (30, 11.0), (35, 8.0), (40, 5.5), (50, 4.5), (60, 4.0)]
SIC_MDOT_PER_AREA = 13000.0 / (np.pi * 5.03 ** 2)
AS506_CECO, AS506_OECO = 135.2, 161.6
AS506_BAY_RISE_MAX = 5.0          # [K] no sensor rose beyond the scatter of the three


def model_sic(alt_km):
    _, p, _, _ = US1976()(np.asarray(alt_km, float) * 1e3)
    return base_heat_flux(BASE_PLUME_EPS["kerolox"], p, SIC_MDOT_PER_AREA, 5, 300.0) / 1e4    # W/cm^2


def sic_burn(bay_h=BASE_BAY_H, bay_c=BASE_BAY_C, dt=0.05):
    """Shield and bay temperatures [K] along the AS-506 S-IC burn (the simulator's
    two-node update): times, shield, bay."""
    atm = US1976()
    T_w, bay, spike = 290.0, 290.0, 0.0
    ts, Tw, Tb = [], [], []
    for t in np.arange(0.0, AS506_OECO, dt):
        h = 7.8e3 * (t / 66.3) ** 2.4
        p = atm(np.array([h]))[1][0]
        n = 5 if t < AS506_CECO else 4
        if abs(t - AS506_CECO) < 0.5 * dt:                     # one F-1 (~2,600 kg/s) stops
            spike += BASE_SPIKE * (2600.0 / (np.pi * 5.03 ** 2)) / BASE_SPIKE_REF
        spike *= np.exp(-dt / BASE_SPIKE_TAU)
        q = base_heat_flux(BASE_PLUME_EPS["kerolox"], p, SIC_MDOT_PER_AREA * n / 5, n, T_w) + spike
        soak = bay_h * (T_w - bay)
        T_w = T_w + dt * (q - soak - 0.85 * SIGMA_SB * (T_w ** 4 - 250.0 ** 4)) / BASE_C
        bay = bay + dt * soak / bay_c
        ts.append(t), Tw.append(T_w), Tb.append(bay)
    return np.array(ts), np.array(Tw), np.array(Tb)


if __name__ == "__main__":
    h = np.array([a for a, _ in AS503], float)
    m = model_sic(h)
    print("altitude km   AS-503 W/cm2   model W/cm2")
    for (a, q), qm in zip(AS503, m):
        print(f"{a:8.0f}   {q:10.1f}   {qm:10.1f}")
    meas = np.array([q for _, q in AS503])
    print(f"mean |error| {np.mean(np.abs(m - meas)):.1f} W/cm2, largest {np.max(np.abs(m - meas)):.1f};"
          f" peak model {m.max():.1f} at {h[np.argmax(m)]:.0f} km vs AS-503 {meas.max():.1f} at {h[np.argmax(meas)]:.0f} km")
    t, Tw, Tb = sic_burn()
    print(f"\nAS-506 S-IC burn: shield peaks at {Tw.max():.0f} K ({t[np.argmax(Tw)]:.0f} s), {Tw[-1]:.0f} K at OECO;"
          f" bay +{Tb[-1] - Tb[0]:.2f} K at OECO (flight: no rise beyond ~{AS506_BAY_RISE_MAX:.0f} K)")
    for H in (BASE_BAY_H, 10.0, 20.0, 40.0):
        rise = sic_burn(bay_h=H)[2][-1] - 290.0
        print(f"  blanket conductance {H:5.1f} W/(m2 K): bay +{rise:5.2f} K")
    # The largest conductance the AS-506 bay data allow (bisection).
    lo, hi = 0.0, 500.0
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if sic_burn(bay_h=mid, dt=0.1)[2][-1] - 290.0 < AS506_BAY_RISE_MAX else (lo, mid)
    print(f"  AS-506 bound: blanket conductance <= {lo:.0f} W/(m2 K) for a bay heat capacity of {BASE_BAY_C:.0e} J/(m2 K)")
