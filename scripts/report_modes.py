"""Elastic mode frequencies and apparent mass of rockets, full and near
burnout: report_modes.py ROCKET [ROCKET ...]"""
import sys

import numpy as np

from rocketsim.sim.flex import FlexModel
from rocketsim.vehicle import aero
from rocketsim.vehicle.model import VehicleModel

for name in sys.argv[1:] or ["nezha_9r"]:
    vm = VehicleModel(name)
    fm = FlexModel(vm)
    V, F1, F2, k1, k2, kr = aero.body_volume_moments(vm.aero)
    cfg = np.zeros(1, int)
    for fill in (1.0, 0.05):
        prop = (vm.el_prop0 * fill)[None]
        fs = fm.state(cfg, prop, vm.el_rcs_cap[None], None, None)
        M, _, _ = vm.mass_properties(cfg, prop, vm.el_rcs_cap[None])
        print(f"{name:18s} fill {fill:4.2f}  mass {M[0] / 1e3:8.2f} t  bending "
              + " ".join(f"{w / 2 / np.pi:6.2f}" for w in fs.omega[0]) + " Hz  torsion "
              + " ".join(f"{w / 2 / np.pi:6.2f}" for w in fs.omega_t[0]) + " Hz")
    print(f"{'':18s} volume {V[0]:8.1f} m3  fineness {vm.aero.length[0] / vm.aero.D_ref[0]:5.1f}  "
          f"k1 {k1[0]:.3f} k2 {k2[0]:.3f} k' {kr[0]:.3f}  lateral apparent mass {1.225 * k2[0] * V[0]:.0f} kg "
          f"(sea-level air), {5.4 * k2[0] * V[0]:.0f} kg (Titan surface)")
