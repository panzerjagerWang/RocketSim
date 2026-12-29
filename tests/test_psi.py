# SPDX-License-Identifier: BSD-3-Clause
"""Plume-surface interaction: erosion threshold and rate, crater volume and
its effect on the ground the contact model sees, the regolith-free Earth."""
import numpy as np

from rocketsim.celestial import bodies
from rocketsim.celestial.terrain import Site
from rocketsim.mathx import quat_from_matrix
from rocketsim.sim.simulator import PSI_CF, PSI_RADII, RocketSim
from rocketsim.sim.world import World
from rocketsim.vehicle.model import VehicleModel


def _hover(body, h_base, rocket="nezha_lunar_lander", thr=0.8):
    """An upright vehicle with its engines lit, its aft end h_base above flat ground."""
    site = Site("s", 0.0, 0.0)
    world = World(bodies.get(body), site)
    vm = VehicleModel(rocket)
    sim = RocketSim(vm, world, 1, dt=0.05)
    prop = vm.el_prop0 * 0.5
    _, cm, _ = vm.mass_properties(np.array([0]), prop[None], vm.el_rcs_cap[None])
    E_, N_, U_ = site.enu()
    Rb = np.stack([U_, E_, N_], axis=1)                                # body x = up
    r, v = world.enu_to_inertial(np.array([[0.0, 0.0, h_base + cm[0, 0] - vm.aero.s_bot[0]]]),
                                 np.zeros((1, 3)), np.array([0.0]))
    E = vm.engines.count
    sim.reset(r=r, v=v, q=quat_from_matrix(world.R_IF(0.0) @ Rb), prop=prop, lit=np.ones(E, bool),
              throttle=np.full(E, thr))
    sim._diagnose()
    return world, vm, sim


def test_erosion_threshold_and_rate():
    reg = bodies.get("moon").regolith
    world, vm, sim = _hover("moon", 2.0)
    F = sim.diag["thrust"][0]
    assert F > 0
    r_e, tanb = 0.5 * vm.aero.D_ref[0], 0.47
    rate = lambda h: max(PSI_CF * F - reg.tau_c * np.pi * (r_e + h * tanb) ** 2, 0.0) / reg.v_bulk
    sim._plume_surface(0.05)
    assert abs(sim.erosion_rate[0] - rate(2.0)) / rate(2.0) < 0.02
    # Onset: the footprint's mean shear falls to the threshold at h_c.
    h_c = (np.sqrt(PSI_CF * F / (np.pi * reg.tau_c)) - r_e) / tanb
    assert 10.0 < h_c < 80.0                                           # Apollo: dust from ~30-40 m
    for f, eroding in ((0.9, True), (1.1, False)):
        _, _, s2 = _hover("moon", f * h_c)
        s2._plume_surface(0.05)
        assert (s2.erosion_rate[0] > 0) == eroding
        assert (s2.dust_tau[0] > 0) == eroding


def test_crater_volume_and_contact():
    reg = bodies.get("moon").regolith
    world, vm, sim = _hover("moon", 1.5)
    for _ in range(400):                                               # 20 s hovering at 1.5 m
        sim._plume_surface(0.05)
    m = sim.eroded[0]
    assert m > 100.0
    # Volume of the bowl (depth at PSI_RADII, linear between) against eroded mass:
    # slumping to the angle of repose only moves material out of the bowl.
    rr = np.linspace(0.0, PSI_RADII[-1], 40001)
    dep = np.interp(rr, PSI_RADII, sim.crater_d[0], left=sim.crater_d[0, 0], right=0.0)
    vol = np.trapezoid(2 * np.pi * rr * dep, rr)
    assert 0.6 * m / reg.rho_bulk < vol <= 1.001 * m / reg.rho_bulk
    assert np.all(np.diff(sim.crater_d[0]) <= 1e-12)                   # deepest at the centre
    # The contact model sees the ground lowered under the crater centre.
    c = sim.crater_c[0]
    pts = world.enu_to_inertial(np.array([[c[0], c[1], 0.0], [c[0] + 500.0, c[1], 0.0]]),
                                np.zeros((2, 3)), np.zeros(2))[0][None]
    g0, _, _, _ = world.surface(pts, np.zeros(1), np.zeros(1, int), np.zeros(1))
    g1, _, _, _ = world.surface(pts, np.zeros(1), np.zeros(1, int), np.zeros(1),
                                crater=(sim.crater_c, PSI_RADII, sim.crater_d))
    assert abs((g1[0, 0] - g0[0, 0]) - sim.crater_d[0, 0]) < 1e-6
    assert abs(g1[0, 1] - g0[0, 1]) < 1e-9                              # far away: untouched


def test_no_regolith_on_earth():
    _, _, sim = _hover("earth", 2.0, rocket="nezha_hopper")
    sim._plume_surface(0.05)
    assert sim.eroded[0] == 0.0 and sim.dust_tau[0] == 0.0


def test_bearing_capacity_factors():
    from rocketsim.sim.simulator import PSI_BEARING
    # Vesic's table: phi 30 deg: N_q 18.40, N_c 30.14, N_gamma 22.40; 40 deg: 64.20, 75.31, 109.41.
    for phi, ref in ((30.0, (18.40, 30.14, 22.40)), (40.0, (64.20, 75.31, 109.41))):
        for v, r in zip(PSI_BEARING(phi), ref):
            assert abs(v - r) / r < 0.005


def test_bearing_capacity_pit_under_a_large_engine():
    from rocketsim.sim.simulator import PSI_BEARING, PSI_CORE
    # A Starship-class ship low over Martian soil: the jet cores exceed the
    # bearing capacity and dig a pit until p(h + d) = q_ult(d).
    from dataclasses import replace
    _, vm, sim = _hover("mars", 3.0, rocket="nezha_mars_ship", thr=0.6)
    # Bearing capacity alone: no gas soaking into the soil (that would erupt as the
    # deepening pit lowers the jet pressure).
    sim.world.body.regolith = replace(sim.world.body.regolith, permeability=0.0, hard_depth=float("inf"), grade=None,
                                      layers=None)
    for _ in range(200):                                               # 10 s at 3 m
        sim._plume_surface(0.05)
    reg = bodies.get("mars").regolith
    e = vm.engines
    lit = sim.lit[0] & (sim.throttle[0] > 0.01)
    F_e = sim.diag["thrust"][0] / lit.sum()
    r0 = np.sqrt(e.exit_area[lit].mean() / np.pi)
    dpit = sim.bcf_depth[0]
    assert dpit > 0.5
    rc = r0 + (3.0 + dpit) * PSI_CORE
    Nq, Nc, Ng = PSI_BEARING(reg.friction_deg)
    gam = reg.rho_bulk * bodies.get("mars").surface_gravity()
    q = 1.3 * reg.cohesion * Nc + gam * dpit * Nq + 0.6 * gam * rc * Ng
    p = F_e / (np.pi * rc * rc)
    assert abs(p - q) / q < 0.05 or sim.crater_d[0, 0] < dpit + 1e-9      # reached equilibrium (or slumped)
    # The lunar lander's engine is far from the regolith's bearing capacity.
    _, _, s2 = _hover("moon", 1.0)
    for _ in range(100):
        s2._plume_surface(0.05)
    assert s2.bcf_depth[0] == 0.0


def test_vortex_lag_of_the_body_crossflow():
    from rocketsim.vehicle.aero import VORTEX_LENGTH, vortex_lag_factor, vortex_lag_update
    D, un = 3.7, np.array([[20.0, 0.0]])
    c = np.zeros((1, 2))
    for _ in range(100):                                               # 1 s: 20 m of sideways travel
        c = vortex_lag_update(c, un, np.array([D]), 0.01)
    expect = 1.0 - np.exp(-20.0 / (VORTEX_LENGTH * D))
    assert abs(vortex_lag_factor(c, un)[0] - expect) < 1e-9
    assert vortex_lag_factor(c, -un)[0] == 0.0                        # reversed: the vortices must re-form


def test_soil_gas_charging_and_eruption_at_shutdown():
    from rocketsim.sim.simulator import PSI_GAS_MU
    # A jet pressing 15 kPa on Martian soil soaks gas into it (delta = 2 sqrt(D t));
    # when it lets go, the trapped overpressure throws up the layer above it.
    reg = bodies.get("mars").regolith
    _, _, sim = _hover("mars", 6.0, rocket="nezha_mars_ship", thr=0.6)
    gam = reg.rho_bulk * bodies.get("mars").surface_gravity()
    p, R, pa, T, dt = 15e3, 6.0, 600.0, 8.0, 0.05
    for _ in range(int(T / dt)):
        sim._soil_gas(dt, reg, gam, np.array([p]), np.array([R]), np.array([pa]))
    D = reg.permeability * (p + pa + 1.0) / (reg.porosity * PSI_GAS_MU)
    delta = sim.pore_d[0]
    assert abs(delta - 2 * np.sqrt(D * T)) / delta < 0.02
    assert sim.pore_p[0] == p and sim.dge_depth[0] == 0.0             # no eruption while the jet holds
    sim._soil_gas(dt, reg, gam, np.array([0.0]), np.array([0.0]), np.array([pa]))     # engines off
    ze = min(delta, (p - reg.cohesion) / gam)
    assert ze > 0.3
    assert abs(sim.dge_depth[0] - ze) < 1e-9
    assert sim.crater_d[0, 0] > ze - 1e-9                              # the erupted layer is gone
    assert sim.dust_tau[0] > 1.0                                       # the eruption's dust burst


def test_lunar_soil_gas_eruption_is_small():
    # A small lander's footprint pressure (~kPa) charges the low-permeability
    # lunar soil only shallowly: the eruption at shutdown is centimetres,
    # min(delta, (p - c) / gamma), far below the Mars ship's.
    reg = bodies.get("moon").regolith
    _, _, sim = _hover("moon", 2.0)
    for _ in range(200):                                               # 10 s at 2 m
        sim._plume_surface(0.05)
    p, delta = sim.pore_p[0], sim.pore_d[0]
    sim.diag["thrust"][:] = 0.0
    sim.throttle[:] = 0.0
    sim._plume_surface(0.05)
    gam = reg.rho_bulk * bodies.get("moon").surface_gravity()
    assert p < 5e3 and delta < 0.3
    assert abs(sim.dge_depth[0] - max(min(delta, (p - reg.cohesion) / gam), 0.0)) < 1e-9
    assert sim.dge_depth[0] < 0.25


def test_hard_layer_stops_the_pit():
    # Ice-cemented ground 1 m under the Martian soil: the jet that digs a deeper
    # pit in uniform soil stops at the layer, and erosion stops where it is bared.
    from dataclasses import replace
    depth = {}
    for hard in (float("inf"), 1.0):
        _, _, sim = _hover("mars", 3.0, rocket="nezha_mars_ship", thr=0.6)
        sim.world.body.regolith = replace(sim.world.body.regolith, permeability=0.0, hard_depth=hard, layers=None)
        for _ in range(200):                                           # 10 s at 3 m
            sim._plume_surface(0.05)
        depth[hard] = sim.crater_d[0].max()
        if hard == 1.0:
            assert sim.bcf_depth[0] <= 1.0 + 1e-9
    assert depth[float("inf")] > 1.2 and abs(depth[1.0] - 1.0) < 1e-6


def test_asymmetric_forebody_vortices():
    import math

    from rocketsim.vehicle import aero
    vm = VehicleModel("nezha_9r")
    g, F_ = vm.aero, vm.fins.count

    def force(al_deg, V, phase):
        al = math.radians(al_deg)
        u = np.array([[V * math.cos(al), V * math.sin(al), 0.0]])
        c = np.array([0])
        return aero.aero_forces(g, vm.fins, c, u, np.zeros((1, 3)), np.array([[25.0, 0.0, 0.0]]), np.array([1.225]),
                                np.array([340.0]), np.array([False]), np.array([0.0]), np.zeros((1, F_)),
                                vm.fin_attached[c], asym_phase=phase).force[0]
    th = g.nose_theta[0]
    assert 0.1 < th < 0.6                                              # the fairing's ogive: a pointed nose
    al = math.degrees(2 * th) + 15.0
    side = force(al, 100.0, np.array([0.0])) - force(al, 100.0, None)
    # Normal to the crossflow plane (crossflow along body y here), of the size of
    # ASYM_CY q_n over the forebody's planform, and reversed by the opposite asymmetry.
    assert abs(side[0]) < 1e-6 and abs(side[1]) < 1e-6 and side[2] > 0
    fore = g.strip_s[0] > g.s_top[0] - g.nose_len[0] - aero.ASYM_FOREBODY * g.D_ref[0]
    qn = 0.5 * 1.225 * (100.0 * math.sin(math.radians(al))) ** 2
    f_al = aero.asym_vortex_strength(th, math.radians(al), 100.0 * math.sin(math.radians(al)) / 340.0)
    assert f_al > 0.9
    expect = aero.ASYM_CY * f_al * qn * (g.strip_d[0] * g.strip_ds[0] * fore).sum() * np.tanh(4.0)
    assert abs(side[2] - expect) / expect < 0.02
    opp = force(al, 100.0, np.array([math.pi])) - force(al, 100.0, None)
    assert abs(opp[2] + side[2]) < 1e-6 * abs(side[2])
    # None below the onset, near broadside, tail-first, or in supersonic crossflow.
    for a_deg, V in ((math.degrees(2 * th) - 5.0, 100.0), (85.0, 100.0), (135.0, 100.0), (al, 400.0)):
        d = force(a_deg, V, np.array([0.0])) - force(a_deg, V, None)
        assert np.abs(d).max() < 1e-6


def test_base_heating_of_a_kerosene_cluster():
    # Near the ground the base of a kerosene cluster takes the plume's radiation,
    # eps F sigma T_p^4 (no recirculation, no entry heating), and its heat shield
    # settles where it radiates that away.
    from rocketsim.sim.simulator import BASE_F, BASE_TP, SIGMA_SB
    _, _, sim = _hover("earth", 100.0, rocket="nezha_9r", thr=1.0)
    sim._base_heating(0.0)
    q = sim.diag["base_heat"][0]
    assert abs(q - 0.5 * BASE_F * SIGMA_SB * BASE_TP ** 4) / q < 1e-6
    for _ in range(4000):                                              # 2000 s
        sim._base_heating(0.5)
    from rocketsim.sim.simulator import BASE_BAY_H
    T = sim.base_T[0]                                                  # radiation plus the soak into the bay
    assert abs(q - 0.85 * SIGMA_SB * (T ** 4 - 250.0 ** 4) - BASE_BAY_H * (T - sim.bay_T[0])) / q < 0.01


def test_base_heating_matches_the_saturn_v_flight_data():
    # Cold-wall heating of the S-IC base heat shield on AS-503 (Boeing
    # D5-15796-1, Fig. 4-24), five F-1s: within 2 W/cm^2 at every altitude read
    # off the plot, the 19 W/cm^2 recirculation peak at 20 km within 10 %.
    import sys
    sys.path.insert(0, "scripts")
    from base_heating_check import AS503, model_sic
    h = np.array([a for a, _ in AS503], float)
    q = np.array([v for _, v in AS503])
    m = model_sic(h)
    assert np.max(np.abs(m - q)) < 2.0
    assert abs(m[h == 20][0] - 19.0) / 19.0 < 0.1


def test_alternating_vortex_shedding_near_broadside():
    import math

    from rocketsim.vehicle import aero
    vm = VehicleModel("nezha_9r")
    g, F_ = vm.aero, vm.fins.count

    def force(al_deg, V, phase):
        al = math.radians(al_deg)
        u = np.array([[V * math.cos(al), V * math.sin(al), 0.0]])
        c = np.array([0])
        return aero.aero_forces(g, vm.fins, c, u, np.zeros((1, 3)), np.array([[25.0, 0.0, 0.0]]), np.array([1.225]),
                                np.array([340.0]), np.array([False]), np.array([0.0]), np.zeros((1, F_)),
                                vm.fin_attached[c], karman_phase=phase).force[0]
    # Broadside at 50 m/s: normal to the crossflow, sqrt(2) C_L' q_n D L sqrt(2 Lc / L) at the crest.
    base = force(90.0, 50.0, None)
    crest = force(90.0, 50.0, np.array([0.5 * math.pi])) - base
    assert abs(crest[0]) < 1e-6 and abs(crest[1]) < 1e-6
    corr = math.sqrt(min(1.0, 2.0 * aero.KARMAN_LC * g.D_ref[0] / g.length[0]))
    expect = math.sqrt(2.0) * aero.KARMAN_CL * corr * 0.5 * 1.225 * 50.0 ** 2 * (g.strip_d[0] * g.strip_ds[0]).sum()
    assert abs(abs(crest[2]) - expect) / expect < 0.02
    trough = force(90.0, 50.0, np.array([1.5 * math.pi])) - base
    assert abs(trough[2] + crest[2]) < 1e-6 * abs(crest[2])                # zero mean over a cycle
    # None at moderate incidence or in a transonic crossflow.
    for a_deg, V in ((45.0, 50.0), (90.0, 330.0)):
        assert np.abs(force(a_deg, V, np.array([0.5 * math.pi])) - force(a_deg, V, None)).max() < 1e-6


def test_graded_soil_resists_the_jet_deeper_down():
    # Martian soil that stiffens with depth (crusty to blocky): the same jet stops
    # at a shallower pit, where the graded bearing capacity balances its pressure.
    from dataclasses import replace

    from rocketsim.sim.simulator import PSI_BEARING, PSI_CORE
    GRADE = (0.05, 0.3, 4000.0, 35.0, 1600.0)                         # Viking-like crusty-to-blocky soil
    reg0 = replace(bodies.get("mars").regolith, layers=None, grade=GRADE)
    c, f, rho, tau = reg0.at(np.array([0.0, 0.05, 0.3, 2.0]))
    assert c[0] == reg0.cohesion and abs(c[-1] - GRADE[2]) < 1e-9 and np.all(np.diff(c) >= 0)
    assert abs(tau[-1] / tau[0] - GRADE[2] / reg0.cohesion) < 1e-9
    depth = {}
    for grade in (None, GRADE):
        _, vm, sim = _hover("mars", 3.0, rocket="nezha_mars_ship", thr=0.6)
        sim.world.body.regolith = reg = replace(sim.world.body.regolith, permeability=0.0, hard_depth=float("inf"),
                                                grade=grade, layers=None)
        for _ in range(200):                                           # 10 s at 3 m
            sim._plume_surface(0.05)
        depth[grade is None] = d = sim.bcf_depth[0]
    assert depth[False] < depth[True]
    # Equilibrium with the graded strength at the pit's depth.
    e = vm.engines
    lit = sim.lit[0] & (sim.throttle[0] > 0.01)
    F_e = sim.diag["thrust"][0] / lit.sum()
    rc = np.sqrt(e.exit_area[lit].mean() / np.pi) + (3.0 + d) * PSI_CORE
    c_d, f_d, rho_d, _ = reg.at(d)
    Nq, Nc, Ng = PSI_BEARING(f_d)
    g = bodies.get("mars").surface_gravity()
    q = 1.3 * c_d * Nc + reg.at(0.5 * d)[2] * g * d * Nq + 0.6 * rho_d * g * rc * Ng
    assert abs(F_e / (np.pi * rc * rc) - q) / q < 0.05 or sim.crater_d[0, 0] < d + 1e-9


def test_base_heating_spike_at_a_part_shutdown_and_bay_soak():
    # One engine of a firing cluster stops: the base radiation jumps by the AS-503
    # inboard-cutoff 4.5 W/cm^2 scaled by its mass flow per base area, then decays
    # over BASE_SPIKE_TAU; the bay behind the shield warms through the blanket.
    from rocketsim.sim.simulator import BASE_BAY_C, BASE_BAY_H, BASE_SPIKE, BASE_SPIKE_REF, BASE_SPIKE_TAU
    _, vm, sim = _hover("earth", 100.0, rocket="nezha_9r", thr=1.0)
    dt = 0.05
    for _ in range(3):
        sim._base_heating(dt)
    q0, bay0 = sim.diag["base_heat"][0], sim.bay_T[0]
    mdot_1 = sim.diag["mdot_engines"][0, 1]
    A_b = vm.aero.A_ref[0] * max(vm.aero.base_ratio[0], 0.1)
    sim.lit[0, 1] = False
    sim._base_heating(dt)
    jump = BASE_SPIKE * mdot_1 / A_b / BASE_SPIKE_REF * np.exp(-dt / BASE_SPIKE_TAU)
    assert abs(sim.base_spike[0] - jump) / jump < 1e-6
    assert sim.diag["base_heat"][0] > q0 + 0.9 * jump
    for _ in range(int(3.0 / dt)):
        sim._base_heating(dt)
    assert abs(sim.base_spike[0] / jump - np.exp(-3.0 / BASE_SPIKE_TAU)) < 0.01
    assert sim.bay_T[0] > bay0 and sim.bay_T[0] - bay0 < BASE_BAY_H * (sim.base_T[0] - 290.0) * 4.0 / BASE_BAY_C


def test_engine_bay_soak_within_the_saturn_v_flight_data():
    # AS-506 (MPR-SAT-FE-69-9, Fig. 18-2): the S-IC aft compartment's air stayed at
    # 285-304 K through the burn, no sensor rising beyond ~5 K, while the shield took
    # up to ~19 W/cm^2. The shield and bay nodes flown along that burn (altitude
    # 7.8 km (t / 66.3 s)^2.4, CECO at 135.2 s, OECO at 161.6 s) must agree.
    from rocketsim.celestial.atmosphere import US1976
    from rocketsim.sim.simulator import (BASE_BAY_C, BASE_BAY_H, BASE_C, BASE_PLUME_EPS, SIGMA_SB,
                                         base_heat_flux)
    atm, mdot_a, dt = US1976(), 13000.0 / (np.pi * 5.03 ** 2), 0.1
    T_w = bay = 290.0
    for t in np.arange(0.0, 161.6, dt):
        p = atm(np.array([7.8e3 * (t / 66.3) ** 2.4]))[1][0]
        n = 5 if t < 135.2 else 4
        q = base_heat_flux(BASE_PLUME_EPS["kerolox"], p, mdot_a * n / 5, n, T_w)
        soak = BASE_BAY_H * (T_w - bay)
        T_w += dt * (q - soak - 0.85 * SIGMA_SB * (T_w ** 4 - 250.0 ** 4)) / BASE_C
        bay += dt * soak / BASE_BAY_C
    assert 500.0 < T_w < 900.0 and 0.0 < bay - 290.0 < 5.0


def test_lunar_regolith_layers():
    reg = bodies.get("moon").regolith
    c, f, rho, tau = reg.at(np.array([0.0, 0.075, 0.15, 0.45, 2.0]))
    assert c[0] == c[1] == 520.0 and rho[1] == 1500.0 and f[1] == 42.0     # the top layer (and above it)
    assert abs(c[2] - 0.5 * (520.0 + 1000.0)) < 1e-9                       # halfway to the 15-30 cm layer
    assert c[3] == c[4] == 3100.0 and f[4] == 53.5 and rho[4] == 1740.0   # the 30-60 cm layer, held below
    assert abs(tau[4] / tau[0] - 3100.0 / 520.0) < 1e-9


def test_martian_and_titan_layers():
    from rocketsim.sim.simulator import PSI_BEARING
    # Mars as at InSight: loose drift, the duricrust from 1 to 21 cm, sand to 31 cm, gravel.
    reg = bodies.get("mars").regolith
    c, f, rho, tau = reg.at(np.array([0.005, 0.1, 0.25, 0.6]))
    assert list(c) == [400.0, 5800.0, 400.0, 1000.0] and list(rho) == [1200.0, 1100.0, 1300.0, 1600.0]
    assert abs(tau[1] / tau[0] - 5800.0 / 400.0) < 1e-9 and reg.hard_depth == 1.0
    # Titan as met by Huygens: a fluffy 7 mm coating on damp cohesive sand that bears
    # ~50 kPa under the 1.3 m probe (its 18 g stop on ~1 m^2).
    reg = bodies.get("titan").regolith
    c, f, rho, _ = reg.at(np.array([0.003, 0.05]))
    assert c[0] == 100.0 and c[1] == 1000.0 and rho[1] == 900.0
    Nq, Nc, Ng = PSI_BEARING(f[1])
    q_ult = 1.3 * c[1] * Nc + 0.3 * rho[1] * bodies.get("titan").surface_gravity() * 1.1 * Ng
    assert 40e3 < q_ult < 60e3


def test_vortex_shedding_locks_in_with_a_bending_mode():
    from rocketsim.sim.simulator import karman_lock_in
    w1, D, dt = 2.0 * np.pi * 1.0, 5.0, 0.01
    omega = np.array([[w1, 3 * w1], [w1, 3 * w1]])
    un = np.array([[0.0, 20.0], [0.0, 20.0]])                            # crossflow along body z; force along -y
    eta = np.zeros((2, 2, 2)); eta_d = np.zeros((2, 2, 2))
    eta[:, 0, 0] = -0.5                                                  # mode 1 displaced 0.5 m along the force side
    ws = np.array([1.1 * w1, 1.5 * w1])                                  # inside / outside the lock-in band
    phase = np.array([0.3, 0.3])
    ws2, pull, gain = karman_lock_in(ws, un, np.array([D, D]), omega, eta, eta_d, phase, dt)
    assert ws2[0] == w1 and ws2[1] == 1.5 * w1                           # frequency captured only near the mode
    assert abs(gain[0] - (1.0 + 3.0 * 0.5 / D)) < 1e-9 and gain[1] == 1.0
    # Pulled toward the phase that puts the force in phase with the modal velocity
    # (motion x = A cos(theta), theta = 0 here: target pi).
    assert pull[0] > 0 and pull[1] == 0.0


def test_coarse_lag_armours_the_surface():
    from dataclasses import replace

    from rocketsim.sim.simulator import PSI_SHIELDS
    reg0 = bodies.get("moon").regolith
    g = bodies.get("moon").surface_gravity()
    # The Apollo soils' mean: 12 % coarser than 1 mm, 2.6 % coarser than 10 mm.
    D, f = reg0.coarse_classes()
    assert abs(f.sum() - 0.121) < 0.002 and abs(f[D > 0.01].sum() - 0.0263) < 1e-9
    _, vm, sim = _hover("moon", 2.0)
    r_e, F = 0.5 * vm.aero.D_ref[0], sim.diag["thrust"][0]
    h = 0.8 * (np.sqrt(PSI_CF * F / (np.pi * reg0.tau_c)) - r_e) / 0.47   # erosion just under way
    # One class of 8 mm fragments, 80 % of the soil: where the shear moves only
    # smaller ones, each kg carried away leaves r = 4 kg of lag; with M = 2/3 rho D
    # the cover is 1 - 1 / (1 + r q t / M) and the eroded mass A M / r ln(1 + r q t / M).
    reg = replace(reg0, coarse=((0.008, 0.008, 0.8),))
    _, _, sim = _hover("moon", h)
    sim.world.body.regolith = reg
    A = np.pi * (r_e + h * 0.47) ** 2
    tau = PSI_CF * F / A
    q, r, M, T = (tau - reg.tau_c) / reg.v_bulk, 4.0, 2.0 / 3.0 * reg.rho_grain * 0.008, 900.0
    for _ in range(int(T)):
        sim._plume_surface(1.0)
    assert abs(sim.rock_moved[0] - tau / (PSI_SHIELDS * reg.rho_grain * g)) < 1e-9 and sim.rock_moved[0] < 0.008
    assert abs(sim.eroded[0] / (A * M / r * np.log(1.0 + r * q * T / M)) - 1.0) < 0.03
    assert abs(sim.armour[0] - (1.0 - 1.0 / (1.0 + r * q * T / M))) < 0.03
    assert sim.eroded[0] < 0.5 * q * A * T                                 # less than half the bare soil's
    # A jet strong enough to move the fragments sweeps the lag away.
    _, _, s2 = _hover("moon", 1.0)
    s2.world.body.regolith = reg
    s2.lag = sim.lag.copy()
    s2._plume_surface(0.05)
    assert s2.armour[0] == 0.0 and s2.rock_moved[0] > 0.008


def test_martian_rocks_blown_away_and_shielding():
    from dataclasses import replace


    reg = bodies.get("mars").regolith
    # Golombek & Rapp: F(D) = k exp(-q D), q = 1.79 + 0.152 / k on Mars; the mass in closed
    # form against the number density integrated with the rock's mass.
    q = reg.rock_q_of_k()
    assert np.isclose(q, 1.79 + 0.152 / reg.rock_k)
    assert np.isclose(reg.rock_area(0.0), reg.rock_k) and np.isclose(reg.rock_area(0.5), reg.rock_k * np.exp(-0.5 * q))
    D = np.geomspace(0.05, 1.0, 20001)
    f = reg.rock_k * q * np.exp(-q * D) / (0.25 * np.pi * D * D)
    num, mass = reg.rocks_between(0.05, 1.0, n=400)
    assert np.isclose(num, np.trapezoid(f, D), rtol=1e-3)
    assert np.isclose(mass, np.trapezoid(f * reg.rho_grain * np.pi * D ** 3 / 6.0, D), rtol=1e-3)
    # The Mars ship hovering at 30 m: it blows away the rocks it can move and the larger
    # ones shield their share of the ground (erosion against the rock-free soil).
    out = {}
    for k in (None, reg.rock_k):
        _, _, sim = _hover("mars", 30.0, rocket="nezha_mars_ship", thr=0.6)
        sim.world.body.regolith = replace(reg, rock_k=k)
        sim._plume_surface(0.05)
        out[k] = (sim.erosion_rate[0], sim.rock_moved[0], sim.rocks_moved())
    (e0, _, (n0, _)), (e1, dmv, (n1, m1)) = out[None], out[reg.rock_k]
    assert n0[0] == 0.0 and n1[0] > 0 and m1[0] > 0 and dmv > reg.rock_dmin
    assert np.isclose(e1 / e0, 1.0 - reg.rock_area(dmv), rtol=1e-6)
    # The Moon (Li & Wu 2018: q = 0.5648 + 0.01285 / k, k = 1.15 % at Chang'E-3): the
    # lander hovering at 2 m blows away the rocks above the sieve it can move.
    moon = bodies.get("moon").regolith
    assert np.isclose(moon.rock_q_of_k(), 0.5648 + 0.01285 / 0.0115) and moon.rock_dmin == 0.04
    _, _, sim = _hover("moon", 2.0)
    sim._plume_surface(0.05)
    n, m = sim.rocks_moved()
    assert sim.rock_moved[0] > 0.04 and n[0] > 0 and m[0] > 0


def test_ejecta_flight():
    from rocketsim.sim.simulator import EJECTA_ANGLE, ejecta_flight
    g = bodies.get("moon").surface_gravity()
    _, vm, sim = _hover("moon", 2.0)
    F = sim.diag["thrust"][0]
    U = F / sim.diag["mdot"][0].sum()
    Rf = 0.5 * vm.aero.D_ref[0] + 2.0 * 0.47
    rc = np.sqrt(vm.engines.exit_area[0] / np.pi) + 2.0 / 12.0       # the jet core at 2 m
    p = F / (np.pi * rc * rc)
    v, x = ejecta_flight(np.array([1e-4, 0.04, 0.1]), p, U, Rf, 3100.0, g)
    # Under the core, sand reaches the 100-2000 m/s inferred from Surveyor III's sandblasting; rocks
    # go slower the larger they are; in vacuum the range is v^2 sin 2a / g.
    assert 100.0 < v[0] < 2000.0 and v[0] > v[1] > v[2] > 0
    assert np.allclose(x, v * v * np.sin(2.0 * EJECTA_ANGLE) / g)
    # Through the thin Martian air a rock flies less far than in vacuum.
    gm = bodies.get("mars").surface_gravity()
    v1, x_vac = ejecta_flight(0.03, 2e3, 3500.0, 50.0, 3000.0, gm)
    v2, x_air = ejecta_flight(0.03, 2e3, 3500.0, 50.0, 3000.0, gm, rho_air=0.015)
    assert np.isclose(v1, v2) and 0.3 * x_vac < x_air < x_vac
