# SPDX-License-Identifier: BSD-3-Clause
"""Mission 6 — one continuous mission: launch from the Earth, land on another world.

One episode flies the whole way with the same vehicle and the same clock (seconds
past J2000): the 6-DOF simulation wherever the engines fire or the ground is near,
and between the burns the N-body coast of ``sim.coast`` (days to months, the
Sun, planets and Moon as point masses plus the J2 of the nearest body). Every
body's frame is oriented by its IAU rotation elements, so a landing site sees
the Sun where it really is at that hour.

earth_moon (after Chang'e 3): launch from Wenchang into a 200 km parking orbit
in the plane that holds the Moon at arrival; trans-lunar injection by the upper
stage (targeted on the N-body model: perilune 100 km, an orbit plane over the
landing site, the arrival time); two trajectory corrections; lunar orbit
insertion into a 100 km orbit; a descent orbit to 15 km on the revolution that
passes over the site; powered descent and landing in Sinus Iridum.

earth_mars (after InSight, in the window that opens on 30 October 2026): launch
into a parking orbit in the plane of the departure asymptote; trans-Mars
injection by the upper stage (C3 ~9 km^2/s^2, targeted on the N-body model at
the B-plane point of a -12 deg entry with the landing site in the orbit plane);
five trajectory corrections over the ~300-day cruise (from the first on they
also hold the entry's downrange angle to the site, i.e. the arrival time); the
cruise stage let go before entry; an unguided entry at ~5.5 km/s, the
supersonic parachute, the heat shield and backshell dropped, powered descent
onto Elysium Planitia (``planetary.EDLPilot``).

The batch moves through the phases together: an environment that finishes a
phase early is held (``RocketSim.hold``) until the rest catch up. Burns are
flown by the vehicle (finite, closed loop on the sensed delta-v); the corrections
of a few m/s are impulses.
"""
from __future__ import annotations

import numpy as np

from ..celestial.ephemeris import t_from_date
from ..celestial.orientation import prime_meridian, to_ecliptic
from ..control.ascent import AscentAutopilot, AscentParams, DONE as ASC_DONE
from ..control.orbital import BurnExecutor, rtn_basis
from ..control.planetary import DescentAutopilot, DescentParams
from ..mathx import cross, quat_from_matrix, quat_to_matrix, unit
from ..orbits import kepler
from ..orbits.lambert import lambert
from ..sim.coast import NBody
from ..sim.placement import on_pad
from ..sim.simulator import Command, RocketSim
from .base import Box, RocketTask
from .common import apply_dispersions, make_world, vehicle

G0 = 9.80665
ASCENT, PARK, TLI, CRUISE, LOI, LUNAR_ORBIT, DOI, TO_PDI, DESCENT, FINISHED, EDL = range(11)
PHASES = ["ascent", "parking_orbit", "trans_lunar_injection", "cruise", "lunar_orbit_insertion",
          "lunar_orbit", "descent_orbit_insertion", "coast_to_pdi", "powered_descent", "finished",
          "entry_descent_landing"]
FLIGHT = {ASCENT, TLI, LOI, DOI, DESCENT, EDL}


class MissionTask(RocketTask):
    name = "mission"
    OUTCOMES = ["running", "success", "crash", "timeout", "tipped", "leg_overload", "off_target",
                "launch_failure", "missed_target", "out_of_propellant"]
    DEFAULTS = {
        "rocket": "nezha_lunar_mission",
        "epoch": "2030-03-18T00:00:00",
        "launch_site": {"name": "wenchang", "lat_deg": 19.61, "lon_deg": 110.95},
        "parking_altitude": 200e3,
        "target": "moon",
        "landing_site": {"name": "sinus_iridum", "lat_deg": 44.12, "lon_deg": -19.51, "pad_radius": 5000.0,
                         "terrain": "lunar_mare", "tiles": 4},
        "orbit_altitude": 100e3,
        "pdi_altitude": 15e3,
        "pdi_range_deg": 17.0,          # powered descent initiation this far uprange of the site
        "tcm_days": [1.0, -0.75],       # corrections: days after injection; negative: before arrival
        "injection_aim": "apse",        # guidance of the injection burn: "apse" or "conic" (control.orbital)
        "dt_ascent": 0.05,
        "dt_space": 0.1,
        "dt_injection": 0.02,           # the upper stage ends its injection at 40-100 m/s^2: 1-2 m/s a step
        "dt_descent": 0.05,
        "decimation": 4,
        "max_days": 12.0,
        "verbose": False,               # print the targeting iterations
        "dispersions": {"thrust": 0.01, "isp": 0.003, "aero": 0.05},
        "reward": {"success": 100.0, "failure": -50.0},
    }
    PRESETS = {
        "earth_moon": {},
        # The 2026 Mars window (scripts/porkchop.py: lowest C3 9.1 km^2/s^2 on 30 October
        # 2026 for arrival on 23 August 2027 at 2.7 km/s), the InSight landing site.
        "earth_mars": {
            "rocket": "nezha_mars_mission",
            "epoch": "2026-10-30T00:00:00",
            "arrival": "2027-08-23T00:00:00",
            "target": "mars",
            "landing_site": {"name": "elysium_planitia", "lat_deg": 4.50, "lon_deg": 135.62, "altitude": -2600.0,
                             "terrain": "mars_plain", "pad_radius": 65000.0, "tiles": 4},
            "target_wind": {"surface_speed": 4.0, "peak_speed": 20.0, "jet_altitude": 15000.0,
                            "jet_width": 10000.0, "gust_sigma": 1.0},
            "entry_altitude": 125e3,
            "entry_path_angle_deg": -12.0,
            # Entry interface to touchdown: ~755 km and ~7.5 min from this approach (5.6 km/s;
            # the planetary preset mars_edl, entered at 5.4 km/s, flies ~680 km).
            "edl_range_deg": 12.75,
            "edl_time": 450.0,
            "edl_lead": 600.0,          # the 6-DOF flight starts this long before entry
            "tcm_days": [10.0, 120.0, -45.0, -8.0, -0.9],
            "dt_edl": 0.02,
            "max_days": 330.0,
            "edl": {"chute_mach": 1.8, "shield_delay": 15.0, "legs_delay": 10.0, "cut_altitude": 1100.0},
        },
    }

    # ------------------------------------------------------------- build
    def _build(self):
        c = self.cfg
        self.vm = vehicle(c["rocket"])
        self.nb = NBody()
        th_e, _ = prime_meridian("earth")
        th_t, _ = prime_meridian(c["target"])
        self.w_earth = make_world({"body": "earth", "site": c["launch_site"], "theta0": th_e}, self.seed_value)
        self.w_target = make_world({"body": c["target"], "site": c["landing_site"], "theta0": th_t,
                                    "wind": c.get("target_wind")}, self.seed_value)
        self.lunar = c["target"] == "moon"
        self.kt = self.nb.idx[c["target"]]
        self.C = {"earth": to_ecliptic("earth"), c["target"]: to_ecliptic(c["target"])}
        self.sim = RocketSim(self.vm, self.w_earth, self.N, dt=c["dt_ascent"], seed=self.seed_value,
                             physics=c.get("physics"))
        self.action_space = Box(-np.ones(4), np.ones(4))
        self.observation_space = Box(-np.full(8, 10.0), np.full(8, 10.0))
        N = self.N
        self.phase = ASCENT                       # batch phase
        self.phase_done = np.zeros(N, dtype=bool)
        self.failed = np.zeros(N, dtype=int)      # outcome code of an environment that failed
        self.t_launch = t_from_date(c["epoch"])
        self.log: list[tuple] = []                # (t, phase name, env-mean note)
        self.coast_track: list[dict] = []         # sparse coast states for the viewer
        self.lander_el = self.vm.serial[-1]
        self.upper_el = self.vm.serial[1] if len(self.vm.serial) > 1 else self.vm.serial[0]
        # After the upper stage goes: the lander (the Moon) or heat shield and lander (a planet).
        self.cfg_cruise = int(np.nonzero(self.vm.bottom == self.vm.serial[min(2, len(self.vm.serial) - 1)])[0][0])
        self.ascent = None
        self.burn = None
        self.descent = None
        self.edl = None

    def phase_name(self, phase):
        return PHASES[phase].replace("lunar", "mars" if self.cfg["target"] == "mars" else "lunar")

    # ------------------------------------------------------------- frames
    def to_ecl(self, world, r, v):
        C = self.C[world.body.name]
        return r @ C.T, v @ C.T

    def from_ecl(self, world, r, v):
        C = self.C[world.body.name]
        return r @ C, v @ C

    def switch_world(self, world):
        """Move the whole batch into another body's frame (positions, velocities and
        attitudes; body rates and everything else unchanged)."""
        sim = self.sim
        old = sim.world
        if old is world:
            return
        k0, k1 = self.nb.idx[old.body.name], self.nb.idx[world.body.name]
        r, v = self.to_ecl(old, sim.r, sim.v)
        r, v = self.nb.change_centre(r, v, sim.t, np.full(self.N, k0), np.full(self.N, k1))
        sim.r, sim.v = self.from_ecl(world, r, v)
        R = quat_to_matrix(sim.q)
        R = np.einsum("ij,njk->nik", self.C[world.body.name].T @ self.C[old.body.name], R)
        sim.q = quat_from_matrix(R)
        sim.world = world
        if world.site is not None and world.site.terrain is not None:
            sim.tile = self.rng.integers(0, world.site.terrain.tiles, self.N)
        sim._mass_dirty = True

    # -------------------------------------------------------------- reset
    def _reset_envs(self, mask):
        assert mask.all(), "a mission episode resets the whole batch"
        c = self.cfg
        sim = self.sim
        if sim.world is not self.w_earth:
            sim.world = self.w_earth
        sim.dt = c["dt_ascent"]
        lat = np.radians(c["launch_site"]["lat_deg"])
        self.incl, t_l = self._launch_window(lat)
        self.t0 = np.full(self.N, t_l)
        on_pad(sim, mask, t=t_l)
        apply_dispersions(sim, self.rng, mask, c)
        self.phase = ASCENT
        self.phase_done[:] = False
        self.failed[:] = 0
        sim.hold[:] = False
        self.log = [(t_l, "launch", f"inclination {np.degrees(self.incl):.2f} deg")]
        self.coast_track = []
        self.ascent = AscentAutopilot(sim, AscentParams(perigee_alt=c["parking_altitude"], apogee_alt=c["parking_altitude"],
                                                        inclination_deg=float(np.degrees(self.incl))))
        self.ascent.reset(mask)
        self.burn = BurnExecutor(sim, group=0)
        self.descent = None
        self.sep_due = np.zeros(self.N, dtype=bool)
        self._reported = np.zeros(self.N, dtype=bool)
        self.max_leg = np.zeros(self.N)
        self.rest_t = np.zeros(self.N)

    def _launch_window(self, lat):
        """Launch time within a day of the epoch at which the parking orbit plane
        (launched north-east at the inclination needed to reach the Moon's
        declination) holds the Moon's direction at arrival."""
        c = self.cfg
        w = self.w_earth
        ts = self.t_launch + np.arange(0.0, 86400.0, 60.0)
        if self.lunar:
            ke, km = self.nb.idx["earth"], self.nb.idx["moon"]
            r_park = w.body.radius + c["parking_altitude"]
            r_moon = 384400e3
            tof = np.pi * np.sqrt((0.5 * (r_park + r_moon)) ** 3 / w.body.mu)
            P, _ = self.nb.positions(ts + 3600.0 + tof)
            m_ecl = unit(P[:, km] - P[:, ke])
        else:
            # The departure asymptote of the heliocentric transfer (Lambert, two-body).
            m_ecl = unit(self._v_inf_departure(ts + 5400.0))
        m_eq = m_ecl @ self.C["earth"]                     # into the Earth's inertial frame
        dec = np.abs(np.arcsin(np.clip(m_eq[:, 2], -1, 1)))
        incl = max(lat + np.radians(0.5), float(dec.max()) + np.radians(2.0))
        beta = np.arcsin(np.clip(np.cos(incl) / np.cos(lat), -1.0, 1.0))
        rs, _ = w.site_state(ts)
        up = unit(rs)
        east = unit(cross(np.array([0.0, 0.0, 1.0]), up))
        north = cross(up, east)
        h = np.cos(beta) * north + np.sin(beta) * east
        n = unit(cross(up, h))
        f = np.einsum("ni,ni->n", n, m_eq)
        cross_idx = np.nonzero(np.sign(f[:-1]) != np.sign(f[1:]))[0]
        k = int(cross_idx[0]) if len(cross_idx) else int(np.argmin(np.abs(f)))
        return incl, float(ts[k])

    def _v_inf_departure(self, t_dep):
        """Hyperbolic excess velocity (ecliptic) leaving the Earth at times t_dep on the
        two-body heliocentric transfer that arrives at the target on the preset's date."""
        sys_ = self.nb.sys
        t_dep = np.atleast_1d(np.asarray(t_dep, float))
        t_arr = t_from_date(self.cfg["arrival"])
        re, ve = sys_.state("earth", t_dep)
        rt, _ = sys_.state(self.cfg["target"], np.full_like(t_dep, t_arr))
        v1, _, _ = lambert(re, rt, t_arr - t_dep, sys_.central.mu)
        return v1 - ve

    # ------------------------------------------------------------- stepping
    def _advance(self, make_cmd):
        # A coast phase is flown here in one go (the batch held, so that the base
        # loop's physics steps change nothing), and ends by opening the next burn.
        if self.phase not in FLIGHT:
            self.sim.hold[:] = True
            self._coast_phase()
        return super()._advance(make_cmd)

    def _next(self, phase):
        self.phase = phase
        self.phase_done[:] = False
        self.sim.hold[:] = self.done.copy()
        self.log.append((float(np.mean(self.sim.t[~self.done])) if (~self.done).any() else 0.0, self.phase_name(phase), ""))

    def _hold(self, m):
        self.phase_done |= m
        self.sim.hold |= m

    # ------------------------------------------------------------- coasts
    def _coast_phase(self):
        sim = self.sim
        live = ~self.done
        if self.phase == PARK:
            self._plan_tli(live)
            self.sim.dt = self.cfg["dt_injection"]
            self._next(TLI)
            self.burn.start(live, self.dv_tli, t_fire=self.t_ign,
                            aim=(self.cfg["injection_aim"], self.h_aim, self.e_aim, self.w_earth.body.mu))
        elif self.phase == CRUISE and not self.lunar:
            ok = np.zeros(self.N, dtype=bool)
            ok[live] = self._cruise_planet(live)
            self._fail(live & ~ok, 8)
            live = ~self.done
            self._start_edl(live)
            self._next(EDL)
        elif self.phase == CRUISE:
            ok = np.zeros(self.N, dtype=bool)
            ok[live] = self._cruise(live)
            self._fail(live & ~ok, 8)
            live = ~self.done
            self.switch_world(self.w_target)
            self.sim.dt = self.cfg["dt_space"]
            self._next(LOI)
            self.burn.start(live, self.dv_loi, t_fire=self.t_ign, rtn=True, energy=self.e_loi, dv_rtn=self.dv_rtn)
        elif self.phase == LUNAR_ORBIT:
            # An orbit that dips into the ground (a flawed insertion) ends there.
            rp, _ = kepler.apsides(sim.r, sim.v, sim.world.body.mu)
            self._fail(live & (rp < sim.world.body.radius + 20e3), 2)
            live = ~self.done
            self._plan_doi(live)
            self._next(DOI)
            self.burn.start(live, self.dv_doi, t_fire=self.t_ign)
        elif self.phase == TO_PDI:
            self._coast_to(live, self.t_pdi - 30.0)
            sim.dt = self.cfg["dt_descent"]
            self._start_descent(live)
            self._next(DESCENT)

    def _start_descent(self, live):
        # The high gate along the approach (the ground track over the site, not due east).
        _, ve, _ = self.sim.local_state()
        u = ve[live, :2].mean(0)
        u = u / max(np.linalg.norm(u), 1e-9)
        p = DescentParams(group=0, divert_radius=500.0, high_gate=(-1500.0 * u[0], -1500.0 * u[1], 2000.0),
                          high_gate_vel=(40.0 * u[0], 40.0 * u[1], -25.0))
        self.descent = DescentAutopilot(self.sim, p, start_phase=0)

    def _state(self, m):
        """Ecliptic states of environments m relative to the current world's body."""
        sim = self.sim
        r, v = self.to_ecl(sim.world, sim.r[m], sim.v[m])
        return r, v, np.full(int(m.sum()), self.nb.idx[sim.world.body.name])

    def _set_state(self, m, r, v, c, t):
        sim = self.sim
        k = self.nb.idx[sim.world.body.name]
        r, v = self.nb.change_centre(r, v, t, c, np.full(len(c), k))
        sim.r[m], sim.v[m] = self.from_ecl(sim.world, r, v)
        sim.t[m] = t

    def _coast_to(self, m, t_end, stop=None):
        """Coast environments m to t_end (scalar, per environment of the batch, or
        per environment of m)."""
        if not m.any():
            return np.zeros(0, dtype=bool)
        r, v, c = self._state(m)
        t = self.sim.t[m].copy()
        t_end = np.asarray(t_end, float)
        t_end = np.full(len(t), float(t_end)) if t_end.ndim == 0 else (t_end[m] if len(t_end) == self.N else t_end)
        r, v, t, c, hit = self.nb.propagate(r, v, t, c, t_end, stop=stop)
        self._record_coast(m, r, v, t, c)
        self._set_state(m, r, v, c, t)
        return hit

    def _record_coast(self, m, r, v, t, c):
        self.coast_track.append({"t": t.tolist(), "centre": [self.nb.names[k] for k in c],
                                 "r": np.round(r, 0).tolist(), "env": np.nonzero(m)[0].tolist()})

    # ------------------------------------------------------- targeting
    def _arrive(self, r, v, t, c, t_max, t_late=None):
        """Propagate to the closest approach to the target (periapsis if captured by
        its sphere; for a planet the entry interface first), or to t_max: r, v, t,
        c, reached. t_late: past it, the closest approach from afar (a first guess
        that misses by more than the sphere) stops too."""
        kt = self.kt
        r_ei = None if self.lunar else self.w_target.body.radius + self.cfg["entry_altitude"]

        def stop(rr, vv, tt, cc):
            rm, vm = self.nb.change_centre(rr, vv, tt, cc, np.full(len(cc), kt))
            rn = np.linalg.norm(rm, axis=1)
            recede = np.einsum("ni,ni->n", rm, vm) > 0
            s = (rn < 2.0 * self.nb.soi[kt]) & recede
            if r_ei is not None:
                s |= rn < r_ei
            if t_late is not None:
                s |= recede & (tt > t_late)
            return s
        return self.nb.propagate(r, v, t, c, t_max, stop=stop)

    def _entry_point(self, r, v, t, c):
        """Target-centred state, time and downrange angle to the landing site (rad,
        positive ahead, in the orbit plane; the site taken edl_time later) at the
        entry interface, from a state stopped there by _arrive (the last fraction
        of a second closed on a straight line). entered: the interface was reached."""
        kt = self.kt
        rm, vm = self.nb.change_centre(r, v, t, c, np.full(len(c), kt))
        r_ei = self.w_target.body.radius + self.cfg["entry_altitude"]
        rn = np.linalg.norm(rm, axis=1)
        vr = np.einsum("ni,ni->n", rm, vm) / rn
        entered = rn < r_ei + 1e3
        dt = np.where(entered & (vr < -1.0), (r_ei - rn) / np.minimum(vr, -1.0), 0.0)
        rm = rm + vm * dt[:, None]
        te = t + dt
        e, hh = unit(rm), unit(cross(rm, vm))
        s = self._site_dir(te + self.cfg["edl_time"])
        phi = np.arctan2(np.einsum("ni,ni->n", hh, cross(e, s)), np.einsum("ni,ni->n", e, s))
        gam = np.arcsin(np.clip(np.einsum("ni,ni->n", e, unit(vm)), -1, 1))
        return rm, vm, te, phi, gam, entered

    def _t_periapsis(self, r, v, t, c, vinf):
        """Time of periapsis of the osculating target-centred hyperbola."""
        mu = self.nb.mu[self.kt]
        rm, vm = self.nb.change_centre(r, v, t, c, np.full(len(c), self.kt))
        a = mu / vinf ** 2
        rn = np.linalg.norm(rm, axis=1)
        e = np.maximum(np.linalg.norm(cross(vm, cross(rm, vm)) / mu - rm / rn[:, None], axis=1), 1.0 + 1e-6)
        H = np.sign(np.einsum("ni,ni->n", rm, vm)) * np.arccosh(np.maximum((1.0 + rn / a) / e, 1.0))
        return t - (e * np.sinh(H) - H) * np.sqrt(a ** 3 / mu)

    def _aimed_entry(self, S, vinf, tp):
        """The aimed approach for asymptote S and speed vinf passing periapsis at tp:
        the hyperbola through the aim point (toward the site, at the |B| of the entry
        flight-path angle). Returns the downrange angle to the site at its entry
        interface (rad; the site taken edl_time later) and whether it passes over the
        site with the planet's rotation (prograde)."""
        mu = self.nb.mu[self.kt]
        r_ei = self.w_target.body.radius + self.cfg["entry_altitude"]
        a = mu / vinf ** 2
        n = np.sqrt(a ** 3 / mu)
        b = r_ei * np.cos(np.radians(self.cfg["entry_path_angle_deg"])) * np.sqrt(1 + 2 * mu / (r_ei * vinf ** 2))
        ea = np.sqrt(1.0 + (b / a) ** 2)
        He = -np.arccosh(np.maximum((1.0 + r_ei / a) / ea, 1.0))
        te = tp + (ea * np.sinh(He) - He) * n
        s = self._site_dir(te + self.cfg["edl_time"])
        sp = unit(s - np.einsum("ni,ni->n", s, S)[:, None] * S)
        hh = unit(cross(sp, S))
        P = S / ea[:, None] - cross(hh, S) * (np.sqrt(ea ** 2 - 1) / ea)[:, None]
        Q = cross(hh, P)
        nu = -np.arccos(np.clip((a * (ea ** 2 - 1) / r_ei - 1.0) / ea, -1.0, 1.0))
        eu = np.cos(nu)[:, None] * P + np.sin(nu)[:, None] * Q
        phi = np.arctan2(np.einsum("ni,ni->n", hh, cross(eu, s)), np.einsum("ni,ni->n", eu, s))
        pole = self.C[self.cfg["target"]][:, 2]
        return phi, hh @ pole > 0

    def _pick_arrival(self, r0, v0, t0, c0, dv, t_guess):
        """Time of periapsis for the entry: within a rotation of the approach found
        (an impulse dv at (r0, v0, t0)), the nearest at which the aimed approach meets
        the entry's downrange angle to the site while passing over it with the
        planet's rotation. Each rotation offers two such times, one with the rotation
        and one against it; the corrections went to either, and an entry against
        Mars' rotation, 450 m/s faster through the air, flew 180 km past the site
        (the downrange angle is the prograde entry's, edl_range_deg)."""
        t_late = float(np.min(t0 + 0.7 * (t_guess - t0)))
        r, v, t, c, _ = self._arrive(r0, v0 + dv, t0, c0, t0 + 420.0 * 86400.0, t_late=t_late)
        _, S, _, _, vinf = self._bplane(r, v, t, c)
        tp0 = self._t_periapsis(r, v, t, c, vinf)
        n, P_rot = len(t0), 2 * np.pi / self.w_target.body.rotation_rate
        g = np.linspace(-1.0, 1.0, 577) * P_rot                       # 5 min steps on Mars
        G = len(g)
        phi, pro = self._aimed_entry(np.repeat(S, G, 0), np.repeat(vinf, G), (tp0[:, None] + g[None]).ravel())
        d = ((phi - np.radians(self.cfg["edl_range_deg"]) + np.pi) % (2 * np.pi) - np.pi).reshape(n, G)
        pro = pro.reshape(n, G)
        cross_ = (np.sign(d[:, :-1]) != np.sign(d[:, 1:])) & (np.abs(d[:, :-1]) < 1.0) & pro[:, :-1] & pro[:, 1:]
        frac = d[:, :-1] / np.where(cross_, d[:, :-1] - d[:, 1:], 1.0)
        dt = np.where(cross_, g[None, :-1] + frac * (g[1] - g[0]), np.inf)
        k = np.argmin(np.abs(dt), axis=1)
        best = dt[np.arange(n), k]
        # (None found: the prograde time nearest the angle.)
        alt = g[np.argmin(np.where(pro, np.abs(d), np.inf), axis=1)]
        return tp0 + np.where(np.isfinite(best), best, alt)

    def _bplane(self, r, v, t, c):
        """B-plane of the approach from the osculating target-centred orbit:
        incoming asymptote S, B = b (S x h), T in the ecliptic, R = S x T.
        Returns B (N, 3), S, T, R, v_inf."""
        km = self.kt
        mu = self.nb.mu[km]
        rm, vm = self.nb.change_centre(r, v, t, c, np.full(len(c), km))
        rn = np.linalg.norm(rm, axis=1)
        h = cross(rm, vm)
        hn = np.linalg.norm(h, axis=1)
        ev = cross(vm, h) / mu - rm / rn[:, None]
        e = np.maximum(np.linalg.norm(ev, axis=1), 1.0 + 1e-6)
        vinf = np.sqrt(np.maximum(np.einsum("ni,ni->n", vm, vm) - 2 * mu / rn, 1e-6))
        eh, hh = unit(ev), h / hn[:, None]
        S = (eh + np.sqrt(e * e - 1)[:, None] * cross(hh, eh)) / e[:, None]
        B = (hn / vinf)[:, None] * unit(cross(S, hh))
        T = unit(cross(S, np.array([0.0, 0.0, 1.0])))
        R = cross(S, T)
        return B, S, T, R, vinf

    def _site_dir(self, t):
        """Unit vector of the landing site from the target's centre, ecliptic, at times t."""
        w = self.w_target
        rs, _ = w.site_state(np.asarray(t, float))
        return unit(rs @ self.C[self.cfg["target"]].T)

    def _target(self, r0, v0, t0, c0, dv0, iters=12, verbose=False, timing=False, t_guess=None, max_step=60.0,
                tp_target=None):
        """Impulse at (r0, v0, t0) (ecliptic, centre c0) for the approach: the B-plane
        aim point that gives periapsis at the orbit altitude (the Moon) or the entry
        flight-path angle at the entry interface (a planet), in a plane holding the
        landing site (6 h after arrival; edl_time after entry). B is nearly linear
        in the impulse (periapsis radius is not: it folds at a grazing pass); two
        conditions on three components, so the least-norm Newton step through a
        finite-difference Jacobian of the N-body model, and the arrival time floats
        (fixing it too made the lunar system near-singular: thousands of m/s).
        timing (a planet, on the cruise): a third condition, the time of periapsis
        tp_target picked at the injection's planning for the entry's downrange angle
        to the site (_pick_arrival; Mars turns 15 km of its equator under the track a
        minute); months out a fraction of a m/s moves the arrival by minutes. (Held
        as the angle itself, at the actual entry point it was non-linear in B and
        stalled 200 km off the aim; on the aimed approach it had two solutions a
        rotation, with and against the rotation.)
        Returns the impulse, the arrival time and the residual (km)."""
        n = len(t0)
        km = self.kt
        mu = self.nb.mu[km]
        Rt = self.w_target.body.radius
        if self.lunar:
            rp_t = Rt + self.cfg["orbit_altitude"]
            t_max = t0 + 8.0 * 86400.0
            eps = np.full(n, 0.2)
            timing = False
        else:
            r_ei = Rt + self.cfg["entry_altitude"]
            cg = np.cos(np.radians(self.cfg["entry_path_angle_deg"]))
            t_max = t0 + 420.0 * 86400.0
            # Finite-difference step: ~100 km of B whatever the time to go.
            t_to = (t_guess if t_guess is not None else t0 + 300 * 86400.0) - t0
            eps = np.clip(1e5 / np.maximum(t_to, 1e4), 0.0005, 2.0)
        ne = 3 if timing else 2
        t_late = None if t_guess is None else float(np.min(t0 + 0.7 * (t_guess - t0)))
        dv = dv0.copy()
        F0 = np.full((n, ne), np.inf)
        t_arr = t0.copy()
        E = np.eye(3)
        side = None
        for it in range(iters):
            # Nominal and three perturbed impulses in one batch.
            DV = np.concatenate([dv] + [dv + eps[:, None] * E[k] for k in range(3)], 0)
            R0, T0, C0 = np.tile(r0, (4, 1)), np.tile(t0, 4), np.tile(c0, 4)
            V0 = np.tile(v0, (4, 1)) + DV
            r, v, t, c, hit = self._arrive(R0, V0, T0, C0, np.tile(t_max, 4), t_late=t_late)
            t_arr = t[:n].copy()
            B, S, T, R, vinf = self._bplane(r, v, t, c)
            # Aim: perpendicular to S, toward the site's direction seen in the B-plane
            # (then the orbit plane holds the site).
            # Every member aims by its own asymptote, speed and arrival (the aim
            # point moves with the impulse: held at the nominal's, the iteration
            # converged only linearly, ~0.5 per step), all on the nominal's axes.
            T0b, R0b = np.tile(T[:n], (4, 1)), np.tile(R[:n], (4, 1))
            s = self._site_dir(t + (6 * 3600.0 if self.lunar else self.cfg["edl_time"]))
            sp = unit(s - np.einsum("ni,ni->n", s, S)[:, None] * S)
            # (The side: for a planet toward the site, the entry then falls on its side of the
            # planet; for the Moon the nominal's at the first iteration. Then kept: chosen per member
            # and per iteration it flipped where B ran nearly across the aim line.)
            if side is None:
                side = np.sign(np.einsum("ni,ni->n", sp[:n], B[:n])) + (np.einsum("ni,ni->n", sp[:n], B[:n]) == 0)
                if not self.lunar:
                    side = np.ones(n)
            sp = sp * np.tile(side, 4)[:, None]
            if self.lunar:
                b_t = rp_t * np.sqrt(1 + 2 * mu / (rp_t * vinf ** 2))
            else:
                b_t = r_ei * cg * np.sqrt(1 + 2 * mu / (r_ei * vinf ** 2))
            dB = B - b_t[:, None] * sp
            cols = [np.einsum("ni,ni->n", dB, T0b) / 1e3, np.einsum("ni,ni->n", dB, R0b) / 1e3]
            if timing:
                # (In km of the site's rotation: 15 km of Mars' equator a minute.)
                tp = self._t_periapsis(r, v, t, c, vinf)
                cols.append((tp - np.tile(tp_target, 4)) * self.w_target.body.rotation_rate * Rt / 1e3)
            F = np.stack(cols, 1)
            F0 = F[:n]
            J = np.stack([(F[(k + 1) * n:(k + 2) * n] - F0) / eps[:, None] for k in range(3)], 2)  # (n, eq, 3 dv)
            JJt = np.einsum("nik,njk->nij", J, J) + 1e-9 * np.eye(ne)
            step = -np.einsum("nki,nk->ni", J, np.linalg.solve(JJt, F0[..., None])[..., 0])
            sn = np.linalg.norm(step, axis=1, keepdims=True)
            step *= np.minimum(1.0, max_step / np.maximum(sn, 1e-9))
            # Backtracking: an impulse that made the miss worse is replaced by the point
            # halfway back to the best one (far from the aim, B is not linear enough for a
            # full step: one trans-Mars injection oscillated by 10^5 km).
            fn = np.linalg.norm(F0, axis=1)
            if it == 0:
                fbest, dv_best, F_best, t_best = fn.copy(), dv.copy(), F0.copy(), t_arr.copy()
            better = fn <= fbest
            fbest = np.where(better, fn, fbest)
            dv_best[better], F_best[better], t_best[better] = dv[better], F0[better], t_arr[better]
            dv = np.where(better[:, None], dv + step, dv_best + 0.5 * (dv - dv_best))
            if verbose:
                print(f"  it {it}: F {F0.round(2).tolist()} step {sn.ravel().round(4).tolist()}", flush=True)
            if np.abs(F_best).max() < 0.5 and (sn.max() < 0.01 or not self.lunar):
                break
        # (The best impulse evaluated, with its Newton step if it was the last one.)
        return np.where(better[:, None], dv, dv_best), t_best, F_best

    def _plan_tli(self, m):
        """Coast in the parking orbit to the injection point, opposite the Moon at
        arrival, and target the injection on the N-body model."""
        sim = self.sim
        idx = np.nonzero(m)[0]
        r, v, c = self._state(m)
        t = sim.t[m].copy()
        mu = self.nb.mu[self.nb.idx["earth"]]
        rn = np.linalg.norm(r, axis=1)
        period = 2 * np.pi * np.sqrt(rn ** 3 / mu)
        # Sample one and a half orbits; pick the point most opposite the Moon at arrival
        # (for a planet: the departure hyperbola's perigee, its true anomaly at
        # infinity behind the asymptote).
        km, ke = self.nb.idx["moon"], self.nb.idx["earth"]
        if not self.lunar:
            vi = self._v_inf_departure(t + 3600.0)
            S, v_inf = unit(vi), np.linalg.norm(vi, axis=1)
            nu_inf = np.arccos(-1.0 / (1.0 + rn * v_inf ** 2 / mu))
        best_t = t.copy()
        best = np.full(len(t), np.inf)
        rr, vv, tt, cc = r.copy(), v.copy(), t.copy(), c.copy()
        for k in range(1, 121):
            rr, vv, tt, cc, _ = self.nb.propagate(rr, vv, tt, cc, t + period * 1.5 * k / 120)
            if self.lunar:
                r_a = 0.5 * (np.linalg.norm(rr, axis=1) + 384400e3)
                tof = np.pi * np.sqrt(r_a ** 3 / mu)
                P, _ = self.nb.positions(tt + tof)
                mdir = unit(P[np.arange(len(tt)), km] - P[np.arange(len(tt)), ke])
                score = np.einsum("ni,ni->n", unit(rr), mdir)       # -1: opposite
            else:
                u, hh = unit(rr), unit(cross(rr, vv))
                ahead = np.arctan2(np.einsum("ni,ni->n", hh, cross(u, S)), np.einsum("ni,ni->n", u, S)) % (2 * np.pi)
                score = np.abs(ahead - nu_inf)
            better = score < best
            best = np.where(better, score, best)
            best_t = np.where(better, tt, best_t)
        # Back to the injection point; first guess: the Hohmann impulse to the Moon's
        # distance at arrival (the perigee speed of the departure hyperbola), along
        # the velocity.
        rr, vv, tt, cc, _ = self.nb.propagate(r, v, t, c, best_t - 1e-3)
        r1 = np.linalg.norm(rr, axis=1)
        if self.lunar:
            P, _ = self.nb.positions(tt + np.pi * np.sqrt((0.5 * (r1 + 384400e3)) ** 3 / mu))
            r_a = np.linalg.norm(P[:, km] - P[:, ke], axis=1)
            dv_h = np.sqrt(mu * (2 / r1 - 2 / (r1 + r_a))) - np.linalg.norm(vv, axis=1)
            t_guess = None
        else:
            dv_h = np.sqrt(v_inf ** 2 + 2 * mu / r1) - np.linalg.norm(vv, axis=1)
            t_guess = np.full(len(tt), t_from_date(self.cfg["arrival"]))
        dv0 = unit(vv) * dv_h[:, None]
        dv, t_arr, F = self._target(rr, vv, tt, cc, dv0, iters=12 if self.lunar else 16,
                                    verbose=self.cfg["verbose"], t_guess=t_guess)
        if not self.lunar:
            # Then the arrival time too (the entry's downrange angle to the site, with
            # the rotation): from the parking orbit a few m/s move it by hours.
            tp_t = self._pick_arrival(rr, vv, tt, cc, dv, t_arr)
            self.tp_target = np.zeros(self.N)
            self.tp_target[m] = tp_t
            dv, t_arr, F = self._target(rr, vv, tt, cc, dv, iters=10, verbose=self.cfg["verbose"], timing=True, t_guess=t_arr,
                                        tp_target=tp_t)
        self.t_arr = np.zeros(self.N)
        self.t_arr[m] = t_arr
        # The burn is centred on the injection point: start half a burn (and the turn) early.
        m_now = sim.diag["mass"][m]
        e = self.vm.engines
        F_up = float((e.thrust_vac * self.vm.eng_active[sim.cfg[idx[0]]]).sum())
        isp = float(e.isp_vac[self.vm.eng_active[sim.cfg[idx[0]]]].max())
        t_burn = m_now * isp * G0 / F_up * (1 - np.exp(-np.linalg.norm(dv, axis=1) / (isp * G0)))
        t_start = tt - 0.5 * t_burn - 45.0
        self.t_ign = np.zeros(self.N)
        self.t_ign[m] = tt - 0.5 * t_burn
        self._coast_to(m, t_start)
        self.dv_tli = np.zeros((self.N, 3))
        C = self.C["earth"]
        self.dv_tli[m] = dv @ C                               # into the Earth's inertial frame
        # The burn is guided onto the impulsive solution's own conic (its angular
        # momentum and eccentricity vectors, two-body about the Earth): wherever the
        # long burn ends, it ends on that orbit. (Aimed at a point of the arc half a day
        # or two days on, Lambert's problem turned ~170 deg, its plane ill-defined: the
        # guidance cut off with 20-30 m/s left and the first correction paid 50-80.)
        rp_, vp_ = rr, vv + dv
        h_ = cross(rp_, vp_)
        e_ = cross(vp_, h_) / mu - unit(rp_)
        self.h_aim = np.zeros((self.N, 3))
        self.e_aim = np.zeros((self.N, 3))
        self.h_aim[m] = h_ @ C
        self.e_aim[m] = e_ @ C
        # The impulsive solution, for the injection's execution error (_injection_error).
        self.ref_inj = (rr.copy(), (vv + dv).copy(), tt.copy(), cc.copy())
        self.log.append((float(t_start.mean()), "tli_plan",
                         f"dv {np.linalg.norm(dv, axis=1).round(1).tolist()} m/s, residual {np.abs(F).max(1).round(3).tolist()}"))

    def _injection_error(self, m):
        """Position and velocity of the flown injection against the impulsive
        solution's trajectory at the same time (N-body), logged at the start of the
        cruise."""
        ref = getattr(self, "ref_inj", None)
        if ref is None:
            return
        r, v, c = self._state(m)
        t = self.sim.t[m].copy()
        rr, vr, tr, cr, _ = self.nb.propagate(*ref, t)
        rr, vr = self.nb.change_centre(rr, vr, t, cr, c)
        dr, dv = r - rr, v - vr
        R, T, Nn = rtn_basis(rr, vr)
        rtn = lambda x: np.stack([np.einsum("ni,ni->n", x, R), np.einsum("ni,ni->n", x, T), np.einsum("ni,ni->n", x, Nn)], 1)
        self.log.append((float(t.mean()), "injection_error",
                         f"dr RTN {(rtn(dr) / 1e3).round(1).tolist()} km, dv RTN {rtn(dv).round(2).tolist()} m/s"))

    def _cruise(self, m):
        """Trajectory corrections (impulses re-targeted on the N-body model) and the
        coast to lunar orbit insertion. Returns the environments that reach the Moon."""
        sim = self.sim
        idx = np.nonzero(m)[0]
        c0 = self.cfg
        isp = float(self.vm.engines.isp_vac[self.vm.engines.element == self.lander_el].max())
        for d in c0["tcm_days"]:
            t_tcm = (sim.t[m] + d * 86400.0) if d > 0 else (self.t_arr[m] + d * 86400.0)
            self._coast_to(m, t_tcm)
            r, v, c = self._state(m)
            dv, t_arr, F = self._target(r, v, sim.t[m].copy(), c, np.zeros_like(r))
            self.t_arr[m] = t_arr
            v = v + dv
            self._set_state(m, r, v, c, sim.t[m].copy())
            mass = sim.diag["mass"][m]
            sim.prop[idx, self.lander_el] -= mass * (1 - np.exp(-np.linalg.norm(dv, axis=1) / (isp * G0)))
            self.log.append((float(sim.t[m].mean()), "tcm", f"dv {np.linalg.norm(dv, axis=1).round(2).tolist()} m/s"))
        # Arrival: perilune, then lunar orbit insertion centred on it.
        r, v, c = self._state(m)
        t = sim.t[m].copy()
        ra, va, ta, ca, hit = self._arrive(r, v, t, c, t + 4 * 86400.0)
        mu_m = self.nb.mu[self.nb.idx["moon"]]
        rpn = np.linalg.norm(ra, axis=1)
        v_circ = np.sqrt(mu_m / rpn)
        dv_loi = unit(va) * (v_circ - np.linalg.norm(va, axis=1))[:, None]
        F_l = float(self.vm.engines.thrust_vac[self.vm.engines.element == self.lander_el].sum())
        mass = sim.diag["mass"][m]
        t_burn = mass * isp * G0 / F_l * (1 - np.exp(-np.linalg.norm(dv_loi, axis=1) / (isp * G0)))
        self._coast_to(m, ta - 0.5 * t_burn - 60.0)
        self.t_ign = np.zeros(self.N)
        self.t_ign[m] = ta - 0.5 * t_burn
        self.dv_loi = np.zeros((self.N, 3))
        self.dv_loi[m] = dv_loi @ self.C[self.cfg["target"]]
        rm, vm_ = self.nb.change_centre(ra, va, ta, ca, np.full(len(ca), self.nb.idx["moon"]))
        self.dv_rtn = np.zeros((self.N, 3))
        self.dv_rtn[m] = np.einsum("nij,nj->ni", np.stack(rtn_basis(rm, vm_), 1), dv_loi)
        # Capture: cut off at the energy of the circular orbit through perilune.
        self.e_loi = np.full(self.N, np.nan)
        self.e_loi[m] = -mu_m / (2.0 * np.linalg.norm(rm, axis=1))
        self.log.append((float(ta.mean()), "perilune", f"altitude {((rpn - self.w_target.body.radius) / 1e3).round(1).tolist()} km, "
                         f"LOI dv {np.linalg.norm(dv_loi, axis=1).round(1).tolist()} m/s"))
        return hit

    def _cruise_planet(self, m):
        """Interplanetary cruise: the corrections (impulses on the lander's thrusters,
        re-targeted on the N-body model; after the first, with the entry's downrange
        angle held too), then the coast to edl_lead before the entry interface.
        Returns the environments whose trajectory enters the atmosphere."""
        sim = self.sim
        idx = np.nonzero(m)[0]
        c0 = self.cfg
        isp = float(self.vm.engines.isp_vac[self.vm.engines.element == self.lander_el].max())
        t_inj = sim.t[m].copy()
        for k, d in enumerate(c0["tcm_days"]):
            t_tcm = (t_inj + d * 86400.0) if d > 0 else (self.t_arr[m] + d * 86400.0)
            self._coast_to(m, t_tcm)
            r, v, c = self._state(m)
            t = sim.t[m].copy()
            # (A trust region of 5 m/s a step: a correction is small, and a full Newton step
            # on the timing condition once threw the trajectory 10^5 km off.)
            dv, t_arr, F = self._target(r, v, t, c, np.zeros_like(r), iters=14, timing=k > 0, max_step=5.0, verbose=self.cfg["verbose"],
                                        t_guess=self.t_arr[m], tp_target=self.tp_target[m])
            self.t_arr[m] = t_arr
            self._set_state(m, r, v + dv, c, t)
            mass = sim.diag["mass"][m]
            sim.prop[idx, self.lander_el] -= mass * (1 - np.exp(-np.linalg.norm(dv, axis=1) / (isp * G0)))
            self.log.append((float(t.mean()), "tcm", f"dv {np.linalg.norm(dv, axis=1).round(3).tolist()} m/s, "
                             f"residual {np.abs(F).max(1).round(2).tolist()} km"))
        r, v, c = self._state(m)
        t = sim.t[m].copy()
        ra, va, ta, ca, _ = self._arrive(r, v, t, c, t + 30 * 86400.0)
        _, _, te, phi, gam, entered = self._entry_point(ra, va, ta, ca)
        self.t_ei = np.zeros(self.N)
        self.t_ei[m] = te
        self._coast_to(m, te - c0["edl_lead"])
        self.log.append((float(te.mean()), "entry_interface",
                         f"flight-path angle {np.degrees(gam).round(2).tolist()} deg, downrange to the site "
                         f"{(phi * self.w_target.body.radius / 1e3).round(1).tolist()} km"))
        return entered

    def _start_edl(self, live):
        """Into the target's frame, the entry attitude (heat shield into the wind,
        turned during the coast) and the entry, descent and landing pilot; the cruise
        stage goes on the first step."""
        sim = self.sim
        self.switch_world(self.w_target)
        sim.dt = self.cfg["dt_edl"]
        x = -unit(sim.v - sim.world.corotation(sim.r))
        y = unit(cross(unit(sim.r), x))
        R = np.stack([x, y, cross(x, y)], 2)
        sim.q[live] = quat_from_matrix(R)[live]
        sim.w[live] = 0.0
        from .planetary import EDLPilot
        self.edl = EDLPilot(sim, self.cfg["edl"])
        self.edl.reset(np.ones(self.N, dtype=bool))
        self.release_due = live & (self.vm.n_pay > 0)

    def _plan_doi(self, m):
        """Pick the revolution whose ground track passes nearest the site, and put the
        descent orbit's perilune pdi_range_deg uprange of it."""
        sim = self.sim
        c0 = self.cfg
        w = sim.world
        mu = w.body.mu
        r = sim.r[m]
        v = sim.v[m]
        h = unit(cross(r, v))
        rn = np.linalg.norm(r, axis=1)
        period = 2 * np.pi * np.sqrt(rn ** 3 / mu)
        t = sim.t[m]
        best_t = t.copy()
        best = np.full(len(t), np.inf)
        # Over two days: the site's distance from the orbit plane (the Moon turns under it).
        for k in range(0, 48 * 4):
            tk = t + 900.0 * k
            rs, _ = w.site_state(tk)
            s = unit(rs)
            off = np.abs(np.einsum("ni,ni->n", s, h))
            better = off < best
            best, best_t = np.where(better, off, best), np.where(better, tk, best_t)
        # Coast (on the full model: an elliptic, perturbed orbit drifts from a circular
        # period by a quarter turn over two days) to a revolution and a half before.
        self._coast_to(m, np.maximum(best_t - 1.5 * period, t))
        r, v, t = sim.r[m], sim.v[m], sim.t[m]
        h = unit(cross(r, v))
        rn = np.linalg.norm(r, axis=1)
        a = 1.0 / (2.0 / rn - np.einsum("ni,ni->n", v, v) / mu)
        period = 2 * np.pi * np.sqrt(a ** 3 / mu)
        # Target perilune: pdi_range_deg uprange of the site (at the plane's closest
        # approach) in the orbit plane, pdi_altitude up. The orbit after insertion is
        # not circular, so the opposite point of a circular orbit misses it: over the
        # next 1.3 revolutions (two-body), every candidate DOI point gets the
        # along-track cut that puts its new perilune at that radius, and the one whose
        # perilune falls nearest the target direction is flown.
        rs, _ = w.site_state(best_t)
        sp = unit(rs - np.einsum("ni,ni->n", rs, h)[:, None] * h)
        D = np.radians(c0["pdi_range_deg"])
        p_t = np.cos(D) * sp - np.sin(D) * cross(h, sp)
        rp_t = w.body.radius + c0["pdi_altitude"]
        n, K = len(t), 260
        dts = 120.0 + np.linspace(0.0, 1.3, K)[None, :] * period[:, None]
        rk, vk = kepler.propagate(np.repeat(r, K, 0), np.repeat(v, K, 0), dts.ravel(), mu)
        f, ok = self._cut_to_perilune(rk, vk, rp_t, mu)
        v2 = vk * f[:, None]
        hv = cross(rk, v2)
        ev = cross(v2, hv) / mu - unit(rk)
        ang = np.arccos(np.clip(np.einsum("ni,ni->n", unit(ev), np.repeat(p_t, K, 0)), -1, 1))
        ang = np.where(ok, ang, np.inf).reshape(n, K)
        k = ang.argmin(1)
        t_doi = t + dts[np.arange(n), k]
        self._coast_to(m, t_doi - 20.0)
        # The cut at the actual DOI point (20 s on, two-body).
        r20, v20 = kepler.propagate(sim.r[m], sim.v[m], np.full(n, 20.0), mu)
        f, _ = self._cut_to_perilune(r20, v20, rp_t, mu)
        self.dv_doi = np.zeros((self.N, 3))
        self.dv_doi[m] = v20 * (f - 1.0)[:, None]
        el = kepler.state_to_elements(r20, v20 * f[:, None], mu)
        n_mean = np.sqrt(mu / el.a ** 3)
        to_peri = ((2 * np.pi - kepler.true_to_mean(el.nu, el.e)) % (2 * np.pi)) / n_mean
        self.t_ign = np.zeros(self.N)
        self.t_ign[m] = t_doi
        self.t_pdi = np.zeros(self.N)
        self.t_pdi[m] = t_doi + to_peri
        best = ang[np.arange(n), k]
        self.log.append((float(sim.t[m].mean()), "doi_plan", f"perilune {np.degrees(best).round(2).tolist()} deg off its target"))

    @staticmethod
    def _cut_to_perilune(r, v, rp, mu):
        """Speed factor f (along the velocity) that puts perilune at radius rp, by
        bisection (perilune grows with f below the current speed); ok: reachable."""
        rn = np.linalg.norm(r, axis=1)
        v2 = np.einsum("ni,ni->n", v, v)
        hn = np.linalg.norm(cross(r, v), axis=1)

        def peri(f):
            eps = 0.5 * f * f * v2 - mu / rn
            h2 = (f * hn) ** 2
            e = np.sqrt(np.maximum(1 + 2 * eps * h2 / mu ** 2, 0.0))
            return h2 / (mu * (1 + e))
        lo, hi = np.full(len(rn), 0.5), np.ones(len(rn))
        ok = (peri(lo) < rp) & (peri(hi) > rp)
        for _ in range(50):
            mid = 0.5 * (lo + hi)
            below = peri(mid) < rp
            lo, hi = np.where(below, mid, lo), np.where(below, hi, mid)
        return 0.5 * (lo + hi), ok

    # --------------------------------------------------------- evaluation
    def _fail(self, m, code):
        new = m & ~self.done
        self.failed[new] = code
        self.done |= new
        self.outcome[new] = code
        self.sim.hold |= new

    def _observe(self):
        sim = self.sim
        alt = sim.diag.get("altitude", np.zeros(self.N))
        v = np.linalg.norm(sim.v, axis=1)
        return np.stack([alt / 1e5, v / 1e4, sim.cfg / 2.0, np.full(self.N, self.phase / 9.0),
                         sim.diag.get("q", np.zeros(self.N)) / 1e4, sim.diag.get("mass", np.ones(self.N)) / 1e5,
                         (sim.t - self.t0) / 86400.0, self.done.astype(float)], 1).astype(np.float32)

    def _evaluate(self):
        sim, d = self.sim, self.sim.diag
        N = self.N
        term = np.zeros(N, dtype=bool)
        outcome = np.zeros(N, dtype=int)
        live = ~self.done & ~sim.hold
        ph = self.phase
        if ph == ASCENT:
            crash = live & (d["altitude"] < -10.0) & (sim.t - self.t0 > 5.0)
            broke = live & (d["q"] > 60e3)
            self._fail(crash | broke, 7)
            ok = live & (self.ascent.phase == ASC_DONE)
            rp = self._perigee()
            self._fail(ok & (rp < self.w_earth.body.radius + 120e3), 7)
            self._hold(ok & ~self.done)
            if (self.phase_done | self.done).all():
                self._next(PARK)
        elif ph in (TLI, LOI, DOI):
            done = live & self.burn.update()
            if ph == TLI:
                # The upper stage is let go once the injection is flown and its engine has
                # spooled down (let go at once, it took the cut-off's tail impulse, the
                # ~10 m/s the guidance cuts early for, with it).
                self.sep_due = getattr(self, "sep_due", np.zeros(N, dtype=bool)) | done
                done = np.zeros(N, dtype=bool)
                sep_now = self.sep_due & (sim.cfg == self.cfg_cruise) & live
                self._hold(sep_now)
            else:
                self._hold(done)
            if (self.phase_done | self.done).all():
                if ph == TLI:
                    self._injection_error(~self.done)
                self._next({TLI: CRUISE, LOI: LUNAR_ORBIT, DOI: TO_PDI}[ph])
        elif ph in (DESCENT, EDL):
            self._landing(live)
        timeout = live & (sim.t - self.t0 > self.cfg["max_days"] * 86400.0)
        self._fail(timeout, 3)
        newly = self.done & (self.outcome > 0)
        term = newly & ~getattr(self, "_reported", np.zeros(N, dtype=bool))
        self._reported = getattr(self, "_reported", np.zeros(N, dtype=bool)) | term
        outcome = np.where(term, self.outcome, 0)
        r = np.where(term & (outcome == 1), self.cfg["reward"]["success"], np.where(term, self.cfg["reward"]["failure"], 0.0))
        # (The base loop marks these done itself.)
        self.done &= ~term
        return r, term, np.zeros(N, dtype=bool), outcome

    def _perigee(self):
        sim = self.sim
        mu = sim.world.body.mu
        r, v = sim.r, sim.v
        rn = np.linalg.norm(r, axis=1)
        e_vec = (np.einsum("n,ni->ni", np.einsum("ni,ni->n", v, v) - mu / rn, r)
                 - np.einsum("n,ni->ni", np.einsum("ni,ni->n", r, v), v)) / mu
        e = np.linalg.norm(e_vec, axis=1)
        a = 1 / (2 / rn - np.einsum("ni,ni->n", v, v) / mu)
        return a * (1 - e)

    def _landing(self, live):
        sim, d = self.sim, self.sim.diag
        pe, ve, Renu = sim.local_state()
        tilt = np.degrees(np.arccos(np.clip(Renu[:, 2, 0], -1, 1)))
        ci = d["contact"]
        kind, pen = ci["kind"], ci["pen"]
        legs = ((kind == 1) & (pen > 0)).any(1)
        hard = ((kind == 2) & (pen > 0)).any(1)
        nl = self.vm.legs.count
        leg_F = ci["Fn"][:, :nl].max(1)
        self.max_leg = np.maximum(getattr(self, "max_leg", np.zeros(self.N)), leg_F)
        speed = np.linalg.norm(ve, axis=1)
        rest = live & (legs | hard) & (speed < 0.3)
        self.rest_t = np.where(rest, getattr(self, "rest_t", np.zeros(self.N)) + sim.dt, 0.0)
        settled = self.rest_t > 1.0
        on = np.linalg.norm(pe[:, :2], axis=1) < self.w_target.site.pad_radius
        overload = live & (self.max_leg > self.vm.legs.max_load)
        tipped = live & (legs | hard) & (tilt > 30.0)
        crash = live & hard & ~tipped
        success = live & settled & ~hard & (tilt < 10.0) & on & ~overload
        off = live & settled & ~success & ~overload & ~tipped & ~crash
        dry = live & (sim.prop[:, self.lander_el] <= 0) & ~(legs | hard)
        for m, code in ((success, 1), (tipped, 4), (overload, 5), (crash, 2), (off, 6), (dry, 9)):
            self._fail(m, code)

    def _episode_extra(self, mask):
        sim = self.sim
        pe, _, _ = sim.local_state()
        return {"phase": [PHASES[self.phase]] * int(mask.sum()),
                "mission_days": ((sim.t[mask] - self.t0[mask]) / 86400.0).tolist(),
                "miss_m": np.linalg.norm(pe[mask, :2], axis=1).tolist(),
                "lander_prop_left_kg": sim.prop[mask, self.lander_el].tolist()}

    def _decode(self, a):
        return Command.zeros(self.N)

    def baseline(self):
        return MissionPilot(self)


class MissionPilot:
    """Baseline: the ascent autopilot, the burn executor and the descent autopilot,
    each in its phase."""

    def __init__(self, task: MissionTask):
        self.task = task

    def reset(self, mask):
        pass

    def command(self, task) -> Command:
        sim = task.sim
        ph = task.phase
        if ph == ASCENT:
            cmd = task.ascent()
        elif ph in (TLI, LOI, DOI):
            cmd = task.burn.command()
            if ph == TLI:
                due = getattr(task, "sep_due", np.zeros(task.N, dtype=bool))
                cmd.separate = due & (sim.cfg < task.cfg_cruise) & (sim.diag["thrust"] < 1.0)
                cmd.throttle[due] = 0.0
        elif ph == EDL:
            cmd = task.edl.command()
            due = getattr(task, "release_due", np.zeros(task.N, dtype=bool)) & (sim.pay_on[:, 0] > 0 if task.vm.n_pay else False)
            cmd.release[due] = 0
        elif ph == DESCENT:
            cmd = task.descent()
        else:
            cmd = Command.zeros(task.N)
        cmd.throttle[sim.hold] = 0.0
        return cmd
