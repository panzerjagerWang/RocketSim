# SPDX-License-Identifier: BSD-3-Clause
"""Mission 3 — Recovery: land a spent booster on a pad or a drone ship.

Presets range from the classic RL benchmark to the full return:

    terminal        1.5 km, ~110 m/s down, small offsets            (easy)
    landing_burn    3.5-5 km, ~250 m/s down, +-250 m offsets          (default)
    droneship       landing_burn conditions onto a heaving, rolling deck
    asds_full       from stage separation: flip, entry burn, grid-fin glide,
                    landing burn onto a drone ship at the ballistic impact point
    rtls_full       from separation back to a landing zone near the pad
    starship_catch  a Super-Heavy-class booster from hot staging back to the
                    launch tower, caught by its arms (no legs)

Touchdown is physical (spring-damper legs with friction on the ground or the
moving deck). Success = the vehicle comes to rest upright (tilt < 10 deg) on
its legs inside the pad radius (on the deck), with no structural contact and
no leg overload.

A tower catch (config "catch") replaces the legs by the arms of the launch
tower: the vehicle's catch points (hardpoints at one station of the stage) must
come down through the arms' height slowly, upright, nearly still sideways and
within the arms' reach of the catch point; then the arms close. Passing below
the arms outside that window is a missed catch, touching the tower a crash
(flagged ``tower_hit`` in the episode record).
Coming down at least "safe_distance" from the tower is a "diverted" return: the
catch called off and the vehicle brought down away from the tower, whatever its
speed (Starship flight 15's booster: its guidance saw the boostback underperform
and the propellant run low, simulated the catch offshore and broke up before the
water). "divert" [east, north] is where the guidance then aims.
"""
from __future__ import annotations

import hashlib
import json
import pathlib

import numpy as np

from ..control.landing import LandingParams, RecoveryAutopilot
from ..mathx import quat_rotate, unit
from ..sim.placement import at_local
from ..sim.simulator import BASE_T_MAX, PHYSICS_VERSION, Command, RocketSim
from .base import Box, RocketTask, deep_update, rng_range
from .common import (ThrustVectorDecoder, apply_dispersions, body_axes_in, group_lit, group_min_throttle,
                     make_world, throttle_from_action, vehicle)

CACHE = pathlib.Path.home() / ".cache" / "rocketsim"


def nominal_separation(rocket: str, reserve: float, world_cfg: dict, target: dict | None = None,
                       physics: dict | None = None, ascent: dict | None = None) -> dict:
    """State of the booster at stage separation on the baseline ascent (cached).
    ``ascent``: AscentParams overrides of the launch (e.g. hot staging)."""
    # (The rocket's description itself is part of the key: an edited file is another rocket.)
    from ..vehicle.spec import load
    parts = [rocket, reserve, world_cfg, target, physics, PHYSICS_VERSION] + ([ascent] if ascent else []) \
        + [load(rocket).to_dict()]
    key = hashlib.sha1(json.dumps(parts, sort_keys=True, default=str).encode()).hexdigest()[:16]
    path = CACHE / f"separation_{key}.json"
    if path.exists():
        return json.loads(path.read_text())
    from .launch import LaunchTask
    cfg = {"rocket": rocket, "meco_reserve": reserve, "world": world_cfg, "dispersions": {}, "physics": physics}
    if target:
        cfg["target"] = target
    if ascent:
        cfg["baseline"] = ascent
    lt = LaunchTask(1, seed=0, config=cfg)
    lt.reset(seed=0)
    pilot = lt.baseline()
    base_T = 290.0
    for _ in range(200000):
        lt.sim.step(pilot.command(lt))
        if lt.sim.cfg[0] == 0:
            base_T = float(lt.sim.base_T[0])          # the booster's heat shield at separation
        if lt.sim.releases:
            break
    rel = lt.sim.releases[0]
    out = {"t": rel.t, "r": rel.r.tolist(), "v": rel.v.tolist(), "q": rel.q.tolist(), "w": rel.w.tolist(),
           "prop": rel.extra["prop"][0], "rcs_prop": rel.extra["rcs_prop"][0],
           "ignitions_used": 1, "base_T": base_T}
    if "plume_dv" in rel.extra:
        # Hot staging: the speed lost to the upper stage's jets, and the engines still burning.
        out.update(plume_dv=rel.extra["plume_dv"], lit=rel.extra["lit"], throttle=rel.extra["throttle"])
    CACHE.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out))
    return out


class RecoveryTask(RocketTask):
    name = "recovery"
    catch = None          # tower catch config (set in _build; subclasses with their own _build land on legs)
    catch_base = 0.0
    OUTCOMES = ["running", "success", "crash", "timeout", "splashdown", "tipped", "leg_overload",
                "out_of_bounds", "breakup", "off_target", "overheat", "diverted"]
    DEFAULTS = {
        "rocket": "nezha_9r",
        "stage": "booster",
        "landing_group": None,     # throttle channel of the landing engine(s); None: auto
        "aux_group": None,         # boostback/entry engines; None: auto
        "world": {"body": "earth",
                  "site": {"name": "nezha_lz1", "lat_deg": 28.49, "lon_deg": -80.54, "pad_radius": 25.0}},
        "dt": 0.02,
        "decimation": 5,
        "max_time": 120.0,
        "start": {"mode": "local", "pos_e": [-250, 250], "pos_n": [-250, 250], "alt": [3500, 5000],
                  "vel_e": [-12, 12], "vel_n": [-12, 12], "vel_u": [-280, -220],
                  "propellant": [9000, 14000], "attitude_jitter_deg": 3.0},
        "action": {"mode": "thrust_vector", "max_tilt_deg": 30.0},
        "bounds": 20000.0,
        "q_limit": 80e3,
        # Tower catch instead of legs (see the module docstring): arm_height above the
        # site [m], station of the catch points on the stage (stage-relative) [m],
        # radius of the arms' reach about the catch point, the window (descent rate,
        # sideways speed, tilt) and the tower as [east, north, half width, height] [m].
        "catch": None,
        "dispersions": {"thrust": 0.02, "isp": 0.005, "aero": 0.1},
        # style "potential": potential-based shaping on distance, speed and tilt;
        # style "velocity_field": track v_ref = -r / tau (|v_ref| <= v_max), a dense
        # guidance-like signal common in RL landing work.
        "reward": {"style": "potential", "shaping": 1.0, "fuel": 0.3, "success": 100.0, "accuracy": 30.0,
                   "failure": -50.0, "touch": 20.0, "glide_time": 15.0, "v_floor": 2.0,
                   "tau": 12.0, "v_max": 120.0, "v_min": 1.0, "track": 0.05, "timeout_failure": True},
        "baseline": {},
    }
    PRESETS = {
        "landing_burn": {},
        "terminal": {"max_time": 60.0,
                     "start": {"pos_e": [-100, 100], "pos_n": [-100, 100], "alt": [1300, 1700],
                               "vel_e": [-5, 5], "vel_n": [-5, 5], "vel_u": [-130, -100],
                               "propellant": [5000, 8000]}},
        "droneship": {"world": {"site": {"name": "nezha_asds", "lat_deg": 30.0, "lon_deg": -74.0,
                                         "pad_radius": 20.0, "platform": {}}},
                      "start": {"pos_e": [-150, 150], "pos_n": [-150, 150]},
                      "dispersions": {"thrust": 0.02, "aero": 0.1}},
        # After the entry burn, 26 km up and 870 m/s (Iridium NEXT 8 at T+360 s, webcast telemetry; the position
        # where its coast ends over the pad, scripts/descent_check.py), coasting on the grid fins to the landing
        # burn. The burn lights where coasting no longer closes the shortfall (ignition_coast): with the default
        # rule the booster lit at ~15 km at 700 m/s and ran its tank dry (seeds 1-13: 62/208 against 193/208 with
        # ignition_coast, 131:0). No further entry burn (the start is after it; above the default 650 m/s the
        # autopilot fired a second one and spent the landing reserve): 206/208 against 193 (+13:-0) on seeds 1-13,
        # 205/208 against 198 (+7:-0) on unseen seeds 14-26, ~0.7 t more left; the 5 lost are 3 leg overloads
        # and 2 break-ups (the fastest draws pass 80 kPa unbraked). The burn planned on 90 % of the thrust
        # (ignition_margin 0.9 instead of 0.78): 208/208 and 206/208 (+3:-0), 1.1-1.3 t more left, and the
        # ignition within ~1 s of the flights' on seven telemetry sets. Grid-fin steering to
        # 15 deg of angle of attack instead of 10 was within noise (+8:-4 over 416), not adopted.
        "post_entry": {"max_time": 240.0, "bounds": 60000.0,
                       "start": {"pos_e": [-12500, -10500], "pos_n": [-500, 500], "alt": [25000, 27000],
                                 "vel_e": [430, 470], "vel_n": [-10, 10], "vel_u": [-760, -720],
                                 "propellant": [9000, 14000]},
                       "baseline": {"ignition_coast": True, "entry_burns": 0, "ignition_margin": 0.9}},
        "windy": {"world": {"wind": {"surface_speed": 10.0, "peak_speed": 25.0, "jet_altitude": 3000.0,
                                     "jet_width": 3000.0, "gust_sigma": 2.0}},
                  "dispersions": {"wind_direction_deg": [0, 360], "wind_scale": [0.0, 1.0]}},
        # Drone ship at the ballistic impact point, no boostback (as on Falcon 9
        # drone-ship missions): ascent, entry and landing burns leave one of the
        # centre engine's four ignitions. With a nearly empty booster the single
        # engine cannot hover; if drag has slowed it more than planned it stops
        # above the deck, and the spare ignition lets it shut down and relight
        # (down to 12 m). With a partial boostback and no spare: ~80 % on held-out
        # seeds; this way 119/128 (scripts/eval_seeds.py, seeds 1-8). The reserve
        # (7.4 % of the densified 428 t load, ~32 t) keeps the single-engine
        # landing burn short; 8 % (34 t) lit it at 15 km in dispersed cases.
        "asds_full": {"start": {"mode": "separation", "reserve": 0.074, "asds_range_fraction": 1.0,
                                "pos_sigma": 300.0, "vel_sigma": 5.0},
                      "world": {"site": {"name": "nezha_asds", "pad_radius": 20.0, "platform": {}}},
                      "dt": 0.05, "decimation": 2, "max_time": 520.0, "bounds": 900e3,
                      "action": {"mode": "thrust_vector", "max_tilt_deg": 179.0, "reference": "retrograde"},
                      # Predict the over-braking at minimum thrust (cut and relight from 20 m
                      # up): seeds 1-9 138/144 against 133/144.
                      # On its 7.4 % reserve no cut-and-relight cycle is affordable: the
                      # deceleration floor at any ignition count (see LandingParams).
                      "baseline": {"boostback": False, "relight_height": 12.0, "overbrake_margin": 2.0,
                                   "decel_floor_any": True}},
        # Return to the launch site: the boostback lofts the booster to ~80 km, so the
        # entry burn waits until 40 km and slows it to 450 m/s (from 60 km / 650 m/s
        # it speeds up again and breaks up at 80 kPa). Still ~20 t of propellant on
        # board, it falls fast through the low atmosphere: the landing-burn ignition
        # counts half the current drag (scripts/sweep_config.py: 0.3 62 %, 0.5 94 %,
        # 0.7 0 % of 8-16 runs). The grid-fin glide may lean 15 deg (not 10) so that
        # the landing burn starts closer over the pad (seeds 1-2: 31/32 vs 27/32).
        "rtls_full": {"start": {"mode": "separation", "reserve": 0.2, "asds_range_fraction": None,
                                "pos_sigma": 300.0, "vel_sigma": 5.0},
                      "baseline": {"entry_altitude": 40e3, "entry_end_speed": 450.0, "ignition_drag": 0.5,
                                   "aero_alpha_max_deg": 15.0,
                                   # Low hover over the pad: translate the last 10-30 m
                                   # firmly (seeds 1-6: 93/96 vs 90/96 with the default 0.03).
                                   "hold_pos_gain": 0.05, "hold_vel_gain": 0.45, "hold_pos_clip": 15.0,
                                   # The divert now tilts the thrust as commanded (lateral
                                   # inversion), so the vertical channel plans with more
                                   # margin (seeds 1-6: 94/96 vs 92/96 at the default 0.78).
                                   "ignition_margin": 0.74},
                      "dt": 0.05, "decimation": 2, "max_time": 520.0, "bounds": 900e3,
                      "action": {"mode": "thrust_vector", "max_tilt_deg": 179.0, "reference": "retrograde"}},
        # Starship flight 15 (13 Nov 2026), booster: hot staging at T+2:21, boostback on
        # the 13 gimbaled engines, no entry burn, grid-fin glide back to the launch
        # tower, landing burn on 13 engines then the centre 3, caught by the tower's arms
        # at the grid fins' hardpoints. The separation state is that of the launch
        # preset "starship" (Starbase, 277 km at 30.5 deg, booster reserve 11 %). The
        # arms' height, reach and the tower's place are assumptions, not published.
        "starship_catch": {
            "rocket": "nezha_starship", "stage": "booster", "landing_group": "inner", "aux_group": "inner",
            "start": {"mode": "separation", "launch": "starship", "asds_range_fraction": None,
                      "pos_sigma": 300.0, "vel_sigma": 5.0},
            "world": {"site": {"name": "nezha_starbase_olp2", "lat_deg": 25.9967, "lon_deg": -97.1543,
                               "pad_radius": 3.0}},
            "catch": {"arm_height": 82.0, "station": 62.0, "radius": 3.0, "max_descent": 2.0,
                      "max_lateral_speed": 1.0, "max_tilt_deg": 5.0, "tower": [0.0, 17.0, 5.0, 146.0],
                      # Off the beach, 2 km east of the tower: as far as a heavy booster's grid
                      # fins and landing burn can move it once the descent has begun. Coming
                      # down 1 km or more from the tower, at any speed, is the called-off catch.
                      "divert": [2000.0, 0.0], "safe_distance": 1000.0},
            "dt": 0.05, "decimation": 2, "max_time": 600.0, "bounds": 900e3,
            # Without an entry burn the booster falls through 150-190 kPa in this model; no
            # figure is published for the stainless-steel booster: the limit is an assumption.
            "q_limit": 250e3,
            "action": {"mode": "thrust_vector", "max_tilt_deg": 179.0, "reference": "retrograde"},
            "baseline": {"terminal_group": "center", "gate_aware": True, "flip_group": "center", "boostback_group": "inner",
                         "boostback_trim_group": "center", "entry_end_speed": 1.0e4, "entry_q_max": 1.0e9,
                         # 13 engines brake to a gate 600 m above the arms at 60 m/s, the
                         # centre three fly the rest (Flight 15: 13 -> 3 within the 25 s burn).
                         "terminal_switch_height": 600.0, "terminal_switch_speed": 60.0,
                         # The last 30 m above the arms in the speed hold, the lateral motion
                         # nulled there: the three at minimum thrust are 0.9-1.0 of the weight.
                         # (The hover test projects the mass after the descent plus 5 s at the
                         # braking mass flow: 1.25 lets that projection pass.) It cannot loiter --
                         # lighter by the second, its minimum thrust soon outweighs it and its
                         # descent stalls short of the arms (seeds 1-3: 2 of 48 still run dry
                         # 1-5 m above them) --: no long waiting for the lateral motion to calm,
                         # and into the arms at 1.5 m/s (the window takes 2; a 20 m hold at
                         # 1.8 m/s arrived too fast or still drifting: 34/48 against 42/48).
                         # The hold's slow tail is shortened (v = h / 6 s instead of h / 10 s):
                         # 42/48 against 41/48, within noise. Only in the last 3 m, still moving
                         # sideways faster than 0.9 m/s (the window takes 1), it pauses up to 2 s
                         # (seeds 1-15: 227/240 against 224, none lost; a stalled descent goes on
                         # on two engines, final_group below).
                         "terminal_height": 30.0, "hover_margin": 1.25,
                         "hover_wait_max": 2.0, "wait_height": 3.0, "wait_speed": 0.9,
                         "touchdown_speed": 1.5, "hold_descent_tau": 6.0,
                         # Coming down from the tower's side, round it (detour circle 18 m about
                         # the tower, the way clear past its face toward the arms): seeds 1-9,
                         # 13 of 144 flew into the tower on the straight line, 1 with the detour.
                         # A detoured booster enters the hold up to ~17 m out: the hold's position
                         # gain 0.08 instead of 0.05 brings it in (0.12, or the velocity gain
                         # raised with it, sets it swinging at the arms: 26/48, 11/48). With the
                         # two settings below, seeds 1-15: 216/240 caught against 202/240, 1 into
                         # the tower against 21 (docs/missions.md).
                         "keep_out_detour": 18.0,
                         # Aim 1 m beyond the arms' centre, away from the tower (as the ship): the
                         # one booster left swinging into the tower at the arms passes them instead
                         # (seeds 1-15: 228/240 either way, tower collisions 1 -> 0; in the windy
                         # wind, seeds 101-103, 41/48 against 40). Before the hold's measured thrust
                         # and the short pause it cost catches (130/144 against 132).
                         "keep_out_bias": 1.0,
                         # Over the tower's footprint, off it toward the arms before the base is
                         # down to its top (146 m): a booster that came in along the tower's line
                         # passed 400 m over it and came down on it at 27 m/s.
                         "keep_out_top": 146.0,
                         # No planned overshoot toward the tower: when the lateral law's path
                         # would enter the keep-out circle, its horizon toward the tower is
                         # shortened until the path passes no more than 3 m beyond the arms
                         # (at most 1.5 m/s^2 more braking). A booster coming in toward the tower
                         # drifted 8-9 m past the arms at 250 m and the late push back swung its
                         # base into it. Seeds 1-15: 228/240 against 227 (+1:-0, tower hits 1 -> 0);
                         # windy 101-103: 40/48 against 38 (+2:-0, 1 -> 0); unseen windy 104-109:
                         # 80/96 against 78 (+2:-0, 3 -> 2). (The ship's flip throws it past the
                         # arms on purpose: on the ship, 141/208 in still air.)
                         "keep_out_overshoot": 3.0,
                         # The landing burn's lateral time-to-go no shorter than 6 s (0.8): the
                         # booster cannot hover, so its lateral law runs into the arms, where a
                         # 3.5 s horizon asked 1.6 m/s^2 toward the tower for 1.3 m of error;
                         # the braking burn that followed tripled the thrust on that lean and it
                         # crossed the arms at 2.6 m/s, its base swinging into the tower.
                         # Windy seeds 101-117 (272 episodes): tower collisions 4 -> 2, caught
                         # +3:-1 (not significant); still air, seeds 1-15, the same 228/240.
                         # (4 s changes no episode; the horizon is above 3.3 s near the arms.)
                         "lateral_tmin": 6.0,
                         # A descent stalled on the centre three at minimum thrust (a light
                         # booster, an engine running hot) goes on on two of them.
                         "final_group": "two",
                         # Thrust bounds from the measured thrust (adaptive-thrust
                         # rule): seeds 1-15 220/240 against 216; at a 5 % thrust dispersion,
                         # seeds 1-6, 83/96 against 73/96.
                         "thrust_measured_tau": 0.5,
                         # The landing burn's lateral disturbance observer (as the ship's, its
                         # model's thrust on the gimbal's measured line). Unseen windy seeds
                         # 104-117: 196/224 against 192 (+5:-1), both boosters into the tower
                         # caught (seed 107 env 13, seed 111 env 2); windy 101-103 40/48 against
                         # 39 (+1:-0); still air, seeds 1-15, 227/240 against 228 (seed 2 env 6
                         # creeps in from 13 m west 3 m behind and crosses the arms 5 m off).
                         "lateral_observer_tau": 2.0,
                         # With an engine of the landing group out, the go/no-go asks for 1.4 x
                         # the predicted landing propellant (1.15 otherwise): flight 15's return
                         # (starship_catch_f15) then diverts 46/48 instead of 36, none crashes
                         # (1) and 1 instead of 8 runs dry above the arms; 1 caught instead of 3.
                         "abort_prop_margin_out": 1.4,
                         # A catch is called off above 9 m/s of steady surface wind (the day's
                         # sounding): in the windy condition, seeds 101-103, of the 4 boosters
                         # above it 2 were caught, 1 hit the tower (gusts at the arms) and 1 came
                         # down 11 m from the arms; with the limit 38 of 48 are caught instead of
                         # 40, 1 hits the tower instead of 2 and 1 misses instead of 2.
                         "abort_wind": 9.0,
                         # The grid-fin glide steers the impact point with up to 15 deg of lean
                         # (10 before): boosters 500-650 m off at 1.5 km reached the hold 40-50 m
                         # out. Seeds 1-15 224/240 against 220, seeds 101-103 45/48 against 41
                         # (20 deg: 225/240 but 4 into the tower).
                         "aero_alpha_max_deg": 15.0,
                         "hold_pos_gain": 0.08, "hold_vel_gain": 0.45, "hold_pos_clip": 15.0,
                         # A 72 m booster on three gimbals: their side force pushes the base
                         # the wrong way first (zero near sqrt(a l / k^2) ~ 0.8 rad/s), so the
                         # landing-burn attitude loop runs at about half the Falcon-class gains.
                         "land_gains": [0.6, 1.5, 0.12]}},
        # Starship flight 15, ship: subsonic at T+22:30:13 in the belly-flop, gliding on its
        # flaps toward Starbase from the west; landing burn at T+22:32:16 on the three
        # sea-level engines, flip, 3 -> 1 engines, caught by the arms at T+22:32:28. The
        # start box, the landing propellant, the arms' height and the catch pins' station
        # are assumptions.
        "ship_catch": {
            "rocket": "nezha_starship", "stage": "ship", "landing_group": "inner", "aux_group": "inner",
            # (The ship lines up over the tower in its hypersonic and transonic glide; from the
            # subsonic belly-flop the flaps move it a few hundred metres: within ~5 deg of trim
            # they glide it at ~1 m/s^2.)
            "start": {"mode": "local", "attitude": "belly", "attitude_jitter_deg": 2.0, "payload_released": True,
                      "pos_e": [-700, -300], "pos_n": [-100, 100], "alt": [7000, 8000],
                      "vel_e": [0, 15], "vel_n": [-5, 5], "vel_u": [-95, -80], "propellant": [25000, 35000]},
            "world": {"site": {"name": "nezha_starbase_olp2", "lat_deg": 25.9967, "lon_deg": -97.1543,
                               "pad_radius": 3.0}},
            "catch": {"arm_height": 64.0, "station": 44.0, "radius": 3.0, "max_descent": 2.0,
                      "max_lateral_speed": 1.0, "max_tilt_deg": 5.0, "tower": [0.0, 17.0, 5.0, 146.0],
                      "divert": [2000.0, 0.0], "safe_distance": 1000.0},
            "dt": 0.02, "decimation": 5, "max_time": 240.0, "bounds": 50e3,
            "baseline": {
                # Go/no-go on the wind alone (an impact point predicted for a point mass means
                # nothing for a gliding ship, which starts kilometres from the tower by design):
                # above 8 m/s of steady surface wind the ship glides to the divert point
                # instead. In the windy condition (seeds 101-103) no ship reached the arms
                # above 8 m/s (0 of 14; ship_catch_3flip 1 of 14); with the limit 8 of the
                # misses beside the tower become diverts and no catch is lost (3flip: 9, 1 lost).
                "belly_flop": True, "abort_iip_error": None, "abort_prop_margin": None, "abort_wind": 8.0,
                # ... gliding downwind (offshore, or along the coast when the wind blows ashore):
                # straight east into that wind, 3 of the 11 called off on seeds 101-103 came
                # down 0.6-1.0 km from the tower; downwind 14 diverted and 1 short.
                "divert_downwind": True,
                # Flip as its own stage, before the landing burn: on the centre engine alone at
                # minimum thrust (on three the flip threw the ship ~40 m/s sideways), from
                # 1100 m or 10 s above 300 m at the descent rate, on an attitude loop with a
                # braking curve (0.15 rad/s^2: one engine at minimum thrust cannot stop a
                # 0.6 rad/s turn in time and the ship swung past upright); the glide stops
                # short of the tower by the flip's ~10 m/s throw.
                "flip_altitude": 1100.0, "flip_lead": 10.0, "flip_floor": 300.0, "landing_flip_group": "center",
                "flip_throttle_min": True, "flip_gains": [1.5, 3.0, 0.6], "flip_brake": 0.15,
                "flip_upright_deg": 15.0, "belly_flip_offset": 40.0,
                # A flip stalled within 25 deg of upright (falling at 80 m/s, the gimbal at its
                # stop) finishes at full thrust (seed 5 env 12 was laid flat by the flow).
                "flip_throttle_deg": 25.0,
                # The glide's heading re-aimed at the target until 100 m out: the start's
                # sideways drift (~60 m) is taken out in the glide, not by the landing burn
                # (which reached the arms 10 m/s sideways). Only with the tower detour below:
                # alone, the ships lined up on the target came back past the tower's corner
                # after the flip's throw (46/64).
                "belly_track": 100.0,
                # Landing burn on an upright ship: three engines to a gate 150 m above the arms
                # at 25 m/s, then one into the arms.
                "terminal_group": "center", "gate_aware": True, "spool_time": 1.5,
                "terminal_switch_height": 150.0, "terminal_switch_speed": 25.0,
                # One engine of a ring of three is 1 m off the axis: its thrust pushes without
                # torque only ~3.4 deg off the body axis, a sideways push that turns with the
                # roll. Aiming the thrust instead of the body (thrust_trim_ff) took the catch
                # from 0/16 to 5/16; the gimbal takes no roll (single_engine_roll False).
                "thrust_trim_ff": True, "single_engine_roll": False,
                "land_gains": [1.0, 2.0, 0.3], "terminal_height": 30.0,
                # Into the arms without insisting on the centre (the arms reach 3 m; hovering
                # for 2 m ran 11 of 16 dry 1.5-4.5 m off), at most 3 s waiting for calm.
                "hold_until": 0.0, "hover_wait_max": 3.0,
                # ... "calm" meaning under 0.9 m/s sideways (the window takes 1), not 0.5: the
                # ships reach the last 15 m still closing 3-6 m/s on the arms and waited out
                # the slow tail of that. Every ship set paired (2026-11-18): +2:-1 over 800
                # episodes, each catch 0.7-1.1 s sooner, ~0.4 t more left. Waiting only in the
                # last 3 m or 6 m (as the booster does): wind 106 and 99/144 against 109; no
                # wait: 93/144.
                "wait_speed": 0.9,
                # The speed hold's slow tail shortened (v = h / 5 s instead of h / 10 s): seeds
                # 1-13 208/208 either way, 4 s sooner into the arms and 1.9 t more left (flight
                # 15 took 12 s from the landing burn's start to the catch, the model ~38 s);
                # and h / 3 s since 2026-11-18 (still at most 4 m/s): the last 30 m took
                # 16 of the ~36 s from the first engine start to the catch (flight 15: 12 s
                # in all). Windy seeds 101-103 and 1-6 109/144 against 107 (+3:-1), unseen
                # 104-109 75/96 either way, ship_entry's wind 39/48 against 37, ship_entry_f15's
                # 36/48 against 38, ship_catch_3flip 207/208 and 33/48 (+2:-1); still air
                # 208/208: +7:-4 in all, each catch ~2 s sooner. (Faster than 4 m/s in the
                # hold, hold_descent_vmax 6 or 8: windy 104 and 100/144.)
                "hold_descent_tau": 3.0,
                # The hold's position loop stiffer than 0.05 / 0.3: gusts walked the ship 3-4 m
                # about the arms over its last 10 m (a 28 s loop). 0.07 / 0.40: windy seeds
                # 101-103 30/48 against 24 (+7:-1), training seeds 1-6 65/96 against 58, crashes
                # 4 -> 2; still air 208/208 (0.61 m from the centre instead of 0.91, 0.14 m/s
                # sideways instead of 0.40), a 5 % thrust dispersion 137/144 against 135. Stiffer
                # swings: 0.08 / 0.45 as good, 0.10 / 0.50 201/208 in still air, 0.12 / 0.55 13/208.
                "hold_pos_gain": 0.07, "hold_vel_gain": 0.40, "hold_pos_clip": 15.0,
                # No push out of the tower's keep-out circle (the detour and the bias below
                # keep the ship off the tower): the circle reaches to 1.4 m of the arms' centre,
                # and its push, a spring without damping, swung a ship hovering by the arms in
                # a gusty wind into the tower. Windy seeds 101-103 and 1-6, 103/144 against
                # 98/144 at the push of 0.3 (+5:-0, tower hits 2 against 4); unseen seeds
                # 104-109 71/96 against 69/96 (+2:-0); still air 208/208 either way. 0.15:
                # 101/144; 0.6, a 2 m wider circle, or braking the speed toward the tower
                # inside it: 90, 74 and 89/144, every one with more tower hits.
                "keep_out_gain": 0.0,
                # The speed hold with an integral term: a ship whose engine ran 7 % above
                # its model crept down at 0.6 m/s on the proportional hold and ran dry 1 m
                # above the arms (seeds 1-13: 202/208 against 196/208).
                "hold_vz_ki": 0.3,
                # Round the tower when it stands between the ship and the arms (the flip
                # throws the ship past them; it comes back from the east, some level with the
                # tower). On a 22 m circle instead of 18: a ship coming back past the tower in
                # a gusty wind cut its corner with the base swinging. Windy seeds 101-103 and
                # 1-6 105/144 against 103 (+2:-0), unseen 104-109 73/96 against 71 (+3:-1),
                # ship_entry's wind 37/48 against 36 (+1:-0): +6:-1, tower collisions 6 -> 4;
                # still air 208/208. (26 m: one ship into the tower in still air, 207/208.)
                "keep_out_detour": 22.0,
                # Aim 1 m beyond the arms' centre, away from the tower (they reach 3 m): an
                # overshoot toward the tower is braked with the base swinging toward it
                # (seeds 1-13: 204/208 against 202/208; 1.5 m the same).
                "keep_out_bias": 1.0,
                # Thrust bounds from the measured thrust (adaptive-thrust rule):
                # seeds 1-13 208/208 against 204/208; at a 5 % thrust dispersion, seeds 1-6,
                # 90/96 against 85/96.
                "thrust_measured_tau": 0.5,
                # The landing burn's lateral disturbance observer, its model's thrust on the
                # gimbal's measured line (on the body axis it lost every ship: 0/208). Windy
                # seeds 1-6 and 101-109 190/240 against 185 (+5:-0; on the unseen 104-109 all 81
                # ships not called off caught, against 76 with 2 into the tower); still air
                # 208/208; ship_entry_shallow's wind 107/144 against 103 (+5:-1), ship_entry's
                # 39/48 either way, ship_entry_f15's 39/48 against 35 (+4:-0, its one into the
                # tower caught): +14:-1 over the ship presets in the wind (exact McNemar
                # p = 0.001). (The booster flies it too, for its tower collisions.)
                "lateral_observer_tau": 2.0}},
        # (Seeds 1-13: 208/208 caught, against 181/208 before the detour, the glide's
        # re-aim, the stalled-flip recovery, the hold's integral, the aim bias and the
        # measured thrust. docs/missions.md.)
    }

    # --------------------------------------------------------------- build
    def _build(self):
        c = self.cfg
        st = c["start"]
        self.sep = None
        wcfg = json.loads(json.dumps(c["world"]))
        if st["mode"] == "separation":
            launch_world = {"body": "earth", "site": {"name": "nezha_lc", "lat_deg": 28.5, "lon_deg": -80.6}}
            target, ascent, reserve = None, None, st.get("reserve")
            if st.get("launch"):
                # The ascent of a launch preset: its site, orbit, reserve and autopilot settings.
                from .base import deep_update
                from .launch import LaunchTask
                lc = deep_update(LaunchTask.DEFAULTS, LaunchTask.PRESETS[st["launch"]])
                launch_world, target, ascent = lc["world"], lc["target"], lc.get("baseline") or None
                reserve = lc["meco_reserve"] if reserve is None else reserve
            self.sep = nominal_separation(c["rocket"], reserve, launch_world, target=target,
                                          physics=c.get("physics"), ascent=ascent)
            frac = st.get("asds_range_fraction")
            if frac:
                wcfg["site"].update(self._asds_site(launch_world, frac))
        self.vm = vehicle(c["rocket"], [c["stage"]])
        self.world = make_world(wcfg, self.seed_value)
        self.sim = RocketSim(self.vm, self.world, self.N, dt=c["dt"], seed=self.seed_value, physics=c.get("physics"))
        self.full = st["mode"] == "separation"
        # Throttle channels: the "center" group lands, the "three" group boosts back /
        # brakes for entry (Nezha-9R naming); otherwise channel 0 does everything.
        names = self.vm.group_names_global
        self.landing_group = c.get("landing_group")
        if isinstance(self.landing_group, str):
            self.landing_group = names.index(self.landing_group)
        if self.landing_group is None:
            self.landing_group = names.index("center") if "center" in names else 0
        self.aux_group = c.get("aux_group")
        if isinstance(self.aux_group, str):
            self.aux_group = names.index(self.aux_group)
        if self.aux_group is None:
            self.aux_group = names.index("three") if "three" in names else self.landing_group
        self.min_thr = group_min_throttle(self.vm, self.landing_group)
        a = c["action"]
        self.dec = ThrustVectorDecoder(group=self.landing_group, max_tilt_deg=a.get("max_tilt_deg", 30.0),
                                       gains=(1.2, 2.5, 0.25))
        self.action_mode = a["mode"]
        act_dim = 5 if self.action_mode == "thrust_vector" else 11
        self.action_space = Box(-np.ones(act_dim), np.ones(act_dim))
        self.observation_space = Box(-np.full(22, 20.0), np.full(22, 20.0))
        N = self.N
        self.touched = np.zeros(N, dtype=bool)
        self.touch_speed = np.zeros(N)
        self.touch_vz = np.zeros(N)
        self.touch_lat = np.zeros(N)
        self.rest_time = np.zeros(N)
        self.max_leg = np.zeros(N)
        self.phi_prev = np.zeros(N)
        self.prop0 = np.ones(N)
        self.landing = LandingParams()
        # Lowest point of the stage (nozzle exits) and, for a tower catch, its height
        # above the site when the catch points are at the arms.
        hard = self.vm.hard[0][self.vm.hard_mask[0]]
        self.low_s = float(hard[:, 0].min())
        self.catch = c.get("catch")
        self.catch_base = 0.0
        self.catch_miss = np.zeros(N)
        self.tower_hit = np.zeros(N, dtype=bool)     # a catch's crash into the tower (episode record)
        if self.catch:
            st_spec = self.vm.spec.stage(c["stage"])
            self.catch_s = st_spec.s0 + float(self.catch["station"])
            self.catch_base = float(self.catch["arm_height"]) - (self.catch_s - self.low_s)

    def _asds_site(self, launch_world: dict, frac: float) -> dict:
        """Drone ship position: a fraction of the way to the ballistic impact point."""
        from ..sim.world import World
        from .common import make_site
        from ..celestial import bodies
        earth = bodies.get("earth")
        site0 = make_site(launch_world["site"])
        w0 = World(earth, site0)
        probe = RocketSim(self.vm_probe(), w0, 1, dt=0.05)
        s = self.sep
        probe.reset(r=s["r"], v=s["v"], q=s["q"], w=s["w"], t=s["t"], prop=np.array([s["prop"]]))
        iip = RecoveryAutopilot(probe).predict_impact()[0]
        pF = site0.position_fixed(earth.radius) + frac * iip @ site0.enu()
        return {"lat_deg": float(np.degrees(np.arcsin(pF[2] / np.linalg.norm(pF)))),
                "lon_deg": float(np.degrees(np.arctan2(pF[1], pF[0])))}

    def vm_probe(self):
        return vehicle(self.cfg["rocket"], [self.cfg["stage"]])

    # --------------------------------------------------------------- reset
    def _reset_envs(self, mask):
        c, sim, rng = self.cfg, self.sim, self.rng
        n = int(mask.sum())
        st = c["start"]
        if st["mode"] in ("entry", "deorbit"):
            # Entry interface: alt [m] above the ground, range [m] from the site along the
            # great circle, coming in on heading_deg (the bearing from the site is its
            # reverse), crossrange [m] to the side, ground-relative speed and flight-path
            # angle; belly first at aoa_deg to the flow, body +y up. "deorbit": the speed and
            # angle those of an impulsive retrograde burn of dv [m/s] from a circular orbit
            # orbit_alt [m] up, two-body to the interface: its inertial speed (energy) and
            # horizontal speed (angular momentum) kept, the ground-relative velocity toward
            # the site what is left after the Earth's rotation at the interface point. It
            # draws one spare number so that the draws after the start (propellant, wind,
            # engines) are those of an "entry" start with a speed and an angle range: the
            # two starts then compare episode by episode.
            R = self.world.body.radius
            Rs = R + self.world.site.altitude
            h = rng_range(rng, st["alt"], n)
            D = rng_range(rng, st["range"], n)
            xr = rng_range(rng, st.get("crossrange", 0.0), n)
            b = np.radians(rng_range(rng, st["heading_deg"], n) + 180.0) + xr / np.maximum(D, 1.0)
            th = D / R
            Rh = R + h
            pos = np.c_[Rh * np.sin(th) * np.sin(b), Rh * np.sin(th) * np.cos(b), Rh * np.cos(th) - Rs]
            up = np.c_[np.sin(th) * np.sin(b), np.sin(th) * np.cos(b), np.cos(th)]
            fwd = np.c_[-np.cos(th) * np.sin(b), -np.cos(th) * np.cos(b), np.sin(th)]     # toward the site
            if st["mode"] == "deorbit":
                mu = self.world.body.mu
                r0 = R + st["orbit_alt"]
                v_a = np.sqrt(mu / r0) - rng_range(rng, st["dv"], n)
                rng.uniform(size=n)
                v_i = np.sqrt(np.maximum(v_a ** 2 + 2.0 * mu * (1.0 / Rh - 1.0 / r0), 0.0))
                v_hi = np.minimum(r0 * v_a / Rh, v_i)
                v_up = -np.sqrt(np.maximum(v_i ** 2 - v_hi ** 2, 0.0))
                u = np.cross(self.world.enu @ np.array([0.0, 0.0, self.world.omega]), Rh[:, None] * up)
                fu = np.einsum("ni,ni->n", fwd, u)
                s = -fu + np.sqrt(np.maximum(fu ** 2 - np.einsum("ni,ni->n", u, u) + v_hi ** 2, 0.0))
                vel = s[:, None] * fwd + v_up[:, None] * up
            else:
                V = rng_range(rng, st["speed"], n)
                gam = np.radians(rng_range(rng, st["gamma_deg"], n))
                vel = V[:, None] * (np.cos(gam)[:, None] * fwd + np.sin(gam)[:, None] * up)
            al = np.radians(st.get("aoa_deg", 60.0))
            vh = unit(vel)
            nrm = unit(up - np.einsum("ni,ni->n", up, vh)[:, None] * vh)
            axis = np.cos(al) * vh + np.sin(al) * nrm
            prop = np.zeros((n, self.vm.n_el))
            prop[:, 0] = rng_range(rng, st["propellant"], n)
            pay = np.zeros(self.vm.n_pay) if st.get("payload_released") else None
            at_local(sim, pos, vel, axis, mask=mask, prop=prop, t=0.0,
                     deck_phase=rng.uniform(0, 2 * np.pi, n), y_hint_enu=up, pay_on=pay)
        elif st["mode"] == "local":
            pos = np.c_[rng_range(rng, st["pos_e"], n), rng_range(rng, st["pos_n"], n), rng_range(rng, st["alt"], n)]
            vel = np.c_[rng_range(rng, st["vel_e"], n), rng_range(rng, st["vel_n"], n), rng_range(rng, st["vel_u"], n)]
            prop = np.zeros((n, self.vm.n_el))
            prop[:, 0] = rng_range(rng, st["propellant"], n)
            jit = np.radians(st.get("attitude_jitter_deg", 0.0))
            y_hint = None
            if st.get("attitude") in ("belly", "belly_tail"):
                # Belly first across the flow: nose level toward the site (belly_tail: away from it, for the
                # baseline's belly_tail_first), body +y up.
                hd = -pos[:, :2] / np.maximum(np.linalg.norm(pos[:, :2], axis=1, keepdims=True), 1e-6)
                if st.get("attitude") == "belly_tail":
                    hd = -hd
                axis = np.concatenate([hd, np.zeros((n, 1))], 1) + rng.normal(0, jit, (n, 3))
                y_hint = [0.0, 0.0, 1.0]
            else:
                axis = -unit(vel) + rng.normal(0, jit, (n, 3))
            # (A ship coming back from orbit has released its payload there.)
            pay = np.zeros(self.vm.n_pay) if st.get("payload_released") else None
            at_local(sim, pos, vel, unit(axis), mask=mask, prop=prop, t=0.0,
                     deck_phase=rng.uniform(0, 2 * np.pi, n), y_hint_enu=y_hint, pay_on=pay)
        else:
            s = self.sep
            r = np.asarray(s["r"]) + rng.normal(0, st["pos_sigma"], (n, 3))
            v = np.asarray(s["v"]) + rng.normal(0, st["vel_sigma"], (n, 3))
            ign = np.tile(self.vm.engines.restarts - s.get("ignitions_used", 1), (n, 1))
            lit = np.asarray(s["lit"], dtype=bool) if "lit" in s else None
            thr = np.asarray(s["throttle"], dtype=float) if "throttle" in s else None
            sim.reset(mask, r=r, v=v, q=s["q"], w=s["w"], t=s["t"], prop=np.array([s["prop"]]),
                      rcs_prop=np.array([s["rcs_prop"]]), ignitions=ign,
                      deck_phase=rng.uniform(0, 2 * np.pi, n), lit=lit, throttle=thr)
            sim.base_T[mask] = s.get("base_T", 290.0)  # the ascent's heating carried over
        apply_dispersions(sim, rng, mask, c)
        self.touched[mask] = False
        self.touch_speed[mask] = 0.0
        self.touch_vz[mask] = 0.0
        self.touch_lat[mask] = 0.0
        self.rest_time[mask] = 0.0
        self.max_leg[mask] = 0.0
        self.t0 = getattr(self, "t0", np.zeros(self.N))
        self.t0[mask] = sim.t[mask]
        self.prop0[mask] = np.maximum(sim.prop[mask, 0], 1.0)
        self.phi_prev[mask] = self._potential()[mask]

    # -------------------------------------------------------------- frames
    def _rel(self):
        pe, ve, Renu = self.sim.local_state()
        return pe, ve, Renu

    def _h_td(self):
        vm = self.vm
        cm = self.sim.diag["cm"][:, 0]
        if vm.legs is None:
            return cm - self.low_s + self.catch_base
        h = cm - vm.legs.foot_deployed[:, 0].min()
        if self.world.site.platform is not None:
            h = h + self.world.site.platform.deck_height
        return h

    # -------------------------------------------------------------- action
    def _decode(self, a):
        sim = self.sim
        N = sim.N
        Menu = self.world.enu_matrix_inertial(sim.t)
        thr = throttle_from_action(a[:, 0], self.min_thr, group_lit(sim, self.landing_group))
        if self.action_mode == "thrust_vector":
            if self.cfg["action"].get("reference") == "retrograde":
                ref = -unit(sim.v - sim.diag["v_air"])
            else:
                ref = Menu[:, 2]
            e1, e2 = Menu[:, 0], Menu[:, 1]
            d = self.dec.direction(ref, e1, e2, a[:, 2], a[:, 3])
            cmd = self.dec(sim, thr, d)
            if self.full and self.aux_group != self.landing_group:
                cmd.throttle[:, self.aux_group] = np.where(a[:, 1] > 0, a[:, 1], 0.0)
            cmd.deploy_legs = a[:, 4] > 0.0
        else:
            cmd = Command.zeros(N)
            cmd.throttle[:, self.landing_group] = thr
            if self.full and self.aux_group != self.landing_group:
                cmd.throttle[:, self.aux_group] = np.where(a[:, 1] > 0, a[:, 1], 0.0)
            cmd.gimbal[:, :2] = a[:, 2:4]
            cmd.fins = a[:, 4:7]
            cmd.rcs[:, :3] = a[:, 7:10]
            cmd.deploy_legs = a[:, 10] > 0.0
        # Engines off once on the ground.
        cmd.throttle[self.touched] = 0.0
        return cmd

    # ----------------------------------------------------------------- obs
    def _observe(self):
        sim, d = self.sim, self.sim.diag
        pe, ve, Renu = self._rel()
        h_td = self._h_td()
        Menu = self.world.enu_matrix_inertial(sim.t)
        axes = body_axes_in(sim, Menu)
        rel = pe.copy()
        rel[:, 2] -= h_td
        scale_p = 10000.0 if self.full else 1000.0
        scale_v = 1000.0 if self.full else 100.0
        obs = np.concatenate([
            rel / scale_p, ve / scale_v, axes, sim.w,
            (sim.prop[:, 0] / self.prop0)[:, None], sim.legs[:, None],
            (sim.throttle.max(1, initial=0.0))[:, None], (d["altitude"] / 1e4)[:, None], (d["q"] / 1e4)[:, None],
            ((sim.t - self.t0) / self.cfg["max_time"])[:, None], self.touched[:, None].astype(float),
        ], 1)
        return np.clip(obs, -20, 20).astype(np.float32)

    # -------------------------------------------------------------- reward
    def _potential(self):
        """Shaping potential: distance to the pad, speed relative to the speed
        allowed at that distance (v_floor + distance / glide_time — the closer to
        the ground, the slower), and tilt. Diving at the pad no longer pays."""
        rw = self.cfg["reward"]
        pe, ve, Renu = self._rel()
        h = pe[:, 2] - self._h_td()
        dist = np.sqrt(pe[:, 0] ** 2 + pe[:, 1] ** 2 + np.maximum(h, 0) ** 2)
        tilt = np.arccos(np.clip(Renu[:, 2, 0], -1, 1))
        v_allow = rw.get("v_floor", 2.0) + dist / rw.get("glide_time", 15.0)
        over = np.minimum(np.linalg.norm(ve, axis=1) / v_allow, 20.0)
        return -(dist / 200.0 + 2.0 * over + tilt)

    def _evaluate(self):
        sim, d, c = self.sim, self.sim.diag, self.cfg
        rw = c["reward"]
        N = self.N
        pe, ve, Renu = self._rel()
        tilt = np.degrees(np.arccos(np.clip(Renu[:, 2, 0], -1, 1)))
        ci = d["contact"]
        kind, pen, flags = ci["kind"], ci["pen"], ci["flags"]
        legs_touch = ((kind == 1) & (pen > 0)).any(1)
        hard_touch = ((kind == 2) & (pen > 0)).any(1)
        water = ((pen > 0) & (flags == 3)).any(1)
        new_touch = (legs_touch | hard_touch) & ~self.touched
        speed = np.linalg.norm(ve, axis=1)
        self.touch_speed = np.where(new_touch, speed, self.touch_speed)
        self.touch_vz = np.where(new_touch, -ve[:, 2], self.touch_vz)
        self.touch_lat = np.where(new_touch, np.linalg.norm(ve[:, :2], axis=1), self.touch_lat)
        self.touched |= new_touch
        if self.catch:
            return self._evaluate_catch(pe, ve, Renu, tilt, hard_touch | legs_touch, water)
        nl = self.vm.legs.count
        leg_F = ci["Fn"][:, :nl].max(1)
        self.max_leg = np.maximum(self.max_leg, leg_F)
        at_rest = self.touched & (speed < 0.3) & (np.linalg.norm(sim.w, axis=1) < 0.05)
        self.rest_time = np.where(at_rest, self.rest_time + sim.dt, 0.0)
        miss = np.linalg.norm(pe[:, :2], axis=1)
        pad = self.world.site.pad_radius
        on_target = miss < pad
        if self.world.site.platform is not None:
            pl = self.world.site.platform
            on_target &= (np.abs(pe[:, 0]) < 0.5 * pl.width) & (np.abs(pe[:, 1]) < 0.5 * pl.length)
        settled = self.rest_time > 1.0
        success = settled & (tilt < 10.0) & on_target & ~hard_touch & (self.max_leg <= self.vm.legs.max_load)
        tipped = self.touched & (tilt > 30.0)
        overload = self.max_leg > self.vm.legs.max_load
        crash = hard_touch & ~tipped
        off_target = settled & ~success & ~tipped & ~overload & ~crash
        far = np.linalg.norm(pe, axis=1) > c["bounds"]
        breakup = d["q"] > c["q_limit"]
        t_ep = sim.t - self.t0
        timeout = t_ep >= c["max_time"]
        overheat = d.get("base_temp", np.zeros(self.N)) > BASE_T_MAX    # the engine section burnt through
        term = success | tipped | overload | crash | water | far | breakup | off_target | overheat
        outcome = np.select([success, water, tipped, overload, crash, off_target, far, breakup, overheat, timeout],
                            [1, 4, 5, 6, 2, 9, 7, 8, 10, 3], 0)
        phi = self._potential()
        if rw.get("style", "potential") == "velocity_field":
            rel = pe.copy()
            rel[:, 2] -= self._h_td()
            dist = np.linalg.norm(rel, axis=1)
            vmag = np.clip(dist / rw["tau"], rw["v_min"], rw["v_max"])
            v_ref = -rel / np.maximum(dist, 1e-6)[:, None] * vmag[:, None]
            r = -rw["track"] * np.linalg.norm(ve - v_ref, axis=1) * sim.dt
            r -= 0.5 * np.radians(tilt) * sim.dt
        else:
            r = rw["shaping"] * (phi - self.phi_prev)
        self.phi_prev = phi
        r -= rw["fuel"] * d["mdot"][:, 0] * sim.dt / self.prop0 * 10.0
        # Partial credit for a soft first contact (helps discover landings).
        r += np.where(new_touch, rw.get("touch", 0.0) * np.exp(-speed / 3.0), 0.0)
        acc = np.clip(1.0 - miss / pad, 0.0, 1.0)
        r += np.where(success, rw["success"] + rw["accuracy"] * acc, 0.0)
        # Not down by the time limit is a failed landing (the time fraction is
        # observed): as a truncation, hovering until the clock runs out was worth
        # more to PPO than a 30 % chance of landing.
        if rw.get("timeout_failure", True):
            term = term | timeout
        r += np.where(term & ~success, rw["failure"], 0.0)
        return r, term, timeout & ~term, outcome

    def _evaluate_catch(self, pe, ve, Renu, tilt, touch, water):
        """Outcome of a tower catch (see the module docstring); the reward is the
        landing reward with the catch in place of the rest on the legs."""
        sim, d, c = self.sim, self.sim.diag, self.cfg
        cc, rw = self.catch, c["reward"]
        te, tn, half, top = cc["tower"]
        cm_s = d["cm"][:, 0]
        axis = Renu[:, :, 0]                                            # body +x in ENU
        hp = pe + axis * (self.catch_s - cm_s)[:, None]                 # the catch points
        dz = hp[:, 2] - cc["arm_height"]
        lat = np.linalg.norm(hp[:, :2], axis=1)
        vz = ve[:, 2]
        still = ((-vz < cc["max_descent"]) & (vz < 0.5) & (np.linalg.norm(ve[:, :2], axis=1) < cc["max_lateral_speed"])
                 & (tilt < cc["max_tilt_deg"]) & (np.linalg.norm(sim.w, axis=1) < 0.1))
        caught = (np.abs(dz) < 0.5) & (lat < cc["radius"]) & still
        missed = (dz < -0.5) & ~caught
        # The tower: a square column; any of the catch points, the CoM or the base
        # inside it (widened by the body's radius) below its top is a collision.
        R = 0.5 * float(self.vm.aero.D_ref[0])
        hit = np.zeros(self.N, dtype=bool)
        for pt in (hp, pe, pe + axis * (self.low_s - cm_s)[:, None]):
            inside = np.maximum(np.abs(pt[:, 0] - te), np.abs(pt[:, 1] - tn)) < half + R
            hit |= inside & (pt[:, 2] < top)
        diverted = np.zeros(self.N, dtype=bool)
        if cc.get("safe_distance"):
            away = np.hypot(pe[:, 0] - te, pe[:, 1] - tn) >= cc["safe_distance"]
            diverted = touch & away
            missed &= ~away                     # (passing under no arms out there)
        crash = (hit | touch) & ~diverted
        newly = (caught | missed | crash | diverted) & (self.catch_miss == 0)
        self.tower_hit |= newly & hit & ~diverted
        self.catch_miss = np.where(newly, np.maximum(lat, 1e-6), self.catch_miss)
        self.touch_speed = np.where(newly, np.linalg.norm(ve, axis=1), self.touch_speed)
        self.touch_vz = np.where(newly, -vz, self.touch_vz)
        self.touch_lat = np.where(newly, np.linalg.norm(ve[:, :2], axis=1), self.touch_lat)
        success = caught & ~crash
        far = np.linalg.norm(pe, axis=1) > c["bounds"]
        breakup = d["q"] > c["q_limit"]
        timeout = (sim.t - self.t0) >= c["max_time"]
        overheat = d.get("base_temp", np.zeros(self.N)) > BASE_T_MAX
        off = missed & ~crash & ~success
        term = success | crash | water | off | far | breakup | overheat | diverted
        outcome = np.select([success, diverted, water, crash, off, far, breakup, overheat, timeout],
                            [1, 11, 4, 2, 9, 7, 8, 10, 3], 0)
        phi = self._potential()
        r = rw["shaping"] * (phi - self.phi_prev)
        self.phi_prev = phi
        r -= rw["fuel"] * d["mdot"][:, 0] * sim.dt / self.prop0 * 10.0
        acc = np.clip(1.0 - lat / cc["radius"], 0.0, 1.0)
        r += np.where(success, rw["success"] + rw["accuracy"] * acc, 0.0)
        if rw.get("timeout_failure", True):
            term = term | timeout
        r += np.where(term & ~success, rw["failure"], 0.0)
        return r, term, timeout & ~term, outcome

    def _episode_extra(self, mask):
        pe, ve, Renu = self._rel()
        miss = self.catch_miss[mask].copy() if self.catch else np.linalg.norm(pe[mask, :2], axis=1)
        out = {"miss_m": miss, "touchdown_speed": self.touch_speed[mask].copy(),
               "touchdown_vz": self.touch_vz[mask].copy(), "touchdown_lateral": self.touch_lat[mask].copy(),
               "tilt_deg": np.degrees(np.arccos(np.clip(Renu[mask, 2, 0], -1, 1))),
               "prop_left_kg": self.sim.prop[mask, 0].copy(), "time_s": (self.sim.t - self.t0)[mask],
               "max_q_kpa": self.sim.max_q[mask] / 1e3, "max_leg_load_kN": self.max_leg[mask] / 1e3}
        if self.catch:
            out["tower_hit"] = self.tower_hit[mask].copy()
            self.catch_miss[mask] = 0.0
            self.tower_hit[mask] = False
        return out

    def baseline(self):
        return RecoveryPilot(self)


# Flight 15's booster as it flew: the boostback underperformed and the catch was called
# off. Three of the ten middle-ring engines do not relight: the boostback takes ~38 s on
# the other ten (flight 15: 36 s, T+146 to T+182; the nominal model's 30 s), the impact
# point is left 2-3 km off and the propellant short, and the go/no-go diverts (seeds
# 1-3, with the engine-out propellant margin of 1.4: 46/48 diverted, 1 caught, 1 missed).
RecoveryTask.PRESETS["starship_catch_f15"] = deep_update(RecoveryTask.PRESETS["starship_catch"], {
    "dispersions": {"engine_out": {"prob": 1.0, "t": [0.0, 0.0], "group": "inner", "count": 3, "min_radius": 2.0}}})
# The ship's last minute closer to flight 15's: the three sea-level engines light at 800 m, flip
# the ship upright in ~4 s (one engine: ~8 s; flight 15: 2 s) and that is the landing burn;
# down to one engine at a gate 300 m above the arms at 25 m/s (7.8 s after the engines light,
# within flight 15's 5-11 s). The glide aims 140 m short for the larger throw.
# (The glide aims 250 m short of the arms, 140 before 2026-11-18: the flip on three throws
# the ship ~30 m/s, and from 60 m short the landing burn's plan (to the arms in ~20 s, at
# rest) overshot them by ~90 m, the ship swinging 100-170 m past and coming back past the
# tower; from ~170 m short the same plan stops at the arms. In the windy wind: seeds
# 101-103 and 1-6 107/144 against 105 (+3:-1), unseen 104-109 75/96 against 73 (+6:-4),
# ship_entry 37/48 either way (+3:-3), ship_entry_f15 38/48 against 35 (+4:-1); tower
# collisions 5 -> 3; ship_catch_3flip in still air 206/208 against 207. 200 m: +2:-4;
# 300 m: +3:-3.)
THREE_ENGINE_FLIP = {"landing_flip_group": "inner", "flip_ends_in_burn": True, "flip_altitude": 800.0,
                     "flip_lead": 3.0, "flip_floor": 300.0, "belly_flip_offset": 250.0,
                     "terminal_switch_height": 300.0, "terminal_switch_speed": 25.0}
# The ship flies that flip whenever the day's steady surface wind exceeds 1 m/s: the
# crosswind stops and reverses the flip on one engine, not the flip on three. On the
# windy condition's training seeds 1-6 (96 episodes, the hold's gains 0.07 / 0.40) the
# one-engine flip caught 54, the three-engine flip 66, the same below 1 m/s, and any switch
# from 0 to 1.5 m/s 66 (2 m/s 65, 3 m/s 64); in still air the one-engine flip catches
# 208/208 against 207/208. Test seeds 101-103: 32/48 against 23/48 (docs/missions.md).
RecoveryTask.PRESETS["ship_catch"]["baseline"]["wind_modes"] = [{"wind_above": 1.0, "baseline": THREE_ENGINE_FLIP}]
# ... and in every wind: seeds 1-13 207/208 (ship_catch 208); in the windy wind, seeds
# 101-103, 32/48 with the 8 m/s limit; ~3 t less left (docs/missions.md). (With the lateral
# observer: 208/208, windy 33/48.)
RecoveryTask.PRESETS["ship_catch_3flip"] = deep_update(RecoveryTask.PRESETS["ship_catch"], {
    "baseline": dict(THREE_ENGINE_FLIP, wind_modes=[])})
# Flight 15's ship from its entry interface: 120 km up, ~5300 km west-south-west of the
# tower, 7.3 km/s, 1.2 deg down, belly first at 60 deg; a lifting entry onto the tower
# (entry_glide: range by the angle of attack, side by a small bank), through Mach 1.1 into
# the belly-flop, then ship_catch's flip, landing burn and catch. The entry geometry is an
# assumption (flight 15's ground track is not published; the range puts the entry's angle
# of attack mid-way in its range); the timeline is in docs/data/starship_flight15.json.
RecoveryTask.PRESETS["ship_entry"] = deep_update(RecoveryTask.PRESETS["ship_catch"], {
    "start": {"mode": "entry", "alt": [120e3, 120e3], "range": [5.2e6, 5.4e6], "crossrange": [-20e3, 20e3],
              "heading_deg": [70.0, 80.0], "speed": [7280.0, 7320.0], "gamma_deg": [-1.25, -1.15], "aoa_deg": 60.0,
              "propellant": [25000, 35000], "payload_released": True},
    "max_time": 1800.0, "bounds": 6e6,
    # (No entry burn: the lifting entry slows the ship; a ballistic peak-q prediction
    # would light the engines.)
    # (The hypersonic glide's attitude loop takes the flaps' effect from their plate force:
    # seeds 1-13 208/208 against 205/208, none lost mid-entry; docs/missions.md.)
    "baseline": {"entry_glide": True, "entry_burns": 0, "entry_flap_normal": True}})
# ... from 5550-5750 km out, the range that puts the transonic time on flight 15's (1122 s
# against 1128 s after the entry interface; landing burn 1301 against 1290, caught 1337
# against 1302): seeds 1-13 206/208, windy 38/48 (34/48, 3 into the tower, before the
# keep-out push was dropped, the detour widened and the three-engine glide aimed 250 m
# short; ship_entry 208/208, 37/48). With the lateral observer: 206/208, windy 39/48
# (35/48 without it on today's code).
RecoveryTask.PRESETS["ship_entry_f15"] = deep_update(RecoveryTask.PRESETS["ship_entry"], {
    "start": {"range": [5.55e6, 5.75e6]}})
# ... from the entry state flight 15's deorbit burn would give: a ~60 m/s burn from the 277 km
# orbit reaches the 120 km interface at 7466 m/s and -0.78 deg over the ground, 7870 m/s
# inertial, near circular speed (scripts/deorbit_check.py; flight 15's 2079 s from its burn
# to its "ship entry" event fits 55-60 m/s). 8700-8900 km out, coming in on 70-77 deg
# (flight 15's orbit crosses the tower's latitude on 73.5). The glide's angle of attack up
# to 85 deg, where little lift is left: the ship sinks out of the near-circular glide
# instead of holding 90 km on its lift and overflying the tower (52-68 deg: 0/32). The
# loops use the flaps from 100 Pa: the glide spends minutes at 300-900 Pa, where the gas
# alone held the trim and ran out before the belly-flop (seeds 1-3 on 70-80 deg 47/48
# against 43/48). On 77-80 deg the inertial speed reaches 7890 m/s, out of the orbit's
# reach: every ship from above 7889.8 m/s and -0.722 deg missed by 7-55 km (7 of 7, seeds
# 1-13). Seeds 1-13 207/208; windy 101-103 39/48 (ship_entry 39/48, the same 7 called off by
# the wind), unseen 104-109 65/96; caught ~1720 s after the interface. With the lateral
# observer: 207/208, windy 101-103 38/48, unseen 104-109 69/96. docs/missions.md.
RecoveryTask.PRESETS["ship_entry_shallow"] = deep_update(RecoveryTask.PRESETS["ship_entry"], {
    "start": {"range": [8.7e6, 8.9e6], "crossrange": [-40e3, 40e3], "heading_deg": [70.0, 77.0],
              "speed": [7462.0, 7470.0], "gamma_deg": [-0.82, -0.74]},
    "max_time": 2400.0, "bounds": 1.2e7,
    "baseline": {"entry_aoa_range": [52.0, 85.0], "entry_fin_min_q": 100.0}})
# The ship's last descent on its centre engine, for learning: upright, 250-350 m up and
# falling at 20-30 m/s (where ship_catch hands over to one engine), up to 60 m off the arms
# on the side away from the tower, the engine off. The policy lights it and flies the
# catch point into the arms' window; the tower stands 17 m north of them.
RecoveryTask.PRESETS["ship_terminal"] = deep_update(RecoveryTask.PRESETS["ship_catch"], {
    "landing_group": "center", "aux_group": "center",
    "start": {"attitude": "upright", "pos_e": [-60.0, 60.0], "pos_n": [-60.0, 0.0], "alt": [250.0, 350.0],
              "vel_e": [-3.0, 3.0], "vel_n": [-3.0, 3.0], "vel_u": [-30.0, -20.0], "propellant": [15000, 20000]},
    "max_time": 60.0, "bounds": 5000.0,
    "baseline": {"belly_flop": False, "gate_aware": False, "terminal_group": None, "wind_modes": []}})


class RecoveryPilot:
    """Baseline: the booster-recovery autopilot (E-guidance landing burn with
    the aero-aware lateral law; flip/boostback/entry/glide for full returns)."""

    def __init__(self, task: RecoveryTask):
        self.task = task
        raw = dict(task.cfg.get("baseline", {}))
        # Wind modes: {"wind_above": W, "baseline": {...}} -- an episode whose day's steady
        # surface wind (the sounding the guidance flies with) exceeds W flies a second
        # autopilot with those settings merged into the baseline (the last mode whose W is
        # exceeded); the mode is chosen once, at the episode's first command.
        modes = raw.pop("wind_modes", None) or []
        self.start = RecoveryAutopilot.FLIP if task.full else RecoveryAutopilot.AERO
        self.aps = [RecoveryAutopilot(task.sim, self._params(task, raw), start_phase=self.start)]
        self.wind_above = []
        for m in modes:
            self.wind_above.append(float(m["wind_above"]))
            b = deep_update(raw, dict(m.get("baseline", {})))
            self.aps.append(RecoveryAutopilot(task.sim, self._params(task, b), start_phase=self.start))
        self.ap = self.aps[0]
        N = task.sim.N
        self.mode = np.zeros(N, dtype=int)
        self._mode_due = np.ones(N, dtype=bool)

    @staticmethod
    def _params(task: RecoveryTask, b: dict) -> LandingParams:
        b = dict(b)
        names = task.vm.group_names_global
        for k in ("landing_group", "terminal_group", "entry_group", "boostback_group", "flip_group",
                  "boostback_trim_group", "landing_flip_group", "final_group"):
            if isinstance(b.get(k), str):          # a throttle-group name of the rocket
                b[k] = names.index(b[k]) if b[k] in names else None
            if k in b and b[k] is None and k not in ("terminal_group", "flip_group", "boostback_trim_group",
                                                     "landing_flip_group", "final_group"):
                del b[k]
        b.setdefault("landing_group", task.landing_group)
        if task.catch:
            b.setdefault("catch_height", task.catch_base)
            # The tower as a keep-out circle: its square's corners plus the body's radius
            # plus 4 m (the catch point lies outside it).
            # (Only with the CoM below the tower's top plus the catch points' height above
            # the base, plus 10 m: higher, nothing of the vehicle can reach the tower.)
            te, tn, half, top = task.catch["tower"]
            R = 0.5 * float(task.vm.aero.D_ref[0])
            b.setdefault("keep_out", (te, tn, half * np.sqrt(2.0) + R + 4.0, top + task.catch_s - task.low_s + 10.0))
            # (Past the square's face toward the arms, plus 2 m, the way to them is clear.)
            u = -np.array([te, tn]) / max(np.hypot(te, tn), 1e-9)
            b.setdefault("keep_out_clear", (half + R) * (abs(u[0]) + abs(u[1])) + 2.0)
            if task.catch.get("divert"):
                b.setdefault("divert_target", tuple(task.catch["divert"][:2]))
                # Every nominal return of seeds 1 and 3 had its impact point within 1.4 km
                # at the decision; from 2.3-3 km (boostback engines out) none made it.
                b.setdefault("abort_iip_error", 2000.0)
        # Lateral command solved on the aerodynamic model, not through a slope (all
        # presets, seeds 1-3: landing_burn 48/48 vs 47, terminal 48/48 vs 46, droneship
        # and asds_full unchanged; the off-target misses of rtls_full disappear).
        b.setdefault("lateral_inversion", True)
        # The booster's landing burn (see LandingParams): the thrust's lag, the fall
        # during a relight, and over-braking predicted at minimum thrust.
        b.setdefault("lag_lookahead", 0.25)
        b.setdefault("fall_aware", True)
        b.setdefault("relight_height", 12.0)
        b.setdefault("overbrake_margin", 2.0)
        # With no relight left, never brake so gently that minimum thrust stops it short
        # (seeds 1-12: asds_full 191/192 vs 188, rtls_full 189/192 vs 188; windy,
        # terminal, landing_burn, droneship unchanged).
        b.setdefault("decel_floor", 0.25)
        # Lateral law on the predicted effectiveness: in a crosswind no tilt moves the
        # booster sideways over a band of dynamic pressure, and the law makes up the
        # drift before it (windy, seeds 1-6: 92/96 vs 87/96; terminal, landing_burn,
        # droneship, rtls_full and asds_full unchanged).
        b.setdefault("lateral_ltv", True)
        b.setdefault("entry_group", task.aux_group)
        b.setdefault("boostback_group", task.aux_group)
        params = LandingParams(**b)
        if not task.full:
            params.boostback = False
        return params

    def reset(self, mask):
        for ap in self.aps:
            self._reset_ap(ap, mask)
        self._mode_due[mask] = True

    def _reset_ap(self, ap, mask):
        ap.phase[mask] = self.start
        ap.t_phase[mask] = 0.0
        ap.ignited[mask] = False
        ap.beta_est[mask] = 0.0
        ap.q_peak[mask] = 0.0
        ap.cda_est[mask] = 0.0
        ap.entry_count[mask] = 0
        ap.go[mask] = 0
        ap.target[mask] = ap.target0[mask]
        if ap.g.catch_h is not None:
            ap.g.catch_h[mask] = ap.p.catch_height
        if hasattr(ap, "burning"):
            ap.burning[mask] = False
        if hasattr(ap, "belly_dir"):
            ap.belly_dir[mask] = 0.0
        if hasattr(ap, "flip_done"):
            ap.flip_done[mask] = False
        # (The landing burn's hand-overs are latched: a new episode starts on the main group.)
        for name in ("switched", "final_sw"):
            if hasattr(ap, name):
                getattr(ap, name)[mask] = False
        ap.g.k_thrust[mask] = 1.0
        ap.g._k_t[mask] = -np.inf
        ap.eg_alpha[mask] = np.radians(ap.p.entry_aoa_deg)
        ap.eg_goal[mask] = np.radians(ap.p.entry_aoa_deg)
        ap.eg_done[mask] = False
        ap.eg_nmeas[mask] = 0
        ap.eg_a0[mask] = np.nan
        ap.eg_t[mask] = -np.inf
        ap.eg_lod[mask] = 0.57
        ap.eg_cds[mask] = 450.0
        ap.eg_phi[mask] = np.nan
        ap._iip_t[mask] = -1e9

    def command(self, task) -> Command:
        if len(self.aps) == 1:
            return self.ap()
        sim = task.sim
        if self._mode_due.any():
            wind = task.world.wind.surface_speed * sim.wind_scale
            m = np.zeros(sim.N, dtype=int)
            for i, w in enumerate(self.wind_above):
                m = np.where(wind > w, i + 1, m)
            self.mode = np.where(self._mode_due, m, self.mode)
            self._mode_due[:] = False
        # (Only the autopilots that fly some environment run; each computes every
        # environment's command, its own rows are kept.)
        out = None
        for i, ap in enumerate(self.aps):
            sel = self.mode == i
            if not sel.any():
                continue
            c = ap()
            if out is None:
                out = c
                continue
            for k, b in vars(c).items():
                if not isinstance(b, np.ndarray) or b.shape[:1] != (sim.N,):
                    continue
                a = getattr(out, k)
                if a is None:
                    a = np.zeros_like(b)
                    setattr(out, k, a)
                a[sel] = b[sel]
        return out
