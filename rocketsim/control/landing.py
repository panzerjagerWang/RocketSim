# SPDX-License-Identifier: BSD-3-Clause
"""Powered-descent guidance and the booster-recovery autopilot.

``eguidance`` is the minimum-acceleration-energy (E-guidance / ZEM-ZEV)
law for a constant gravity field: with time-to-go T the total acceleration
is linear in time and meets the target position and velocity exactly,

    a(0) = 6 (r_f - r - v T) / T^2 - 2 (v_f - v) / T
    a(T) = -6 (r_f - r - v T) / T^2 + 4 (v_f - v) / T .

``select_tgo`` searches T on a grid for the shortest time whose thrust
acceleration (a - g) stays inside the engine's throttle range at both ends,
which keeps engines that cannot hover (T/W > 1 at minimum throttle) lit all
the way down ("hoverslam").

``RecoveryAutopilot`` flies a booster back: flip, optional boostback, entry
burn, grid-fin steering on the predicted impact point, landing burn, legs,
touchdown cut-off. Every phase is vectorised over the batch.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..mathx import cross, quat_from_two_vectors, quat_mul, quat_rotate, quat_rotate_inv, unit
from ..sim.simulator import Command
from .attitude import AttitudeController

# A belly-first Starship-class ship's hypersonic drag area and lift-to-drag ratio against
# the angle of attack [deg], relative values of this model's aerodynamics (zero-bank
# entries from 100 km at 7.3 km/s, Mach 12-17): the entry guidance scales the values it
# measures at the angle flown by them. (80 and 85 deg: the model's static hypersonic
# forces, aero.aero_forces at 70 km and 7 km/s, which give 0.64/0.91, 0.81/0.73, 1/0.55,
# 1.16/0.39, 1.26/0.24 at the measured angles, scaled to the measured values at 76 deg:
# 1.28/0.17 and 1.29/0.09 there. Not to 90 deg, where the ratio is 0.)
ENTRY_AOA = np.array([45.0, 52.0, 60.0, 68.0, 76.0, 80.0, 85.0])
ENTRY_CDS = np.array([0.68, 0.83, 1.00, 1.10, 1.18, 1.20, 1.21])
ENTRY_LOD = np.array([0.95, 0.76, 0.57, 0.44, 0.30, 0.21, 0.11])


def eguidance(r, v, r_f, v_f, T):
    T = np.maximum(T, 1e-3)[..., None]
    dr = r_f - r - v * T
    dv = v_f - v
    a0 = 6.0 * dr / T ** 2 - 2.0 * dv / T
    aT = -6.0 * dr / T ** 2 + 4.0 * dv / T
    return a0, aT


def select_tgo(r, v, r_f, v_f, g, a_min, a_max, T_lo=0.5, T_hi=240.0, K=96, margin=0.85,
               min_margin=1.08):
    """Shortest feasible time-to-go per environment (N,), and the violation."""
    N = r.shape[0]
    Ts = np.geomspace(T_lo, T_hi, K)                                  # (K,)
    a0, aT = eguidance(r[:, None, :], v[:, None, :], r_f[:, None, :], v_f[:, None, :],
                       np.broadcast_to(Ts, (N, K)))
    t0 = np.linalg.norm(a0 - g[:, None, :], axis=2)
    t1 = np.linalg.norm(aT - g[:, None, :], axis=2)
    amax = margin * a_max[:, None]
    amin = min_margin * a_min[:, None]
    viol = (np.maximum(t0 - amax, 0) + np.maximum(t1 - amax, 0)
            + np.maximum(amin - t0, 0) + np.maximum(amin - t1, 0))
    # The trajectory must not dip below the target height: check the midpoint.
    Tm = Ts[None, :, None]
    a0v = a0[..., 2:3]
    aTv = aT[..., 2:3]
    c2 = (aTv - a0v) / Tm
    tm = 0.5 * Tm
    z_mid = r[:, None, 2:3] + v[:, None, 2:3] * tm + 0.5 * a0v * tm ** 2 + c2 * tm ** 3 / 6.0
    viol = viol + 0.05 * np.maximum(r_f[:, None, 2] - z_mid[..., 0] - 1.0, 0.0)
    feasible = viol <= 1e-9
    first = np.where(feasible.any(1), feasible.argmax(1), viol.argmin(1))
    return Ts[first], viol[np.arange(N), first]


def min_energy_inputs(k, b, dt, rx, rv):
    """Minimum-energy piecewise-constant input u (N, n) of x' = v, v' = -k v + b u
    (k, b constant over each of n intervals of length dt (N,)), from x = v = 0 to
    x(T) = rx, v(T) = rv (N,): sum u^2 dt least. Each interval integrated exactly."""
    N, n = k.shape
    kx = k * dt[:, None]
    small = kx < 1e-4
    xs = np.where(small, 1.0, kx)
    e = np.exp(-kx)
    f1 = np.where(small, dt[:, None] * (1.0 - 0.5 * kx), (1.0 - e) / xs * dt[:, None])
    f2 = np.where(small, dt[:, None] ** 2 * (0.5 - kx / 6.0), (dt[:, None] - f1) / xs * dt[:, None])
    # Map from the end of interval j to T: [[1, A_j], [0, B_j]].
    A = np.zeros((N, n))
    B = np.ones((N, n))
    for j in range(n - 2, -1, -1):
        A[:, j] = f1[:, j + 1] + A[:, j + 1] * e[:, j + 1]
        B[:, j] = B[:, j + 1] * e[:, j + 1]
    Gx, Gv = b * (f2 + A * f1), b * B * f1
    Wxx, Wxv, Wvv = (Gx * Gx).sum(1), (Gx * Gv).sum(1), (Gv * Gv).sum(1)
    eps = 1e-9 * (Wxx + Wvv) + 1e-30
    det = (Wxx + eps) * (Wvv + eps) - Wxv ** 2
    nx = ((Wvv + eps) * rx - Wxv * rv) / det
    nv = ((Wxx + eps) * rv - Wxv * rx) / det
    return Gx * nx[:, None] + Gv * nv[:, None]


@dataclass
class LandingParams:
    touchdown_speed: float = 1.0      # [m/s] vertical at contact
    leg_deploy_altitude: float = 900.0
    gate_height: float = 0.0          # extra height of the guidance target above touchdown
    max_tilt_deg: float = 30.0        # thrust direction limit from vertical during the burn
    ignition_margin: float = 0.78     # fraction of max thrust the ignition rule plans with
    spool_time: float = 1.0           # ignition latency allowance [s]
    terminal_height: float = 12.0     # below this, vertical-velocity hold (if the engine can hover)
    # "Can hover": minimum thrust below this fraction of the weight (at the mass after
    # the descent plus 5 s). A tower catch on three engines near the weight at minimum
    # thrust holds above 1 (it comes down into the arms at the speed hold's pace).
    hover_margin: float = 0.95
    # Speed hold's descent: hold_descent_tau [s] of height per m/s (v = h / tau, within
    # the touchdown speed and 4 m/s).
    hold_descent_tau: float = 10.0
    hold_descent_vmax: float = 4.0       # ... and at most this fast [m/s]
    # Integral gain of the speed hold [1/s^2] (0: proportional only). The flight computer
    # does not know the day's thrust (dispersed a few per cent): on the proportional hold
    # (1.5/s) a ship's engine running 7 % above its model crept down at 0.6 m/s instead
    # of 1.1 and ran dry 1 m above the arms.
    hold_vz_ki: float = 0.0
    # Thrust bounds from the measured thrust (None: the model's engine): scaled by the
    # measured / modelled thrust ratio, filtered with this time constant [s] once the
    # engines burn and held while an engine starts or tails off (an
    # adaptive-thrust rule). The flight computer does not know the day's
    # thrust: a booster tuned on a 2 % dispersion lost a third of its catches at 5 %.
    thrust_measured_tau: float | None = None
    # Belly-flop descent (a Starship-class ship): until the landing burn the body
    # lies across the flow, belly down (body +y up, flaps level), nose toward the
    # target. Pitching the nose down tilts the body's normal force forward and
    # glides it toward the nose (nose up: backward). Flown as a glider on ground
    # speed: the speed toward the target that covers the distance in the time left
    # to fall (at most belly_speed_max), the pitch belly_gain rad per m/s short of
    # it, within belly_pitch_max_deg. (An impact point predicted for a point mass
    # does not do: the body keeps its speed along the nose, it loses it across.)
    # The landing burn's start flips it upright.
    belly_flop: bool = False
    # The attitude loops take the flaps' effectiveness from their plate force (normal force
    # along the plate's normal plus drag) instead of drag along the flow alone
    # (attitude.effectiveness; False: as before).
    flap_normal: bool = False
    # Hypersonic lifting entry of a belly-first ship before its belly-flop (False: off):
    # above entry_end_mach the body flies belly first at an angle of attack to the
    # air-relative velocity that a predictor-corrector sets, within entry_aoa_range, for the
    # range to a point entry_aim_short short of the target (point mass with the drag area
    # and lift-to-drag ratio measured on the way, scaled between angles by ENTRY_CDS and
    # ENTRY_LOD), banked in proportion to the heading error; below entry_end_mach the
    # belly-flop. (Range by bank, as the Shuttle flew it, did not work: the flaps' force runs
    # along the flow, so they hold no torque about it, and the reaction control emptied its
    # 3 t of gas holding the bank by Mach 8.)
    entry_glide: bool = False
    entry_aoa_deg: float = 60.0          # the angle of attack at the entry interface
    entry_aoa_range: tuple = (52.0, 68.0)
    entry_aoa_rate_deg: float = 1.0      # [deg/s]
    entry_end_mach: float = 1.1
    entry_aim_short: float = 10000.0     # (the transition's own glide carries it the rest)
    entry_trans_rate_deg: float = 2.0    # [deg/s] from the glide's angle to the belly-flop's 90
    entry_bank_max_deg: float = 15.0
    entry_update: float = 4.0
    entry_bank_rate_deg: float = 2.0     # [deg/s]
    # The side miss the bank takes out: "straight", that of the straight track in the
    # target's frame; "predicted", that of the range predictor's flight (the bank flown held,
    # its side lift included) with the bank's sine stepped by miss over the side shift a unit
    # sine gives (also from the predictor). Over 8000+ km the straight track turns with the
    # Earth under the ship ~9 km a minute. (The predicted law sees that drift at once and
    # banks 13-15 deg before there is air on the flaps: on the shallow entry the roll cost
    # ~130 kg of gas, ships met the 300-900 Pa stretch, where the flaps cannot trim 68 deg,
    # with less, and 4 of 48 the straight law caught ran dry; on ship_entry the same 48/48.)
    entry_bank_law: str = "straight"
    # The aerodynamics are read only above entry_meas_q [Pa] dynamic pressure, with the
    # angle of attack within entry_meas_aoa_deg of its command (None: always); the angle's
    # goal moves at most entry_step_deg per update, and only after entry_meas_min readings.
    # (Seeds 1-13: steps of 2 deg 205/208 but 3 lost mid-entry -- the gas spent in a roll
    # cycle while the dynamic pressure builds -- against 1 with 5 deg; no update before 20
    # readings above 800 Pa, 194/208.)
    entry_meas_q: float = 300.0
    entry_meas_aoa_deg: float | None = 2.0
    entry_meas_min: int = 0
    entry_step_deg: float = 5.0
    # Attitude loop of the lifting entry (k_att, k_rate, max_rate) and its roll channel's
    # (k_att, k_rate): a slow roll, or the flaps, rate limited at their stops, and the
    # reaction control drive a roll limit cycle once banked (it emptied the 3 t of gas by
    # Mach 20); a stiff pointing loop, or the angle of attack drifts up with the dynamic
    # pressure (63 -> 78 deg through a bank reversal at Mach 16, the gas gone again).
    entry_gains: tuple = (1.0, 2.0, 0.1)
    entry_roll_gains: tuple = (0.5, 1.0)
    entry_rcs_deadband: float = 0.0     # reaction-control commands below this are not fired
    entry_fin_damping: float = 0.1      # the flaps' allocation damping (see AttitudeController)
    # Dynamic pressure [Pa] above which the lifting entry's loops use the flaps (below, the
    # reaction control alone). A shallow entry glides for minutes at 300-900 Pa: with the
    # loops' 500 the gas held the trim there and ran out before the belly-flop
    # (ship_entry_shallow's start on 70-80 deg, seeds 1-3: 43/48 with 500, 47/48 with 100;
    # ship_entry in the windy wind 37/48 with 100 against 39/48).
    entry_fin_min_q: float = 500.0
    entry_flap_normal: bool = False     # the flaps' effectiveness from their plate force (attitude.effectiveness)
    belly_gain: float = np.radians(1.0)
    belly_pitch_max_deg: float = 15.0
    belly_speed_max: float = 60.0
    # ... and never faster than it can stop by the aim point gliding at belly_decel [m/s^2]
    # (a glider changes speed at ~1 m/s^2: aimed on the time left alone, it arrived at
    # 30 m/s and the flip threw it past the tower).
    belly_decel: float = 0.6
    # Flip before the landing burn [m above the touchdown height] (None: the burn's
    # start flips it): below this a belly-flopping vehicle lights landing_flip_group
    # at minimum thrust and turns upright on the flip's attitude loop; the ignition rule
    # then lights the landing burn on an upright vehicle. (A slow flip on one engine
    # timed by the ignition rule was either too early for the burn's minimum thrust
    # or too late to finish.)
    flip_altitude: float | None = None
    # ... or earlier for a faster fall: once it is less than flip_lead seconds above
    # flip_floor at its descent rate (a ship falling at 100 m/s needs ~1300 m, not 1100).
    flip_lead: float = 0.0
    # The flip stage hands over to the landing burn as soon as the body is within
    # flip_upright_deg of upright (False: the ignition rule lights the burn later). For a
    # flip on the landing group itself (flight 15: the three engines light, the ship flips
    # in ~2 s and that is the landing burn): three engines at minimum thrust outweigh the
    # ship, and held in the flip stage it stopped falling and climbed away.
    flip_ends_in_burn: bool = False
    flip_floor: float = 300.0
    # The flip throws the vehicle forward (the engines light while the nose is still
    # level): the glide aims this far short of the target along its approach
    # direction (fixed at the start of the belly-flop) so that the flip carries it
    # over the target [m].
    belly_flip_offset: float = 0.0
    # Glide tail first (experimental, not checked against flight data): the nose points back along the approach,
    # so that the flip's thrust, along the nose while the body is still level, brakes the approach instead of
    # throwing the ship past the target (nose first it adds 15-28 m/s forward; docs/missions.md). The glide law is
    # the same: pitching the nose up tilts the belly's normal toward the target as pitching it down does nose first.
    belly_tail_first: bool = False
    # ... arriving at the aim point still closing on it at this speed [m/s] (0: at rest), for the flip to take out.
    belly_arrive_speed: float = 0.0
    # Re-aim that approach direction at the target while farther from it than this [m]
    # (None: fixed where the belly-flop began). The glide moves the body along its nose
    # only; a heading fixed at the start keeps the cross-track drift of the first seconds
    # (the start's sideways speed, ~5 m/s, dies out over ~60 m) up to the flip, and the
    # landing burn arrived at the arms moving 10 m/s sideways to make it up.
    belly_track: float | None = None
    # Minimum throttle while the body is more than 45 deg from upright (the flip out of
    # the belly-flop): the tilt-compensated throttle would otherwise run the engines at
    # full thrust pointing sideways (75 m/s of lateral speed in the 2 s flip).
    flip_throttle_min: bool = False
    # ... but only while the body points more than this far from the command [deg]: nearer,
    # the flip engine throttles up for gimbal torque (a ship falling at 100 m/s stalled 17 deg
    # short of upright on one engine at minimum thrust, against the tail-first flow). With
    # flip_altitude, a flip stage that stalls within this angle of upright runs the flip
    # engine at full thrust until it is upright (see RecoveryAutopilot.__call__).
    flip_throttle_deg: float = 0.0
    # Engine group that flies the landing burn while the body is more than 45 deg from
    # upright (None: the landing group): flipping on one engine instead of three cuts
    # the sideways throw of the flip to a third.
    landing_flip_group: int | None = None
    # The flip is over once the body points within this angle of the commanded thrust
    # direction [deg] (for the three settings above): the landing group lit 45 deg off
    # pushed a ship sideways by ~6 m/s^2 for the rest of its swing. (Measured from the
    # command, not from upright: a burn that leans to divert would never "finish".)
    flip_upright_deg: float = 45.0
    lateral_lead: float = 0.0         # lateral channel converges this long before touchdown [s]
    terminal_group: int | None = None # engine group for the final metres (e.g. one engine that can hover)
    terminal_switch_height: float = 60.0   # the main burn aims at this height ...
    terminal_switch_speed: float = 8.0     # ... at this descent rate, then hands over
    # The main burn treats the hand-over gate as its end (a 13-engine Super Heavy burn
    # whose minimum thrust is ~3 g): the ignition rule and the over-braking test aim at
    # the gate's height and speed, an over-braking main group hands over early (near
    # the gate's speed) instead of cutting, the tilt allowance follows the height above
    # the ground and the lateral channel counts the terminal descent's time too.
    gate_aware: bool = False
    # Engine group the terminal group hands over to in the speed hold once the descent has
    # stalled on it: at minimum throttle and descending at less than 0.3 m/s (None: never;
    # the hand-over is latched). A light booster on its three centre engines at minimum
    # thrust, an engine running a few per cent hot, stopped descending 9 m above the arms,
    # climbed and ran dry (4 of 240, seeds 1-15); two of the three have a third less
    # minimum thrust. (On the model's minimum thrust above 0.97 of the weight it switched
    # boosters that would have come down, and two off-axis engines cost them precision.)
    final_group: int | None = None
    lateral_tmin: float = 0.8         # floor of the lateral time-to-go [s]
    tilt_compensation: bool = True    # throttle for the vertical channel from the actual tilt
    # Lateral command -> tilt: False maps through the slope of the lateral force at
    # the current attitude (lateral_gain); True searches the tilt on the full model
    # (thrust + aerodynamics at that attitude, lateral_inversion_k tilts per step).
    lateral_inversion: bool = False
    lateral_inversion_k: int = 13
    # [s] the vertical law is evaluated this far ahead: the engine's throttle time constant
    # (spool_tau 0.25 s), as the thrust commanded now arrives that late (0: off; the
    # recovery pilot uses 0.25: seeds 1-12 asds_full 188/192 vs 186/192, rtls_full
    # 188/192 either way).
    lag_lookahead: float = 0.0
    # Count the free fall low down: gravity's gain while the engine starts in the
    # ignition stopping distance, and the fall time as the floor of the lateral
    # time-to-go (the recovery pilot: on). The recovery-tuned settings (this, the
    # lookahead, relight_height 12 and overbrake_margin 2) cost the Mars ship's
    # supersonic retro-propulsion landing 9 of 16 (seed 1): it over-braked at 260 m,
    # cut, relit, cut again at 100 m and relit one engine too late.
    fall_aware: bool = False
    # Deceleration floor of an engine that cannot hover at touchdown and has no
    # ignition left (see terminal_command): this fraction of the way from its
    # minimum-thrust braking at the touchdown mass to full thrust (None: off; the
    # recovery pilot uses 0.25).
    decel_floor: float | None = None
    # ... with an ignition left too. The drone-ship return lands on a 7.4 % reserve, too
    # little for a cut, a fall and a relight (asds_full seed 11: cut at 33 m, relit at
    # 26 m, ran dry at 21 m); a terminal descent with tonnes to spare relights and keeps
    # the time for its lateral correction (recovery windy: 37/48 with the floor at any count).
    decel_floor_any: bool = False
    land_gains: tuple = (1.0, 2.0, 0.2)  # attitude k_att, k_rate, max_rate during the landing burn
    # ... while the body is more than 45 deg from upright in the landing burn (the flip out
    # of a belly-flop: fast), if set; land_gains afterwards (gentle: a tall vehicle on one
    # gimbal moves its base the wrong way first).
    flip_gains: tuple | None = None
    flip_brake: float | None = None      # braking curve of the flip's attitude loop [rad/s^2]
    # The landing burn's attitude loops give no roll demand to a lone off-axis gimbaled
    # engine (AttitudeController.single_engine_roll = False): fins and RCS roll.
    single_engine_roll: bool = True
    # Point the thrust, not the body (the landing burn): engines whose thrust centroid
    # is off the axis (one engine of a ring) push without torque only along the line
    # from that centroid through the CoM, a few degrees off the body axis in a direction
    # fixed to the body; aimed body-first that offset is a sideways push that turns
    # with the vehicle's roll. True: the commanded body axis is offset so that this
    # zero-torque line lies along the guidance's thrust direction.
    thrust_trim_ff: bool = False
    landing_group: int = 2
    entry_group: int = 1
    boostback_group: int = 1
    entry_altitude: float = 60e3
    entry_end_speed: float = 650.0
    entry_q_max: float = 60e3         # keep burning while the predicted peak dynamic pressure exceeds this
    entry_min_speed: float = 350.0    # ... but never below this airspeed (the velocity would turn over)
    entry_burns: int = 1              # 2: allow a second, lower entry burn on a lofted return
    entry_floor: float = 12e3         # no entry burn below this altitude (the landing burn takes over)
    ignition_drag: float = 0.0        # share of the current drag deceleration the ignition rule counts on
    # Light the landing burn only when coasting no longer helps: past the stopping height on the burn alone, a
    # booster whose shortfall (that height less the height left) one more second of coasting with its full drag
    # would shrink keeps coasting (False: light as soon as the stopping height is reached). Fast in dense air the
    # coast brakes harder than the burn, whose plume shields the base: from Iridium NEXT 8's state after its entry
    # burn (26 km, 867 m/s) the rule alone lit at 14.8 km at 700 m/s, 19 km short on the burn alone, and ran the
    # tank dry; the flight coasted and lit at 4.2 km (scripts/descent_check.py).
    ignition_coast: bool = False
    relight_height: float = 60.0      # over-braking above this height: shut down, fall, relight (if an ignition is left)
    # Predict the over-braking: stopping at minimum thrust (v^2 / (2 (a_min - g))) more
    # than this many metres above the deck counts as over-braking too (None: off). The
    # recovery pilot uses 2 with relight_height 12: a light booster with T/W > 1 at
    # minimum thrust, braked by a gusty wind near the ground, no longer climbs at minimum
    # thrust until 60 m before cutting (recovery windy, seeds 1-6: 88/96 vs 72/96;
    # terminal, landing_burn, droneship unchanged at 48/48).
    overbrake_margin: float | None = None
    overbrake_min_height: float = 20.0   # ... only this high up: time to fall, relight and spool up
    aero_alpha_max_deg: float = 10.0
    aero_gain: float = 1.0 / 1500.0   # rad of tilt per metre of impact-point error
    boostback: bool = True
    boostback_tolerance: float = 1000.0
    # Engine group kept burning at minimum throttle through the flip (None: off):
    # a large booster turns on its gimbals, not on its reaction control (Super Heavy
    # keeps its centre engines lit from hot staging into the boostback).
    flip_group: int | None = None
    # Finish the boostback on a smaller engine group once the impact point is this
    # close to the target along the burn [m] (None: off). A cluster's minimum
    # throttle sweeps the impact point too fast to stop it on time (a 13-engine
    # Super Heavy boostback ended 4.7 km past the tower).
    boostback_trim_group: int | None = None
    boostback_trim_distance: float = 15e3
    # Hover hold over the target (an engine that can hover): lateral law
    # -kv v + kp dx (dx clipped), and how close to come before descending (0: off).
    hold_vel_gain: float = 0.4
    hold_pos_gain: float = 0.03
    hold_pos_clip: float = 10.0
    hold_until: float = 0.0
    # Longest wait in the low hover for the lateral motion to die out before
    # descending anyway at the touchdown speed (inf: wait as long as it takes).
    hover_wait_max: float = float("inf")
    # ... the wait's window: below this height above the touchdown height [m], while
    # moving sideways faster than wait_speed [m/s].
    wait_height: float = 15.0
    wait_speed: float = 0.5
    # [s] Time constant of the lateral disturbance observer in the model-searched
    # tilt (lateral_inversion): the measured lateral acceleration minus the model's at
    # the attitude held and the thrust on its measured line, low-passed and taken off the
    # demand (None: off). It sees what the model leaves out -- dispersed aerodynamics,
    # the thrust's lag and magnitude, the bending modes.
    lateral_observer_tau: float | None = None
    # Lateral law on the burn's predicted control effectiveness (with lateral_inversion,
    # in an atmosphere): the tilt acts through the thrust less the air's response, which
    # grows with the dynamic pressure and the crossflow angle (in a crosswind the two
    # cancel over a band of dynamic pressure where no tilt moves the booster sideways),
    # and the crossflow pulls the booster toward the wind; predicted along the vertical
    # plan with the model's crossflow force and the day's steady wind profile. The
    # minimum-energy tilt history that ends on the target at rest (see ltv_lateral); in
    # vacuum or still air at constant thrust it is the E-guidance law above.
    lateral_ltv: bool = False
    lateral_ltv_nodes: int = 20
    # Caught by a launch tower's arms instead of landing on legs: the height of the
    # vehicle's lowest point above the site at the moment of the catch [m]. The
    # descent then ends in the air, at the arms (0: on the ground).
    catch_height: float = 0.0
    # Keep-out circle around an obstacle by the target (a launch tower): (east, north,
    # radius) [m]. Inside it the landing burn's lateral demand is pushed away from the
    # obstacle by keep_out_gain [1/s^2] per metre of intrusion, so a hover that has
    # drifted to the tower's side goes round it, not through it (None: off). An optional
    # fourth value is the height above the site [m] below which the push acts (the CoM
    # high enough over the obstacle cannot hit it: a booster passing 400 m over the
    # tower was pushed away from the arms at 0.5 g, swung back at 22 m/s and hit it).
    keep_out: tuple | None = None
    keep_out_gain: float = 0.5
    # ... and go round it: while the straight line from the vehicle to the target passes
    # within this radius of the keep-out centre [m], with the obstacle between the two,
    # the landing burn aims at the point of that circle nearest the line instead; the aim
    # slides round the circle as the vehicle moves until the line is clear (None: off).
    # (A booster coming down from the tower's side took the straight line to the arms
    # and flew its base into the tower: all 6 of 48 crashes, seeds 1-3.)
    keep_out_detour: float | None = None
    # ... except beyond this distance from the keep-out centre toward the target [m]: past
    # the obstacle's face on the target's side the straight line cannot cross it (None:
    # never; otherwise a target just outside the circle is reached only round its rim).
    keep_out_clear: float | None = None
    # Height of the obstacle's top above the site [m] (None: off). Over the keep-out circle
    # and above that top, the lateral demand toward the target's side is at least what
    # crosses the face (keep_out_clear) before the vehicle's lowest point comes down to the
    # top: (d - v t) 2 / t^2. (A booster that came in along the tower's line passed 400 m
    # over it and drifted toward the arms at 1 m/s, its lateral plan spread over the whole
    # descent, while it fell at 40 m/s: its base came down on the tower.)
    keep_out_top: float | None = None
    # Aim this far beyond the target, away from the keep-out centre [m] (0: at the target):
    # an overshoot toward the tower is braked with the top leaning away from it and the
    # base swinging toward it.
    keep_out_bias: float = 0.0
    # ... and brake the speed toward the obstacle inside the circle by this much [1/s]
    # (None: off). (Tried on the ship in a gusty wind: 0.5 and 1.0 caught 89 and 82 of
    # 144 against 98, more of them into the tower; the ship flies with no push at all.)
    keep_out_damp: float | None = None
    # ... and plan no overshoot toward it: the lateral law's path (to the target in T, at
    # rest) overshoots by up to ~4 v T / 27 when the vehicle moves toward the target; along
    # the obstacle's direction the horizon is shortened, while the path would pass more
    # than this far beyond the target toward the obstacle [m] (None: off). (A booster 460 m
    # up, 12 m short moving 6.8 m/s toward the tower, planned 13.6 m past the arms on the
    # ~22 s horizon; it drifted 8-9 m past, and the late push back swung its base into the
    # tower.)
    keep_out_overshoot: float | None = None
    keep_out_overshoot_amax: float = 1.5   # ... braking added for it at most [m/s^2]
    # Go/no-go of the return (a tower catch): decided once, when the falling vehicle
    # passes abort_altitude. It diverts to divert_target (ENU east/north [m], e.g. off
    # the coast) if the predicted impact point is more than abort_iip_error from the
    # target, or if the propellant left is less than abort_prop_margin times the
    # landing burn's prediction (landing_propellant) (None: never). The prediction
    # was 11 % below what the nominal Starship-class catch burned (92 t against 102 t,
    # seed 0): 1.15.
    # (abort_iip_error or abort_prop_margin None: that test is not made.)
    divert_target: tuple | None = None
    abort_altitude: float = 40e3
    abort_iip_error: float | None = 5000.0
    abort_prop_margin: float | None = 1.15
    # ... and this margin instead once an engine of the landing group has failed (None: the
    # same): the prediction leaves out what an engine-out burn loses (three middle-ring
    # engines out, boosters that passed at 1.27-1.40 ran dry above the arms or crashed;
    # flight 15's booster called its catch off for this).
    abort_prop_margin_out: float | None = None
    # ... or if the day's steady surface wind (the sounding the guidance flies with; gusts
    # unknown) exceeds this [m/s] (None: no wind limit). A gust at the arms swung boosters
    # into the tower in strong wind.
    abort_wind: float | None = None
    # Divert downwind (False: to divert_target): the same distance, in the direction of the
    # day's steady wind across the glide with its part against divert_target's direction
    # left out (so never back over the land behind the site; with the wind blowing ashore,
    # along the coast to its downwind side). A ship called off by the wind limit glides
    # against that wind otherwise, and three of the windy condition's fell short of 1 km.
    divert_downwind: bool = False


class LandingGuidance:
    """Thrust-acceleration command in the site ENU frame."""

    def __init__(self, sim, params: LandingParams):
        self.sim = sim
        self.p = params
        self.wait_t = np.zeros(sim.N)              # time spent waiting in the low hover
        self.vz_int = np.zeros(sim.N)              # integral of the speed hold's error
        self.k_thrust = np.ones(sim.N)             # measured / modelled thrust (thrust_measured_tau)
        self._k_t = np.full(sim.N, -np.inf)
        self._t_seen = np.full(sim.N, -np.inf)
        # Lateral disturbance observer: last velocity, time, model prediction, estimate.
        self._obs_v = np.zeros((sim.N, 2))
        self._obs_t = np.full(sim.N, -np.inf)
        self._obs_pred = np.zeros((sim.N, 2))
        self.lat_dist = np.zeros((sim.N, 2))
        self.catch_h = None                         # per-environment catch height (a diverted return: 0)

    def gravity_enu(self) -> np.ndarray:
        """Apparent gravity in ENU: gravity, the centrifugal term of the
        rotating site and the buoyancy of the air (an empty booster is ~3 %
        lighter at sea level, a Titan lander ~5 %; a guidance that ignored it
        would brake too hard at minimum throttle)."""
        sim = self.sim
        g = sim.diag["gravity"]
        w = np.array([0.0, 0.0, sim.world.omega])
        g_app = g - cross(w, cross(w, sim.r))
        fb = sim.diag.get("F_buoyancy")
        if fb is not None:
            g_app = g_app + quat_rotate(sim.q, fb) / sim.diag["mass"][:, None]
        M = sim.world.enu_matrix_inertial(sim.t)
        return np.einsum("nij,nj->ni", M, g_app)

    def thrust_bounds(self, group: int) -> tuple[np.ndarray, np.ndarray]:
        sim = self.sim
        vm, e = sim.vm, sim.vm.engines
        # (Engines that have failed are known to the flight computer: left out.)
        act = vm.eng_active[sim.cfg] & e.groups[None, :, group] & (sim.t[:, None] < sim.fail_t)
        p = sim.diag["p_amb"][:, None]
        k = self._measured_thrust()[:, None] if self.p.thrust_measured_tau else 1.0
        fmax = np.maximum(e.thrust_vac * e.max_throttle * k - p * e.exit_area, 0.0) * act
        fmin = np.maximum(e.thrust_vac * e.min_throttle * k - p * e.exit_area, 0.0) * act
        M = sim.diag["mass"]
        return fmin.sum(1) / M, fmax.sum(1) / M

    def _measured_thrust(self) -> np.ndarray:
        """Filtered measured / modelled thrust ratio (one update per physics step; 1 at the
        start of an episode and until the engines burn)."""
        sim = self.sim
        t = sim.t
        self.k_thrust = np.where(t < self._k_t, 1.0, self.k_thrust)     # time ran backwards: a new episode
        self._k_t = np.where(t < self._k_t, -np.inf, self._k_t)
        fresh = t > self._k_t
        if not fresh.any():
            return self.k_thrust
        e = sim.vm.engines
        firing = sim.lit & (sim.throttle > 0.05)
        nominal = (np.where(firing, sim.throttle, 0.0) * e.thrust_vac).sum(1)
        back = (sim.diag["p_amb"][:, None] * e.exit_area * firing).sum(1)
        # (No update while an engine starts or tails off: a shut-down engine is no longer
        # lit at once while its thrust decays, and the ratio would jump at a hand-over.)
        steady = ~((sim.lit & ((sim.throttle <= 0.05) | (sim.start_t > 0.0))) | (~sim.lit & (sim.throttle > 0.01))).any(1)
        ok = fresh & (nominal > 0) & (sim.diag["thrust"] > 0) & steady
        k_meas = (sim.diag["thrust"] + back) / np.maximum(nominal, 1e-9)
        dt = np.clip(t - self._k_t, 0.0, 1.0)
        a = np.where(np.isfinite(dt), np.clip(dt / self.p.thrust_measured_tau, 0.0, 1.0), 1.0)
        self.k_thrust = np.where(ok, self.k_thrust + a * (k_meas - self.k_thrust), self.k_thrust)
        self._k_t = np.where(fresh, t, self._k_t)
        return self.k_thrust

    def lateral_gain(self, ell_i: np.ndarray, thrust: np.ndarray, delta: float = 0.02) -> np.ndarray:
        """Lateral force per radian of whole-vehicle tilt toward ell_i (inertial
        unit vector): thrust tilting with the body plus the aerodynamic response
        (finite difference of the full aero model, fins at their current
        deflection). Negative when aerodynamics dominate (lean-away regime)."""
        sim = self.sim
        world = sim.world
        if world.body is None or not world.body.has_atmosphere:
            return thrust.copy()
        from ..mathx import quat_from_axis_angle
        from ..vehicle import aero as _aero
        d = sim.diag
        vm = sim.vm
        u = d["airspeed_body"]
        ell_b = quat_rotate_inv(sim.q, ell_i)
        ell_b[:, 0] = 0.0
        ell_b = unit(ell_b)
        axis = cross(np.broadcast_to([1.0, 0.0, 0.0], ell_b.shape), ell_b)   # tilt axis (body)
        qd = quat_from_axis_angle(axis, np.full(sim.N, delta))
        u2 = quat_rotate_inv(qd, u)                                         # airspeed in the tilted body
        fin_act = vm.fin_attached[sim.cfg] if vm.fins.count else np.zeros((sim.N, 0))
        firing = d["thrust"] > 0
        args = (vm.aero, vm.fins, sim.cfg)
        tail = (d["cm"], d["rho"], d["sound"], firing, d["thrust"], sim.fin, fin_act)
        F1 = _aero.aero_forces(*args, u, sim.w, *tail).force
        F2 = _aero.aero_forces(*args, u2, sim.w, *tail).force
        F2_old = quat_rotate(qd, F2)                                        # back to the untilted body axes
        dF = np.einsum("ni,ni->n", F2_old - F1, ell_b) / delta
        return thrust + dF

    def horizontal_force(self, th, e, az, amin, amax) -> np.ndarray:
        """Horizontal force (ENU, N) with the body axis tilted th [rad] from the
        vertical along the horizontal unit vector e (N, 2), reached by the shortest
        turn from the current attitude: the thrust, throttled so that its vertical
        part gives az within [amin, amax], plus the aerodynamic force at that
        attitude (fins at their current deflection)."""
        from ..vehicle import aero as _aero
        sim = self.sim
        N = sim.N
        d = sim.diag
        vm = sim.vm
        M = d["mass"]
        Menu = sim.world.enu_matrix_inertial(sim.t)
        b = np.einsum("ni,nij->nj", np.concatenate([np.sin(th)[:, None] * e, np.cos(th)[:, None]], 1), Menu)
        xb = quat_rotate(sim.q, np.tile([1.0, 0.0, 0.0], (N, 1)))
        qc = quat_mul(quat_from_two_vectors(xb, b), sim.q)
        v_air = quat_rotate(sim.q, d["airspeed_body"])                     # inertial
        fin_act = vm.fin_attached[sim.cfg] if vm.fins.count else np.zeros((N, 0))
        F = _aero.aero_forces(vm.aero, vm.fins, sim.cfg, quat_rotate_inv(qc, v_air), sim.w, d["cm"], d["rho"],
                              d["sound"], d["thrust"] > 0, d["thrust"], sim.fin, fin_act).force
        T = np.clip(M * np.maximum(az, 0.1) / np.cos(th), M * amin, M * amax)
        return np.einsum("nij,nj->ni", Menu, quat_rotate(qc, F) + T[:, None] * b)[:, :2]

    def _aero_k(self, K: int, u: np.ndarray, w: np.ndarray | None = None) -> np.ndarray:
        """The aerodynamic model (fins at their current deflection) at the body airspeeds u
        (N K, 3) of K candidates per environment, environment-major, with the body rates w
        (N, 3; the vehicle's own by default): the force (N K, 3), row for row what one call per
        candidate gives. (One call instead of K: the model's cost on a few rows is its Python
        overhead.)"""
        from ..vehicle import aero as _aero
        sim = self.sim
        d, vm = sim.diag, sim.vm
        fin_act = vm.fin_attached[sim.cfg] if vm.fins.count else np.zeros((sim.N, 0))
        rep = [np.repeat(np.asarray(x), K, axis=0) for x in
               (sim.cfg, sim.w if w is None else w, d["cm"], d["rho"], d["sound"], d["thrust"] > 0, d["thrust"],
                sim.fin, fin_act)]
        return _aero.aero_forces(vm.aero, vm.fins, rep[0], u, *rep[1:]).force

    def _horizontal_force_k(self, th, e, az, amin, amax) -> np.ndarray:
        """horizontal_force for K tilts th (N, K) along e (N, 2) at once: (N, K, 2)."""
        sim = self.sim
        N, K = th.shape
        d = sim.diag
        M = d["mass"]
        Menu = sim.world.enu_matrix_inertial(sim.t)
        thf = th.reshape(-1)
        eK, MenuK, qK, MK, azK, aminK, amaxK = (np.repeat(np.asarray(x), K, axis=0)
                                                for x in (e, Menu, sim.q, M, az, amin, amax))
        b = np.einsum("ni,nij->nj", np.concatenate([np.sin(thf)[:, None] * eK, np.cos(thf)[:, None]], 1), MenuK)
        xb = quat_rotate(sim.q, np.tile([1.0, 0.0, 0.0], (N, 1)))
        qc = quat_mul(quat_from_two_vectors(np.repeat(xb, K, axis=0), b), qK)
        v_air = quat_rotate(sim.q, d["airspeed_body"])                     # inertial
        F = self._aero_k(K, quat_rotate_inv(qc, np.repeat(v_air, K, axis=0)))
        T = np.clip(MK * np.maximum(azK, 0.1) / np.cos(thf), MK * aminK, MK * amaxK)
        return np.einsum("nij,nj->ni", MenuK, quat_rotate(qc, F) + T[:, None] * b)[:, :2].reshape(N, K, 2)

    def lateral_tilt(self, a_lat, az, amin, amax, tilt_max, K: int = 13):
        """Tilt from the vertical [rad] along a horizontal ENU direction e (both
        returned) whose horizontal force -- the thrust tilting with the body
        (throttled for az on the vertical) plus the aerodynamic model at that
        attitude, fins at their current deflection -- is closest to M a_lat.
        Searched on the model itself: a booster slipping sideways through the air
        feels a crossflow force at zero tilt, and at the angles of attack of a
        divert that force is far from linear in the tilt (the slope at the current
        attitude can have the opposite sign to the secant the command needs)."""
        N = self.sim.N
        M = self.sim.diag["mass"]

        def force(th, e):
            return self.horizontal_force(th, e, az, amin, amax)

        F_des = M[:, None] * a_lat
        dF = F_des - force(np.zeros(N), np.tile([1.0, 0.0], (N, 1)))
        n = np.linalg.norm(dF, axis=1)
        e = np.where((n > 1e-6)[:, None], dF / np.maximum(n, 1e-9)[:, None], np.array([1.0, 0.0]))
        ths = np.linspace(-1.0, 1.0, K)[None, :] * tilt_max[:, None]       # (N, K)
        Fk = self._horizontal_force_k(ths, e, az, amin, amax) - F_des[:, None]
        g = np.einsum("nki,ni->nk", Fk, e)                                  # along e
        # Crossings of the along-e force through the demand; the smallest tilt wins.
        g0, g1 = g[:, :-1], g[:, 1:]
        root = ths[:, :-1] + g0 / np.where(g0 == g1, 1e-12, g0 - g1) * (ths[:, 1:] - ths[:, :-1])
        root = np.where(np.sign(g0) * np.sign(g1) <= 0, root, np.inf)
        i = np.arange(N)
        k = np.argmin(np.abs(root), axis=1)
        best = ths[i, np.argmin(np.linalg.norm(Fk, axis=2), axis=1)]        # unreachable: closest
        return np.where(np.isfinite(root[i, k]), root[i, k], best), e

    def ltv_lateral(self, pe, ve, target, T, hh, vz, dec, az, vtd) -> np.ndarray:
        """Lateral acceleration demand (ENU east/north, (N, 2)) of the minimum-energy
        tilt history over the time-to-go T (see LandingParams.lateral_ltv).

        The air's sideways force against the crossflow angle comes from the model
        itself at the current dynamic pressure and Mach number (a table over angles,
        scaled with the dynamic pressure of the vertical plan): nonlinear, as the
        crossflow drag grows with the square of the angle. The zero-tilt motion
        drifts with the day's steady wind profile; about it, along the crossflow the
        tilt acts through the slope of that force, across it through the secant
        (the force turning with the crossflow), against the thrust in both. On these
        two axes the deviation v' = -k v + b u is integrated exactly over intervals of
        constant k, b, and the first interval's tilts u0 give the demand: the drift
        now plus b0 u0, for the model-searched tilt to realise."""
        sim, p = self.sim, self.p
        w = sim.world
        d = sim.diag
        N, n = sim.N, p.lateral_ltv_nodes
        idx = np.arange(N)
        M0 = d["mass"]
        V = np.linalg.norm(d["airspeed_body"], axis=1)
        q0 = np.maximum(0.5 * d["rho"] * V * V, 1.0)                 # the table's dynamic pressure
        al = np.radians([0.0, 3.0, 7.0, 12.0, 20.0, 32.0, 50.0, 90.0])
        A = len(al)
        VA, alA = np.repeat(V, A), np.tile(al, N)
        u = np.stack([-VA * np.cos(alA), VA * np.sin(alA), np.zeros(N * A)], 1)
        ftab = -self._aero_k(A, u, np.zeros((N, 3)))[:, 1].reshape(N, A)
        ftab = ftab - ftab[:, :1]                                    # [N] at q0, against the crossflow
        slope = np.diff(ftab, axis=1) / np.diff(al)[None, :]

        def f_of(a):
            a = np.clip(a, 0.0, al[-1])
            j = np.clip(np.searchsorted(al, a) - 1, 0, len(al) - 2)
            return ftab[idx, j] + slope[idx, j] * (a - al[j]), np.maximum(slope[idx, j], 0.0)

        # The vertical plan at the interval mid-points.
        dt = T / n
        tm = T[:, None] * (np.arange(n) + 0.5)[None, :] / n
        vzt = np.maximum(-np.minimum(vz[:, None] + dec[:, None] * tm, -vtd), 1.0)
        ht = np.maximum(hh[:, None] + vz[:, None] * tm + 0.5 * dec[:, None] * tm ** 2, 0.0)
        alt = ht + (w.site.altitude if w.site is not None else 0.0)
        rho = np.asarray(w.body.atmosphere(alt.ravel())[0]).reshape(N, n)
        qt = 0.5 * rho * vzt ** 2                                     # (plus the crossflow below)
        Mt = np.maximum(M0[:, None] - d["mdot"][:, 0:1] * tm, 0.5 * M0[:, None])
        wind = (w.wind.steady(alt, sim.wind_dir[:, None], sim.wind_scale[:, None]) if w.wind.active
                else np.zeros((N, n, 2)))
        # Axes: along the vehicle's sideways motion through the air now, and across.
        rel0 = ve[:, :2] - wind[:, 0]
        s0 = np.linalg.norm(rel0, axis=1)
        e_par = np.where((s0 > 0.5)[:, None], rel0 / np.maximum(s0, 1e-9)[:, None], np.array([1.0, 0.0]))
        e_perp = np.stack([-e_par[:, 1], e_par[:, 0]], 1)
        # Zero-tilt drift (exact over each interval at its secant pull) and the
        # linearisation about it.
        v = ve[:, :2].copy()
        x = np.zeros((N, 2))
        k_par, k_perp, b_par, b_perp = (np.zeros((N, n)) for _ in range(4))
        acc0 = np.zeros((N, 2))
        for j in range(n):
            rel = v - wind[:, j]
            s = np.linalg.norm(rel, axis=1)
            a = np.arctan2(s, vzt[:, j])
            F, Fp = f_of(a)
            sc = 0.5 * rho[:, j] * (vzt[:, j] ** 2 + s ** 2) / (q0 * Mt[:, j])
            v2 = vzt[:, j] ** 2 + s ** 2
            k_sec = np.where(s > 1e-3, F / np.maximum(s, 1e-3), Fp / vzt[:, j]) * sc   # pull per m/s, secant
            k_par[:, j] = (Fp * vzt[:, j] + 2.0 * F * s) / v2 * sc            # ... tangent (angle and speed)
            k_perp[:, j] = k_sec
            b_par[:, j] = az - Fp * sc
            b_perp[:, j] = az - np.where(a > 1e-4, F / np.maximum(a, 1e-4), Fp) * sc
            if j == 0:
                acc0 = -k_sec[:, None] * rel
            kd = k_sec * dt
            ee = np.exp(-kd)
            g1 = np.where(kd > 1e-6, (1.0 - ee) / np.maximum(k_sec, 1e-12), dt)
            x = x + wind[:, j] * dt[:, None] + rel * g1[:, None]
            v = wind[:, j] + rel * ee[:, None]
        dpos = target[:, :2] - pe[:, :2]
        rx, rv = dpos - x, -v
        u_par = min_energy_inputs(k_par, b_par, dt, np.einsum("ni,ni->n", rx, e_par), np.einsum("ni,ni->n", rv, e_par))[:, 0]
        u_perp = min_energy_inputs(k_perp, b_perp, dt, np.einsum("ni,ni->n", rx, e_perp), np.einsum("ni,ni->n", rv, e_perp))[:, 0]
        self.ltv_dbg = {"k_par": k_par, "k_perp": k_perp, "b_par": b_par, "b_perp": b_perp, "wind": wind,
                        "q": qt, "tm": tm, "rx": rx, "rv": rv, "u_par": u_par, "u_perp": u_perp,
                        "e_par": e_par, "ftab": ftab}
        return acc0 + (b_par[:, 0] * u_par)[:, None] * e_par + (b_perp[:, 0] * u_perp)[:, None] * e_perp

    def _limit_overshoot(self, pe, ve, target, T, a_lat):
        """LandingParams.keep_out_overshoot: along the direction from the target to the
        obstacle, the lateral law's horizon shortened to the longest (of 0.1 T ... T) whose
        planned path passes no more than keep_out_overshoot beyond the target."""
        p = self.p
        e = np.array(p.keep_out[:2], dtype=float) - target[:, :2]            # toward the obstacle
        e = e / np.maximum(np.linalg.norm(e, axis=1), 1e-9)[:, None]
        x0 = np.einsum("ni,ni->n", pe[:, :2] - target[:, :2], e)             # past the target
        w = np.einsum("ni,ni->n", ve[:, :2], e)
        f = np.linspace(0.4, 1.0, 13)
        Tc = np.maximum(T[:, None] * f[None, :], 0.5)                         # (N, F)
        a0 = -6.0 * x0[:, None] / Tc ** 2 - 4.0 * w[:, None] / Tc
        j = 12.0 * x0[:, None] / Tc ** 3 + 6.0 * w[:, None] / Tc ** 2
        sg = np.linspace(0.0, 1.0, 21)
        tt = Tc[:, :, None] * sg[None, None, :]                               # (N, F, S)
        x = x0[:, None, None] + w[:, None, None] * tt + 0.5 * a0[:, :, None] * tt ** 2 + j[:, :, None] * tt ** 3 / 6.0
        ok = x.max(2) <= p.keep_out_overshoot
        # Only when the planned path (on the full horizon) enters the keep-out circle: far
        # to the obstacle's side the same overshoot passes it.
        c = np.stack([-e[:, 1], e[:, 0]], 1)
        c0 = np.einsum("ni,ni->n", pe[:, :2] - target[:, :2], c)
        cw = np.einsum("ni,ni->n", ve[:, :2], c)
        Tn = Tc[:, -1:]
        tn = Tn * sg[None, :]
        ca0 = -6.0 * c0[:, None] / Tn ** 2 - 4.0 * cw[:, None] / Tn
        cj = 12.0 * c0[:, None] / Tn ** 3 + 6.0 * cw[:, None] / Tn ** 2
        cn = c0[:, None] + cw[:, None] * tn + 0.5 * ca0 * tn ** 2 + cj * tn ** 3 / 6.0
        D = np.linalg.norm(np.array(p.keep_out[:2], dtype=float) - target[:, :2], axis=1)
        threat = (np.hypot(D[:, None] - x[:, -1, :], cn) < p.keep_out[2]).any(1)
        # the longest horizon that keeps the path short of the limit (none: the shortest)
        k = np.where(ok.any(1), len(f) - 1 - np.argmax(ok[:, ::-1], axis=1), 0)
        a_new = a0[np.arange(len(k)), k]
        a_old = np.einsum("ni,ni->n", a_lat, e)
        fix = threat & (~ok[:, -1]) & (a_new < a_old)
        # (Bounded: braking at 24 deg of tilt, a booster reversed its motion, overshot 44 m
        # the other way and came back at 20 m/s into the tower.)
        add = np.maximum(a_new - a_old, -p.keep_out_overshoot_amax)
        return a_lat + np.where(fix, add, 0.0)[:, None] * e

    def terminal_command(self, pe, ve, target, h_td, h_rel, group, vtd=None, h_tilt=None, t_extra=0.0,
                         upd=None) -> np.ndarray:
        """Thrust acceleration (ENU) for the final descent onto ``target``.

        Vertical: the constant deceleration that reaches the touchdown speed at
        touchdown height, (v^2 - v_td^2) / (2 h), recomputed every step (vertical-
        speed hold below ``terminal_height`` for engines that can hover).
        Lateral: E-guidance with the vertical channel's time-to-go, turned into a
        tilt through the effective lateral gain (thrust + aerodynamics). The tilt
        allowance narrows toward the ground: h_tilt is the height it is scheduled
        on (default h_rel; a burn aiming at a hand-over gate in the air passes the
        height above the ground, not above the gate). t_extra [s] lengthens the
        lateral time-to-go: such a burn still has the terminal group's descent
        after the gate, and aiming the lateral channel at the gate's time alone
        demands a divert it saturates on and overshoots.
        """
        sim, p = self.sim, self.p
        N = sim.N
        d = sim.diag
        if p.keep_out is not None and p.keep_out_bias > 0.0:
            away = target[:, :2] - np.array(p.keep_out[:2], dtype=float)
            away = away / np.maximum(np.linalg.norm(away, axis=1), 1e-9)[:, None]
            target = np.array(target, dtype=float, copy=True)
            target[:, :2] += p.keep_out_bias * away
        target0, target = target, self.detour_target(pe, ve, target)
        g_enu = self.gravity_enu()
        gz = -g_enu[:, 2]
        amin, amax = self.thrust_bounds(group)
        vz = ve[:, 2] - self.deck_motion()[1]          # relative to the (heaving) deck
        vtd = p.touchdown_speed if vtd is None else vtd
        hh = np.maximum(h_rel, 0.3)
        # (Planned from where the vehicle will be one engine time constant on: the thrust
        # commanded now arrives that much later, and near the ground the demand rises fast.)
        hv = np.maximum(h_rel + vz * p.lag_lookahead, 0.3)
        dec = np.where(vz < -vtd, (vz * vz - vtd * vtd) / (2.0 * hv), 0.0)
        if p.decel_floor is not None:
            # An engine that will not hover by touchdown (its minimum thrust at the
            # touchdown mass outweighs the vehicle) must not brake gently: once the
            # constant deceleration to the ground falls to its minimum-thrust braking,
            # it stops short and climbs. Below a floor a fraction decel_floor of the
            # way from that braking to full thrust, hold minimum thrust (fall, brake
            # later); the floor is always reachable from both sides. Only without an
            # ignition left: otherwise the over-braking rule cuts and relights, and a
            # late hard braking leaves too little time for a gusty wind (recovery
            # windy, seeds 1-3: 37/48 against 45/48 with the floor at any ignition count).
            m = d["mass"]
            t_go = 2.0 * hh / np.maximum(-vz + vtd, 0.5)
            m_td = np.maximum(m - d["mdot"][:, 0] * t_go, 0.5 * m)
            lo_td, hi_td = amin * m / m_td - gz, amax * m / m_td - gz
            floor = lo_td + p.decel_floor * (hi_td - lo_td)
            ign_left = np.where(sim.vm.engines.groups[None, :, group], sim.ign_left, 99).min(1)
            coast = (lo_td > 0) & (vz < -vtd) & (dec < floor) & ((ign_left <= 0) | p.decel_floor_any)
            dec = np.where(coast, amin - gz, dec)
        az = gz + dec + 1.0 * (-vtd - vz) * (vz > -vtd)
        # Hovering burns propellant and minimum thrust grows against the weight: an
        # engine that would no longer hover with a margin once it has come down at the
        # touchdown speed (plus 5 s) does not hold.
        m_now = d["mass"]
        t_down = hh / np.maximum(vtd, 0.3)
        m_end = np.maximum(m_now - d["mdot"][:, 0] * (t_down + 5.0), 0.5 * m_now)
        can_hover = amin * m_now / m_end < p.hover_margin * gz
        hold = can_hover & (h_rel < p.terminal_height)
        v_cmd = -np.clip(h_rel / p.hold_descent_tau, vtd, p.hold_descent_vmax)
        # Hover low over the ground until the lateral motion has died out
        # (essential in low gravity, where tilting buys little lateral force).
        lat_speed = np.linalg.norm(ve[:, :2], axis=1)
        # A rate-limited attitude loop can keep a light lander circling at ~1 m/s;
        # after hover_wait_max it descends at the touchdown speed, still nulling
        # the lateral motion (as crews did, touching down at up to ~1 m/s sideways).
        # Without a relight, an engine that would be near its weight at minimum thrust
        # after 15 s more does not wait: rtls_full seeds 1 and 11 had boosters at ~0.93
        # of their weight hover 6 m up for their 0.3-0.8 m/s of lateral drift to die
        # out, outgrow their weight, climb to over 1 km and fall when they ran dry.
        ign_left = np.where(sim.vm.engines.groups[None, :, group], sim.ign_left, 99).min(1)
        m_wait = np.maximum(m_now - d["mdot"][:, 0] * (t_down + 15.0), 0.5 * m_now)
        wait = (lat_speed > p.wait_speed) & (h_rel < p.wait_height) & ((ign_left > 0) | (amin * m_now / m_wait < 0.85 * gz))
        t_now = sim.t
        # (The timers and integrators below change only in the environments this call
        # commands, upd (None: all): the landing burn calls this once per engine group
        # present in the batch, and each call reset the others' hold integral and hover
        # wait with its own group's gate.)
        upd_m = np.ones(N, dtype=bool) if upd is None else upd
        new_ep = t_now < self._t_seen                 # time ran backwards: a new episode
        dt_step = np.clip(t_now - self._t_seen, 0.0, 1.0)
        wait_t = np.where(new_ep | (h_rel > p.wait_height), 0.0, self.wait_t + np.where(wait, dt_step, 0.0))
        self.wait_t = np.where(upd_m, wait_t, self.wait_t)
        self._t_seen = np.where(upd_m, t_now, self._t_seen)
        v_cmd = np.where(wait, np.where(wait_t < p.hover_wait_max, 0.0, -vtd), v_cmd)
        # Hover over the ground until within hold_until of the target (an engine that
        # can hover has the time to translate; a miss is a failed landing).
        miss = np.linalg.norm(target[:, :2] - pe[:, :2], axis=1)
        v_cmd = np.where((p.hold_until > 0) & (miss > p.hold_until) & (h_rel < 15.0), 0.0, v_cmd)
        az_hold = gz + 1.5 * (v_cmd - vz)
        if p.hold_vz_ki > 0.0:
            vz_int = np.where(new_ep | ~hold, 0.0, np.clip(self.vz_int + (v_cmd - vz) * dt_step, -2.0, 2.0))
            self.vz_int = np.where(upd_m, vz_int, self.vz_int)
            az_hold = az_hold + p.hold_vz_ki * vz_int
        az = np.where(hold, az_hold, az)
        # Lateral E-guidance, time-to-go from the vertical channel.
        # Lateral motion is finished a few seconds before touchdown.
        # (Capping it at 1.3 or 1.6 h/v, for a booster that comes down faster than the
        # constant deceleration assumes, overshot: windy 40/48, terminal 17/48 at 1.3.)
        T = np.maximum(2.0 * hh / np.maximum(-vz + vtd, 0.5) - p.lateral_lead + t_extra, p.lateral_tmin)
        dx = target[:, :2] - pe[:, :2] - ve[:, :2] * T[:, None]
        a_lat = 6.0 * dx / T[:, None] ** 2 + 2.0 * ve[:, :2] / T[:, None]
        if p.lateral_ltv and p.lateral_inversion and sim.world.body is not None and sim.world.body.has_atmosphere:
            a_lat = np.where(hold[:, None], a_lat, self.ltv_lateral(pe, ve, target, T, hh, vz, dec, az, vtd))
        if p.keep_out is not None and p.keep_out_overshoot is not None:
            a_lat = self._limit_overshoot(pe, ve, target, T, a_lat)
        dpos = target[:, :2] - pe[:, :2]
        dpos = dpos * np.minimum(1.0, p.hold_pos_clip / np.maximum(np.linalg.norm(dpos, axis=1), 1e-9))[:, None]
        a_lat = np.where(hold[:, None], -p.hold_vel_gain * ve[:, :2] + p.hold_pos_gain * dpos, a_lat)
        if p.keep_out is not None:
            ke, kn, kr = p.keep_out[:3]
            off = pe[:, :2] - np.array([ke, kn])
            dist = np.linalg.norm(off, axis=1)
            push = p.keep_out_gain * np.clip(kr - dist, 0.0, None)
            if len(p.keep_out) > 3:
                push = np.where(pe[:, 2] < p.keep_out[3], push, 0.0)
            if p.keep_out_top is not None and p.keep_out_clear is not None:
                u = target0[:, :2] - np.array([ke, kn])
                u = u / np.maximum(np.linalg.norm(u, axis=1), 1e-9)[:, None]
                d_exit = p.keep_out_clear - np.einsum("ni,ni->n", off, u)
                catch_h = self.catch_h if self.catch_h is not None else p.catch_height
                base_z = pe[:, 2] - (h_td - catch_h)
                t_top = np.maximum(base_z - p.keep_out_top, 0.0) / np.maximum(-ve[:, 2], 1.0)
                over = (dist < kr) & (d_exit > 0.0) & (t_top > 0.0)
                v_u = np.einsum("ni,ni->n", ve[:, :2], u)
                a_req = 2.0 * (d_exit - v_u * t_top) / np.maximum(t_top, 0.5) ** 2
                a_u = np.einsum("ni,ni->n", a_lat, u)
                a_lat = a_lat + (np.where(over, np.maximum(a_req - a_u, 0.0), 0.0))[:, None] * u
            if p.keep_out_damp is not None:
                v_in = np.maximum(-np.einsum("ni,ni->n", ve[:, :2], off) / np.maximum(dist, 1e-6), 0.0)
                inside = dist < kr
                if len(p.keep_out) > 3:
                    inside &= pe[:, 2] < p.keep_out[3]
                push = push + np.where(inside, p.keep_out_damp * v_in, 0.0)
            a_lat = a_lat + (push / np.maximum(dist, 1e-6))[:, None] * off
        hn = np.linalg.norm(a_lat, axis=1)
        ell = np.concatenate([a_lat / np.maximum(hn, 1e-9)[:, None], np.zeros((N, 1))], 1)
        Menu = sim.world.enu_matrix_inertial(sim.t)
        ell_i = np.einsum("ni,nij->nj", ell, Menu)
        Mv = d["mass"]
        Fz = Mv * np.maximum(az, 0.1)
        tilt_max = np.clip(2.0 + 0.4 * (h_rel if h_tilt is None else h_tilt), 2.0, p.max_tilt_deg)
        tilt_max = np.radians(np.where(hold, np.maximum(tilt_max, 10.0), tilt_max))
        hz = np.maximum(az, 1e-3)
        if p.lateral_inversion and sim.world.body is not None and sim.world.body.has_atmosphere:
            if p.lateral_observer_tau:
                # Measured lateral acceleration over the last step against the model's
                # at the attitude held then; restarts after a gap (a new episode, a
                # coast without the burn).
                dt = t_now - self._obs_t
                xb = np.einsum("nij,nj->ni", Menu, quat_rotate(sim.q, np.tile([1.0, 0.0, 0.0], (N, 1))))     # body axis, ENU
                # (Only near upright: the model does not describe a flip out of a belly-flop.)
                fresh = (dt > 0.0) & (dt < 0.5) & (xb[:, 2] > np.cos(np.radians(30.0)))
                a_meas = (ve[:, :2] - self._obs_v) / np.maximum(dt, 1e-9)[:, None]
                k = np.clip(dt / p.lateral_observer_tau, 0.0, 1.0)[:, None]
                lat_dist = np.where(fresh[:, None], self.lat_dist + k * (a_meas - self._obs_pred - self.lat_dist), 0.0)
                a_lat = a_lat - lat_dist
                sh = np.linalg.norm(xb[:, :2], axis=1)
                e_now = np.where((sh > 1e-9)[:, None], xb[:, :2] / np.maximum(sh, 1e-9)[:, None], np.array([1.0, 0.0]))
                th_b = np.arctan2(sh, xb[:, 2])
                obs_pred = self.horizontal_force(th_b, e_now, az, amin, amax) / Mv[:, None]
                # The thrust along its measured line (the gimbal's), not the body axis: one
                # engine off the axis pushes ~3 deg off it (which thrust_trim_ff aims), and
                # the observer took that for a disturbance the demand then lost a second time
                # (ship_catch seed 1 in still air: 0/16, all 6-9 m off; 16/16 on the measured
                # line). Nor the line through the centre of mass: the gimbal's attitude
                # control then reads as a disturbance, fed back into the tilt (0/48).
                ft = np.einsum("nij,nj->ni", Menu, quat_rotate(sim.q, d["F_thrust"]))
                fn = np.linalg.norm(ft, axis=1)
                xt = np.where((fn > 1e-6)[:, None], ft / np.maximum(fn, 1e-9)[:, None], xb)
                th_t = np.arctan2(np.linalg.norm(xt[:, :2], axis=1), xt[:, 2])
                T_b = np.clip(Mv * np.maximum(az, 0.1) / np.cos(th_b), Mv * amin, Mv * amax)
                T_t = np.clip(Mv * np.maximum(az, 0.1) / np.cos(th_t), Mv * amin, Mv * amax)
                obs_pred = obs_pred + (T_t[:, None] * xt[:, :2] - T_b[:, None] * xb[:, :2]) / Mv[:, None]
                uu = upd_m[:, None]
                self.lat_dist = np.where(uu, lat_dist, self.lat_dist)
                self._obs_pred = np.where(uu, obs_pred, self._obs_pred)
                self._obs_v = np.where(uu, ve[:, :2], self._obs_v)
                self._obs_t = np.where(upd_m, t_now, self._obs_t)
            tilt, e = self.lateral_tilt(a_lat, az, amin, amax, tilt_max, p.lateral_inversion_k)
            return np.concatenate([np.tan(tilt)[:, None] * e * hz[:, None], hz[:, None]], 1)
        G = self.lateral_gain(ell_i, np.maximum(d["thrust"], Fz))
        Gmin = 0.25 * Fz
        G = np.where(np.abs(G) < Gmin, np.where(G >= 0, Gmin, -Gmin), G)
        tilt = np.clip(Mv * hn / G, -tilt_max, tilt_max)
        return np.concatenate([np.tan(tilt)[:, None] * ell[:, :2] * hz[:, None], hz[:, None]], 1)

    def detour_target(self, pe, ve, target) -> np.ndarray:
        """The landing burn's aim with the keep-out obstacle in the way (see
        LandingParams.keep_out_detour): the point of the detour circle nearest the
        straight line to the target, while that line passes inside the circle with the
        obstacle between the vehicle and the target; the target otherwise. (Rules for a
        vehicle already over the obstacle -- straight out to the circle, or on toward the
        target from its near half and out sideways from its far half -- did not help:
        seeds 1-9 131 and 128 of 144 against 132, the second cutting the tower's corners.)"""
        p = self.p
        if p.keep_out is None or p.keep_out_detour is None:
            return target
        c = np.array(p.keep_out[:2], dtype=float)
        x = pe[:, :2]
        seg = target[:, :2] - x
        L = np.maximum(np.linalg.norm(seg, axis=1), 1e-9)
        lam = np.einsum("ni,ni->n", c - x, seg) / L ** 2
        q = x + lam[:, None] * seg - c                  # nearest point of the line, from the centre
        dq = np.linalg.norm(q, axis=1)
        # (Dead behind the obstacle: round it on the side the vehicle is moving to.)
        perp = np.stack([-seg[:, 1], seg[:, 0]], 1) / L[:, None]
        perp *= np.where(np.einsum("ni,ni->n", perp, ve[:, :2]) < 0.0, -1.0, 1.0)[:, None]
        n = np.where((dq > 1e-3)[:, None], q / np.maximum(dq, 1e-9)[:, None], perp)
        between = (lam > 0.0) & (lam < 1.0) & (dq < p.keep_out_detour)
        if p.keep_out_clear is not None:
            u = target[:, :2] - c
            u = u / np.maximum(np.linalg.norm(u, axis=1), 1e-9)[:, None]
            between &= np.einsum("ni,ni->n", x - c, u) < p.keep_out_clear
        out = np.array(target, dtype=float, copy=True)
        out[between, :2] = (c + p.keep_out_detour * n)[between]
        return out

    def deck_motion(self):
        """Height and vertical rate of a heaving landing deck (0 without one)."""
        sim = self.sim
        pl = sim.world.site.platform if sim.world.site is not None else None
        if pl is None:
            return np.zeros(sim.N), np.zeros(sim.N)
        heave, _, _, dheave, _, _ = pl.deck(sim.t, sim.deck_phase)
        return heave, dheave

    def touchdown_height(self) -> np.ndarray:
        """CoM height above the ground when standing on the legs (or when held by
        the tower's arms, catch_height above it)."""
        sim = self.sim
        vm = sim.vm
        cm = sim.diag["cm"][:, 0]
        low = vm.legs.foot_deployed[:, 0].min() if vm.legs is not None else vm.hard[sim.cfg][..., 0].min(1)
        h = cm - low + (self.catch_h if self.catch_h is not None else self.p.catch_height)
        site = sim.world.site
        if site is not None and site.platform is not None:
            h = h + self.deck_motion()[0]            # the deck where it is now (the ship reports its motion)
        if site is not None and site.terrain is not None and not site.terrain.flat:
            pe, _, _ = sim.local_state()
            hz, _, _ = site.terrain.height(pe[:, 0], pe[:, 1], sim.tile)
            h = h + hz
        return h


class RecoveryAutopilot:
    """Booster return-to-landing autopilot (phases vectorised over the batch)."""

    FLIP, BOOSTBACK, COAST, ENTRY, AERO, LANDING, DONE = range(7)
    NAMES = ["flip", "boostback", "coast", "entry_burn", "aero", "landing_burn", "done"]

    def __init__(self, sim, params: LandingParams | None = None, start_phase: int | None = None,
                 target_enu: np.ndarray | None = None):
        self.sim = sim
        self.p = params or LandingParams()
        self.g = LandingGuidance(sim, self.p)
        N = sim.N
        self.phase = np.full(N, self.FLIP if start_phase is None else start_phase)
        self.t_phase = np.zeros(N)
        self.att = AttitudeController(k_att=1.0, k_rate=2.0, max_rate=0.2, flap_normal=self.p.flap_normal)
        self.target = np.zeros((N, 3)) if target_enu is None else np.broadcast_to(target_enu, (N, 3)).copy()
        self.iip = np.zeros((N, 3))
        self._iip_t = np.full(N, -1e9)    # per environment: its update rate follows its own phase
        self.ignited = np.zeros(N, dtype=bool)
        self.beta_est = np.zeros(N)       # ballistic coefficient estimated from measured drag
        self.q_peak = np.zeros(N)         # predicted peak dynamic pressure of the unpowered fall
        self.cda_est = np.zeros(N)        # drag area C_D A [m^2] measured on the way
        self.entry_count = np.zeros(N, dtype=int)
        self.go = np.zeros(N, dtype=int)          # go/no-go of the return: 0 open, 1 go, -1 diverted
        self.target0 = self.target.copy()
        # Lifting entry (entry_glide): bank size and side, the time of its last update, and
        # the measured lift-to-drag ratio and drag area (the defaults before the air bites).
        self.eg_alpha = np.full(N, np.radians(self.p.entry_aoa_deg))   # the angle flown
        self.eg_goal = self.eg_alpha.copy()                            # ... and its goal
        self.eg_t = np.full(N, -np.inf)
        self.eg_done = np.zeros(N, dtype=bool)       # the belly-flop reached after the entry
        self.eg_nmeas = np.zeros(N, dtype=int)       # aerodynamic readings taken
        self.eg_a0 = np.full(N, np.nan)              # the angle of attack when the transition began
        self.eg_lod = np.full(N, 0.57)
        self.eg_cds = np.full(N, 450.0)
        self.eg_phi = np.full(N, np.nan)             # the bank flown (signed, rate-limited)
        self.eg_sb = np.full(N, np.nan)              # the bank's sine the predicted side miss asks for
        ka, kr, mr = self.p.land_gains
        self.att_land = AttitudeController(k_att=ka, k_rate=kr, max_rate=mr,
                                           single_engine_roll=self.p.single_engine_roll, rates_from=self.att,
                                           flap_normal=self.p.flap_normal)
        self.att_flip = None
        self.att_entry = None
        self.att_glide = None
        if self.p.entry_glide:
            ka, kr, mr = self.p.entry_gains
            kw = dict(k_att=ka, k_rate=kr, max_rate=mr, rates_from=self.att, roll_gains=tuple(self.p.entry_roll_gains),
                      rcs_deadband=self.p.entry_rcs_deadband, fin_damping=self.p.entry_fin_damping,
                      fin_min_q=self.p.entry_fin_min_q)
            # (The hypersonic glide's loop and the transition's and belly-flop's after it.)
            self.att_entry = AttitudeController(flap_normal=self.p.flap_normal, **kw)
            self.att_glide = AttitudeController(flap_normal=self.p.entry_flap_normal or self.p.flap_normal, **kw)
        if self.p.flip_gains is not None:
            ka, kr, mr = self.p.flip_gains
            self.att_flip = AttitudeController(k_att=ka, k_rate=kr, max_rate=mr,
                                               single_engine_roll=self.p.single_engine_roll,
                                               alpha_brake=self.p.flip_brake, rates_from=self.att,
                                               flap_normal=self.p.flap_normal)

    def _goto(self, m, ph):
        if np.any(m):
            self.phase[m] = ph
            self.t_phase[m] = 0.0

    # ------------------------------------------------------- impact point
    def predict_impact(self, beta: float | np.ndarray | None = None, dt: float = 2.0) -> np.ndarray:
        """Ballistic impact point (ENU) with drag, point-mass, vectorised."""
        sim = self.sim
        w = sim.world
        r = sim.r.copy()
        v = sim.v.copy()
        N = sim.N
        if beta is None:
            A = sim.vm.aero.A_ref[sim.cfg]
            beta = np.where(self.beta_est > 0, self.beta_est, sim.diag["mass"] / (1.3 * A))
        beta = np.broadcast_to(beta, (N,))
        live = np.ones(N, dtype=bool)
        t = sim.t.copy()
        # Planned entry burn (retrograde, entry engine group) still ahead of us.
        pending = self.phase < self.AERO
        _, a_entry = self.g.thrust_bounds(self.p.entry_group)
        a_entry = a_entry * 0.9
        # The air moves with the steady wind profile (known from the day's wind
        # sounding, as for real recovery guidance); the gusts are not known.
        still = np.zeros((N, 3))
        for _ in range(int(2400 / dt)):
            h = np.linalg.norm(r, axis=1) - w.R
            live &= h > (w.site.altitude if w.site is not None else 0.0)
            if not live.any():
                break
            rho = w.body.atmosphere(h)[0]
            va = v - w.air_velocity(r, t, h, still, sim.wind_dir, sim.wind_scale)
            sp = np.linalg.norm(va, axis=1)
            a = w.body.gravity(r) - (0.5 * rho * sp / beta)[:, None] * va
            burn = pending & (h < self.p.entry_altitude) & (sp > self.p.entry_end_speed)
            pending = pending & ~((h < self.p.entry_altitude) & (sp <= self.p.entry_end_speed))
            a = a - (burn * a_entry / np.maximum(sp, 1.0))[:, None] * va
            # Smaller steps in the dense low atmosphere.
            step = np.where(h < 20e3, 0.5 * dt, dt) * live
            v = v + a * step[:, None]
            r = r + v * step[:, None]
            t = t + step
        pe, _ = w.inertial_to_enu(r, v, t)
        return pe

    def _entry_aero(self, alpha: np.ndarray):
        """Drag area and lift-to-drag ratio at angle of attack alpha [rad]: the values
        measured at the angle flown, scaled by the model's ratios between angles."""
        a = np.degrees(alpha)
        a0 = np.degrees(self.eg_alpha)
        cds = self.eg_cds * np.interp(a, ENTRY_AOA, ENTRY_CDS) / np.interp(a0, ENTRY_AOA, ENTRY_CDS)
        lod = self.eg_lod * np.interp(a, ENTRY_AOA, ENTRY_LOD) / np.interp(a0, ENTRY_AOA, ENTRY_LOD)
        return cds, lod

    def entry_predict(self, alpha: np.ndarray, dt: float = 2.0, side: bool = False):
        """Range error of the lifting entry flown on from here at angle of attack alpha (N,)
        [rad] and the bank flown now: the distance, along the line from here to the target,
        from where the point mass slows to entry_end_mach to the point entry_aim_short short
        of the target; positive: short. Every environment (rows are independent).
        side: the bank's side lift flown too, and also returned: the side miss there (> 0:
        the target to the right of the line) and the shift to the right a unit sine of bank
        would add."""
        sim, p = self.sim, self.p
        w = sim.world
        N = sim.N
        r, v, t = sim.r.copy(), sim.v.copy(), sim.t.copy()
        m = sim.diag["mass"]
        cds, lod = self._entry_aero(alpha)
        lv = lod * np.cos(np.nan_to_num(self.eg_phi))             # the vertical part of the lift
        ls = lod * np.sin(np.nan_to_num(self.eg_phi))             # ... and the side part
        sv, sx = np.zeros(N), np.zeros(N)                          # side shift of a unit sine
        live = np.ones(N, dtype=bool)
        still = np.zeros((N, 3))
        pe0, _ = w.inertial_to_enu(r, v, t)
        u_app = unit(self.target[:, :2] - pe0[:, :2] + 1e-9)
        for _ in range(int(3000 / dt)):
            h = np.linalg.norm(r, axis=1) - w.R
            rho, _, _, a_snd = w.body.atmosphere(h)
            va = v - w.air_velocity(r, t, h, still, sim.wind_dir, sim.wind_scale)
            V = np.linalg.norm(va, axis=1)
            live &= (V > p.entry_end_mach * a_snd) & (h > 3000.0)
            if not live.any():
                break
            vh = va / np.maximum(V, 1e-6)[:, None]
            up = r / np.linalg.norm(r, axis=1)[:, None]
            n = unit(up - np.einsum("ni,ni->n", up, vh)[:, None] * vh)
            Dm = 0.5 * rho * V * V * cds / m
            acc = w.body.gravity(r) - Dm[:, None] * vh + (Dm * lv)[:, None] * n
            step = np.where(V > 1500.0, dt, 0.25 * dt) * live
            if side:
                # (The side speed a unit sine builds up is slowed by the drag with the rest
                # of the speed: without that the shift came out twice a second prediction's.)
                acc = acc + (Dm * ls)[:, None] * cross(vh, n)
                sv = sv + Dm * (lod - sv / np.maximum(V, 1.0)) * step
                sx = sx + sv * step
            v = v + acc * step[:, None]
            r = r + v * step[:, None]
            t = t + step
        pe, _ = w.inertial_to_enu(r, v, t)
        e = np.einsum("ni,ni->n", self.target[:, :2] - pe[:, :2], u_app) - p.entry_aim_short
        if not side:
            return e
        d = self.target[:, :2] - pe[:, :2]
        return e, d[:, 0] * u_app[:, 1] - d[:, 1] * u_app[:, 0], sx

    def _entry_dt(self) -> np.ndarray:
        """Time since the entry step last ran, per environment (0 at the first call)."""
        t = self.sim.t
        last = getattr(self, "_eg_seen", None)
        dt = np.zeros_like(t) if last is None else np.clip(t - last, 0.0, 1.0)
        self._eg_seen = t.copy()
        return dt

    def _entry_glide(self, belly, d, up_i, d_des, roll_ref):
        """Attitude of the lifting entry (see LandingParams.entry_glide), in place."""
        sim, p = self.sim, self.p
        N = sim.N
        # (Below entry_end_mach the angle of attack goes on, at entry_trans_rate_deg and wings
        # level, to the belly-flop's 90 deg, then the belly-flop takes over: pitched there at
        # once, the ship spent its reaction-control gas in 20 s; and below Mach ~0.8 neither
        # flaps nor gas hold 50-60 deg.)
        eg = belly & ~self.eg_done
        trans = eg & (d["mach"] <= p.entry_end_mach)
        dt = self._entry_dt()
        if not eg.any():
            return
        d_belly, r_belly = d_des.copy(), roll_ref.copy()        # the belly-flop's attitude
        self.eg_a0 = np.where(trans & np.isnan(self.eg_a0), self.eg_alpha, self.eg_a0)
        va = sim.v - d["v_air"]
        V = np.linalg.norm(va, axis=1)
        vh = va / np.maximum(V, 1e-6)[:, None]
        # Measured drag area and lift-to-drag ratio at the angle flown (filtered, once the
        # air bites and only with the attitude on its command: read during an attitude
        # transient they made the predicted range swing by hundreds of km, the angle's goal
        # with it, and the transients that followed set the roll cycling until the gas ran
        # out, 2000 km from the tower).
        F = quat_rotate(sim.q, d["F_aero"])
        D = -np.einsum("ni,ni->n", F, vh)
        Lv = F + D[:, None] * vh
        xb = quat_rotate(sim.q, np.tile([1.0, 0.0, 0.0], (N, 1)))
        aoa = np.arccos(np.clip(np.einsum("ni,ni->n", xb, vh), -1.0, 1.0))
        ok = eg & ~trans & (d["q"] > p.entry_meas_q) & (D > 0.0)
        if p.entry_meas_aoa_deg is not None:
            ok &= np.abs(aoa - self.eg_alpha) < np.radians(p.entry_meas_aoa_deg)
        a = 0.05
        self.eg_cds = np.where(ok, (1 - a) * self.eg_cds + a * D / np.maximum(d["q"], 1.0), self.eg_cds)
        self.eg_lod = np.where(ok, (1 - a) * self.eg_lod + a * np.linalg.norm(Lv, axis=1) / np.maximum(D, 1.0), self.eg_lod)
        self.eg_nmeas = self.eg_nmeas + ok
        # Range: the angle of attack, a Newton step on the predicted range error every
        # entry_update seconds (a higher angle flies shorter), once the aerodynamics have
        # been measured (before, the entry interface's angle is held).
        lo, hi = np.radians(p.entry_aoa_range[0]), np.radians(p.entry_aoa_range[1])
        due = eg & ~trans & (sim.t - self.eg_t >= p.entry_update - 1e-9) & (self.eg_nmeas >= p.entry_meas_min)
        if due.any():
            da = np.radians(2.0)
            a0 = self.eg_goal
            if p.entry_bank_law == "predicted":
                e0, xp, sx = self.entry_predict(a0, side=True)
                sb = np.sin(np.nan_to_num(self.eg_phi)) + xp / np.maximum(sx, 1.0)
                self.eg_sb = np.where(due, np.clip(sb, -1.0, 1.0), self.eg_sb)
            else:
                e0 = self.entry_predict(a0)
            e1 = self.entry_predict(np.minimum(a0 + da, hi + da))
            slope = (e1 - e0) / da
            step = np.where(slope > 1e-3, -e0 / np.maximum(slope, 1e-3), -np.sign(e0) * da)
            step = np.clip(step, -np.radians(p.entry_step_deg), np.radians(p.entry_step_deg))
            self.eg_goal = np.where(due, np.clip(a0 + step, lo, hi), self.eg_goal)
            self.eg_t = np.where(due, sim.t, self.eg_t)
            self.eg_err = np.where(due, e0, getattr(self, "eg_err", np.zeros(N)))
        self.eg_goal = np.where(trans, np.radians(90.0), self.eg_goal)
        da_max = np.radians(np.where(trans, p.entry_trans_rate_deg, p.entry_aoa_rate_deg)) * dt
        self.eg_alpha = np.where(eg, self.eg_alpha + np.clip(self.eg_goal - self.eg_alpha, -da_max, da_max), self.eg_alpha)
        # Crossrange: the bank whose lift's side part, 2 x / t_go^2, takes out the side miss
        # x of the straight track (t_go: range over ground speed), at most entry_bank_max_deg
        # (positive: lift to the right). (In proportion to the heading error instead, the
        # bank sat at its limit for the last few hundred km: the error grows as the range
        # shrinks.)
        pe, ve, _ = sim.local_state()
        to_t = self.target[:, :2] - pe[:, :2]
        rng = np.linalg.norm(to_t, axis=1)
        vg = np.linalg.norm(ve[:, :2], axis=1)
        z = ve[:, 0] * to_t[:, 1] - ve[:, 1] * to_t[:, 0]
        x_miss = -z / np.maximum(vg, 1e-6)                       # > 0: the target to the right
        t_go = np.maximum(rng / np.maximum(vg, 1.0), 30.0)
        a_lift = np.linalg.norm(Lv, axis=1) / sim.diag["mass"]
        sb = np.clip(2.0 * x_miss / t_go ** 2 / np.maximum(a_lift, 0.1), -1.0, 1.0)
        if p.entry_bank_law == "predicted":
            sb = np.where(np.isnan(self.eg_sb), sb, self.eg_sb)
        goal = np.clip(np.arcsin(sb), -np.radians(p.entry_bank_max_deg), np.radians(p.entry_bank_max_deg))
        goal = np.where(trans, 0.0, goal)
        phi = np.where(np.isnan(self.eg_phi), 0.0, self.eg_phi)
        dmax = np.radians(p.entry_bank_rate_deg) * dt
        self.eg_phi = np.where(eg, phi + np.clip(goal - phi, -dmax, dmax), self.eg_phi)
        phi = np.nan_to_num(self.eg_phi)
        up_v = unit(up_i - np.einsum("ni,ni->n", up_i, vh)[:, None] * vh)
        n = np.cos(phi)[:, None] * up_v + np.sin(phi)[:, None] * cross(vh, up_v)
        al = self.eg_alpha
        d_e = np.cos(al)[:, None] * vh + np.sin(al)[:, None] * n
        # Through the transition the attitude blends into the belly-flop's (nose level
        # toward the target, body +y up) as the angle comes up to 90 deg, so that the
        # belly-flop takes over where the transition left off (switched at once, the
        # attitude jumped and the reaction control emptied).
        a0 = np.nan_to_num(self.eg_a0, nan=np.radians(60.0))
        wb = np.where(trans, np.clip((al - a0) / np.maximum(np.radians(90.0) - a0, 1e-3), 0.0, 1.0), 0.0)[:, None]
        d_des[eg] = unit((1.0 - wb) * d_e + wb * d_belly)[eg]
        roll_ref[eg] = unit((1.0 - wb) * n + wb * r_belly)[eg]
        self.eg_done |= trans & (self.eg_alpha >= np.radians(89.5))

    def predict_peak_q(self, horizon: float = 240.0, dt: float = 1.0) -> np.ndarray:
        """Peak dynamic pressure of an unpowered fall from the current state (point
        mass with drag). A booster lofted high on a return-to-launch-site profile
        speeds up again after a short entry burn; this tells the entry burn when
        it has done enough."""
        sim = self.sim
        w = sim.world
        r = sim.r.copy()
        v = sim.v.copy()
        N = sim.N
        A = sim.vm.aero.A_ref[sim.cfg]
        # Drag area as measured (the mass keeps changing during the burn); before
        # drag can be measured, a tail-first booster has C_D A ~ 1.8 A_ref.
        beta = sim.diag["mass"] / np.where(self.cda_est > 0, self.cda_est, 1.8 * A)
        live = np.ones(N, dtype=bool)
        qmax = np.zeros(N)
        ground = w.site.altitude if w.site is not None else 0.0
        still = np.zeros((N, 3))
        for _ in range(int(horizon / dt)):
            h = np.linalg.norm(r, axis=1) - w.R
            live &= h > ground
            if not live.any():
                break
            rho = w.body.atmosphere(h)[0]
            va = v - w.air_velocity(r, sim.t, h, still, sim.wind_dir, sim.wind_scale)
            sp = np.linalg.norm(va, axis=1)
            q = 0.5 * rho * sp * sp
            qmax = np.where(live, np.maximum(qmax, q), qmax)
            a = w.body.gravity(r) - (0.5 * rho * sp / beta)[:, None] * va
            step = np.where(h < 20e3, 0.5 * dt, dt) * live
            v = v + a * step[:, None]
            r = r + v * step[:, None]
        return qmax

    def landing_propellant(self, dt: float = 0.5) -> np.ndarray:
        """Propellant the landing burn will need [kg], predicted from here: the
        unpowered fall (point mass, the drag area measured on the way, steady wind)
        until the ignition rule would light the engines, the main burn's speed change
        with its gravity loss (planning ignition_margin of full thrust, drag left out:
        the plume shields the base), then the terminal group's descent from the
        hand-over gate and the hold above the target, on the rocket equation."""
        sim, p = self.sim, self.p
        w, d = sim.world, sim.diag
        N = sim.N
        M = d["mass"]
        A = sim.vm.aero.A_ref[sim.cfg]
        beta = M / np.where(self.cda_est > 0, self.cda_est, 1.8 * A)
        gz = -self.g.gravity_enu()[:, 2]
        _, amax = self.g.thrust_bounds(p.landing_group)
        a_plan = np.maximum(p.ignition_margin * amax, gz + 1.0)
        two = p.terminal_group is not None
        vg = p.terminal_switch_speed if two else p.touchdown_speed
        h_gate = p.terminal_switch_height if two else 0.0
        r, v = sim.r.copy(), sim.v.copy()
        h_td = self.g.touchdown_height()
        ground = (w.site.altitude if w.site is not None else 0.0) + h_td
        v_ign = np.zeros(N)
        live = np.ones(N, dtype=bool)
        still = np.zeros((N, 3))
        for _ in range(int(600 / dt)):
            h = np.linalg.norm(r, axis=1) - w.R
            va = v - w.air_velocity(r, sim.t, h, still, sim.wind_dir, sim.wind_scale)
            sp = np.linalg.norm(va, axis=1)
            vz = -np.einsum("ni,ni->n", v, unit(r))
            lit = live & (vz > 0) & (h - ground <= np.maximum(vz * vz - vg * vg, 0.0) / (2.0 * (a_plan - gz)) + h_gate)
            v_ign = np.where(lit, sp, v_ign)
            live &= ~lit
            if not live.any():
                break
            rho = w.body.atmosphere(h)[0]
            a = w.body.gravity(r) - (0.5 * rho * sp / beta)[:, None] * va
            v = v + a * dt * live[:, None]
            r = r + v * dt * live[:, None]
        dv_main = np.maximum(v_ign - vg, 0.0) * a_plan / (a_plan - gz)
        t_after = (2.0 * h_gate / (vg + p.touchdown_speed) if two else 0.0) + p.terminal_height / 1.5 + 5.0
        dv = dv_main + vg + gz * t_after
        e = sim.vm.engines
        ve = float(np.mean(e.isp_vac[e.groups[:, p.landing_group]])) * 9.80665
        return M * (1.0 - np.exp(-dv / ve))

    def _go_no_go(self):
        """Decide once per return whether to go for the target or divert (see LandingParams)."""
        sim, p = self.sim, self.p
        N = sim.N
        falling = np.einsum("ni,ni->n", sim.v, sim.r) < 0.0
        open_ = (self.go == 0) & np.isin(self.phase, [self.COAST, self.ENTRY, self.AERO]) \
            & (sim.diag["altitude"] < p.abort_altitude) & falling
        if not open_.any():
            return
        miss = np.linalg.norm((self.target0 - self.iip)[:, :2], axis=1)
        prop = sim.prop[np.arange(N), sim.vm.bottom[sim.cfg]]
        divert = np.zeros(N, dtype=bool)
        need = np.full(N, np.nan)
        if p.abort_iip_error is not None:
            divert |= open_ & (miss > p.abort_iip_error)
        if p.abort_prop_margin is not None:
            need = self.landing_propellant()
            margin = np.full(N, p.abort_prop_margin)
            if p.abort_prop_margin_out is not None:
                grp = sim.vm.engines.groups[:, p.landing_group]
                out = ((sim.t[:, None] >= sim.fail_t) & grp[None, :]).any(1)
                margin = np.where(out, p.abort_prop_margin_out, margin)
            divert |= open_ & (prop < margin * need)
        if p.abort_wind is not None:
            divert |= open_ & (sim.world.wind.surface_speed * sim.wind_scale > p.abort_wind)
        self.go = np.where(open_, np.where(divert, -1, 1), self.go)
        if divert.any():
            dt_ = np.tile(np.asarray(p.divert_target[:2], dtype=float), (N, 1))
            if p.divert_downwind:
                R = np.linalg.norm(dt_[0])
                u0 = dt_[0] / max(R, 1e-9)
                en = sim.world.wind.steady(np.full(N, 3000.0), sim.wind_dir, sim.wind_scale)
                along = en @ u0
                dw = np.where((along >= 0.0)[:, None], en, en - along[:, None] * u0)
                n = np.linalg.norm(dw, axis=1)
                dt_ = np.where((n > 0.1)[:, None], R * dw / np.maximum(n, 1e-9)[:, None], dt_)
            self.target[divert, 0] = dt_[divert, 0]
            self.target[divert, 1] = dt_[divert, 1]
            if self.g.catch_h is None:
                self.g.catch_h = np.full(N, p.catch_height)
            self.g.catch_h[divert] = 0.0
        self.go_info = {"miss": miss, "prop": prop, "need": need}

    # --------------------------------------------------------------- step
    def __call__(self) -> Command:
        sim, p = self.sim, self.p
        N = sim.N
        d = sim.diag
        cmd = Command.zeros(N)
        self.t_phase += sim.dt
        if p.thrust_measured_tau:
            # The measured-thrust filter steps every control step (its first call of a step
            # updates it): run only when some environment's guidance asked for the thrust
            # bounds, its step, and so one environment's estimate, depended on the others'.
            self.g._measured_thrust()
        pe, ve, Renu = sim.local_state()
        Menu = sim.world.enu_matrix_inertial(sim.t)                  # rows E,N,U (inertial)
        up_i = Menu[:, 2]
        v_rel_i = sim.v - d["v_air"]
        retro = -unit(v_rel_i)
        d_des = retro.copy()
        thr = np.zeros((N, 4))
        h_td = self.g.touchdown_height()
        h_rel = pe[:, 2] - h_td
        # Online ballistic coefficient from the measured drag (engines off, q > 1 kPa).
        q = d["q"]
        va_hat = unit(v_rel_i)
        F_air_i = quat_rotate(sim.q, d["F_aero"])
        drag = -np.einsum("ni,ni->n", F_air_i, va_hat)
        ok = (q > 1000.0) & (d["thrust"] <= 0) & (drag > 0)
        b_now = d["mass"] / np.maximum(drag / np.maximum(q, 1e-3), 1e-3)
        self.beta_est = np.where(ok, np.where(self.beta_est > 0, 0.9 * self.beta_est + 0.1 * b_now, b_now),
                                 self.beta_est)
        # Drag area for the entry prediction: only along the flow (a booster
        # broadside to the flow during the boostback shows half again as much).
        ub = d["airspeed_body"]
        axial = np.abs(ub[:, 0]) > np.cos(np.radians(15.0)) * np.linalg.norm(ub, axis=1)
        c_now = d["mass"] / b_now
        okc = ok & axial
        self.cda_est = np.where(okc, np.where(self.cda_est > 0, 0.9 * self.cda_est + 0.1 * c_now, c_now),
                                self.cda_est)
        # (Per environment: an update rate, or a peak-q prediction, set by whether any
        # environment of the batch was burning or falling made one environment's guidance
        # depend on the others'.)
        burning_phase = np.isin(self.phase, [self.BOOSTBACK, self.ENTRY])
        self._clock = getattr(self, "_clock", 0.0) + sim.dt
        due = (self._clock - self._iip_t >= np.where(burning_phase, 0.2, 1.0) - 1e-9) | (self._iip_t < -1e8)
        if due.any():
            dt_iip = self._clock - self._iip_t
            first = self._iip_t < -1e8
            self.iip_prev = np.where(due[:, None], self.iip, getattr(self, "iip_prev", self.iip))
            self.iip = np.where(due[:, None], self.predict_impact(), self.iip)
            falling = due & (np.isin(self.phase, [self.COAST, self.ENTRY, self.AERO]) & (d["altitude"] < p.entry_altitude + 5e3)
                             & (d["altitude"] > p.entry_floor))
            if falling.any():
                self.q_peak = np.where(falling, self.predict_peak_q(), self.q_peak)
            rate = (self.iip - self.iip_prev) / np.maximum(dt_iip, 1e-3)[:, None]
            self._iip_rate = np.where((due & ~first)[:, None], rate,
                                      np.where(first[:, None], 0.0, getattr(self, "_iip_rate", np.zeros((N, 3)))))
            self._iip_t = np.where(due, self._clock, self._iip_t)
        if p.divert_target is not None:
            self._go_no_go()
        err = self.target - self.iip
        err[:, 2] = 0.0
        ph = self.phase

        xb = quat_rotate(sim.q, np.tile([1.0, 0, 0], (N, 1)))
        corr = np.einsum("ni,nij->nj", unit(err), Menu)                  # horizontal, toward the target
        err_n = np.linalg.norm(err, axis=1)
        m = ph == self.FLIP
        if m.any():
            need_bb = p.boostback & (err_n > p.boostback_tolerance)
            aim = np.where(need_bb[:, None], corr, retro)
            d_des[m] = aim[m]
            if p.flip_group is not None:
                thr[m, p.flip_group] = 0.01           # (raised to the engines' minimum)
            ang = np.arccos(np.clip(np.einsum("ni,ni->n", xb, aim), -1, 1))
            ok = m & (ang < np.radians(12.0))
            self._goto(ok & need_bb, self.BOOSTBACK)
            self._goto(ok & ~need_bb, self.COAST)
        m = ph == self.BOOSTBACK
        if m.any():
            # Burn along the error direction frozen at the start of the burn; stop on
            # the projection (the impact point moves ~10-20 km/s at full thrust).
            new = m & (self.t_phase <= sim.dt + 1e-9)
            self.bb_dir = getattr(self, "bb_dir", np.zeros((N, 3)))
            self.bb_dir[new] = np.concatenate([unit(err[:, :2]), np.zeros((N, 1))], 1)[new]
            self.bb_trim = getattr(self, "bb_trim", np.zeros(N, dtype=bool))
            self.bb_trim &= m & ~new
            # (The trim on the smaller group steers on the error as it is now: the
            # cross-track part left by the main burn closes too.)
            err_dir = np.concatenate([unit(err[:, :2]), np.zeros((N, 1))], 1)
            bdir = np.where(self.bb_trim[:, None], err_dir, self.bb_dir)
            dir_i = np.einsum("ni,nij->nj", bdir, Menu)
            d_des[m] = dir_i[m]
            ang = np.arccos(np.clip(np.einsum("ni,ni->n", xb, dir_i), -1, 1))
            # Light once aligned; afterwards stay lit (minimum throttle while the
            # attitude is off) — every relight costs one of the few ignitions.
            self.burning = getattr(self, "burning", np.zeros(N, dtype=bool))
            self.burning = m & (self.burning | (ang < np.radians(12)))
            e_par = np.where(self.bb_trim, err_n, np.einsum("ni,ni->n", err, self.bb_dir))
            rate = -np.einsum("ni,ni->n", getattr(self, "_iip_rate", np.zeros((N, 3))), bdir)
            t_null = e_par / np.maximum(rate, 1.0)
            th = np.where(ang < np.radians(45), np.clip(t_null / 4.0, 0.0, 1.0), 0.0)
            if p.boostback_trim_group is None:
                thr[self.burning, p.boostback_group] = np.maximum(th, 0.02)[self.burning]
            else:
                start = m & ~self.bb_trim & self.burning & (e_par < p.boostback_trim_distance)
                self.bb_trim = m & (self.bb_trim | start)
                self.bb_err_min = getattr(self, "bb_err_min", np.full(N, np.inf))
                self.bb_t_trim = getattr(self, "bb_t_trim", np.zeros(N))
                self.bb_err_min = np.where(start, np.inf, np.minimum(self.bb_err_min, err_n))
                self.bb_t_trim = np.where(start, 0.0, self.bb_t_trim + sim.dt)
                main = self.burning & ~self.bb_trim
                thr[main, p.boostback_group] = np.maximum(th, 0.02)[main]
                trim = self.burning & self.bb_trim
                thr[trim, p.boostback_trim_group] = np.maximum(th, 0.02)[trim]
            out = m & ((e_par < 0.3 * p.boostback_tolerance) | (self.t_phase > 150.0)
                       | ((ve[:, 2] < 0) & (d["altitude"] < p.entry_altitude + 10e3)))
            if p.boostback_trim_group is not None:
                # The trim is over once the error grows again (passed the target: more
                # burning only moves the impact point away) or after 30 s.
                out |= m & self.bb_trim & ((err_n > self.bb_err_min + 200.0) | (self.bb_t_trim > 30.0))
            self.burning &= ~out
            self._goto(out, self.COAST)
        m = ph == self.COAST
        if m.any():
            speed = np.linalg.norm(v_rel_i, axis=1)
            hot = (speed > p.entry_end_speed + 50) | (self.q_peak > p.entry_q_max)
            go = m & (d["altitude"] < p.entry_altitude) & hot
            self.entry_count += go
            self._goto(go, self.ENTRY)
            self._goto(m & (d["altitude"] < p.entry_altitude) & ~hot, self.AERO)
        # A second entry burn lower down when the fall would still overload the airframe.
        m = (ph == self.AERO) & (self.t_phase > 2.0) & (self.entry_count < p.entry_burns)
        if m.any():
            speed = np.linalg.norm(v_rel_i, axis=1)
            again = m & (self.q_peak > p.entry_q_max) & (speed > p.entry_min_speed + 100.0) & (d["altitude"] > p.entry_floor)
            self.entry_count += again
            self._goto(again, self.ENTRY)
        m = ph == self.ENTRY
        if m.any():
            thr[m, p.entry_group] = 1.0
            # Thrust dominates: tilt the thrust toward the target to move the impact point.
            tl = np.minimum(err_n / 4000.0, 1.0) * np.radians(15.0)
            d_des[m] = unit(retro + np.tan(tl)[:, None] * corr)[m]
            speed = np.linalg.norm(v_rel_i, axis=1)
            done = (speed < p.entry_end_speed) & (self.q_peak < 0.85 * p.entry_q_max)
            self._goto(m & (done | (speed < p.entry_min_speed)), self.AERO)
        # Aerodynamic steering on the impact point (coast, entry, aero).
        steer = np.isin(ph, [self.COAST, self.AERO]) & (d["q"] > 2000.0)
        if steer.any():
            # Lean the top away from the target so crossflow lift pushes toward it.
            mag = np.minimum(np.linalg.norm(err, axis=1) * p.aero_gain, np.radians(p.aero_alpha_max_deg))
            dirh = np.einsum("ni,nij->nj", unit(err), Menu)
            tilt = -dirh - np.einsum("ni,ni->n", -dirh, retro)[:, None] * retro
            d_des[steer] = unit(retro + np.tan(mag)[:, None] * unit(tilt))[steer]
        roll_ref = None
        pre_flip = np.zeros(N, dtype=bool)
        if p.belly_flop:
            belly = np.isin(ph, [self.COAST, self.AERO, self.ENTRY])
            # Heading: the approach direction, toward the target from where the belly-flop
            # began (east/north); the glide aims belly_flip_offset short of the target on it.
            self.belly_dir = getattr(self, "belly_dir", np.zeros((N, 2)))
            to_t = self.target[:, :2] - pe[:, :2]
            new = belly & (np.linalg.norm(self.belly_dir, axis=1) < 0.5)
            if p.belly_track is not None:
                new |= belly & (np.linalg.norm(to_t, axis=1) > p.belly_track)
            self.belly_dir[new] = (to_t / np.maximum(np.linalg.norm(to_t, axis=1, keepdims=True), 1e-6))[new]
            hd = np.where((np.linalg.norm(self.belly_dir, axis=1) > 0.5)[:, None], self.belly_dir, np.array([1.0, 0.0]))
            along = np.einsum("ni,ni->n", to_t, hd) - p.belly_flip_offset
            # Time left to fall to the landing burn (~1 km up), at the current descent rate.
            t_fall = np.maximum(h_rel - 1000.0, 100.0) / np.maximum(-ve[:, 2], 10.0)
            v_stop = np.sqrt(np.where(along > 0.0, p.belly_arrive_speed ** 2, 0.0) + 2.0 * p.belly_decel * np.abs(along))
            v_des = np.sign(along) * np.minimum(np.minimum(np.abs(along) / t_fall, p.belly_speed_max), v_stop)
            v_al = np.einsum("ni,ni->n", ve[:, :2], hd)
            th = np.clip((v_des - v_al) * p.belly_gain, -np.radians(p.belly_pitch_max_deg),
                         np.radians(p.belly_pitch_max_deg))
            if p.belly_tail_first:
                nose = np.concatenate([-np.cos(th)[:, None] * hd, np.sin(th)[:, None]], 1)   # ENU, tail first, nose up by th
            else:
                nose = np.concatenate([np.cos(th)[:, None] * hd, -np.sin(th)[:, None]], 1)   # ENU, nose down by th
            d_des[belly] = np.einsum("ni,nij->nj", nose, Menu)[belly]
            roll_ref = up_i.copy()
            if p.entry_glide:
                self._entry_glide(belly, d, up_i, d_des, roll_ref)
            # (Far from the site its tangent plane is no height: a ship thousands of km out
            # in the lifting entry is "below" it. No flip and no landing burn until the
            # belly-flop, a few km from the target, where the two agree within metres.)
            eg_on = belly & ~self.eg_done if p.entry_glide else np.zeros(N, dtype=bool)
            # (The entry's attitude loop flies the belly-flop after it as well.)
            self._eg_on = belly if p.entry_glide else eg_on
            if p.flip_altitude is not None:
                h_flip = np.maximum(p.flip_altitude, p.flip_floor + np.maximum(-ve[:, 2], 0.0) * p.flip_lead)
                pre_flip = belly & (h_rel < h_flip) & ~eg_on
                d_des[pre_flip] = up_i[pre_flip]
                g_flip = p.landing_flip_group if p.landing_flip_group is not None else p.landing_group
                thr[pre_flip, g_flip] = 0.01           # (raised to the engines' minimum)
                if p.flip_throttle_deg > 0.0:
                    # A flip that stalls within flip_throttle_deg of upright (closing at less
                    # than 2 deg/s) runs the flip engine at full thrust for gimbal torque until
                    # within half flip_upright_deg: falling at 80 m/s, one engine at minimum
                    # thrust stalled 17 deg short with its gimbal at the stop, the ship never
                    # counted as flipped and the flow laid it flat. (Full thrust through every
                    # flip's last 25 deg threw the others sideways: seeds 1-7, 98/112 vs 105.)
                    c_up = np.einsum("ni,ni->n", quat_rotate(sim.q, np.tile([1.0, 0, 0], (N, 1))), up_i)
                    ang = np.degrees(np.arccos(np.clip(c_up, -1.0, 1.0)))
                    dt = sim.t - getattr(self, "_flip_t", sim.t)
                    rate = np.where((dt > 0.0) & (dt < 1.0), (getattr(self, "_flip_ang", ang) - ang)
                                    / np.maximum(dt, 1e-6), np.inf)          # [deg/s] toward upright
                    stall = pre_flip & (ang < p.flip_throttle_deg) & (rate < 2.0)
                    self.flip_boost = (pre_flip & (getattr(self, "flip_boost", np.zeros(N, dtype=bool)) | stall)
                                       & (ang > 0.5 * p.flip_upright_deg))
                    self._flip_ang, self._flip_t = ang, sim.t.copy()
                    thr[self.flip_boost, g_flip] = 1.0
                if p.flip_ends_in_burn:
                    c_up = np.einsum("ni,ni->n", quat_rotate(sim.q, np.tile([1.0, 0, 0], (N, 1))), up_i)
                    upright = pre_flip & (c_up >= np.cos(np.radians(p.flip_upright_deg)))
                    self._goto(upright, self.LANDING)
                    self.ignited |= upright
        # Landing-burn ignition: stopping distance on the vertical channel with
        # the thrust left over after the lateral correction the burn must make.
        cand = np.isin(ph, [self.COAST, self.AERO, self.ENTRY]) & (h_rel < 15000.0) & (ve[:, 2] < 0)
        if p.belly_flop and p.entry_glide:
            cand &= ~eg_on
        if cand.any():
            amin, amax = self.g.thrust_bounds(p.landing_group)
            gz = -self.g.gravity_enu()[:, 2]
            vz = -ve[:, 2]
            a_plan = p.ignition_margin * amax
            # Time left for the lateral correction: the burn's, but never less than the fall
            # itself (slow after a cut-off low down, v / a would make it ~0 and the lateral
            # demand, ~ 1 / t^2, would leave no thrust for braking: an early relight).
            tb = vz / np.maximum(a_plan - gz, 0.5)
            if p.fall_aware:
                tb = np.maximum(np.maximum(tb, np.sqrt(2.0 * np.maximum(h_rel, 0.0) / np.maximum(gz, 0.1))), 0.5)
            # Lateral correction still needed = where the vehicle would land ballistically.
            lat_err = self.target[:, :2] - self.iip[:, :2]
            a_lat = np.linalg.norm(6.0 * lat_err / tb[:, None] ** 2, axis=1)
            a_vert = np.sqrt(np.maximum(a_plan ** 2 - a_lat ** 2, (0.5 * a_plan) ** 2))
            # A heavy booster still falling fast low down is braked hard by the air;
            # counting part of that drag delays the ignition (shorter burn, less gravity loss).
            # (Only part: once lit, the retro-plume shields the base and the drag drops to
            # 10-20 % -- a rule built on that burn drag alone ignites far too early here,
            # where coasting through the dense air brakes harder than the burn does.)
            a_drag = np.where(self.beta_est > 0, d["q"] / np.maximum(self.beta_est, 1.0), 0.0)
            dec = np.maximum(a_vert - gz + p.ignition_drag * a_drag, 0.5)
            # While the engine starts it keeps falling, gaining what gravity gives beyond
            # the drag (nothing for a fast booster near its terminal speed; all of g after
            # a cut-off low down, where the old v t_s let a relight start ~5 m and
            # ~10 m/s late); a speed the drag would take off is not counted.
            ts = p.spool_time

            def stop_height(vz_, a_drag_):
                dec_ = np.maximum(a_vert - gz + p.ignition_drag * a_drag_, 0.5)
                a_free = np.maximum(gz - a_drag_, 0.0) if p.fall_aware else 0.0
                v_s = vz_ + a_free * ts
                if p.terminal_group is not None and p.gate_aware:
                    # A burn that hands over to a terminal group brakes to the hand-over gate.
                    vg = p.terminal_switch_speed
                    return (np.maximum(v_s * v_s - vg * vg, 0.0) / (2.0 * dec_) + vz_ * ts + 0.5 * a_free * ts * ts
                            + p.terminal_switch_height)
                return v_s * v_s / (2.0 * dec_) + vz_ * ts + 0.5 * a_free * ts * ts

            h_stop = stop_height(vz, a_drag)
            go = cand & (h_rel <= h_stop)
            if p.ignition_coast and go.any():
                # (Only when some environment would light now: the look-ahead can only hold an ignition back.)
                # Up to ten seconds more of coasting, second by second: gravity less the vertical part of the
                # full drag, which grows with the air's density on the way down (one second alone missed it: at
                # SAOCOM 1A's 610 m/s at 15 km, coasting and a burn planned on 90 % of the thrust braked alike
                # for that second, the rule lit there and ran dry; ten seconds on, the denser air brakes more).
                short_now = h_stop - h_rel
                spd = np.maximum(np.linalg.norm(ve, axis=1), 1.0)
                vh2 = np.maximum(spd * spd - vz * vz, 0.0)
                beta = np.maximum(self.beta_est, 1.0)
                vz_k, h_k, wait = vz.copy(), h_rel.copy(), np.zeros(N, dtype=bool)
                for _ in range(10):
                    spd_k = np.sqrt(vh2 + vz_k * vz_k)
                    rho_k = sim.world.body.atmosphere(np.maximum(h_k + h_td, 0.0))[0]
                    a_dr = np.where(self.beta_est > 0, 0.5 * rho_k * spd_k * spd_k / beta, 0.0)
                    vz_n = np.maximum(vz_k + (gz - a_dr * vz_k / np.maximum(spd_k, 1.0)), 0.0)
                    h_k = h_k - 0.5 * (vz_k + vz_n)
                    vz_k = vz_n
                    # Too late on the burn alone already, but coasting closes the shortfall: wait.
                    wait |= (stop_height(vz_k, a_dr) - h_k < short_now - 1.0) & (h_k > 0.0)
                go &= ~wait
            self._goto(go, self.LANDING)
            self.ignited |= go
        m = self.phase == self.LANDING
        if m.any():
            grp = np.full(N, p.landing_group)
            two_stage = p.terminal_group is not None
            if two_stage:
                self.switched = getattr(self, "switched", np.zeros(N, dtype=bool))
                self.switched |= m & (h_rel < p.terminal_switch_height + 3.0)
                grp = np.where(self.switched, p.terminal_group, grp)
                if p.final_group is not None:
                    eng = sim.vm.engines
                    gm = eng.groups[:, p.terminal_group]
                    at_min = ((sim.throttle[:, gm] <= eng.min_throttle[gm] + 0.02).all(1)
                              & (sim.throttle[:, gm] > 0.0).any(1))
                    self.final_sw = getattr(self, "final_sw", np.zeros(N, dtype=bool))
                    self.final_sw |= (m & self.switched & (h_rel < p.terminal_height) & (h_rel > 1.0)
                                      & at_min & (ve[:, 2] > -0.3))
                    grp = np.where(self.final_sw, p.final_group, grp)
            xb0 = quat_rotate(sim.q, np.tile([1.0, 0, 0], (N, 1)))
            cmd0 = unit(getattr(self, "last_d_des", np.broadcast_to(up_i, (N, 3))))
            # (A flip happens once: done, it stays done, or a lean the burn commands for its
            # lateral correction would toggle the engines off and on and spend the ignitions.)
            self.flip_done = getattr(self, "flip_done", np.zeros(N, dtype=bool))
            self.flip_done |= m & (np.einsum("ni,ni->n", xb0, cmd0) >= np.cos(np.radians(p.flip_upright_deg)))
            self.flipping = m & ~self.flip_done
            if p.landing_flip_group is not None:
                grp = np.where(self.flipping & ~getattr(self, "switched", np.zeros(N, dtype=bool)), p.landing_flip_group, grp)
            a_thr = np.zeros((N, 3))
            amin = np.zeros(N)
            amax = np.zeros(N)
            for gi in np.unique(grp):
                sel = grp == gi
                if two_stage and gi == p.landing_group:
                    # Main burn: aim at the hand-over gate above the ground.
                    if p.gate_aware:
                        # (After the gate, the terminal group's constant-deceleration descent.)
                        t_after = 2.0 * p.terminal_switch_height / (p.terminal_switch_speed + p.touchdown_speed)
                        a_g = self.g.terminal_command(pe, ve, self.target, h_td, h_rel - p.terminal_switch_height,
                                                      int(gi), vtd=p.terminal_switch_speed, h_tilt=h_rel,
                                                      t_extra=t_after, upd=sel & m)
                    else:
                        a_g = self.g.terminal_command(pe, ve, self.target, h_td, h_rel - p.terminal_switch_height,
                                                      int(gi), vtd=p.terminal_switch_speed, upd=sel & m)
                else:
                    a_g = self.g.terminal_command(pe, ve, self.target, h_td, h_rel, int(gi), upd=sel & m)
                lo, hi = self.g.thrust_bounds(int(gi))
                a_thr[sel], amin[sel], amax[sel] = a_g[sel], lo[sel], hi[sel]
            a_i = np.einsum("ni,nij->nj", a_thr, Menu)
            d_des[m] = unit(a_i)[m]
            if p.thrust_trim_ff:
                e = sim.vm.engines
                w_e = (sim.throttle > 0) * e.thrust_vac[None, :]                          # (N,E) lit engines
                pc = np.einsum("ne,ei->ni", w_e, e.pos) / np.maximum(w_e.sum(1), 1e-9)[:, None]
                u0 = unit(d["cm"] - pc)                                                   # zero-torque line (body)
                x_b = np.tile([1.0, 0.0, 0.0], (N, 1))
                delta = quat_rotate(sim.q, x_b - u0)
                lit_any = w_e.sum(1) > 0
                d_des[m & lit_any] = unit(d_des + delta)[m & lit_any]
            xb = quat_rotate(sim.q, np.tile([1.0, 0, 0], (N, 1)))
            # Tilt-compensated thrust: the vertical channel gets what it asked for
            # whatever the current attitude error (as on a multicopter).
            if p.tilt_compensation:
                up_dot = np.einsum("ni,ni->n", xb, up_i)
                mag = np.maximum(a_thr[:, 2], 0.0) / np.maximum(up_dot, 0.6)
            else:
                mag = np.maximum(np.einsum("ni,ni->n", a_i, xb), 0.0)
            frac = np.clip((mag - amin) / np.maximum(amax - amin, 1e-6), 0.0, 1.0)
            if p.flip_throttle_min:
                err = np.arccos(np.clip(np.einsum("ni,ni->n", xb, unit(getattr(self, "last_d_des", d_des))), -1.0, 1.0))
                frac = np.where(self.flipping & (err > np.radians(p.flip_throttle_deg)), 0.0, frac)
            for gi in np.unique(grp):
                sel = m & (grp == gi)
                emin = sim.vm.engines.min_throttle[sim.vm.engines.groups[:, int(gi)]].min()
                thr[sel, int(gi)] = (emin + (1.0 - emin) * frac)[sel]
            # Over-braking with an engine that cannot hover: shut down, fall, relight
            # later on the stopping-distance rule (if an ignition is left).
            can_hover_now = amin < 0.98 * (-self.g.gravity_enu()[:, 2])
            e = sim.vm.engines
            grp = e.groups[:, p.landing_group]
            ign_left = np.where(grp[None, :], sim.ign_left, 99).min(1)
            over = a_thr[:, 2] < 0.92 * amin
            if p.overbrake_margin is not None:
                # Braking at just above minimum thrust stops it short all the same:
                # catch it while there is still height to fall and relight. (A main burn
                # that hands over to a terminal group brakes to the hand-over gate, not to
                # a stop: the test is on the height and speed of that gate.)
                gz = -self.g.gravity_enu()[:, 2]
                vz_rel = ve[:, 2] - self.g.deck_motion()[1]
                h_gate = h_rel.copy()
                v_gate = np.zeros(N)
                if two_stage and p.gate_aware:
                    pre = ~self.switched
                    h_gate = np.where(pre, h_rel - p.terminal_switch_height, h_rel)
                    v_gate = np.where(pre, p.terminal_switch_speed, 0.0)
                h_stop = np.where(vz_rel < 0, np.maximum(vz_rel ** 2 - v_gate ** 2, 0.0)
                                  / (2.0 * np.maximum(amin - gz, 0.05)), 0.0)
                over |= (vz_rel < 0) & (h_stop < h_gate - p.overbrake_margin) & (h_gate > p.overbrake_min_height)
            # (Diagnostics of the last landing-burn step.)
            self.burn_dbg = {"a_z": a_thr[:, 2].copy(), "amin": amin.copy(), "amax": amax.copy(), "over": over.copy()}
            if two_stage and p.gate_aware:
                # The main group over-braking near the gate's speed: hand over to the
                # terminal group now (shut the other engines down). Faster than that the
                # terminal group could not stop in time: cut and relight as below.
                vz_now = -(ve[:, 2] - self.g.deck_motion()[1])
                early = m & ~self.switched & over & (vz_now < 1.5 * p.terminal_switch_speed)
                self.switched |= early
                over &= ~early
            relight = (m & ~can_hover_now & over & (h_rel > p.relight_height) & (ign_left > 0)
                       & (self.t_phase > 2.0))
            thr[relight] = 0.0
            self._goto(relight, self.AERO)
            # Touchdown: legs (or anything) touch -> engines off.
            c = d["contact"]
            touch = (c["pen"] > 0).any(1)
            # (Not by height for a tower catch: the arms end the flight. A booster that paused
            # for lateral calm just above them had its engines cut 0.3 m up and fell through.)
            catch_h = self.g.catch_h if self.g.catch_h is not None else np.full(N, p.catch_height)
            done = m & (touch | ((h_rel < 0.3) & (ve[:, 2] > -0.3) & (catch_h <= 0.0)))
            self._goto(done, self.DONE)
        done_now = self.phase == self.DONE
        cmd.deploy_legs |= np.isin(self.phase, [self.LANDING, self.DONE]) & (h_rel < p.leg_deploy_altitude)
        self.last_d_des = d_des.copy()
        gim, fins, rcs = self.att(sim, d_des, roll_ref=roll_ref)
        eg_on = getattr(self, "_eg_on", None)
        if self.att_entry is not None and eg_on is not None and eg_on.any():
            g5, f5, r5 = self.att_entry(sim, d_des, roll_ref=roll_ref)
            gim[eg_on], fins[eg_on], rcs[eg_on] = g5[eg_on], f5[eg_on], r5[eg_on]
            hyp = eg_on & ~self.eg_done & (sim.diag["mach"] > self.p.entry_end_mach)
            if hyp.any():
                g6, f6, r6 = self.att_glide(sim, d_des, roll_ref=roll_ref)
                gim[hyp], fins[hyp], rcs[hyp] = g6[hyp], f6[hyp], r6[hyp]
        if pre_flip.any() and self.att_flip is not None:
            g4, f4, r4 = self.att_flip(sim, d_des)
            gim[pre_flip], fins[pre_flip], rcs[pre_flip] = g4[pre_flip], f4[pre_flip], r4[pre_flip]
        land = self.phase == self.LANDING
        if land.any():
            g2, f2, r2 = self.att_land(sim, d_des)
            gim[land], fins[land], rcs[land] = g2[land], f2[land], r2[land]
            if self.att_flip is not None:
                flip = land & getattr(self, "flipping", np.zeros(N, dtype=bool))
                if flip.any():
                    g3, f3, r3 = self.att_flip(sim, d_des)
                    gim[flip], fins[flip], rcs[flip] = g3[flip], f3[flip], r3[flip]
        # On the ground: everything off (legs carry the vehicle).
        gim[done_now] = 0.0
        fins[done_now] = 0.0
        rcs[done_now] = 0.0
        thr[done_now] = 0.0
        cmd.throttle = thr
        cmd.gimbal, cmd.fins, cmd.rcs = gim, fins, rcs
        return cmd
