# The seven missions

Every mission is a batched, Gymnasium-style task:

```python
from rocketsim.tasks import make, evaluate
task = make("recovery", num_envs=64, seed=0, preset="landing_burn", rocket="nezha_9r")
obs, info = task.reset(seed=0)
obs, reward, terminated, truncated, info = task.step(actions)      # actions in [-1, 1]
evaluate(task, episodes=32)                    # the mission's baseline autopilot
evaluate(task, my_policy, episodes=32)         # anything with act(obs) -> actions
```

Episodes auto-reset; `info["episode"]` carries the outcome and the mission
metrics, `info["final_obs"]` the last observation (for bootstrapping on time
limits). `./rocketsim.sh run TASK --preset P --record ep.json --plot ep.png`
runs the baseline and saves a replay for the web viewer.

The physical vehicle is always the rocket of the mission's `rocket` (and
`stage`) setting, so a user-built rocket flies every mission whose geometry it
supports (legs for landings, restartable engines for deployment, ...).

---

## 1 · Launch — `launch`

Pad to orbit. The rocket stands on the pad held by clamps (released at 1.2 ×
weight), flies through the atmosphere (US 1976, winds and gusts optional,
max-Q) and stages.

* **Action (4)**: throttle; thrust pitch from the local vertical toward the
  launch heading; yaw out of the plane; stage separation flag. An inner attitude
  loop turns the thrust direction into gimbal/RCS commands; the fairing goes
  automatically above 110 km.
* **Observation (18)**: altitude, radial / downrange / crossrange velocity,
  perigee and apogee error, thrust axis in the local frame, body rates,
  propellant of the active stage, stage, q, mass, time, thrust.
* **Reward**: orbital-energy gain, +100 on success (+50 × propellant left),
  −50 on failure.
* **Success**: perigee and apogee within ±15 km of the target (and the
  inclination, if set) with the engines off. Failure: falling back, q above the
  structural limit (45 kPa), upper stage dry before orbit.
* **Presets**: `leo` (200 km circular), `leo_reusable` (8 % booster reserve for
  recovery), `sso` (550 km, 97.6°, from 34.6° N), `gto`, `windy`, `heavy_leo`,
  `engine_out`, `starship` (Starship flight 15, below).
* **`starship`**: the Starship-class stack `nezha_starship` from Starbase into flight 15's
  276 × 278 km, 30.5° orbit with hot staging (`scripts/flight15_timeline.py` compares it with the
  flight's public timeline).
* **Baseline**: vertical rise, pitch kick, zero-α gravity turn with max-Q and
  g-limit throttling, MECO at the propellant reserve, separation, and a
  linear-terminal ("PEG-lite") upper-stage guidance that nulls radius, radial
  rate and plane errors at cut-off; minimum-throttle finish and spool-down
  compensated energy cut-off.

## 2 · Satellite deployment — `deploy`

A restartable stage in a parking orbit carries a stack of satellites to their
slots. Decision steps are manoeuvres (deployments last hours or days).

* **Action (5)**: impulse in radial / along-track / normal (flown as a finite
  burn by the 6-DOF vehicle with closed-loop delta-v cut-off; small trims fly on
  RCS axial translation), coast time (in orbits, propagated analytically),
  release-next-satellite flag.
* **Observation (16)**: semi-major-axis, perigee and apogee errors w.r.t. the
  next slot, eccentricity, argument of latitude, phase error of the next slot
  w.r.t. the first released satellite, remaining satellites, propellant,
  ignitions, time.
* **Reward**: change of the summed slot quality (exp of squared normalised
  altitude, eccentricity and phase errors), −delta-v/100, ±50 at the end.
* **Success**: every satellite within 5 km altitude, e < 0.002 and 3° of its
  phase slot, judged after propagating all satellites to the end of the episode.
* **Presets**: `constellation` (six satellites, 60° apart at 550 km, from a
  300 km parking orbit), `dense_plane`, `multi_altitude` (400 … 900 km).
* **Baseline**: Hohmann transfer, release, then fewest-revolution phasing
  orbits above the perigee limit, re-circularisation and release, recomputed
  from the actual state after every burn.
* **`starship_starlink`**: the ship pushes its 26 satellites out of the bay's side slot one by one,
  as Starship flight 15 did. Success: every satellite out and no two objects closer than 10 m during
  the deployment and two orbits after it. `scripts/record_deploy.py` records an episode.

## 3 · Recovery — `recovery`

Land a spent booster (default: the Nezha-9R first stage) on a pad or a drone
ship. Touchdown is physical: spring-damper legs with friction on the ground or
on a heaving, rolling deck.

* **Action (5, thrust-vector mode)**: landing-engine switch and throttle
  (with hysteresis: an engine that is off lights when a > 0.25, a lit engine
  shuts down when a < −0.5; while lit, minimum throttle up to a = 0.5, then
  linear to full at a = 1 — see [learning.md](learning.md)); auxiliary
  (three-engine) throttle in the full-return presets; thrust tilt east / north
  from the reference (vertical, or retrograde in the full return); deploy legs.
  **Direct mode (11)**: throttles, gimbal, grid fins (roll/pitch/yaw), RCS,
  legs.
* **Observation (22)**: position to the target (touchdown height removed),
  velocity, body axes, body rates, propellant, legs, throttle, altitude, q,
  time, touchdown flag.
* **Reward**: potential-based shaping on distance, speed and tilt (or
  `reward.style: velocity_field`), fuel, +100 (+30 accuracy) on success, −50
  on failure.
* **Success**: at rest on its legs, tilt < 10°, inside the pad radius (on the
  deck), no structural contact, no leg overload. Failures: crash (structure
  touches), tipped (> 30°), leg overload, off target (at rest outside the pad
  or landing zone), splashdown, out of bounds, break-up (q > 80 kPa), timeout.
* **Presets**: `terminal`, `landing_burn`, `droneship`, `windy`, `asds_full`
  (from the separation state of the baseline ascent: flip, entry burn,
  grid-fin glide, landing burn onto a drone ship waiting at the ballistic
  impact point), `rtls_full` (full boostback to the launch site),
  `post_entry` (after the entry burn, 26 km up at 870 m/s, as Iridium NEXT 8 at T+360 s:
  the grid-fin coast and the landing burn, lit with `ignition_coast` on 90 % of the thrust
  and no second entry burn: 208/208 on seeds 1–13 and 206/208 on 14–26, against 62/208 with the default
  ignition rule, which lights at ~15 km at 700 m/s and runs the tank dry),
  `starship_catch` and `ship_catch` (tower catches, below).
* **Tower catch** (config `catch`; modelled on Starship flight 15). The vehicle has
  no legs: the launch tower's arms take it at hardpoints (`catch.station` on the
  stage). Success = the catch points come down through the arms' height
  (`arm_height`, ±0.5 m) within `radius` (3 m) of the catch point, descending at
  < 2 m/s, < 1 m/s sideways, < 5° tilt, rates < 0.1 rad/s. Passing below the arms
  outside that window is `off_target`; the catch points, the CoM or the base inside
  the tower column (`tower` = east, north, half width, height; widened by the body's
  radius) or any ground contact is `crash`; coming down within `divert` (east,
  north, radius) off the coast is `diverted`: the catch called off. The guidance's
  "touchdown height" becomes the height of the lowest point when the catch points
  are at the arms (`LandingParams.catch_height`).
* **`starship_catch`**: the Super-Heavy-class booster from hot staging back to the tower: flip and
  boostback, grid-fin glide, a go/no-go at 40 km (divert offshore when the predicted impact point is more
  than 2 km off, the propellant is below 1.15 times the landing burn's prediction, or the steady surface
  wind is above 9 m/s), a landing burn on 13 engines and the last part on the centre three. While the tower
  stands between the booster and the arms, the guidance aims at the point of a circle round it.
  `starship_catch_f15` is flight 15's own return with three boostback engines out.
* **`ship_catch`**: the Starship-class ship from its belly-flop through the flip into the arms;
  `ship_catch_3flip` flips on three engines in every wind; `ship_terminal` is the last 250–350 m.
  `ship_entry`, `ship_entry_f15` and `ship_entry_shallow` start at the entry interface.
* **Baseline**: a constant-deceleration vertical law, minimum-energy lateral guidance whose tilt is solved
  on the aerodynamic model, and a lateral disturbance observer that predicts the thrust along its measured
  line (`lateral_observer_tau`); PD attitude control with allocation to gimbals, fins and RCS.

## 4 · Landing on other worlds — `landing`

The recovery touchdown physics on other bodies, with procedural terrain
(craters, boulders, fractal relief, slopes) and a hazard-avoidance problem.

* **Action / observation**: as in recovery; the observation can include a
  lidar-like height patch (8 × 8 samples, 12 m spacing) around the sub-vehicle
  point; the parachute is a command in the Titan preset.
* **Presets**:
  `moon_braking` (Apollo-LM-class lander, 10 km up, 60 km uprange, 600 m/s),
  `moon_terminal` (high gate over rough highland terrain),
  `ceres` (low-gravity lander, 0.28 m/s², rubble; 300 m landing zone),
  `mars_srp` (Starship-class ship, supersonic retro-propulsion from 8 km with Mars
  winds; three engines, then one engine for the last 60 m),
  `titan` (parachute descent through 1.5 bar of nitrogen, then a powered
  touchdown with a nozzle sized for the surface pressure; 2 km landing zone),
  `venus` (Venera-13-class probe: entry at 11 km/s and −20°, the heat shield
  dropped under a parachute, the canopy released 50 km up, an hour's fall on
  an aerobraking disk through the VIRA atmosphere onto a crushable ring;
  the superrotating cloud deck drifts it hundreds of kilometres, so any intact
  upright landing within 400 km counts; near-still surface air, 0.5 m/s as
  Venera 14 heard it; 5 ms steps for the last 50 m, `dt_ground`, where the
  stiff landing ring rings at 40–100 rad/s),
  `mars_edl` (InSight-class lander from the entry interface: 125 km, 5.4 km/s,
  −12°, a 70° sphere-cone heat shield, the disk-gap-band parachute at Mach 1.8,
  heat shield and backshell dropped, twelve pulsed 302 N thrusters to
  touchdown; the unguided entry scatters along the track, so the landing zone
  is InSight's 130 km ellipse, a 65 km radius).
  An entry state far uprange (`speed`, `path_angle_deg`, `heading_deg`) is set
  on the sphere: `pos_e`/`pos_n` are great-circle distances and `alt` the
  height over the site's sphere, the angles in the local frame there.
* **Baselines**: airless bodies — gated E-guidance (braking to the high gate
  with the time-to-go searched inside the throttle range, approach to the low
  gate) with lidar hazard detection and re-targeting to the safest reachable
  cell, then hover-capable terminal descent (hover until the lateral motion has
  died out — essential in low gravity; on Ceres the approach may tilt 60°,
  since 45° buys only 0.3 m/s² sideways, and the lander's 100 N RCS keeps it
  upright when the engine, hovering at 0.28 m/s², gives almost no gimbal
  torque); atmospheres — the recovery autopilot (glide, landing burn, optional
  two-stage hand-over); on Titan the lander falls to 1.5 km before opening the
  parachute (half the time drifting under the canopy) and cuts it and lights
  the engine at the same moment 40 m above the ground. Braking from far
  uprange is flown in the site's spherical frame (height over the sphere, arc
  distance; the centrifugal relief of the curved path fading in the gravity
  integrals as the lander slows). Venus: nothing to steer — parachute below
  Mach 0.9, shield dropped 5 s later, canopy released at 50 km. Mars
  (`planetary.EDLPilot`): the thrusters hold the heat shield into the wind,
  parachute below Mach 1.8, heat shield 15 s later, legs 10 s after, backshell
  let go 1.1 km above the ground (radar altitude, over the sphere), then the
  airless-body autopilot from its approach phase onto a spot 15 s ahead along
  the drift.

## 5 · Route planning among the stars — `route`

Patched-conic mission design over real ephemerides (JPL approximate elements,
1800–2050) or another star system (TRAPPIST-1). The propellant budget is the
rocket's: stage by stage through the rocket equation.

* **Action (4)**: next body; time of flight (log scale around the Hohmann
  time); departure date in the window (or stay time at an orbited body); end the
  mission.
* **Observation (2K + 6)**: current body, visited set, time, delta-v left,
  arrival v∞, mode, legs used.
* **Costs**: departure from the parking/capture orbit, powered flyby
  (periapsis burn plus the turn achievable above the minimum flyby altitude),
  capture into a circular or elliptic orbit, landing estimate, entry-speed
  limit for an Earth return.
* **Presets**: `mars_orbit`, `mars_round_trip`, `grand_tour` (1976–78 window:
  Jupiter, Saturn, Uranus, Neptune), `outer_orbiter` (Jupiter flyby, Saturn
  orbit), `inner_tour`, `trappist`.
* **Baseline**: beam search over sequences and dates with porkchop-grid leg
  evaluation (options kept diverse in time), then Nelder-Mead refinement of the
  epochs. `verify_nbody` re-flies every leg with all planets' gravity and
  estimates the mid-course correction.

### Least-propellant route to one destination — `flyto`

`plan` scores visits before propellant and only tries the listed targets, once
each, so it can miss the cheap way to a destination or never reach it. `flyto`
has one objective, the propellant burned to reach one body, on the same
patched-conic costs and rocket budget, and it picks the gravity assists itself:
any heavy planet, repeatedly, including the start body and whole-revolution arcs.

```bash
./rocketsim.sh flyto jupiter                                   # cheapest bound orbit, next 10 years
./rocketsim.sh flyto mars --arrive land --max-years 4 --plot m.png
./rocketsim.sh flyto saturn --arrive flyby,orbit --window 2030-01-01 2040-01-01 --out s.json
./rocketsim.sh flyto trappist1b --system trappist1 --start trappist1e
python scripts/min_fuel_table.py OUT_DIR                       # every body, every way of arriving
```

* **Arrivals**: `flyby`; `orbit`, the cheapest bound orbit (periapsis at the minimum
  flyby altitude, apoapsis at half the sphere of influence); `circular`, 300 km
  circular; `land`, 300 km circular plus the body's landing delta-v.
* **Objective**: `VehicleBudget` burns its stages in a fixed order, so propellant
  is a function of the summed delta-v and minimising either is the same thing.
* **Search** (`planning/min_fuel.py`): forward search over (body, time, arrival
  v_inf) on staggered time grids, keeping the cheapest label per v_inf cell and
  dropping labels dearer than the best complete route, then differential
  evolution on the epochs of the best sequences and a wider final search on the
  front runners. A flyby's periapsis must lie inside the sphere of influence. Within
  15 m/s the route with fewer flybys wins; the routes are ranked with their
  mid-course burns counted.
* **Defaults**: 96 sequences refined per arrival and grid (`--candidates`); departure in the next 10 years; flight up to 12 years or 1.5 Hohmann
  times, at most 22; up to 5 flybys, 7 for a target far inside the start body's
  orbit. Long flights buy little past a point: the report lists the faster routes
  found, and `--max-years` caps the flight.
* **Check** (`verify_route`): two-body closure of each arc; each arc re-flown with
  all planets' gravity and retargeted at mid-course; flyby altitude and turn. The
  mid-course burns are added to the reported propellant.
* **Not in the search**: deep-space manoeuvres between bodies, low thrust,
  launch-site limits on the departure asymptote, three-body capture. It is a
  heuristic: the routes are verified, their optimality is not proved. The Moon is
  not a heliocentric destination (use the `mission` task). A route stays inside one
  star system: there is no transfer between stars.
* **Checked against** a global differential evolution on each destination's chosen
  sequence for the `orbit` arrival, which never sees the grid
  (`scripts/min_fuel_crosscheck.py`): at most 4 m/s
  better (Saturn), level on five, and far worse on the long sequences. Other
  sequences can still win: raising `--candidates` from 96 to 144 can save tens of
  m/s, and `routes.json` keeps the best verified route of several runs.

## 6 · Asteroid-belt traverse — `belt`

Cross a slab of drifting rocks inside a corridor without hitting anything.
Rocks follow free Hill (Clohessy-Wiltshire) motion — straight lines in the
main belt, Keplerian shear in a planetary ring; sizes follow a power law.

* **Action (6)**: main-engine throttle, thrust direction (3-vector, the
  attitude loop points the ship), RCS translation (body y, z).
* **Observation (17 + 11K)**: own velocity, progress, lateral offsets, body
  axes, rates, propellant, time, and K = 12 threat tokens (relative position and
  velocity, radius, time and distance of closest approach, current distance),
  optionally noisy.
* **Reward**: progress per metre, fuel, −50 on collision or leaving the
  corridor, +50 at the exit.
* **Collision**: swept test of the ship capsule against every rock sphere
  over each physics step.
* **Presets**: `main_belt` (coasting straight through hits a rock in about
  80 % of the episodes), `sparse`, `dense`, `fast_rocks`, `noisy_radar`,
  `saturn_ring`.
* **Baselines** (`baseline.kind`), all flown with the main engine for the bulk
  and RCS translation for quick sideways moves:
  * `token_mpc` (default) — every second, score a grid of 75 constant
    accelerations over a 20 s look-ahead against the straight-line tracks of
    the K threat tokens (the policy's own observation); keep the one with the
    largest clearance, preferring small accelerations, the corridor centre and
    the cruise speed.
  * `apf` — artificial potential field on the tokens (repulsion from each
    rock's closest-approach point, attraction to the cruise velocity and the
    corridor centre); purely reactive.
  * `planner` — the `token_mpc` look-ahead on the true tracks of every rock
    within reach (privileged information).
  * `coast` — engines off: a measure of how dense the field is.

## 7 · From the Earth to another world — `mission`

One episode is one continuous flight with the same vehicle and the same clock
(seconds past J2000): the 6-DOF simulation wherever an engine fires or the
ground or the air is near, and between the burns the N-body coast of
`sim.coast` (days to months; the Sun, planets and Moon as point masses on
their ephemerides plus the J2 of the nearest body). Every body's frame is set
by its IAU rotation elements, so the landing site faces the Sun as it really
does at that hour of that date (the surface renders take their lighting from
it). The batch moves through the phases together; an environment that is done
with a phase early is held (`RocketSim.hold`) until the others catch up.

* **Action / observation**: the baseline flies every phase (the phase, the
  altitude, speed, configuration, dynamic pressure, mass and mission time are
  observed); a policy can take over the flight phases through the same
  commands as the other missions.
* **`earth_moon`** (after Chang'e 3, Nezha-9R expendable + a 3.8 t lander):
  launch from Wenchang at the minute when the parking-orbit plane holds the
  Moon at arrival; 200 km parking orbit; trans-lunar injection by the upper
  stage, targeted on the N-body model in the B-plane (perilune 100 km, an
  orbit plane over Sinus Iridum) and flown with velocity-to-be-gained guidance
  onto the impulsive solution's energy, plane and apse line; two corrections;
  lunar orbit insertion (finite, held in the orbit frame, cut off on the
  energy of the circular orbit); a descent orbit to 15 km on the revolution
  over the site; powered descent from ~500 km uprange (braking in the site's
  spherical frame), approach with hazard avoidance, terminal descent.
* **`earth_mars`** (after InSight; alias `earth_to_mars`): launch on
  30 October 2026, the lowest-C3 day of the 2026 window
  (`scripts/porkchop.py`: C3 9.1 km²/s², arrival 23 August 2027 at 2.7 km/s);
  parking orbit in the plane of the departure asymptote (inclination 27°);
  trans-Mars injection (~3.63 km/s) targeted on the N-body model at the
  B-plane point of a −12° entry with Elysium Planitia in the orbit plane. Then
  the arrival time is held too: a time of periapsis picked for the entry's
  downrange angle to the site, on the pass over it with Mars' rotation (the
  pass against it is 450 m/s faster through the air). The injection is flown
  like the lunar one; the
  cruise stage and five corrections over ~300 days on the lander's thrusters
  (10 and 120 days after injection, 45, 8 and 0.9 days before entry); the
  6-DOF flight resumes 10 minutes before the entry interface with the cruise
  stage let go; then the `mars_edl` sequence (`planetary.EDLPilot`).
* **Outcomes**: success (upright, settled, inside the landing zone: 5 km on
  the Moon, InSight's ellipse on Mars), crash, tipped, leg overload, off
  target, launch failure, missed target (the coast never reaches it),
  out of propellant, timeout.
* **Recording**: `scripts/run_mission.py PRESET SEED N` prints the mission log
  (burns, corrections, arrival, the descent); `scripts/record_mission.py
  PRESET SEED OUT` writes the viewer's scene files of the launch (pad to orbit)
  and the landing (entry or powered descent to touchdown), the mission log in
  the scene.
