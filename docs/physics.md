# Physics models, assumptions and checks

RocketSim follows robotics simulator conventions: SI units, linear
velocity in the world frame, angular velocity in the body frame, and an
itemised wrench ("mechanical transparency": thrust, aerodynamic body and fin
forces, RCS, gravity and contact are reported separately in `sim.diag`). The
core is batched NumPy: every array has a leading environment axis.

## Variable-mass body with liquids

* 6-DOF variable-mass body, RK4 with actuators held over the step
  (`dt` 0.02–0.2 s per mission). Quaternion attitude (body → inertial),
  renormalised every step. The state is the centre of mass.
* Mass, centre of mass and the full 3 × 3 inertia tensor are recomputed from
  the stage aggregates, the liquid columns of every tank, RCS propellant,
  payload items and the fairing. Within an RK step the CoM and inertia of the
  step start are reused; the mass stays exact.
* The liquids do not spin with their tanks: an inviscid liquid in an
  axisymmetric tank has no roll coupling (viscous spin-up takes hours), so a
  column's own roll inertia is left out (`physics.liquid_roll`, default 0;
  off-axis tanks still carry m(y² + z²)).
* Rotational equation of a variable-mass body (Thomson; Eke & Mao 2002):

      I ω̇ + ω × I ω = τ − (dI/dt) ω − J ω,   J = Σ ṁ_e (|r_e|² 1 − r_e r_eᵀ)

  The exhaust leaving each nozzle exit r_e takes the angular momentum of the
  exit point with it (jet damping, J); dI/dt is the change of the inertia of
  the draining tanks about the moving CoM (finite difference of the mass
  model along the current flow). The net transverse damping is ṁ l_e² − |İ|.
* Gravity-gradient torque of the central body, 3μ/r⁵ (r × I r): a slender
  stage coasting in orbit librates about the local vertical at
  n √(3 (I_t − I_x)/I_t).
* Configuration changes keep the structure where it is: on separation,
  fairing jettison and payload release the state moves to the new CoM (r and
  v carried over with ω × Δ); the dropped stage leaves from its own CoM; the
  separation pushers (0.5 m/s on the upper stack) recoil on the dropped stage,
  so linear momentum is conserved.

### Propellant slosh

Every tank column without a propellant management device has its first
lateral slosh mode as a spring-mass (flat-bottom upright cylinder of radius R,
liquid depth h, ξ = 1.8412 the first root of J1'; Abramson, NASA SP-106;
Ibrahim, *Liquid Sloshing Dynamics*, 2005):

    m1 = m_L · 2 tanh(ξh/R) / ((ξ² − 1) ξh/R)
    ω1² = a_x ξ tanh(ξh/R) / R
    m1 sits h − (2R/ξ) tanh(ξh/2R) above the tank bottom

with a_x the axial specific force. A deep tank's slosh mass is a small share
of the liquid and sits 2R/ξ below the surface (the sloshing pressure acts R/ξ
below it, the equivalent pendulum is R/ξ long); a shallow layer — a booster
during its landing burn — sloshes almost entirely (m1 → 0.84 m_L). Damping
ratio `tanks.slosh_damping` (default 0.03, ring baffles).

The slosh masses are integrated with the body: linear momentum, angular
momentum about the CoM and each mass's lateral equation form one linear
system per step (first order in the displacements S_k), including the
overturning moment Σ m_k S_k × (a − g) of liquid displaced under axial
acceleration and the Coriolis terms. Simplifications: one mode per tank, the
liquid's pitch inertia is the frozen column's, the stiffness has a floor of
a_x = 0.05 m/s² (low-g surface tension and baffles), modes faster than
1.6/dt are stiffened for RK4 stability (use dt ≤ 0.05 s to study slosh), and
the displacement is bounded at half the tank radius. Tanks with a propellant
management device are diaphragm/bladder tanks: no free surface, no slosh.

### Propellant settling and engine starts

A liquid engine needs liquid at its tank outlet. When the axial specific
force turns negative (drag on a coasting stage, a forward push) the ullage gas
migrates aft through the liquid as a Taylor bubble rising at
U = 0.35 √(|a_x| D) (Davies & Taylor 1950) and reaches the outlet after
crossing the shortest liquid column h of the stage; a positive a_x sends it
back. The state φ = travelled distance / h (0 settled, 1 gas at the outlet):

* a start needs φ < 0.5; the start sequence fires the RCS aft-to-fore
  (ullage) until it is, so a restart after a coast is delayed by the settling
  time, and keeps it firing through the engines' start transient until they
  push (2026-11-15: stopped as the start began, a ship's belly-flop drag
  (a_x ≈ −0.17 m/s²) unsettled the liquid again within the 0.35 s, the starting
  engines ingested gas and each retry spent an ignition);
* a running engine whose outlet uncovers (φ = 1) ingests gas and flames out;
* after 120 s below 2·10⁻³ m/s² the liquid has wetted the walls and floats
  (φ = 1);
* stages with a propellant management device (default for hypergolic and
  hydrazine tanks, `tanks.propellant_management`) and vehicles held on the
  pad start at any time.

A full stage coasting under MECO-like drag (−0.026 m/s²) keeps its outlet
covered for tens of seconds — the gas has a whole column to cross — while a
nearly empty booster unsettles in seconds and needs its RCS before a relight.

### Flexible body: six bending modes, three torsion modes, aeroelasticity, gyros

The stack is an Euler–Bernoulli beam with the bending stiffness EI and a
torsion bar with the stiffness GJ of its stages (`stages[].bending_stiffness`;
default: half the structure mass as an aluminium skin, EI = E π R³ t,
GJ = G 2π R³ t) and the mass distribution of the moment (structure, engines,
the liquid columns, payload, fairing) on 48 stations (`sim/flex.py`).

* Bending, both lateral planes, Rayleigh–Ritz on a 15-function basis:
  - the first 14 uniform free-free shapes (cosh β cos β = 1, β = 4.730, 7.853,
    10.996, …; evaluated without the cancellation of cosh − σ sinh, 1 − σ in
    closed form), made orthogonal to rigid translation and rotation of the
    current mass distribution;
  - a load-dependent Ritz vector (Wilson, Yuan & Dickens 1982): the static
    elastic deflection of the free stack under a unit side force at its aft
    end, the gimbal, held by its own inertia (inertia relief). It is computed
    every step by summing the loads aft of each station into shear and moment,
    then curvature M/EI, then slope and deflection, with rigid motion removed.
    The free-free shapes have no shear at the ends and converge slowly on the
    response to an end force; this one vector carries it.

  The problem K v = ω² M v (K_ij = ∫EI φ_i'' φ_j'' dx, M_ij = ∫m φ_i φ_j dx,
  solved in batch by Cholesky reduction) gives upper bounds. The lowest six
  modes are integrated in time; exact for a uniform beam. Against a 48-element
  finite-element solution they lie within +0.6 to +4.2 % for the Nezha-9R and
  +0.1 to +2.3 % for the Mars ship, at full, 30 % and 5 % fill. Nezha-9R
  frequencies are 1.06 / 2.74 / 4.76 / 7.80 / 12.1 / 16.8 Hz at lift-off and
  2.3 / 5.6 / 15 / 27 / 35 / 48 Hz near burnout: draining propellant stiffens
  the stack.
* **The modes above the sixth are kept as residual modes** (modes 7–15:
  22–540 Hz at lift-off, 74–1,045 Hz near burnout). They follow their load
  quasi-statically, η = Q / (M_g ω²), with η̇ their change over the step: the
  mode-acceleration (residual-flexibility) method. They add the static
  flexibility the truncated modes carry, without resolving frequencies no time
  step can.

  A mode above the sixth is integrated in time like the first six whenever
  the step resolves it: ω dt < π/3, six or more steps per period. Sampled
  more coarsely, its oscillation would only alias into the gyros and the
  loads. With the tasks' steps (0.02–0.05 s) all of them are residual. A 1 ms
  step integrates them up to ~160 Hz (`advance(..., n_dyn)`; tested).

  The check is `scripts/modal_truncation.py`. In the finite-element model
  every mode k contributes φ_k(base) φ_k'(x)/ω_k² to the quasi-static slope
  and deflection under a lateral force at the gimbal; summed over all modes,
  that is the static flexibility with inertia relief.

  The FE modes from the seventh up carry 2.5 / 1.6 / 1.2 % of the slope at the
  rate gyro (full / 30 % / 5 % fill) and 1.4 / 0.7 / 0.7 % of the tip
  deflection. Error of the simulator's own modes against the FE total:

  | fill | six modes alone | six + residual modes |
  |---|---|---|
  | full | 0.97 % slope, 0.52 % tip | 0.05 % slope, 0.23 % tip |
  | 30 % | 0.19 % / 0.31 % | 0.00 % / 0.13 % |
  | 5 % | 0.13 % / 0.16 % | 0.02 % / 0.09 % |
  | Mars ship, full | 0.46 % / 0.10 % | 0.11 % / 0.04 % |

  Without the Ritz vector (14 uniform shapes only), the residual modes brought
  the full-fill error only from 1.6 / 1.5 % to 0.8 / 1.2 %.

  `tests/test_flex.py::test_residual_modes_restore_the_static_flexibility`
  holds it to 0.3 %. The uniform shapes at stations that recur every step
  (aerodynamic strips, engines, fins) are cached. With the bigger basis the
  step is faster than v15's: 32 vs 48 ms for 16 boosters, 258 vs 360 ms for
  256.
* Torsion: the free-free shapes cos(nπx/L), n = 1…5, made orthogonal to rigid
  roll, are a Rayleigh–Ritz basis with K_ij = ∫GJ ψ_i' ψ_j' dx and
  M_ij = ∫j ψ_i ψ_j dx (j: polar mass moment per length of the structure and
  engines; liquids do not spin with the tanks). The lowest three are
  integrated in time, exact for a uniform tube (Nezha-9R: 17, 37 and 53 Hz).
  The fourth and fifth are residual, like the bending modes above the sixth.

Each modal coordinate obeys

    M_g (η̈ + 2ζω η̇ + ω² η) = Q,   ζ = 0.01

with Q the generalised force of every lateral force on the structure
(bending: thrust with its gimbal and follower components, aerodynamic strips,
the potential lift at its centre of pressure, fins, RCS, slosh reactions,
contact) or of every roll torque (torsion: engine roll gimbal, fin and RCS
roll moments at their stations). The coordinates are advanced exactly over
each step with Q held, so stiff modes stay stable. Couplings back to the
rigid body:

* follower thrust — every engine points along the bent axis at its mount;
* aeroelasticity — each aerodynamic strip, fin and the potential centre of
  pressure see the crossflow of their elastic velocity and of their tilted
  axis (u_n += Σ η̇ φ − u_x φ' η);
* rate gyros (`flex_sensing`) — the IMU at the forward end of the active
  stage turns with the bent and twisted airframe and reads
  ω + (ψ θ̇, −Σφ' η̇_z, Σφ' η̇_y).

The gyro coupling closes the classic control–structure loop: without
filtering, the attitude loop of the returning booster drove its bending mode
at high dynamic pressure (phantom rates up to 0.2 rad/s, 22 cm tail
deflection) and the stage broke up. The attitude controller therefore filters
the gyro rates like flight software does — a second-order low-pass at half the
predicted first bending frequency (`AttitudeController.measured_rates`).

### Unsteady lift of fins and grid fins

The circulatory lift of a lifting surface lags a change of incidence
(Wagner). With R. T. Jones's approximation in semichords travelled
s = 2Vt/c, W(s) = 1 − 0.165 e^(−0.0455 s) − 0.335 e^(−0.3 s): half the lift
at once, the rest over tens of chords. Two lag states per fin integrate it
exactly with the quasi-steady coefficient held over a step (c: fin chord;
grid fins: the lattice depth, 0.3 m); the crossflow-drag part of the fin
force stays quasi-steady.

On the body, the attached (potential) lift is non-circulatory: its unsteady
part is the apparent mass below. The separated crossflow is circulatory: the
vortex pair behind each section, and with it the crossflow drag, builds up
over a few diameters of sideways travel after an impulsive start (Sarpkaya
1966; Schwabe 1935).

An effective crossflow c (body y, z) lags the actual one u_n:

    dc/dt = (u_n − c) |u_n| / (2.5 D)

The viscous crossflow strips are scaled by the share of c along u_n, so
after a reversal they start again from zero, until the vortices have
re-formed (`aero.vortex_lag_update`, `vortex_lag_factor`; switch
`unsteady_aero`). A suddenly yawed booster therefore feels its separated
crossflow force grow over ~10 m of sideways travel, not at once. In steady
flight nothing changes.

**Asymmetric forebody vortices** (switch `vortex_asymmetry`; Keener & Chapman
1974; Ericsson & Reding 1981; Lamont 1982). On a pointed nose at incidence
beyond about twice its semi-apex angle θ (the equivalent cone, atan(R/L_nose)),
the vortex pair over the forebody turns asymmetric. The result is a side force
normal to the crossflow plane, even at zero sideslip. The model:

- It acts on the nose and the next two diameters. The sectional coefficient
  is up to 0.8 on q_n d ds, of the order of the crossflow drag there.
- It builds up from 2θ to 2θ + 10° and fades between 60° and 80° (near
  broadside the shedding alternates and the mean side force vanishes).
- It disappears as the crossflow Mach number M sin α rises from 0.4 to 0.7.
- A blunt nose and tail-first flight do not develop it.
- Its sign is set by microscopic asymmetries of the nose tip. Each vehicle
  draws a random azimuth of its asymmetry (a random stream of its own), and
  the force turns over smoothly as the crossflow comes round past it, as the
  side force of a rolled wind-tunnel model does.
- It follows the vortex build-up above.

For the Nezha-9R fairing (θ = 24°) it starts at 48° incidence. At 100 m/s
and 70° it is ~150 kN against a normal force of 1.3 MN. The launch never
flies there; a vehicle that tumbles or flies nose-first at high incidence in
dense air does.

**Alternating vortex shedding near broadside** (switch `vortex_shedding`). As
the flow comes round to broadside (60–80° incidence, either end first), the
vortices leave each side in turn at the Strouhal frequency f = St u_n/D. The
side force on each section oscillates normal to the crossflow, with zero mean.
At flight Reynolds numbers (~1e7, transcritical) St ≈ 0.27 and the rms
sectional coefficient C_L' ≈ 0.12 (Schewe 1983; ESDU 96030). The shedding is
coherent over ~2 diameters, so over a body of length L the net force is the
coherent one times √(min(1, 2·2D/L)). Each vehicle carries a shedding phase
advanced at f, with the ~10 % spread in frequency of real shedding (a random
walk of the phase, from the same separate random stream). The force fades as
the crossflow turns transonic (M_n from 0.6 to 0.9) and builds up with the
vortices as above. For the Nezha-9R broadside at 50 m/s at sea level it is
±37 kN at 2.6 Hz (with the fairing diameter as D).

**Lock-in with the bending modes** (`karman_lock_in`). Within ~20 % of a bending
frequency the shedding takes the structure's frequency and is pulled toward
the phase that feeds its motion: the side force in phase with the modal
velocity, a negative damping (Blevins 1990; Williamson & Govardhan 2004). Its
lift grows with the vibration amplitude A, C_L'(1 + 3 A/D) up to A/D = 0.5.
`tests/test_psi.py` checks three things:

- capture of the frequency only inside the band;
- the gain;
- the pull toward the energy-feeding phase.

### Apparent mass and buoyancy of the body

Accelerating the vehicle also accelerates the air it displaces. For a body of
revolution the reaction is that of an apparent mass, which enters the
equations of motion with the rigid-body mass matrix (`_solve_motion`, with
slosh). For a section of radius r it is ρπr² per unit length laterally (strip
theory), so with S(x) the section area, x the station and x_cm the CoM:

    m_lat = k₂ ρ ∫S dx,   s = k₂ ρ ∫S (x − x_cm) dx,   I_a = k' ρ ∫S (x − x_cm)² dx,   m_ax = k₁ ρ ∫S dx

The lateral acceleration of a section is a_y + ω̇_z d or a_z − ω̇_y d, with
d = x − x_cm. The coefficients are Lamb's (Hydrodynamics, §373) for a prolate
spheroid of the body's fineness:

* sphere: k₁ = k₂ = 0.5, k' = 0;
* slender body: k₁ → 0, k₂, k' → 1;
* Nezha-9R (fineness 13): 0.014, 0.974, 0.922.

The undisturbed pressure gradient adds buoyancy ρV(−g) at the centre of volume
(Froude–Krylov). The steady potential lift (the Munk term) is already in the
aerodynamic model, so only the acceleration terms are added.

For the Nezha-9R the apparent mass is 950 kg at sea level (0.16 % of its
mass). It matters for a large ship in a dense atmosphere: the Mars ship
would carry 14 t in Titan's air.

Checks:
- The coefficients reproduce Lamb's table (fineness 1, 2, 5, 10) to 0.003.
- A light horizontal cylinder released in sea-level air falls at
  g (M − ρV) / (M + k₂ρV).

### Plume–surface erosion and dust

A plume eroding loose regolith follows Roberts (1963): the gas spreading over
the surface shears it, and grains go where that shear exceeds the regolith's
threshold τ_c. The jet's thrust F_n meets the ground squarely (thrust × cos of
the tilt to the surface normal) over a footprint of radius
R = r_e + h tan β, where h is the height of the base and
β ≈ 25° in vacuum, 12° in dense air. With wall shear C_f F_n / (πR²),
C_f = 0.05, the eroded mass rate is

    ṁ = max(0, C_f F_n − τ_c π R²) / v_bulk

with v_bulk the speed the eroded mass leaves at.

**Crater.** The eroded mass is spread over the footprint (depth increment
ṁ dt / (ρ_bulk πR²)). Depth is kept on 28 log-spaced radii about the
erosion-weighted impingement point, with walls slumped to the 35° angle of
repose. The contact model and the ground effect see the ground lowered by it
(`World.surface(..., crater=...)`), and the ground normal tilts with the crater
wall.

**Dust.** The fine fraction streams out as a sheet. Over the footprint its
optical depth is

    τ = κ f_fines ṁ / (2πR v_fines),   κ = 3Q / (2ρ_grain d)

In air the fines stay aloft for `settle` seconds. A lidar beam crossing the
sheet at slant optical depth τ sec θ returns from the dust (up to a few
degrees above the ground) with probability 1 − e^(−τ sec θ) (`landing`
tasks' terrain patch).

**Regolith per body** (`celestial/bodies.py`, `REGOLITH`):

| body | τ_c [Pa] | v_bulk [m/s] | ρ_bulk [kg/m³] | fines | v_fines [m/s] | κ [m²/kg] | settle [s] |
|---|---|---|---|---|---|---|---|
| Moon, Vesta | 1.0 | 30 | 1500 | 0.2 | 300 | 190 | 0 |
| Mars | 0.5 | 20 | 1400 | 0.3 | 50 | 400 | 20 |
| Ceres | 2.0 | 30 | 1300 | 0.1 | 200 | 190 | 0 |
| Titan | 0.2 | 5 | 800 | 0.05 | 5 | 100 | 60 |

Earth's pads, decks and the ocean do not erode.

**In the baseline landings** (`scripts/psi_report.py`, 8 episodes each,
physics v14 with all the soil models below: graded soil over the hard layer;:

| preset | erosion starts at | eroded mass | crater depth | pit (bearing failure) | gas eruption | peak dust τ |
|---|---|---|---|---|---|---|
| moon_terminal | 34 m | 0.9 t (max 2.3) | 1.2 cm (max 4.4) | 0 | 0.2 cm (max 1.1) | 132 (the burst at cutoff) |
| moon_braking | 33 m | 0.5 t (max 0.6) | 0.3 cm (max 0.5) | 0 | 0 | 0.16 |
| ceres | 4 m | < 0.01 t | 0 | 0 | 0 | 0.007 |
| titan | 41 m | 8.4 t | 31 cm | 8 cm | 16 cm | 647 |
| mars_srp | 784 m | 2,400 t (peak 10 t/s) | 1.0 m: the ice table | 1.0 m | 11 cm (max 13) | ~2e4 (brown-out) |

Every landing in the table succeeds (8/8).

The lunar figures match the Apollo record: crews saw dust from about
30–40 m up, an eroded mass of order a tonne, and little cratering. The large
peak τ of moon_terminal is the dust burst of the gas eruption at engine cutoff,
on the ground.

On Mars the jet scours down to the ice table at 1 m and the pit stops there.
In uniform soil (v12, no hard layer) the same landings eroded 4,300 t, dug
2.4 m pits and erupted 18 cm. With the ice table and uniform soil above it
(v13) they eroded 116 t and erupted 0.3 cm. v14 adds the graded soil and also
changes the ship's flight (six bending modes, the Kármán force while it falls
broadside), so the hover over the pad differs. Eroded mass and eruption depth
follow how long the jet charges the soil before cutoff; this comparison does
not separate the two causes.

**Deep cratering: bearing-capacity failure.** Under a large engine close to
the ground, the jet core is pushed into the soil, not only blown across it.
The core's stagnation pressure at standoff x is

    p = F_e / (π (r_e + x/12)²)

since the centreline dynamic pressure of a round turbulent jet falls as
(6d/x)². Terzaghi's ultimate bearing capacity of a circular footing of width
B at depth d is

    q_ult = 1.3 c N_c + γ d N_q + 0.3 γ B N_γ

with N_q, N_c, N_γ the Prandtl–Reissner/Vesic factors of the friction angle
and γ = ρ_bulk g. Where p exceeds q_ult, the pit under the cluster deepens (at
up to 0.5 m/s) until p(h + d) = q_ult(d): the pit lowers the jet while the
overburden strengthens the soil. The pit's walls collapse to the angle of
repose, widening it.

Soil strength per body: cohesion c, friction angle φ.

| body | c [kPa] | φ |
|---|---|---|
| Moon (Apollo soil mechanics) | 0.5 | 42° |
| Mars (InSight; layered, below) | 0.4 (5.8 in the duricrust) | 30° (35°) |
| Ceres | 1.5 | 35° |
| Titan (Huygens; layered, below) | 0.1 (1.0 under the 7 mm coating) | 25° (30°) |

In the baseline landings:

- **Mars ship:** in uniform soil its pits were 2.4 m deep (at most 2.6 m; v12),
  1.6 m before the soil-gas models; with the ice table at 1 m (v13) they stop
  there. Its legs stand outside the pits and the landings succeed.
- **Lunar lander:** never reaches the bearing capacity, as Apollo's craters
  were shallow scours.
- **Titan lander:** 7–8 cm.

**Gas in the soil: diffusion-driven flow and diffused-gas eruption.** The jet
does not only shear and press the surface. It also forces gas into the pores of
the soil (Scott & Ko 1968, Metzger et al. 2009). The model has four parts.

- **Charging.** While the pressure p on the footprint exceeds the cohesion,
  gas soaks in by Darcy flow of an ideal gas. The diffusivity is

      D = k p_mean / (φ μ)

  with k the permeability, φ the porosity and μ = 2e-5 Pa s. The gas reaches
  the depth δ = 2 √(D t), capped at 5 m, over the footprint radius. The pore
  pressure follows p while p rises.
- **Diffusion-driven flow (DDF).** Gas leaving the soil around the jet drags the
  crater rim upward and outward. The seepage gradient is i ≈ p_pore / (δ + R),
  and the stable slope falls from tan β to tan β (1 − i/γ), with a floor of
  0.2 tan β. Wider, shallower-walled pits result.
- **Diffused-gas eruption (DGE, "explosive erosion").** When the jet lets go
  (shutdown, throttle-down, lift-off), the gas left in the pores pushes up with
  the overpressure Δp = p_pore − p. Where Δp exceeds the cohesion plus the
  weight of the soil above, the charged layer erupts to the depth
  min(δ, (Δp − c)/γ). The erupted soil adds to the eroded mass and throws its
  fines up as a dust burst. The vented pores keep only what the cohesion can
  hold.
- **Otherwise the gas leaks out** over δ²/D.

| body | permeability k [m²] | porosity φ |
|---|---|---|
| Moon | 5e-12 | 0.5 |
| Mars | 1e-11 | 0.5 |
| Ceres | 1e-12 | 0.5 |
| Titan | 1e-11 | 0.4 |

In the baseline landings (`scripts/psi_report.py`, columns "gas eruption" and
"pit"):

- **Lunar lander.** Its jet barely stresses the soil. The touchdown erupts
  millimetres.
- **Titan lander.** Its slow, dense-gas jet charges the soil for tens of
  seconds, and the touchdown erupts ~16 cm.
- **Mars ship.** Its engines charge the soil above the ice table, and cutoff
  erupts ~11 cm in v14 (0.3 cm in v13, 18 cm in uniform soil in v12; see the table).

**Layered soil: the hard layer.** Below the loose regolith lies a layer the
jet can neither scour, push down nor charge with gas (`Regolith.hard_depth`):

| body | hard layer |
|---|---|
| Moon (and Vesta) | 4.5 m: the maria regolith over fractured bedrock |
| Mars | 1.0 m: ice-cemented ground at the mid-latitude sites proposed for crewed landings (SWIM ice maps); Phoenix's thrusters bared its ice table at ~5 cm at 68° N |
| Ceres | 1.0 m: its ice table (Dawn GRaND) |
| Titan | none: organic sand |

The layer acts four ways:

- Viscous erosion takes mass only from the part of the footprint not yet
  scoured down to the layer, weighting the radius bins by area.
- A bearing-capacity pit stops at the layer.
- Gas charges the soil only down to the layer.
- An eruption cannot go deeper than the layer.

`tests/test_psi.py`: the Mars ship hovering at 3 m digs more than 1.2 m in
uniform soil, and exactly 1 m with the ice table at 1 m.

**Graded soil above the hard layer** (`Regolith.grade`, `Regolith.at(z)`). The
loose soil compacts with depth. Erosion, the pits and the soil gas use the
properties at the bottom of the crater: cohesion, friction angle, bulk density
and an erosion threshold that scales with the cohesion. The pit's bearing
capacity uses the strength at its depth and the density halfway down for the
overburden.

| body | surface | depth | source |
|---|---|---|---|
| Moon (and Vesta) | 0.5 kPa, 42°, 1.50 g/cm³ above 0.1 m | 3 kPa, 52°, 1.74 g/cm³ below 0.45 m | Carrier, Olhoeft & Mendell 1991 (Lunar Sourcebook) |
| Mars | 1 kPa, 32°, 1.40 g/cm³ above 0.05 m | 4 kPa, 35°, 1.60 g/cm³ below 0.3 m | Viking soil classes (drift over crusty to blocky), Moore & Jakosky 1989 |

`tests/test_psi.py`: with the Martian grading, the Mars ship's pit at 3 m is
shallower than in uniform soil and settles where the graded bearing capacity
balances the jet.

The Moon now uses `Regolith.layers`, a piecewise-linear profile through any
number of layers, held beyond the first and last. Its values are the Lunar
Sourcebook's layer values at the layers' mid-depths:

| layer | depth | cohesion | friction | density |
|---|---|---|---|---|
| 0–15 cm | 7.5 cm | 0.52 kPa | 42° | 1.50 g/cm³ |
| 15–30 cm | 22.5 cm | 1.0 kPa | 48° | 1.66 g/cm³ |
| 30–60 cm | 45 cm | 3.1 kPa | 53.5° | 1.74 g/cm³ |

The 4.5 m bedrock lies below them.

**Mars and Titan are now layered from in-situ measurements** (v16; the
two-level `grade` above remains for other bodies and is still tested).

Mars, as measured at the InSight site by the HP3 mole's penetration
attempts, the arm's scoop and the thermal sensors (Spohn et al. 2022,
arXiv:2112.04438). Contacts are sharp. Then comes the ice table of a
mid-latitude crewed site at 1 m.

| layer | depth | cohesion | friction | density | measured |
|---|---|---|---|---|---|
| sand and dust | 0–1 cm | 0.4 kPa | 30° | 1.20 g/cm³ | scrape walls need ≥ 0.4 kPa |
| duricrust | 1–21 cm | 5.8 kPa | 35° | 1.10 g/cm³ | scoop-cut wall 5.8 kPa; penetration 0.5–1.2 MPa (4–25 kPa) |
| sand | 21–31 cm | 0.4 kPa (taken) | 30° | 1.30 g/cm³ | from the mole's thermal and penetration record |
| gravel, ~15 % rock | > 31 cm | 1 kPa (taken) | 40° | 1.60 g/cm³ | 5.3 MPa to penetrate |

The erosion threshold scales with the cohesion. The jet blows away the drift
and meets a duricrust 14 times harder to scour. InSight's own descent engines
scoured ~5 cm pits that bared the cohesive layer.

Titan, as met by Huygens (Zarnecki et al. 2005; Atkinson et al. 2010; Lorenz
et al. 2009 via Schröder, Karkoschka & Lorenz 2012). A ~7 mm fluffy coating
like light snow (0.1 kPa, 25°, 0.45 g/cm³) lies on damp, cohesive sand of
~2 mm grains. The probe's 18 g stop on ~1 m² means ~50 kPa of bearing
strength. This bearing-capacity model gives that with 1.0 kPa of cohesion at
30° and 0.9 g/cm³ (organic grains with liquid methane in the pores): 48 kPa
under a 1.1 m footprint. The old uniform 0.1 kPa gave ~14 kPa.
`tests/test_psi.py::test_martian_and_titan_layers` checks both.

**Rock fragments: the coarse lag** (v17, `Regolith.coarse`, `rho_grain`).
Regolith is not all fines. The jet moves a fragment of diameter D only where
its wall shear τ = 0.05 F_n/A exceeds Shields' threshold for rough turbulent
flow,

    τ > θ_c ρ_grain g D,   θ_c = 0.045.

The jet therefore moves fragments up to D = τ/(θ_c ρ_grain g). Of the soil it
digs out, the coarser fraction f stays behind: f/(1 − f) kg per kg carried
away. It stays as a lag of L kg/m² in each radius bin, which covers
1 − exp(−L/(⅔ ρ_grain D)) of the ground (⅔ ρ D is one closed layer of
spheres) and shields that part from erosion. Once the shear can move the
fragments, the lag is swept away. A gas eruption throws it up with its layer.
Each sieve class is split into four log-uniform sub-classes.

The Moon's coarse fraction is the mean of 14 sieved Apollo 11–17 soils
(McKay, Fruland & Heiken 1974, Table 1 of Fernandes & Wurz 2011). The
rake-like samples 15400 and 70180 (74–83 % > 10 mm) are left out. The
fragments have a specific gravity of 3.1 (Lunar Sourcebook).

| class | 1–2 mm | 2–4 mm | 4–10 mm | > 10 mm (taken as 10–40 mm, what a scoop holds) |
|---|---|---|---|---|
| mass fraction | 3.9 % | 2.8 % | 2.8 % | 2.6 % |

The other bodies have no sieve data; for them the model reports only the
largest fragment the jet moves (`rock_moved`), using 3 g/cm³.

`tests/test_psi.py::test_coarse_lag_armours_the_surface` checks the
threshold and the closed form. With one class (8 mm, 80 % of the soil) under
a shear that cannot move it, the eroded mass follows A M/r ln(1 + r q t/M),
with r = f/(1 − f) and M = ⅔ ρ D, within 3 %. The cover follows
1 − 1/(1 + r q t/M), and a jet strong enough sweeps the lag away.

In the baseline landings (`scripts/psi_report.py`) the lag does not matter. Erosion
starts at ~34 m, where the shear already moves 4 mm fragments. By ~20 m it
moves everything a scoop holds, and by touchdown fragments of 10–11 cm.

| | lag cover, at most | eroded mass | without the coarse fraction |
|---|---|---|---|
| moon_terminal | 0.02 % | 449.1 kg | 449.1 kg |
| moon_braking | 0.02 % | 498.7 kg | 498.7 kg |

A lunar landing on blocky ground (the rake samples' 74–83 % > 10 mm), or a
lander hovering high for long, would be armoured.

**Rocks on the Martian surface** (v17, `Regolith.rock_k`). Above the
sieve's centimetres lie rocks and boulders. On Mars their size-frequency follows
Golombek & Rapp (1997), fitted to the Viking, Pathfinder, Phoenix, Spirit and
InSight sites (Golombek et al. 2021). The cumulative fractional area covered by
rocks of diameter D or larger is

    F(D) = k exp(−q D),   q = 1.79 + 0.152 / k  [1/m],

with k = 3 % (InSight's near field; Phoenix 2 %, Spirit 5 %). A rock covers
πD²/4. The number per m² between two diameters follows by integration, and
the mass in closed form, (2/3) ρ k/q [(1 + qD) e^(−qD)] between the limits.

The jet moves rocks up to the Shields size d. At each radius the model keeps
the largest d reached. Every rock from 3 cm (where InSight's counts stop) up to
it has been blown away, reported as `rocks_moved()` and the diagnostic
`rock_mass_moved`. Rocks larger than d stay put, cover F(d) of the ground and
shield it from erosion.

`tests/test_psi.py::test_martian_rocks_blown_away_and_shielding` checks three
things:

- the model and the closed-form mass against the integrated number density;
- the erosion of the Mars ship hovering at 30 m, which falls by exactly F(d);
- the rocks it blows away.

The Moon has the same law with its own coefficients. Li & Wu (2018, JGR
Planets 123, 1061) fitted the Chang'E-3, Luna 17 and Luna 23 sites from descent
and orbital images: q = 0.5648 + 0.01285/k, with k = 1.15 % along the Yutu
traverse. Lunar rocks are counted from 4 cm, where the Apollo sieve classes end.

Titan (v20) has the rounded ice cobbles of the Huygens site: 4–15 cm in the
DISR surface image (PIA07232; the two by the probe 15 and 4 cm at 85 cm). They
cover ~15 % of the ground from 4 cm up and a few % above 10 cm: k = 0.33,
q = 20 /m. This is an estimate from the image; no count was published. They are
water ice (ρ = 950 kg/m³ in the Shields size and the ejecta's flight), so the
jet moves cobbles three times larger than it would move basalt. Ceres has no
rock population (Dawn saw boulders only around fresh craters, at metres per
pixel).

**The flight of what the jet blows out** (`ejecta_flight`). The wall jet's
gas runs at the exhaust speed U (thrust over mass flow), with density p/U² for
the pressure p it presses on the ground. The fastest fragments start under the
jet cores, so p is the core's stagnation pressure, F_e / (π (r_e + h/12)²), as
for the bearing capacity. A fragment of diameter D is dragged,
a = ¾ C_d ρ_g (U − v)²/(ρ_r D) with C_d = 1, over the footprint's radius. It
leaves at 2°: Apollo video photogrammetry put the spray at 1–3° (NTRS
20090022233). It then flies a vacuum arc, v² sin 2θ / g, or through the local
air, with its drag integrated. Under the lunar lander at 2 m:

| fragment | launch | range |
|---|---|---|
| sand, 0.1 mm | 408 m/s | 7.1 km |
| 1 mm | 138 m/s | 811 m |
| 4 cm rock | 22 m/s | 21 m |
| 10 cm rock | 14 m/s | 9 m |

The sand's speed falls within the 100–2,000 m/s inferred from Surveyor III's
sandblasting by Apollo 12 (400–2,500 m/s in a later estimate). The smallest counted rocks fly fastest. The model
keeps their fastest launch and its conditions, and `ejecta_range()` gives
their farthest flight (a hazard radius for hardware near the pad).
`tests/test_psi.py::test_ejecta_flight` checks three things:

- the sand's speed;
- the order of the speeds by size;
- the vacuum range, and a shorter range through Martian air.

In the baseline landings (8 each):

| | rocks blown away | the smallest counted, launched at | flying to (mean, farthest) |
|---|---|---|---|
| moon_terminal | 19 of 4 cm or more | 68 m/s | 202 m, 331 m |
| moon_braking | 22 | 71 m/s | 228 m, 438 m |
| mars_srp | ~38,700 of 3 cm or more (11.7 t), up to 1.2 m | 779 m/s | 6.2 km, 6.7 km through the thin air |

The Mars ship's jets move rocks up to 1.2 m and throw the small ones kilometres:
a hazard to anything standing near a landing site. What they cannot move covers F(1.2 m) ≈ 0, so the erosion
barely changes: 8,121 t, against 8,120 before the rocks.

**The crater keeps the eroded volume** (v17). Before v17, the depth added
over the footprint was the eroded mass spread over the whole footprint. Bins
already scoured down to the hard layer were then capped, so the soft bins
deepened too slowly by the bared fraction. The crater's volume fell short of
the eroded mass over the bulk density. Now each bin deepens by what leaves it,
q dt/ρ times its bare (soft, uncovered) fraction. The baseline landings do not
change: the Mars ship still erodes
8,120 t and erupts 15.5 cm, the same to the tonne as in v16 (the erosion rate
depends on the bared area, not on the depth). Its jet moves fragments up to ~1.2 m;
the lunar landers' 11–12 cm, Ceres' 12 cm and Titan's 10 cm.

Why the Mars ship's erosion changed between v13 and v14 (`psi_report.py` with
`RS_REGOLITH` / `RS_CONFIG` ablations):

| v14 run | eroded | eruption |
|---|---|---|
| without grading or shedding | 116 t | 0.3 cm |
| with shedding only | 116 t | 0.3 cm |
| with grading only | 2,400 t | 10.9 cm |

The grading alone does it. In uniform soil the bearing-capacity pit digs
straight down to the 1 m ice table under the engines, and the erosion and the
gas stop there. A crust that stiffens with depth slows that pit, so the jet
scours the wider footprint for longer and charges a deeper layer of gas before
cutoff.

`tests/test_psi.py` covers two cases.

A jet pressing 15 kPa on Martian soil:

- charges it to δ = 2 √(D T) (within 2 %), with no eruption while it holds;
- at shutdown erupts min(δ, (p − c)/γ), more than 30 cm, which leaves a pit at
  least that deep and a dust burst.

A lunar touchdown erupts less than 25 cm, as the same formula gives.

### Jet ground effect

Near the ground the jet spreads as a wall jet that entrains the gas under the
base and lowers its pressure (suck-down). Wyatt's single-jet correlation, as
reviewed by Kuhn et al. (NASA TM-102261, "On the anomalies in single-jet
suckdown data", which found it a lower bound: −0.016 … −0.02 in their tests),

    ΔL / T = −0.012 (h / D)^−2.3

with h the height of the base above the surface (h/D ≥ 0.25) and D the base
diameter, scaled by how squarely the jet meets the ground and by the ambient
pressure (full above 20 kPa, none in vacuum). A vehicle launched from a hold-down
mount is exempt: the flame trench ducts the jet away. For a booster landing on a pad
it costs about 5 % of thrust at 2 m and 0.6 % at 5 m. The dust and steam
clouds of the jet hitting the ground are rendered by the viewer; the erosion
they come from is above.

**Clusters of separate jets: the fountain** (v17, `cluster_ground_lift`,
`kuhn_two_jet`). Two or more jets hitting the ground side by side send wall
jets into each other. These turn up as a fountain onto the base between them,
and vortex-like flows between fountain and jets pull the base down harder.
Kuhn, Bellavia, Corsiglia & Wardwell (1991, NASA TM-102268) built a method from
the pressures measured under two-jet models. They replaced the single-jet
suck-down with a fountain term and a suck-down term for each jet's side:

    X0 / e = 0.8 (S/A_j)^-0.21 (h/e)^0.5
    Cp_max = 8 (e/d)^-2 (S/A_j)^-0.25 (e/(e+h))^3.3   for e/(e+h) > 0.4
           = 95 (e/d)^-2 (S/A_j)^-0.25 (e/(e+h))^6    below
    ΔL_f / T = 0.5 (2 X0 · 2y / 2A_j) Cp_max
    Cp_min − Cp_∞ = −0.71 (e/d)^-2 (S'/A_j)^0.25 (e/(e+h))^3.5
    K_s = 0.01 (S_v/S_s)^0.55 (e/d)² NPR^-0.12 (h/d_e)^(1.3 (S_v/S_s)^-0.25 − 1)
    ΔL_s / T = K_s (Cp_min − Cp_∞) (S' − ΔS/2) / 2A_j

The symbols:

- e: half the spacing of the jets; d: jet diameter; A_j: exit area of one jet;
- S: base area; 2y: the fountain strip's length across the base;
- S': each jet's side of the strip; S_s: the base beyond the jet;
  S_v = S' − S_s − ΔS/2;
- d_e = √2 d.

The report's text prints K_s with 0.1, but its Fig. 18 prints 0.01. Only 0.01
fits the data there (at most −0.3 T); 0.1 gives −2.7 T for its own delta-wing
model. Kuhn's data cover e/d = 3.5–6, S/A_j = 50–156 and NPR ≤ 6. Rocket jets
are far beyond NPR 6, so NPR is taken at 6.

The method is for two jets. A cluster is taken as its pairs of nearest
neighbours, each pair on the whole base, weighted 2/n so that the base counts
once per jet (exact for two jets). Jets set closer than e/d ≈ 1.5 merge before
they reach the ground. They keep the single-jet law, blended into the two-jet
method between e/d = 1.5 and 3. Like the suck-down, the result is scaled by
the ambient pressure. `scripts/fountain_check.py`:

| cluster | e/d | | h/D 0.25 | 0.5 | 1 | 2 |
|---|---|---|---|---|---|---|
| hopper, three engines | 3.2 | single jet (before) | −29 % | −5.9 % | −1.2 % | −0.24 % |
| | | fountain | +18 % | +2.9 % | +0.17 % | +0.01 % |
| | | suck-down | −19 % | −5.2 % | −1.1 % | −0.22 % |
| | | net (now) | −1.2 % | −2.3 % | −0.9 % | −0.22 % |
| Mars ship, three sea-level engines | 0.65 | merged: single jet | | | | |
| Nezha-9R booster, three engines | 0.67 | merged: single jet | | | | |

On Kuhn's circular disc (two jets, e/d = 3.5) the method gives +0.18 T of
fountain and −0.29 T of suck-down at h/d_e = 2, both fading by h/d_e = 8.

The increments act where Kuhn's report puts them when it sums them times
their arms for the pitching moment: each fountain at its jets' midpoint, each
suck-down at the centroid of its jet's side of the bisector. A symmetric
cluster feels no moment. With an engine out, the fountain between the two jets
left lifts their side of the base and pitches the vehicle away from them.

`tests/test_flex.py::test_fountain_lift_of_separate_jets` checks four things:

- Kuhn's disc;
- the pairing;
- the moments, zero for the full ring of three and the fountain's alone with
  one engine out;
- the switch between the two laws in the simulator.

### Base (engine-section) heating

The base of the active stage is a lumped heat shield (`_base_heating`,
`base_heat_flux`; diagnostics `base_heat`, `base_temp`, shown as BASE in the
viewer). Its heat capacity is 3e4 J/(m² K) and its emissivity 0.85; it radiates
to 250 K and starts cool again on the next stage after staging. A recovered
booster starts with the temperature its shield reached on the nominal ascent.
Its heat fluxes:

- **Plume radiation:** ε F σ T_p⁴. The soot of an afterburning kerosene mantle
  radiates at T_p ≈ 1900 K and the base sees the plume with a view factor
  F ≈ 0.25. The emissivity depends on the propellant: sooty kerosene 0.5;
  methane 0.1; the gas bands of hydrogen and storable exhaust 0.05. For
  kerosene this is 92 kW/m² near the ground, falling to 0.45 of that above
  ~15 km as the fuel-rich mantle stops burning.
- **Recirculation:** once the plumes of a cluster swell into each other, gas
  turns back into the base: K (ṁ/A_base) c_p (T_r − T_w) with T_r ≈ 1800 K. In
  the plume expansion E = √(p_e/p_a) it rises over E = 1.8–3.5, then falls as
  (3.6/E)^1.1 and is gone by E = 30.
- **Entry, engines first:** half the stagnation-point heating (Sutton–Graves),
  cut by a retro-plume as the drag is, by 1/(1 + 3 C_T).
- **Part-cluster shutdown:** when some engines of a firing cluster stop, the
  base fills with their residual fuel-rich products and its radiation jumps.
  The S-IC's inboard engine cutoff gave +4.5 W/cm² on AS-501–503 (Fig. 4-24).
  The jump scales with the stopped engines' mass flow per base area against
  one F-1's over the S-IC base, and decays over 1 s.
- **Heat soak:** the engine bay behind the shield (thrust structure, lines,
  avionics) is a second node of 2e5 J/(m² K) behind a blanket of 5 W/(m² K).
  `bay_temp` shows how much of the shield's heat reaches it.

  Checked against AS-506 (Saturn V Launch Vehicle Flight Evaluation Report,
  MPR-SAT-FE-69-9, Fig. 18-2). The S-IC aft compartment's air stayed at
  285–304 K from lift-off to cut-off; no sensor rose beyond ~5 K (C107-115
  302 → 296 K, C203-115 295 → 285 → 290 K, C205-115 300 ± 5 K).

  `scripts/base_heating_check.py` flies the shield and bay nodes along the
  AS-506 burn: altitude 7.8 km (t / 66.3 s)^2.4, through Mach 1 at 66.3 s and
  7.8 km, max-Q at 83.0 s and 13.6 km, CECO at 135.2 s and 44.0 km, and OECO at
  161.6 s and 66.1 km (Table 4-1, all within 1.5 %), with the centre-engine
  cutoff and its spike. The shield reaches ~700 K and the bay warms 0.9 K.
  The data allow a blanket of up to ~29 W/(m² K)
  (`test_engine_bay_soak_within_the_saturn_v_flight_data`). Only this upper
  bound is constrained: cryogenic lines and purge cooled the real compartment.

The radiation level, its fall with altitude, the recirculation's onset, peak
and decline, and K = 3.06e-4 are fitted to the Saturn V S-IC base heat shield
in flight. The source is AS-503 radiation calorimeters between the outboard
F-1 engines (Boeing D5-15796-1, Fig. 4-24; the report also gives the TV-camera
record of recirculated gas reaching the base at 12–13 km and fully established
at 18–20 km). `scripts/base_heating_check.py` evaluates the model cold-wall
with the S-IC's mass flow per base area (164 kg/(m² s)):

| altitude [km] | 0 | 5 | 10 | 14 | 16 | 18 | 20 | 22 | 25 | 30 | 35 | 40 | 50 | 60 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| AS-503 [W/cm²] | 9.5 | 7.5 | 5.0 | 7.0 | 11 | 15 | 19 | 17 | 15 | 11 | 8.0 | 5.5 | 4.5 | 4.0 |
| model [W/cm²] | 9.2 | 7.5 | 4.6 | 6.5 | 11.0 | 16.5 | 19.2 | 17.0 | 14.1 | 10.7 | 8.5 | 7.1 | 4.2 | 4.2 |

The mean error is 0.5 W/cm² and the largest 1.6 W/cm², at 40 km, just before
AS-503's inboard engine cutoff, whose spike the part-shutdown term adds on top.

Above BASE_T_MAX = 1600 K the engine section is lost: outcome `overheat` in the
launch and recovery tasks. The baseline flights stay far below the limit: the
Nezha-9R booster's shield peaks at ~750 K on the ascent (its recirculation
peak, ~230 kW/m², at about 20 km) and ~810–860 K after the landing burn.
`tests/test_psi.py` checks two things:

- the ground-level flux and the shield's radiative equilibrium;
- the fit to the AS-503 data, within 2 W/cm² everywhere and 10 % at the peak.

### Engine start transient

Ignition command to the onset of thrust takes `start_delay` (turbopump spin-up
and ignition; default 0.35 s for pump-fed engines above 100 kN, 0.05 s for
pressure-fed thrusters), then the throttle spools up with `spool_tau`;
shutdown tails off with the same time constant.

### Switching effects off

`config={"physics": {...}}` in any task (or `RocketSim(..., physics=...)`):
`slosh`, `variable_mass`, `gravity_gradient`, `settling`, `flex`,
`flex_sensing`, `start_transient`, `ground_effect`, `unsteady_aero`, `vortex_asymmetry`, `vortex_shedding`,
`added_mass`, `plume_surface` (booleans) and `liquid_roll` (0–1).
`scripts/physics_ablation.py TASK PRESET EPISODES SEED` reruns a baseline with
each effect off in turn.

Neglected, with the reason:

* at the tasks' time steps, the dynamics of bending modes above the sixth and
  torsion modes above the third, all above 20 Hz. The step cannot resolve
  them. A smaller step integrates them, and their static flexibility is kept
  to < 0.3 % either way. `scripts/flex_dt_check.py` measures what the
  dynamics would change (recovery:terminal, seed 1, 16 landings; the landing
  booster's sixth mode is at ~157 Hz, so a 0.5 ms step adds modes 7–9, to
  333 Hz):

  | | same outcome | touchdown speed | leg load | miss | peak of modes > 6 |
  |---|---|---|---|---|---|
  | 0.5 ms, modes > 6 residual, against the task's 0.02 s | 16/16 | 0.08 m/s | 6.1 % | 0.19 m | 0.98× |
  | 0.5 ms, modes 7–9 dynamic, against residual | 16/16 | 0.000 m/s | 0.0 % | 0.001 m | 1.04× |

  The modes' own dynamics amplify them by 4 % and change no touchdown. The
  step itself (and the autopilot, which runs at it) moves the leg loads by 6 %.
  Modes above the 15th (above ~0.5 kHz) are left out altogether. Panel flutter
  and shell buckling are outside the scope of a flight simulator;
* the spanwise structure of the shedding beyond a correlation length (lock-in
  with the bending modes is modelled);
* soil layers whose properties are not in the profile (lenses); rocks on Ceres
  and Titan (no size-frequency data); the ejecta's flight is computed for a
  report, but the fragments are not tracked or allowed to hit anything;
  clusters of separate jets beyond the fountain data (e/d over 6, S/A_j over
  ~160: the hopper's 225 is extrapolated), and the single-jet suck-down's
  moment (its law gives no centre: it acts on the axis);
* fires in the engine bay (an engine failure triggers the part-cluster
  shutdown spike, above, but nothing burns on).

A numerical guard freezes any environment whose state leaves the
finite/physical range (tasks end it as a failure).


## Environment

* Gravity: point mass + J2 of the central body; Hill (Clohessy-Wiltshire)
  acceleration in the belt frame.
* Rotating bodies: the integration frame is inertial; sites, terrain, wind and
  the atmosphere co-rotate.
* Atmospheres: U.S. Standard Atmosphere 1976 (closed-form layers to 86 km,
  tabulated density to 1000 km); NASA Glenn Mars model; Venus from the VIRA
  table (Seiff et al. 1985: 92 bar and 737 K at the surface, temperature and
  pressure every few kilometres to 100 km, isothermal above; γ from the CO₂
  heat capacity at the local temperature, 1.19 at the surface); an exponential
  model for Titan; vacuum elsewhere. Wind: jet profile in the local ENU frame
  whose direction veers with altitude (`veer_deg_per_km`: directional shear),
  plus Ornstein-Uhlenbeck gusts.
* Bodies: IAU/JPL GM, radius, J2 and rotation of the Sun, the planets, Pluto,
  the Moon, Titan, Europa, Ceres and Vesta; the TRAPPIST-1 system (Agol et al.
  2021 periods and masses, circular coplanar orbits assumed).
* Ephemerides: JPL "Keplerian Elements for Approximate Positions of the Major
  Planets" (Standish, valid 1800–2050), approximate osculating elements for
  Ceres and Vesta, mean lunar elements with nodal and apsidal precession.
  The Standish elements of the Earth are those of the Earth-Moon barycentre;
  the Earth and the Moon are placed about it by their mass ratio.
* Body orientation (`celestial.orientation`): IAU WGCCRE rotation elements
  (Archinal et al. 2011) — pole right ascension and declination and prime
  meridian W(t) of the Earth, Moon, Mars and Venus — so a site on another
  world faces the Sun as it really does at that hour of that date.

## Propulsion

* Thrust F = throttle · F_vac − p_amb · A_e (exit-area pressure loss), mass flow
  from Isp_vac; first-order spool, minimum and maximum throttle, ignition count,
  no ignition above the nozzle's ambient-pressure limit, flame-out when the
  stage runs dry.
* Engine failure (v17, `RocketSim.fail_t`; the `engine_out` dispersion and
  launch preset). At its failure time an engine shuts down for good. Its thrust
  tails off with the spool constant, and it cannot be relit. The rest follows
  from the existing models: the thrust drops, the offset engine leaves a
  pitching torque for the gimbals, the base takes the part-shutdown heat spike,
  and the burn runs longer. On `launch:engine_out` one outer engine of the nine
  fails between 30 s and 120 s, as one did on Falcon 9 CRS-1 at T+79 s. The
  baseline reaches orbit in 46 of 48 (seeds 1–3). The two losses failed at ~36 s,
  fell back short of orbit and broke up re-entering
 . `tests/test_physics.py::test_engine_failure_shuts_one_engine_down`
  checks the shutdown, the 8/9 thrust and the torque.
* Hot staging (2026-11-15, `Command.hot_stage`). The next stage's engines light
  while the stages are still joined (Starship: the ship's six on top of the
  booster, whose centre three keep burning). Their jets hit the dome of the stage
  below and leave sideways through the vented interstage: a jet turned through
  90° pushes the dome with its whole thrust, and part of the flow leaves the
  vents still moving aft, so the dome takes `HOT_STAGE_CAPTURE` = 0.85 of the
  thrust and the stack gains the remaining 15 % (an assumption: no flight
  figure is published). At separation there are no pushers. The released stage
  loses the speed of the jets' push as the gap d opens, the dome catching
  1 / (1 + (d/D)²) of it (the plumes spread), with the upper stage accelerating
  away under its thrust and the lower stage under the engines it keeps burning;
  integrated until the push is spent (`RocketSim._plume_kick`, ~20 m/s for a
  near-empty Super-Heavy-class booster). The engines still burning and their
  throttles are recorded with the release, so a return can start from them.
  `tests/test_starship.py` checks the 15 % and the momentum of the push.
* Gimbal: two tilt axes plus a differential roll tilt for engine clusters,
  rate-limited. Engine groups map to up to four throttle command channels.
* RCS: quads at body stations — roll couples, pitch/yaw through station
  forces, lateral and axial translation, separate propellant. The thrusters
  answer a command through a first-order lag of 20 ms (valve opening and
  chamber pressure rise take 10–50 ms), with the engines' start transient (v17).
* The internal propellant flow (v17). The vehicle and its contents are taken as
  one control volume.
  - **Momentum balance for the CoM:** besides the thrust, the steady flow
    inside turns with the vehicle, and the exhaust leaves with the exit's
    rotational velocity: M a = F − ω × ∫v_rel dm − ṁ ω × r_exit. Each tank's
    column drains at ṁ/(ρA) and the feed line carries ṁ on, so
    ∫v_rel dm = −ṁ (x_surface − x_exit) along the body axis. This gives
    F = [Σ ṁ_k (x_surface,k − x_exit) + ṁ (x_cm − x_exit)] (ω × x_body),
    ~0.2 % of a full first stage's thrust at 0.1 rad/s.
  - **Angular-momentum balance:** the axial flow carries no angular momentum of
    its own, and the exhaust leaves with ṁ r_exit × (ω × r_exit). So
    I ω̇ + ω × Iω + İω = M − Jω, with İ the contents' inertia rate (tanks
    draining from their free surfaces) and J the exit flux. That is the jet
    damping and dI/dt the rotational equation already had. The internal
    flow's Coriolis torque is contained in them, not missing.
  `tests/test_physics.py::test_coriolis_force_of_the_propellant_flow_and_rcs_lag`
  checks it against the hand formula, and the RCS lag.

## Aerodynamics

* Axial force from Mach tables for ogive noses, blunt tops and engines-first
  flight; base drag with the engines off; supersonic retro-propulsion drag
  collapse when the engines fire into the flow (factor 1/(1 + 3 C_T), ≥ 0.1).
* Normal force: slender-body potential terms at every area change met by the
  flow (Barrowman centres of pressure), walked from whichever end leads, plus
  viscous crossflow on 60 axial strips (Allen & Perkins, Jorgensen crossflow
  drag vs crossflow Mach and fineness) using each strip's local velocity — this
  gives pitch damping and the high-α / belly-flop regime without extra
  coefficients.
* Fins, grid fins and flaps are flat plates with their own local flow, normal
  force slope, Mach factor (grid fins choke transonically), C_N(α) without stall
  discontinuity and drag; flaps change exposed area.
* Legs and parachutes add drag at their positions; stagnation heating by
  Sutton-Graves. A parachute's mass (and, for Mars, the backshell's, which
  goes with it) leaves the vehicle when the canopy is cut.
* Blunt heat shields (`heat_shield: {cd, cp_station}` on a stage): flown base
  first, the aeroshell's pressure force acts along the relative wind through
  its centre of pressure (a sphere's centre of curvature; ~0.6 D behind a
  70° sphere-cone's face), with C_N = C_D sin α on the shield's frontal area,
  in place of the slender-body base-first terms (the stack behind rides in its
  wake), and the axial coefficient scaled to its C_D (sphere 0.92, 70°
  sphere-cone 1.65). Stowed fins (`stowed: true`: Venera's aerobraking disk
  folded inside the aeroshell) meet the flow only once their stage is at the
  bottom. The heat-shield bottom also takes no aerodynamic base heating.
* The payload fairing is in the aerodynamic outline only while the first or
  second serial stage is attached (it is always gone before the second stage
  separates; v19: kept in every configuration, it gave a Mars lander falling
  from its backshell the aerodynamics of a 4.2 × 5.5 m fairing 20 m long in
  lever, and it tumbled when its engines lit).

## Contact

* Feet and structural hard points (nozzle exits, aft ring, mid and top rings)
  against a sphere + heightfield terrain (bilinear, slope-aware normals) or a
  heaving, rolling deck; outside the deck is water.
* Normal force: spring-damper (leg stiffness from 0.15 m static deflection,
  stroke with a stiffer bottoming), structural points as stiff as a leg.
* Friction: regularised Coulomb force (0.5 m/s) in the ODE plus a post-step
  stick/slip impulse bounded by the Coulomb cone for the CoM slip and the spin
  about the contact normal (a stiffer regularisation made RK4 unstable).
* The step has to resolve the contact (v20). RK4 diverges once ω·dt exceeds
  ~2.8, so `dt_ground` = [height, dt] shortens the step below a radar height.
  - The Venus lander's eight feet on flat ground ring at
    ω = √(8k/m) ≈ 40 rad/s, and a bottomed-out foot at ~100 rad/s.
  - At the descent's 50 ms the touchdown diverged: a 7 m/s fall ended as a
    "crash" at 0 m/s, or with 197 kN on a foot.
  - At 5 ms below 50 m it lands at 6.7–7.4 m/s with 35–37 kN
    (`tests/test_tasks.py::test_venus_touchdown_takes_short_steps`).
  - The other landers ring slower and step at 20–50 ms.
* The ground under the descent autopilot (v20). A target carries its ground's
  own height in the site's tangent plane: the terrain on the site's sphere,
  √((R_s + h)² − e² − n²) − R_s. The touchdown height is then the CoM's
  height over the feet alone. `touchdown_height()` adds the terrain under the
  vehicle, for the recovery autopilot's pads on the datum. With both, the
  terrain was counted twice:
  - a Mars lander over ground 46 m below the datum aimed 46 m under it and
    struck at 12 m/s;
  - over ground 14 m above, it stopped 14 m early and landed.

  On seeds 1–3, moon_terminal, moon_braking, titan, ceres and mars_edl landed
  240 of 240. The first four landed 191 of 192 at v17.

## Orbits and planning

* Universal-variable Kepler propagation (any conic, any time step), element
  conversions, Kepler equation (elliptic and hyperbolic), CW closed form.
* Lambert (zero revolution) by bisection on the universal variable.
* Patched conics: departure/capture burns, powered flybys with the
  minimum-altitude turn constraint, Hohmann and phasing orbits.
* N-body coast between burns (`sim.coast.NBody`, task `mission`): the Sun,
  Venus, Earth, Moon, Mars, Jupiter and Saturn as point masses on their
  ephemerides plus the J2 of the body the state is centred on (pole from the
  IAU elements), in the accelerating frame of that body (the indirect term);
  RK4 at a step of 0.004 of the local orbital time scale 2π√(d³/μ) of the
  nearest body (capped at 6 h); the centre follows the spheres of influence;
  stop events (closest approach, entry interface) are bisected to 0.5 s.
* Targeting (`MissionTask._target`): B-plane Newton on (B·T, B·R) with a
  finite-difference Jacobian of the N-body model and the least-norm step
  (two conditions, three impulse components, the arrival time floating); the
  aim point lies toward the landing site seen in the B-plane, at the
  periapsis radius of the lunar orbit or at the |B| of a −12° entry at Mars
  (b = r_EI cos γ √(1 + 2μ/(r_EI v∞²))). On the interplanetary cruise a third
  condition holds the entry's downrange angle to the site (the arrival time:
  months out a fraction of a m/s moves it by minutes). Since v20 the
  condition is a time of periapsis, as B-plane targeting holds a time of
  flight. It is picked once, when the injection is planned
  (`_pick_arrival`), on the aimed approach: the hyperbola of the actual
  asymptote and v∞ through the aim point.

  - Within one rotation either side of the approach found, the aimed
    approach meets the downrange angle twice: once passing over the site with
    the rotation and once against it (`_aimed_entry`). The nearest time with
    the rotation is taken.
  - Every correction then holds that time (in km of the site's rotation, ωR Δt).

  Two earlier forms failed:

  - The angle at the actual entry point. A −12° path grazes the interface,
    so the entry point slides along the track non-linearly with B: 300 km of
    B moved it by hundreds of km. Newton asked for hundreds of m/s along the
    track, and in 2 of 3 cases it stalled 200 km off the aim, with entries at
    −6.7° and −3.5°.
  - The angle on the aimed approach. It converged in all 5 cases to under
    0.5 km, but to either branch. One entry against Mars' rotation went in
    450 m/s faster through the air, flew 180 km past the site and overloaded
    a leg. The downrange angle `edl_range_deg` is calibrated for an entry
    with the rotation.
* Finite burns (`control.orbital.BurnExecutor`): closed loop on the sensed
  delta-v, ignition centred on the impulsive point; RTN-held impulses with an
  energy cut-off (capture), or velocity-to-be-gained guidance (injections,
  `injection_aim`): at every step v_g = v_req(r) − v, steered along, throttled
  on and cut off on, with v_req the velocity at the current position of the
  orbit with the impulsive solution's energy, plane (turned about r to hold
  it) and apse line — from the orbit equation and the energy,
  μe² − 2εr cos ν e − (μ + 2εr) = 0 (`v_for_apse`). Three earlier forms left
  the first correction 50–80 m/s (trans-lunar) and 45 m/s (trans-Mars): a
  Lambert arc to a point half a day or two days on turns ~170°, where its
  plane is ill-defined; driving onto the impulsive conic itself keeps its
  orientation but not its size when the burn ends 20–30 km off it; and in all
  of them the upper stage was let go the step after cut-off, taking with it
  the ~10 m/s of spool-down the cut-off had allowed for. The stage now goes
  once its thrust is gone, and the injection is flown at 20 ms (1–2 m/s a
  step at the 40–100 m/s² an upper stage ends on): the trajectory half a day
  out lies 20–110 km and 1–4 m/s from the impulsive one.
* Powered descent from far uprange (`control.planetary.DescentAutopilot`,
  braking): E-guidance in the site's spherical frame (height over the
  sphere, great-circle offset, the velocity in the vehicle's own local frame
  turned into the site's). Gravity there loses the centrifugal v_h²/r of the
  curved path and gains −2 v_r v_h / r; the relief fades as the lander brakes,
  so the gravity integrals over the time to go take v_h falling linearly to
  the high gate's: ∫g dt adds T(v₀² + v₀v_f + v_f²)/(3r), ∫∫g dt² adds
  T²(v₀²/2 + v₀Δ/3 + Δ²/12)/r. In the flat site frame a lander 500 km uprange
  lies 60-70 km below the site's horizon and the guidance climbed 35 km;
  with the curvature held at its current value it saw no gravity at orbital
  speed and pushed the lander down.

## Automated checks (`./rocketsim.sh test`)

`tests/test_physics.py`

* US 1976 densities at 0, 11, 20, 50, 86 km within 2 %; Mars surface density.
* Kepler round trip and energy / angular momentum conservation over 70 000 s;
  hyperbolic propagation.
* Lambert arcs re-propagated land on the target (≤ 1 m over 1.5 AU).
* Earth's ephemeris at J2000 within 0.01 AU of the known position; Earth–Mars
  synodic period.
* Vehicle mass equals the sum of its parts; inertia symmetric positive definite.
* A vacuum burn matches the rocket equation to 0.1 %.
* Torque-free tumbling conserves world angular momentum to 1e-6.
* A 10-minute coast matches Kepler propagation to < 25 m.
* A booster resting on its legs settles with leg loads equal to its weight
  (2 %).

`tests/test_dynamics.py`

* Separation: a point of the upper stage does not move when the stack
  separates; total linear momentum is conserved with the pusher recoil.
* Slosh frequency of an accelerated tank within 1 % of Abramson's ω1 and the
  per-period decay at the baffle damping ratio; slosh-mass share in the deep
  and shallow limits; slosh-mass height 2R/ξ below a deep free surface.
* Linear momentum of a free-floating stage with sloshing tanks conserved to
  10⁻⁶.
* Gravity-gradient pitch libration period in a 100 km lunar orbit within 2 %
  of 2π / (n √(3 (I_t − I_x)/I_t)).
* Burning with a transverse spin: d(Iω)/dt = −J ω (jet-damping flux) within
  2 %, and the spin decays.
* Settling: a full stage under MECO-like drag keeps its outlet covered; after
  a weightless coast the start waits for the ullage burn for the Taylor-bubble
  settling time (10 %); a PMD stage starts at once.

* Engine start: thrust begins `start_delay` after the ignition command.

`tests/test_flex.py`

* The free-free roots β of cosh β cos β = 1 to 1e-8; the first three bending
  frequencies of a uniform free-free beam within 1 % of β² √(EI / (m L⁴)); the
  first two torsion frequencies of a uniform tube within 2 % of
  (nπ/L) √(GJ / j).
* Rayleigh–Ritz frequencies of the loaded Nezha-9R stack (full and 30 %)
  against a finite-element (Hermite beam) solution: modes 1–6 within −1/+3 %,
  −1/+6 % and −1/+8 % for the rest. Measured: +0.7, +1.7, +0.7, +0.7, +2.3,
  +2.8 % full; +0.6, +1.7, +1.6, +3.5, +3.9, +4.2 % at 30 %.
* Apparent mass: Lamb's spheroid coefficients (fineness 1, 2, 5, 10) to 0.003;
  a light horizontal cylinder in sea-level air falls at g (M − ρV)/(M + k₂ρV)
  (`tests/test_flex.py`).
* Plume–surface erosion (`tests/test_psi.py`): the erosion rate of a hovering
  lunar lander matches max(0, C_f F − τ_c πR²)/v_bulk (2 %); erosion and dust
  start below, not above, the threshold height h_c (between 10 and 80 m for
  the lander); the crater's volume is the eroded volume less what slumped out
  of it, it is deepest at the centre, and the contact surface is lowered by
  exactly its depth there and untouched far away; nothing erodes on Earth.
  The coarse lag: the Shields threshold, the closed-form eroded mass and cover
  of one fragment class (3 %), and the lag swept away by a stronger jet.
* A gimballed engine bends the beam to Q / (M_g ω²) and the response
  oscillates at the mode frequency (5 %).
* Jet ground effect: the suck-down force of an upright booster at 2 m and
  6 m matches the correlation (2 %), and vanishes on the Moon. Separate jets
  (the hopper) take Kuhn's fountain and suck-down, close-set ones (the
  booster's three) the single-jet law; Kuhn's disc within his data.
* Wagner lag: the two lag states reproduce Jones's W(s) to 1e-9.

`tests/test_record.py`: the webcast timeline (liftoff, Mach 1, max-Q, MECO,
stage separation, SES, fairing, SECO; boostback, entry and landing burns).

`tests/test_tasks.py`: every task and preset builds and steps with finite
observations; every rocket parses; parser errors name the field; the CW closed
form matches RK4 integration; segment–segment distance; belt collisions are
detected; the recovery baseline lands; the Mars plan departs with a realistic
v∞; Gymnasium registration; the landing burn's deceleration floor holds
minimum thrust only for a booster that cannot hover by touchdown and has no
ignition left.
