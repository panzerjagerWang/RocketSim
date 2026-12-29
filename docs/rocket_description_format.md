# Rocket Description Format (RDF)

A rocket is described in one YAML (or JSON) file — the rocket's URDF. The
simulator compiles it into a batched physical model (`VehicleModel`): mass,
centre of mass and inertia that follow the propellant, engines with throttle,
gimbal and restart limits, aerodynamics of every stack configuration, legs,
reaction control and the discrete events (staging, fairing jettison, payload
release, leg deployment, parachute).

```bash
./rocketsim.sh report my_rocket.yaml      # design table: masses, burn times, T/W, delta-v, CoM, CP, static margin
./rocketsim.sh draw   my_rocket.yaml      # side-profile figure
./rocketsim.sh urdf   my_rocket.yaml      # URDF robot model (stages = links, gimbals/fins/legs = joints)
```

Files in `rockets/` can be referenced by name (`nezha_9r`); any path works too,
and every task accepts an inline description (`make("belt", rocket={...})`).

## Coordinates

Stations `s` run along the body axis from the aft plane of the **first** stage
(s = 0) toward the nose. Inside a stage, stations are **stage-relative** (0 =
that stage's aft plane); the parser converts them. The body frame has +x along
the axis toward the nose; engines thrust along +x. Azimuths are measured about
+x from +y toward +z.

## Top level

| key | meaning |
|---|---|
| `name`, `description` | text |
| `stages` | list of stages, **bottom first** (serial stages stack in order) |
| `payload` | optional: `adapter_mass`, `fairing`, `items` |
| `metadata`, `notes`, `sources` | free text, ignored |

## Stage

| key | default | meaning |
|---|---|---|
| `name` | `stageK` | used by tasks (`stage: booster`) and in reports |
| `length`, `diameter` | required | [m] |
| `structure_mass` | required | tanks, interstage, avionics [kg] (engines, fins, legs, RCS are added from their own entries) |
| `structure_station` | mid-length | centre of the structure's mass above the stage's aft plane [m]; the mass is spread evenly about it as far as the nearer end (a lander's heavy pressure vessel low in its frame) |
| `mount` | `serial` | `serial` or `side` (strap-on boosters around the first serial stage) |
| `count`, `offset`, `azimuth_deg`, `aft_station` | 1, auto, 90, 0 | side boosters: instances, radial offset of their axis, first azimuth, absolute aft station |
| `tanks` | none | propellant: see below |
| `engines` | `[]` | engine mounts: see below |
| `groups` | `{all: all}` | named throttle groups (engine indices within the stage); **command channel k drives the k-th distinct group name of the rocket** (max 4) |
| `fins`, `grid_fins` | `[]` | aerosurfaces |
| `legs` | none | landing legs |
| `rcs` | none | reaction control |
| `parachute` | none | drag device deployed by command |
| `nose` | `none` | `{shape: ogive|cone|blunt|none, length}`; the nose occupies the top `length` metres of the stage |
| `color` | `#e0e0e0` | visualisation |

### `tanks`

```yaml
tanks: {type: kerolox, mass: 395700, capacity: 395700, bottom: 1.0, order: fuel_low, ullage: 0.03}
```

`type` is a catalogue propellant (`kerolox`, `kerolox_densified`, `methalox`,
`methalox_densified` (subcooled LOX 1230 and CH4 446 kg/m³), `hydrolox`,
`hypergolic`, `hydrazine`) or a dict (`{type: methalox, rho_ox: 1200}`);
`mixture_ratio` may be overridden. Two settled liquid columns (oxidizer and
fuel, `order` says which is lower) start at `bottom`; their lengths follow
from capacity, density and tank radius, and the parser refuses tanks that do
not fit in the stage.

### `engines`

```yaml
engines:
  - {type: nz-k1, count: 9, layout: center_ring, ring_radius: 1.25, mount_station: 1.6, gimbal: all}
  - {thrust_vac: 3000, isp_vac: 315, exit_diameter: 0.3, mass: 12, length: 0.6, min_throttle: 0.05,
     restarts: 20, propellant: hypergolic, key: my-engine, mount_station: 0.6}
```

| mount key | meaning |
|---|---|
| `type` | catalogue engine (`./rocketsim.sh list` / web catalogue); any engine field below overrides it |
| `count`, `layout` | `single`, `ring`, `center_ring` (= octaweb), `custom` (+ `positions: [[y, z], ...]`) |
| `ring_radius`, `azimuth_deg` | ring geometry |
| `mount_station` | gimbal point, stage-relative |
| `gimbal` | `all`, `none`, `center` |

| engine field | meaning |
|---|---|
| `thrust_vac`, `isp_vac` | at 100 % throttle |
| `thrust_sl` or `exit_diameter` | gives the exit area: F(p) = F_vac − p·A_e |
| `min_throttle`, `max_throttle`, `spool_tau` | throttle range and first-order spool time constant |
| `gimbal_deg`, `gimbal_rate_deg` | gimbal range and slew rate |
| `restarts` | ignitions available (every light-up uses one) |
| `max_ambient_pressure` | the engine will not ignite above this pressure (vacuum nozzles) |
| `mass`, `length` | dry mass, gimbal point to nozzle exit |

Catalogue engines are *class* models with rounded public figures of the engine
named in their `analog` field (Merlin-1D-class `nz-k1`, Raptor-2-class `nz-m2`,
Raptor-3-class `nz-m3` / `nz-m3v`,
RL10-class `nz-h1v`, RS-25-class `nz-h2`, Apollo-descent-engine-class `nz-d1`,
…). They are not manufacturer data.

### `fins` / `grid_fins`

```yaml
grid_fins: {count: 4, station: 40.0, span: 1.2, chord: 1.5, azimuth_deg: 45, mass: 300,
            max_deflection_deg: 20, rate_deg_s: 40}
fins:
  - {kind: flap, count: 2, station: 8.0, span: 4.0, chord: 12.0, azimuths_deg: [90, 270], mass: 3000}
```

`kind`: `planar` (lift fins), `grid` (lattice fins: high normal force, transonic
choking), `flap` (drag flaps: deflection opens the flap). `movable: false`
makes fixed stabilisers; `cn_alpha`, `cd0` override the catalogue.

### `legs`

```yaml
legs: {count: 4, attach_station: 10.0, foot_station: -1.5, foot_radius: 8.5, azimuth_deg: 45,
       mass: 525, deploy_time: 3.0, stroke: 0.6, friction: 0.6, drag_area: 2.0,
       stiffness: auto, damping_ratio: 0.7, max_load: 0}
```

Feet are spring-damper contacts with Coulomb friction; `stiffness: auto` gives
0.15 m static deflection at the landed weight; `max_load: 0` means 1.5 × the
landed weight per leg. Exceeding it is a leg failure.

### `rcs`

```yaml
rcs: {type: cold_gas_n2, thrust: 3000, stations: [38.5], propellant_mass: 500, mass: 200}
```

Quads of thrusters at each station: roll couples, pitch/yaw through lateral
forces at the stations (one station gives torque plus side force, two give a
pure couple), lateral and axial translation. Propellant is separate from the
main tanks.

### `parachute`

```yaml
parachute: {cd_area: 60.0, mass: 25, inflation_time: 2.0, max_deploy_q: 2500, max_deploy_mach: 1.6}
```

## Payload

```yaml
payload:
  adapter_mass: 100
  fairing: {length: 13.1, diameter: 5.2, mass: 1900, nose_fraction: 0.45, shape: ogive}
  items:
    - {name: sat, mass: 2500, count: 4, length: 2.0, diameter: 2.0}
```

Items stack upward from the top of the last serial stage; each can be
released by command (only after the fairing is gone).

A payload bay inside the top stage instead of a fairing (a Starship-class ship):

```yaml
payload:
  bay_station: 36.0        # floor of the bay above the top stage's aft plane [m]
  eject_speed: 0.5         # release push [m/s] (default 0.6)
  eject_axis: y            # x: forward out of the adapter (default); y or z: sideways through a door
  items:
    - {name: sat, count: 26, mass: 2000, length: 0.3, diameter: 7.0}
```

The items stack upward from the bay's floor and must fit inside the stage; a
bay carries no fairing. The push and its recoil act along the given body axis.

## Configurations

The parser derives the flight configurations: `0` = everything, then one per
staging event (side boosters first). In each configuration the bottom serial
stage (plus attached side boosters) is the active one: its engines may fire, its
legs touch the ground. `spec.subset(["booster"])` gives a single-stage rocket
(the recovery task flies the Nezha-9R booster this way).

## Validation

The parser reports the offending field: unknown keys, missing required
fields, impossible tank volumes, engine indices out of range, unknown catalogue
parts. The design report warns about lift-off T/W below 1.15, aerodynamic
instability, vacuum nozzles at lift-off and landing engines that cannot hover.
