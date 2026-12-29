# Tutorial — Rockets as robots: build a rocket, fly six missions

RocketSim treats a rocket like a robot. Its description file is the
rocket's URDF: stages are links; engine gimbals, fins and landing legs are
joints; throttles, gimbals, fins, RCS and discrete events (staging, fairing
jettison, payload release, legs, parachute) are actuators. The simulator turns
the file into a 6-DOF variable-mass model and flies it through six missions:
launch, satellite deployment, booster recovery, landing on other worlds,
multi-body route planning and an asteroid-belt traverse.

No ROS, Gazebo, Isaac or GPU is needed; PPO uses PyTorch (CPU is enough).

```bash
cd RocketSim
./rocketsim.sh list
./rocketsim.sh test                 # ~45 physics, mission and learning checks, a few minutes
```

## 1. Look at a rocket

```bash
./rocketsim.sh report nezha_9r
./rocketsim.sh draw nezha_9r --out /tmp/9r.png
./rocketsim.sh urdf nezha_9r --out /tmp/9r.urdf && check_urdf /tmp/9r.urdf
```

The report gives, per flight configuration, the ignition and burnout masses,
burn time, thrust-to-weight, vacuum delta-v, centre of mass, centre of pressure
and static margin, plus warnings. For Nezha-9R (Falcon-9-class figures):
545.5 t at lift-off, T/W 1.42, booster 147 s / 3.9 km/s, upper stage 374 s /
6.9 km/s, aerodynamically unstable (−4.9 calibres) like the real vehicle —
it flies on thrust vectoring.

## 2. Build your own

Copy `rockets/nezha_hopper.yaml` (a small vertical-landing test vehicle) and
change it: tank load, number and type of engines, leg span, grid fins. The
format is documented in `docs/rocket_description_format.md`;
errors name the offending field. Run the report again until the warnings are
the ones you accept, then fly it:

```bash
./rocketsim.sh run recovery --preset terminal --rocket my_hopper.yaml \
  --config '{"stage": "hopper", "world": {"site": {"pad_radius": 10}}, "start": {"alt": [700, 900],
             "vel_u": [-45, -30], "pos_e": [-60, 60], "pos_n": [-60, 60], "propellant": [1500, 2000]}}' \
  --episodes 8 --record /tmp/hop.json --plot /tmp/hop.png
```

## 3. The missions

| mission | try | baseline |
|---|---|---|
| launch | `./rocketsim.sh run launch --preset leo_reusable --envs 4 --episodes 4 --plot /tmp/launch.png` | gravity turn, max-Q throttling, PEG-like upper stage: 199 × 201 km |
| deployment | `./rocketsim.sh run deploy --preset constellation --plot /tmp/sats.png` | Hohmann + phasing: six satellites, 1.2° slot error |
| recovery | `./rocketsim.sh run recovery --preset droneship --record /tmp/asds.json` | landing burn with E-guidance whose tilt is solved on the aerodynamic model: 100 % on a heaving deck (seeds 1–3); `rtls_full` flies back to the pad from separation (96 %) |
| other worlds | `./rocketsim.sh run landing --preset moon_terminal --plot /tmp/moon.png` | gated descent with lidar hazard avoidance: 100 % |
| routes | `./rocketsim.sh plan --preset grand_tour --plot /tmp/tour.png` | beam search + refinement: Earth 1976 → J → S → U → N 1990 |
| asteroid belt | `./rocketsim.sh run belt --preset main_belt --plot /tmp/belt.png` | look-ahead on the radar tokens: 96 % (coasting 23 %) |

Every preset and its success rule is described in
`docs/missions.md`; `./rocketsim.sh benchmark` regenerates the
full table.

## 4. Learn

```bash
./rocketsim.sh train landing --preset moon_terminal --out /tmp/moon --steps 3e6               # PPO
./rocketsim.sh train landing --preset moon_terminal --algo td3 --demos 100000 --bc-coef 1     --out /tmp/moon_td3 --steps 1e6 --envs 32                                                   # TD3 + demonstrations
./rocketsim.sh imitate landing --preset moon_terminal --out /tmp/moon_bc --iterations 12       # DAgger
./rocketsim.sh run landing --preset moon_terminal --policy /tmp/moon_bc/best.pt --episodes 32
./rocketsim.sh curves /tmp/moon /tmp/moon_td3 /tmp/moon_bc --out /tmp/curves.png
```

The paper's results of every learner on `moon_terminal`, `recovery:terminal` and `recovery:ship_terminal`
are listed in docs/learning.md.

or, from any Gymnasium library:

```python
import gymnasium as gym, rocketsim.learn.gym_env
env = gym.make("RocketSim/Belt-v0", preset="main_belt")
```

## 5. Watch it

```bash
./rocketsim.sh web
```

Open <http://localhost:8790>: build a rocket with the quick-builder form (it
writes the YAML for you; a two-stage default flies to a 198 km orbit with the
launch baseline) or edit YAML on the left, see the report and the 3-D
model, fly a mission on the server, replay it in 3-D; saved scenes from
`--record` under `runs/` appear in the Replay tab.

For a launch-webcast style replay of a launch, booster return or landing:

```bash
./rocketsim.sh run recovery --preset asds_full --envs 1 --episodes 1 --record runs/asds.json
# then open http://localhost:8790/viewer?episode=asds.json&cam=track
```

Cameras `track` (ground camera with a long lens), `onboard` (on the stage,
looking aft), `chase` and `wide`; the overlay shows stage speed and altitude,
lit engines, propellant, the mission timeline and the physics readouts.

## Honest limits

Engines and vehicles use rounded public class figures; aerodynamics are
engineering models (slender body + crossflow + plates), not CFD; liquids do not
slosh; the bodies are rigid; ephemerides are the JPL approximate elements
(arc-minute level); the route model is patched conics with an N-body check;
the dense rock fields are a stress test, far denser than the real main belt.
`docs/physics.md` lists every assumption and the checks that
pin the models down.
