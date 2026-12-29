# RocketSim: A Batched Rocket Simulator for Learning Powered Flight From Launch to Tower Catch

Jiaqing Wang†\*, Kaixuan Han†, Ruixuan Hu. Shanghai Jiao Tong University. († equal contribution, \* corresponding author)

[Project page](https://panzerjagerwang.github.io/RocketSim/) · [Paper (PDF)](docs/paper/RocketSim.pdf) · [Supplement](docs/paper/RocketSim_supplement.pdf) · [Video](https://panzerjagerwang.github.io/RocketSim/#video)

![RocketSim missions](docs/img/fig1.jpg)

RocketSim describes a rocket the way a robot is described. Stages are links, gimbals, fins and legs are joints, and
engines, thrusters and staging events are actuators. It steps batches of six-degree-of-freedom variable-mass rockets with
engine transients, aerodynamics at any angle of attack, propellant slosh and bending. Six missions (launch, satellite
deployment, booster and ship recovery, planetary landing, route planning and a debris belt) come with a learning
interface and reference autopilots, among them tower catches modeled on Starship flight 15.

## Install

Python 3.10 or newer. The simulator itself needs only NumPy, SciPy, PyYAML and Matplotlib.

```bash
git clone https://github.com/panzerjagerWang/RocketSim && cd RocketSim
pip install -e ".[learn,web,test]"
./rocketsim.sh list                                                    # rockets, tasks and presets
./rocketsim.sh run recovery --preset ship_catch --episodes 16 --envs 16 --seed 1 --record ship.json
./rocketsim.sh web                                                     # viewer at http://127.0.0.1:8790
python paper/scripts/catch_table.py                                    # tower-catch counts of the paper
python paper/scripts/learning_table.py paper/learning/runs out.json    # learning table of the paper
./rocketsim.sh test                                                    # test suite
```

`./rocketsim.sh` runs the package from this folder without an installation; set `ROCKETSIM_PY` to choose the interpreter.

## Use as a learning environment

```python
from rocketsim.tasks import make
task = make("recovery", num_envs=64, seed=0, preset="ship_terminal")
obs, _ = task.reset(seed=0)
obs, reward, terminated, truncated, info = task.step(actions)   # (64, act_dim) in [-1, 1]
```

```bash
./rocketsim.sh imitate recovery --preset ship_terminal --out runs/ship_dagger --iterations 12 --steps 30000
./rocketsim.sh train landing --preset moon_terminal --out runs/moon_ppo --steps 4e6 --gamma 0.995
```

## Results of the paper

| Method | Booster landing | Ship tower catch | Lunar landing |
|---|---|---|---|
| Reference autopilot (of 48) | 48 | 48 | 48 |
| PPO (of 144) | 0 | 0 | 0 |
| SAC (of 144) | 0 | 0 | 0 |
| TD3+BC (of 144) | 4 | 4 | 28 |
| DAgger (of 144) | 23 | 144 | 117 |
| DAgger then PPO (of 144) | 36 | 144 | 127 |

In still air the reference autopilots caught 227 of 240 boosters and 1,037 of 1,040 ships. The simulated ascents matched
seven Falcon 9 flights with a mean error of 4.3% in altitude and in speed.

## Layout

| Path | Content |
|---|---|
| `rocketsim/` | simulator, autopilots, tasks, learners, web viewer |
| `rockets/` | rocket descriptions (YAML) |
| `docs/` | [physics](docs/physics.md), [missions](docs/missions.md), [learning](docs/learning.md), [tutorial](docs/tutorial.md), [description format](docs/rocket_description_format.md), project page |
| `scripts/` | evaluation, telemetry comparison and calibration scripts |
| `paper/catches`, `paper/observer` | episode records of the tower catches, with and without the observer |
| `paper/learning`, `paper/policies` | training and test records of all learners, trained policies |
| `paper/telemetry`, `paper/flight15` | comparison with the Falcon 9 telemetry and the flight 15 timeline |
| `paper/timing` | computation times on a desktop core and an Orin NX |

Large meshes and texture maps are not included. The web viewer works without them; the path-traced orbit, route and catch
views look for them in the folder named by `ROCKETSIM_ASSETS`.

## Limitations

RocketSim is one simulator. Its slosh, bending and high-incidence aerodynamic models have been checked against flight data
only through the ascent telemetry and the flight 15 timeline. The Starship-class vehicles use published class-level values
and labeled assumptions. No learned policy has flown on hardware. Do not use it for the safety assessment of a real vehicle.

## Citation

```bibtex
@misc{wang2026rocketsim,
  title  = {RocketSim: A Batched Rocket Simulator for Learning Powered Flight From Launch to Tower Catch},
  author = {Wang, Jiaqing and Han, Kaixuan and Hu, Ruixuan},
  year   = {2026},
  note   = {Preprint. https://panzerjagerwang.github.io/RocketSim/}
}
```

## License

BSD-3-Clause, see [LICENSE](LICENSE). Bundled third-party files and data sources are listed in [THIRD_PARTY.md](THIRD_PARTY.md).
