# Learning with the missions

## Batched API

```python
from rocketsim.tasks import make, evaluate
task = make("belt", num_envs=64, seed=0, preset="main_belt")
obs, _ = task.reset(seed=0)                 # (64, obs_dim) float32
obs, r, term, trunc, info = task.step(a)    # a: (64, act_dim) in [-1, 1]
```

* `task.observation_space`, `task.action_space` are `Box`es (`.to_gymnasium()`).
* Same-step auto-reset; `info["final_obs"]`, `info["episode"]` (return, length,
  outcome, mission metrics) for the finished environments.
* `task.cfg` is the whole task definition (a dict; presets are dict overrides),
  stored with every training run.
* Domain randomisation: initial states, propellant, thrust/Isp/aero scales,
  wind direction and strength, terrain tiles, rock fields and densities.

## Gymnasium

```python
import gymnasium as gym
import rocketsim.learn.gym_env          # registers RocketSim/<Task>-v0
env = gym.make("RocketSim/Landing-v0", preset="moon_terminal")
```

`RocketVectorEnv(task, num_envs)` exposes a whole batch with the vector API.

## Algorithms

```bash
./rocketsim.sh train landing --preset moon_terminal --out runs/moon_ppo --steps 4e6 --gamma 0.995 --config '{"decimation": 6}'
./rocketsim.sh train landing --preset moon_terminal --algo sac --out runs/moon_sac --steps 1e6 --envs 32
./rocketsim.sh train landing --preset moon_terminal --algo td3 --demos 100000 --bc-coef 1 --out runs/moon_td3d
./rocketsim.sh imitate landing --preset moon_terminal --out runs/moon_bc --iterations 12 --steps 30000
./rocketsim.sh run landing --preset moon_terminal --policy runs/moon_sac/best.pt --episodes 32
./rocketsim.sh curves runs/moon_ppo runs/moon_sac runs/moon_bc --out curves.png
```

Every trainer writes `best.pt`, `last.pt`, `progress.csv`, `history.json` and
`meta.json` (the full task config and the hyper-parameters) to its run
directory; `learn.load_policy` loads any of the checkpoints for `run`, the
workbench and `tasks.evaluate`.

* **PPO** (`learn/ppo.py`): Gaussian policy (2 × 256 tanh MLP, learned
  log-std), separate value network, running observation normalisation, GAE
  (λ 0.95), clipped surrogate, value bootstrap on time-limit truncation,
  linear learning-rate decay; optional `--target-kl` early stop.
* **SAC / TD3** (`learn/offpolicy.py`, `--algo sac|td3`): twin Q networks,
  tanh-squashed actor (SAC with automatic entropy temperature; TD3 with target
  smoothing and delayed actor updates), replay buffer fed by all environments
  at once with `--utd` gradient steps per transition. `--demos N` records N
  transitions of the baseline autopilot through the policy's own action
  interface into a separate demonstration buffer that makes up `--demo-frac`
  of every batch (DDPGfD); `--bc-coef` adds behaviour cloning on those samples
  to the actor loss, scaled by the mean |Q| (TD3+BC).
* **DAgger** (`learn/imitation.py`, `imitate`): `expert_actions` maps the
  baseline autopilot's command back into the normalised action; the student
  rolls out a mixture with the teacher, every visited state is labelled by the
  teacher and the policy mean is regressed on the aggregate. The checkpoint
  has the PPO format.

## Fine-tuning an imitation policy with PPO

```bash
./rocketsim.sh train landing --preset moon_terminal --init runs/moon_bc/best.pt --init-std 0.05     --vf-warmup 100 --lr 3e-5 --gamma 0.995 --target-kl 0.01 --bc-coef 10 --out runs/moon_ft
```

`--init` loads the policy and its observation normaliser (frozen from then
on); the first `--vf-warmup` updates fit only the critic; `--init-std` sets the
exploration noise; `--bc-coef` pulls the policy mean toward the initial policy.
Landing tolerates little noise (`scripts/noise_sensitivity.py` measures it), and without the pull toward the
student PPO tends to unlearn the landing.

## Engine on/off in the landing actions

A landing engine has a minimum throttle and a finite number of ignitions, so
the recovery and landing tasks read the throttle action through a switch with
hysteresis (`tasks/common.py: throttle_from_action`):

| engine | action | result |
|---|---|---|
| off | a ≤ 0.25 | stays off |
| off | a > 0.25 | lights |
| lit | a < −0.5 | shuts down |
| lit | −0.5 ≤ a ≤ 0.5 | minimum throttle |
| lit | 0.5 < a ≤ 1 | linear to full throttle |

The teacher's actions for imitation are −1 (off) and 0.5 … 1 (lit), a full
unit away from the shutdown threshold. Two simpler maps failed in practice:

* `[-1, 1] → [0, 1]` linearly makes "off" a sliver at −1. Gaussian exploration
  around "off" used all four ignitions of a Nezha-9R centre engine within 40
  control steps, and a DAgger student that outputs −0.98 instead of −1 lit the
  engine at the top of the descent.
* `a ≤ 0` off, `0 < a ≤ 1` minimum … full (LunarLanderContinuous) puts the
  teacher's minimum-throttle action next to the boundary: exploration
  noise then switches the engine off.

## Reward knobs worth studying

* Recovery / landing: `reward.style = potential | velocity_field`. The default
  potential penalises speed relative to the speed allowed at the current
  distance (`v_floor + distance / glide_time`): a plain distance + speed
  potential teaches policies to dive at the pad and crash (observed with PPO).
  A soft-touch bonus (`touch`) rewards gentle first contact. The control
  period (`decimation`) and γ matter: landings last 50–100 s.
* Recovery / landing: running out of time is a failed landing
  (`reward.timeout_failure`, default true: terminated with the failure
  penalty; the time fraction is in the observation). As a truncation, a policy
  that hovers until the clock runs out would never be penalised.
* Belt: progress scale vs collision penalty (risk appetite), sensor noise
  (`noisy_radar`), token count.
* Deployment: delta-v weight vs slot accuracy; decision budget.
* Route: visit bonus vs delta-v weight; the planner is a strong baseline to
  imitate or improve on.

## Reference results

Landings out of 144 test episodes (three training seeds, 48 episodes each on seeds 101 to 103), from the paper.
The two autopilot rows fly 48 episodes. The run records are in `paper/learning/runs`.

| method | booster landing | ship tower catch | lunar landing |
|---|---|---|---|
| reference autopilot (of 48) | 48 | 48 | 48 |
| autopilot through the action interface (of 48) | 48 | 48 | 47 |
| PPO, 4 M steps | 0 | 0 | 0 |
| SAC, 1 M steps | 0 | 0 | 0 |
| TD3+BC, 1 M steps, 100 k demonstrations | 4 | 4 | 28 |
| DAgger, 12 iterations | 23 | 144 | 117 |
| DAgger, then PPO for 3 M steps | 36 | 144 | 127 |

The presets are `recovery:terminal`, `recovery:ship_terminal` and `landing:moon_terminal`. Rebuild the table with
`python paper/scripts/learning_table.py paper/learning/runs out.json`.
