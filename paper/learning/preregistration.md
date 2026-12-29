# Pre-registration: learning track (written 2026-11-19 23:17 JST, before any run below)

## Question

How far do standard learners get on RocketSim's powered-descent tasks, against the reference autopilot of each
task, with the same budget and protocol for every learner?

## Tasks (control period = the preset's default, decimation 5 at dt 0.02 s, 10 Hz)

- recovery:terminal — Falcon-9-class booster, landing burn from 1.3 to 1.7 km onto a pad.
- recovery:ship_terminal — Starship-class ship on its centre engine from 250 to 350 m onto the tower's arms
  (catch window 3 m, 2 m/s down, 1 m/s sideways, 5 deg tilt; tower 17 m north of the arms). New preset of
  2026-11-19; reference autopilot 48/48 on seeds 1 to 3, replayed through the action interface 16/16 on seed 1.
- landing:moon_terminal — lunar lander, terminal descent with hazard avoidance.

## Learners (three training seeds each: 0, 1, 2; network 2 x 256 for every learner)

| learner | budget | settings |
|---|---|---|
| PPO | 4 M env steps, 64 envs | gamma 0.995, lr 3e-4 |
| SAC | 1 M env steps, 32 envs | gamma 0.995, utd 0.25 |
| TD3 + demonstrations + BC | 1 M env steps, 32 envs | 100 k autopilot transitions, demo share 0.25, BC 1 |
| DAgger | 12 iterations x 30 k labelled states, 32 envs | throttle weight 1 |
| DAgger then PPO | 3 M env steps from the DAgger student | init std 0.05, critic warm-up 100, lr 3e-5, target KL 0.01, pull to the student 10 |

Checkpoint: best.pt (selected on the trainers' own validation seeds 10000 + seed). Training seeds 0 to 2 (DAgger
iterations use seed + iteration, demonstrations seed + 1); validation seeds 10000 to 10002.

## Evaluation

Test seeds 101, 102, 103, 16 environments each (48 episodes per policy), one episode per environment, deterministic
actions (scripts/eval_policy_once.py). The reference autopilot (scripts/eval_once.py) and its replay through the
action interface (scripts/eval_policy_once.py ... replay) fly the same 48 episodes.

## Families (exact McNemar on discordant episodes, Holm within each family)

- F1 (one per task, 5 tests): each learner against the reference autopilot. The three training seeds' policies are
  each paired with the autopilot on the same 48 episodes, 144 pairs per learner.
- F2 (one per task, 1 test): the autopilot replayed through the action interface against the autopilot.

Reported for every learner and seed: successes out of 48; mean and range over the three seeds; miss distance and
touchdown speed on the episodes both the learner and the autopilot completed. All outcomes are reported, including
zero successes.
