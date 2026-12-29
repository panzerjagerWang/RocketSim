# SPDX-License-Identifier: BSD-3-Clause
"""Command line of RocketSim.

    python -m rocketsim list
    python -m rocketsim report nezha_9r
    python -m rocketsim draw nezha_9r --out nezha_9r.png
    python -m rocketsim urdf nezha_9r --out nezha_9r.urdf
    python -m rocketsim run recovery --preset landing_burn --episodes 16 --record ep.json --plot ep.png
    python -m rocketsim train recovery --preset terminal --out runs/rec --steps 2e6
    python -m rocketsim imitate recovery --preset landing_burn --out runs/rec_bc
    python -m rocketsim curves runs/rec runs/rec_bc --out curves.png
    python -m rocketsim plan --preset grand_tour --plot tour.png
    python -m rocketsim flyto jupiter --arrive orbit --plot jupiter.png
    python -m rocketsim flyto mars --method hoc_ga --budget 600 --workers 6
    python -m rocketsim benchmark --episodes 16 --out benchmark.md
    python -m rocketsim web --port 8790
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time

import numpy as np


def _json(o):
    return json.dumps(o, indent=1, default=lambda x: x.tolist() if hasattr(x, "tolist") else str(x))


def cmd_list(a):
    from .tasks import get_class, names
    from .vehicle.spec import available
    print("rockets:", ", ".join(available()))
    for n in names():
        c = get_class(n)
        print(f"task {n:<9} presets: {', '.join(c.PRESETS)}")


def cmd_report(a):
    from .vehicle.model import VehicleModel
    from .vehicle.report import format_report, performance_report
    vm = VehicleModel(a.rocket)
    rep = performance_report(vm)
    print(_json(rep) if a.json else format_report(rep))


def cmd_draw(a):
    from .viz.drawing import design_figure
    print(design_figure(a.rocket, a.out or f"{pathlib.Path(a.rocket).stem}.png"))


def cmd_urdf(a):
    from .vehicle.urdf import export
    print(export(a.rocket, a.out or f"{pathlib.Path(a.rocket).stem}.urdf"))


def _policy(task, spec):
    if spec in (None, "baseline"):
        return None
    from .learn import load_policy
    return load_policy(spec)


def cmd_run(a):
    from .tasks import evaluate, make
    cfg = json.loads(a.config) if a.config else None
    policy = _policy(None, a.policy)
    preset = a.preset
    if policy is not None:
        from .learn import policy_task_args
        preset, cfg = policy_task_args(policy, a.task, preset, cfg)
    task = make(a.task, num_envs=a.envs, seed=a.seed, preset=preset, config=cfg, rocket=a.rocket)
    rec = None
    if (a.record or a.plot) and getattr(task, "sim", None) is not None and a.task not in ("deploy",):
        from .viz.record import Recorder
        rec = Recorder(task, env=0, every=a.every)
    t0 = time.time()
    res = evaluate(task, policy, episodes=a.episodes, seed=a.seed)
    print(_json(res["summary"]))
    print(f"wall {time.time() - t0:.1f} s")
    if a.json:
        pathlib.Path(a.json).write_text(_json(res))
    if rec is not None and a.record:
        from .viz.record import episode_json
        episode_json(task, rec, a.record)
        print("recorded", a.record)
    if a.plot:
        from .viz import plots
        if a.task == "launch":
            plots.plot_launch(rec, a.plot)
        elif a.task in ("recovery", "landing"):
            plots.plot_landing(rec, a.plot, pad_radius=task.world.site.pad_radius)
        elif a.task == "belt":
            plots.plot_belt(task, rec, a.plot)
        elif a.task == "route":
            plots.plot_route(task, task.plan(), a.plot)
        elif a.task == "deploy":
            plots.plot_deploy(task, a.plot)
        print("plot", a.plot)


def cmd_train(a):
    if a.algo in ("sac", "td3"):
        from .learn.offpolicy import train as train_off
        train_off(a.task, a.preset, a.out, a.algo, a.steps, a.envs, a.seed,
                  json.loads(a.config) if a.config else None, lr=a.lr, gamma=a.gamma, utd=a.utd,
                  demos=a.demos, demo_frac=a.demo_frac, bc_coef=a.bc_coef, eval_every=a.eval_every,
                  threads=a.threads)
        return
    from .learn.ppo import train
    train(a.task, a.preset, a.out, a.steps, a.envs, a.rollout, lr=a.lr, gamma=a.gamma, seed=a.seed,
          threads=a.threads, eval_every=a.eval_every, config=json.loads(a.config) if a.config else None,
          init=a.init, init_std=a.init_std, vf_warmup=a.vf_warmup, target_kl=a.target_kl, bc_coef=a.bc_coef)


def cmd_imitate(a):
    from .learn.imitation import dagger
    dagger(a.task, a.preset, a.out, a.iterations, a.steps, a.envs, seed=a.seed,
           config=json.loads(a.config) if a.config else None, throttle_weight=a.throttle_weight)


def cmd_plan(a):
    from .planning.route import verify_nbody
    from .tasks import make
    task = make("route", num_envs=1, preset=a.preset, config=json.loads(a.config) if a.config else None,
                rocket=a.rocket)
    plan = task.plan(a.planner, verbose=True)
    s = plan.summary()
    s["nbody_check"] = verify_nbody(task.problem, plan) if plan.legs else []
    print(_json(s))
    if a.plot:
        from .viz.plots import plot_route
        print("plot", plot_route(task, plan, a.plot))


def cmd_flyto(a):
    from .planning.min_fuel import FlyTo, best_verified, plan_min_fuel, report, summarize
    system = a.system
    if system.endswith((".yaml", ".yml")):
        import yaml
        system = yaml.safe_load(pathlib.Path(system).read_text())

    def epoch(x):
        try:
            return float(x)
        except ValueError:
            return x

    arrive = tuple(a.arrive.split(","))
    via = None if a.via is None else [] if a.via == "none" else a.via.split(",")
    req = FlyTo(a.dest, arrive, system=system, start=a.start, rocket=a.rocket, park_altitude=a.park_altitude * 1e3,
                window=tuple(epoch(x) for x in a.window) if a.window else None,
                max_days=a.max_years * 365.25 if a.max_years else None, via=via, max_flybys=a.max_flybys,
                dt_days=a.dt_days, candidates=a.candidates, workers=a.workers, seed=a.seed)
    if a.method != "esls" and not a.budget:
        sys.exit(f"--method {a.method} needs --budget (CPU seconds of its search)")
    try:
        if a.method == "esls":
            res = plan_min_fuel(req, verbose=True)
        else:
            from .planning.route_baselines import plan_baseline
            res = plan_baseline(a.method, req, a.budget, verbose=True)
    except ValueError as e:
        sys.exit(str(e))
    out = {}
    for m in arrive:
        plan, check = best_verified(res, m)
        print()
        print(report(res, m, check))
        out[m] = summarize(res.problems[m], plan, check) if plan else None
    if a.out:
        pathlib.Path(a.out).write_text(_json(out))
        print("saved", a.out)
    if a.plot and res.best(arrive[0]):
        from .viz.route_plot import plot_flyto
        print("plot", plot_flyto(res.problems[arrive[0]], res.best(arrive[0]), a.plot))


def cmd_curves(a):
    from .viz.plots import plot_training
    print(plot_training(a.runs, a.out, a.labels.split(",") if a.labels else None, title=a.title))


def cmd_benchmark(a):
    from .benchmark import run_benchmark
    run_benchmark(a.episodes, a.out, a.envs, quick=a.quick, only=a.only.split(",") if a.only else None)


def cmd_web(a):
    from .web.server import serve
    serve(a.host, a.port)


def cmd_test(a):
    import pytest
    root = pathlib.Path(__file__).resolve().parents[1]
    sys.exit(pytest.main(["-q", "-p", "no:cacheprovider", str(root / "tests")]))


def main(argv=None):
    ap = argparse.ArgumentParser(prog="rocketsim", description="RocketSim: rockets as robots")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list", help="rockets, tasks and presets").set_defaults(fn=cmd_list)
    p = sub.add_parser("report", help="design report of a rocket")
    p.add_argument("rocket")
    p.add_argument("--json", action="store_true")
    p.set_defaults(fn=cmd_report)
    p = sub.add_parser("draw", help="side-profile figure of a rocket")
    p.add_argument("rocket")
    p.add_argument("--out")
    p.set_defaults(fn=cmd_draw)
    p = sub.add_parser("urdf", help="export a rocket as a URDF robot model (links, gimbal/fin/leg joints)")
    p.add_argument("rocket")
    p.add_argument("--out")
    p.set_defaults(fn=cmd_urdf)
    p = sub.add_parser("run", help="evaluate a policy (default: the baseline autopilot) on a task")
    p.add_argument("task")
    p.add_argument("--preset")
    p.add_argument("--rocket")
    p.add_argument("--policy", default="baseline", help="'baseline' or a PPO checkpoint (.pt)")
    p.add_argument("--episodes", type=int, default=8)
    p.add_argument("--envs", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--config")
    p.add_argument("--record", help="scene JSON of env 0's first episode (web viewer)")
    p.add_argument("--plot", help="figure of env 0's first episode")
    p.add_argument("--every", type=int, default=2)
    p.add_argument("--json", help="write all episode records")
    p.set_defaults(fn=cmd_run)
    p = sub.add_parser("train", help="train PPO, SAC or TD3 on a task")
    p.add_argument("task")
    p.add_argument("--algo", default="ppo", choices=["ppo", "sac", "td3"])
    p.add_argument("--utd", type=float, default=0.25, help="SAC/TD3: gradient steps per transition")
    p.add_argument("--demos", type=int, default=0, help="SAC/TD3: transitions of the baseline in a demo buffer")
    p.add_argument("--demo-frac", type=float, default=0.25, help="SAC/TD3: share of demo samples per batch")
    p.add_argument("--preset")
    p.add_argument("--out", required=True)
    p.add_argument("--steps", type=float, default=2e6)
    p.add_argument("--envs", type=int, default=64)
    p.add_argument("--rollout", type=int, default=64)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--eval-every", type=float, default=5e5)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--config")
    p.add_argument("--init", help="start from a checkpoint, e.g. a DAgger student (imitate)")
    p.add_argument("--init-std", type=float, help="exploration std when starting from --init (e.g. 0.05)")
    p.add_argument("--vf-warmup", type=int, help="critic-only updates before the policy moves (default 10 with --init)")
    p.add_argument("--target-kl", type=float, help="stop an update's epochs beyond this KL (e.g. 0.01)")
    p.add_argument("--bc-coef", type=float, default=0.0,
                   help="PPO: pull toward the --init policy; SAC/TD3: behaviour cloning on the demos")
    p.set_defaults(fn=cmd_train)
    p = sub.add_parser("imitate", help="DAgger imitation of a mission's baseline autopilot")
    p.add_argument("task")
    p.add_argument("--preset")
    p.add_argument("--out", required=True)
    p.add_argument("--iterations", type=int, default=8)
    p.add_argument("--steps", type=int, default=20000)
    p.add_argument("--envs", type=int, default=32)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--config")
    p.add_argument("--throttle-weight", type=float, default=1.0, help="weight of the throttle in the loss")
    p.set_defaults(fn=cmd_imitate)
    p = sub.add_parser("plan", help="plan a multi-body route")
    p.add_argument("--preset", default="mars_orbit")
    p.add_argument("--planner", default="beam", choices=["beam", "greedy"])
    p.add_argument("--rocket")
    p.add_argument("--config")
    p.add_argument("--plot")
    p.set_defaults(fn=cmd_plan)
    p = sub.add_parser("flyto", help="least-propellant route to one destination (the gravity assists are searched)")
    p.add_argument("dest")
    p.add_argument("--arrive", default="orbit", help="flyby, orbit (cheapest bound orbit), circular (300 km), land; comma-separated")
    p.add_argument("--rocket", default="nezha_probe")
    p.add_argument("--system", default="solar_system", help="solar_system, trappist1 or a YAML file")
    p.add_argument("--start", help="default: earth")
    p.add_argument("--park-altitude", type=float, default=300.0, help="km")
    p.add_argument("--window", nargs=2, metavar=("FROM", "TO"), help="departure window: dates, or days past J2000; default: the next 10 years")
    p.add_argument("--max-years", type=float, help="longest flight; default: 12 years or 1.5 Hohmann times, at most 22")
    p.add_argument("--via", help="flyby bodies, comma-separated, or none; default: the heavy bodies out to the destination")
    p.add_argument("--max-flybys", type=int, help="default: 5, or 7 for a target far inside the start body's orbit")
    p.add_argument("--dt-days", type=float, help="search step; default: 1/40 of the shortest orbital period")
    p.add_argument("--candidates", type=int, default=96, help="sequences refined per arrival and grid; more finds a little more, slower")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", help="save the routes as JSON")
    p.add_argument("--plot")
    p.add_argument("--method", default="esls", choices=["esls", "hoc_ga", "enum_de"],
                   help="esls: the label-search planner (default); hoc_ga, enum_de: two-level baselines")
    p.add_argument("--budget", type=float, help="hoc_ga, enum_de: CPU seconds of the sequence search")
    p.set_defaults(fn=cmd_flyto)
    p = sub.add_parser("curves", help="learning curves of PPO and DAgger runs")
    p.add_argument("runs", nargs="+")
    p.add_argument("--out", default="curves.png")
    p.add_argument("--labels")
    p.add_argument("--title", default="training")
    p.set_defaults(fn=cmd_curves)
    p = sub.add_parser("benchmark", help="baseline results of every mission preset")
    p.add_argument("--episodes", type=int, default=16)
    p.add_argument("--envs", type=int, default=8)
    p.add_argument("--out", default="benchmark.md")
    p.add_argument("--quick", action="store_true")
    p.add_argument("--only", help="comma-separated task:preset[:baseline] keys, e.g. launch:sso,belt:main_belt:planner")
    p.set_defaults(fn=cmd_benchmark)
    p = sub.add_parser("web", help="rocket builder and 3-D mission viewer in the browser")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8790)
    p.set_defaults(fn=cmd_web)
    sub.add_parser("test", help="run the test suite").set_defaults(fn=cmd_test)
    a = ap.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
