# SPDX-License-Identifier: BSD-3-Clause
"""Browser workbench: build a rocket, check its design, fly a mission, replay it in 3-D.

    python -m rocketsim web --port 8790      # then open http://127.0.0.1:8790

Endpoints (JSON):
    GET  /api/rockets                 names of the rockets in rockets/
    GET  /api/rocket/{name}           YAML text of a rocket
    GET  /api/catalog                 parts catalogue
    POST /api/analyze  {yaml}         design report + 3-D geometry (or the validation error)
    GET  /api/tasks                   missions and presets
    POST /api/run      {task, preset, yaml?, rocket?, policy?}   -> {job}
    POST /api/plan     {preset, yaml?}                           -> {job}
    GET  /api/job/{id}                status / result of a background job
    GET  /api/episodes                saved scene files (runs/)
    GET  /api/episode?path=...        one saved scene
"""
from __future__ import annotations

import json
import os
import pathlib
import threading
import time
import traceback
import uuid

import numpy as np

STATIC = pathlib.Path(__file__).resolve().parent / "static"
RUNS = pathlib.Path(os.environ.get("ROCKETSIM_RUNS") or pathlib.Path(__file__).resolve().parents[2] / "runs")


def _clean(o):
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, np.ndarray):
        return _clean(o.tolist())
    if isinstance(o, (np.floating, float)):
        v = float(o)
        return v if np.isfinite(v) else None
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


def _spec_from(body: dict):
    import yaml
    from ..vehicle.spec import load, parse
    if body.get("yaml"):
        return parse(yaml.safe_load(body["yaml"]), source="<web>")
    return load(body.get("rocket", "nezha_9r"))


def analyze(body: dict) -> dict:
    from ..vehicle.model import VehicleModel
    from ..vehicle.report import performance_report
    from ..viz.record import _rocket_geometry
    try:
        spec = _spec_from(body)
        vm = VehicleModel(spec)
    except Exception as exc:  # validation errors are user-facing
        return {"ok": False, "error": str(exc)}
    return _clean({"ok": True, "report": performance_report(vm), "geometry": _rocket_geometry(vm)})


JOBS: dict[str, dict] = {}


def _job(fn, *args):
    jid = uuid.uuid4().hex[:10]
    JOBS[jid] = {"status": "running", "started": time.time(), "result": None, "error": None}

    def work():
        try:
            JOBS[jid]["result"] = _clean(fn(*args))
            JOBS[jid]["status"] = "done"
        except Exception as exc:
            JOBS[jid]["status"] = "error"
            JOBS[jid]["error"] = f"{exc}\n{traceback.format_exc(limit=4)}"

    threading.Thread(target=work, daemon=True).start()
    return jid


def run_mission(body: dict) -> dict:
    from ..tasks import evaluate, make
    from ..viz.record import Recorder, episode_json
    name = body["task"]
    preset = body.get("preset") or None
    rocket = None
    if body.get("yaml"):
        import yaml
        rocket = yaml.safe_load(body["yaml"])
    policy, config = None, None
    if body.get("policy") and body["policy"] != "baseline":
        from ..learn import load_policy, policy_task_args
        policy = load_policy(body["policy"])
        preset, config = policy_task_args(policy, name, preset, None)
    task = make(name, num_envs=1, seed=int(body.get("seed", 0)), preset=preset, config=config, rocket=rocket)
    if name == "route":
        plan = task.plan()
        return {"kind": "route", "summary": plan.summary(), "scene": route_scene(task, plan)}
    if name == "deploy":
        res = evaluate(task, policy, episodes=1, seed=int(body.get("seed", 0)))
        return {"kind": "deploy", "summary": res["summary"], "episode": res["episodes"][0],
                "scene": deploy_scene(task)}
    every = {"launch": 4, "recovery": 2, "landing": 2, "belt": 2}.get(name, 2)
    rec = Recorder(task, env=0, every=every)
    task.autoreset = False
    res = evaluate(task, policy, episodes=1, seed=int(body.get("seed", 0)))
    # Saved under runs/web so the webcast viewer can open it.
    rel = f"web/{name}_{preset or 'default'}_s{int(body.get('seed', 0))}_{uuid.uuid4().hex[:6]}.json"
    scene = episode_json(task, rec, RUNS / rel)
    return {"kind": "episode", "summary": res["summary"], "episode": res["episodes"][0], "scene": scene,
            "saved": rel}


def route_scene(task, plan) -> dict:
    sys_ = task.system
    scale = 1.495978707e11 if sys_.central.name == "sun" else 1e9
    orbits = {}
    t0 = plan.legs[0].t_dep if plan.legs else task.problem.window[0]
    for name in sys_.primaries():
        T = sys_.period(name)
        ts = t0 + np.linspace(0, T, 180)
        orbits[name] = {"pts": (sys_.position(name, ts) / scale).round(4).tolist(), "color": sys_.body(name).color}
    arcs = [(a / scale).round(4).tolist() for a in plan.trajectory(sys_, 120)]
    legs = [{"from": l.frm, "to": l.to, "t_dep": l.t_dep, "t_arr": l.t_arr,
             "p_dep": (sys_.position(l.frm, l.t_dep) / scale).tolist(),
             "p_arr": (sys_.position(l.to, l.t_arr) / scale).tolist()} for l in plan.legs]
    return {"frame": "helio", "unit": "AU" if scale > 1e10 else "Gm", "central": sys_.central.name,
            "central_color": sys_.central.color, "orbits": orbits, "arcs": arcs, "legs": legs}


def deploy_scene(task) -> dict:
    from ..orbits import kepler
    sim = task.sim
    i = 0
    ks = np.nonzero(task.released[i])[0]
    sats = []
    if len(ks):
        r, v = kepler.propagate(task.sat_r[i, ks], task.sat_v[i, ks], sim.t[i] - task.sat_t[i, ks], task.mu)
        for k, rr, vv in zip(ks, r, v):
            sats.append({"k": int(k), "orbit": (kepler.sample_orbit(rr, vv, task.mu, 160) / 1e3).round(1).tolist(),
                         "pos": (rr / 1e3).tolist()})
    return {"frame": "orbit", "body_radius_km": task.R / 1e3, "satellites": sats}


def serve(host: str = "127.0.0.1", port: int = 8790):
    from fastapi import FastAPI, HTTPException
    from fastapi.responses import FileResponse, JSONResponse
    from fastapi.staticfiles import StaticFiles
    import uvicorn

    from ..tasks import get_class, names
    from ..vehicle import catalog
    from ..vehicle.spec import ROCKET_DIR, available

    app = FastAPI(title="RocketSim")
    app.mount("/static", StaticFiles(directory=str(STATIC)), name="static")
    # Optional large assets kept out of the source tree (planet maps for the route viewer): ROCKETSIM_ASSETS=<dir>.
    if os.environ.get("ROCKETSIM_ASSETS"):
        app.mount("/assets", StaticFiles(directory=os.environ["ROCKETSIM_ASSETS"]), name="assets")

    @app.middleware("http")
    async def revalidate(request, call_next):
        # Pages and scripts are edited in place: browsers must revalidate them
        # (without this, heuristic caching keeps running an old webcast.js).
        response = await call_next(request)
        response.headers.setdefault("Cache-Control", "no-cache")
        return response

    @app.get("/")
    def index():
        return FileResponse(STATIC / "index.html")

    @app.get("/viewer")
    def viewer():
        return FileResponse(STATIC / "viewer.html")

    @app.get("/api/rockets")
    def rockets():
        return available()

    @app.get("/api/rocket/{name}")
    def rocket(name: str):
        p = ROCKET_DIR / f"{name}.yaml"
        if not p.exists():
            raise HTTPException(404, "unknown rocket")
        return {"name": name, "yaml": p.read_text(encoding="utf-8")}

    @app.get("/api/catalog")
    def cat():
        return _clean(catalog.catalogue())

    @app.post("/api/analyze")
    def an(body: dict):
        return JSONResponse(analyze(body))

    @app.get("/api/tasks")
    def tasks():
        return {n: {"presets": list(get_class(n).PRESETS), "doc": (get_class(n).__module__)} for n in names()}

    @app.post("/api/run")
    def run(body: dict):
        return {"job": _job(run_mission, body)}

    @app.post("/api/plan")
    def plan(body: dict):
        return {"job": _job(run_mission, {"task": "route", **body})}

    @app.get("/api/job/{jid}")
    def job(jid: str):
        if jid not in JOBS:
            raise HTTPException(404, "unknown job")
        j = JOBS[jid]
        return JSONResponse({"status": j["status"], "elapsed": time.time() - j["started"], "result": j["result"],
                             "error": j["error"]})

    @app.get("/api/episodes")
    def episodes():
        if not RUNS.exists():
            return []
        return sorted(str(p.relative_to(RUNS)) for p in RUNS.rglob("*.json") if p.stat().st_size < 50e6
                      and p.name not in ("meta.json", "history.json"))

    @app.get("/api/episode")
    def episode(path: str):
        p = (RUNS / path).resolve()
        if RUNS.resolve() not in p.parents:
            raise HTTPException(403, "outside the runs directory")
        return JSONResponse(json.loads(p.read_text()))

    print(f"RocketSim workbench on http://{host}:{port}")
    uvicorn.run(app, host=host, port=port, log_level="warning")
