# SPDX-License-Identifier: BSD-3-Clause
"""Shared helpers for the missions: world/vehicle construction, action
decoding, observation pieces and domain randomisation."""
from __future__ import annotations

import functools

import numpy as np

from ..celestial import bodies
from ..celestial.terrain import Platform, Site, Terrain, terrain_preset
from ..control.attitude import AttitudeController
from ..mathx import quat_rotate, unit
from ..sim.simulator import Command
from ..sim.world import WindModel, World
from ..vehicle.model import VehicleModel
from ..vehicle.spec import load
from .base import rng_range


@functools.lru_cache(maxsize=32)
def _vehicle_cached(key: str, stages: tuple | None):
    spec = load(key)
    if stages:
        spec = spec.subset(list(stages))
    return VehicleModel(spec)


def vehicle(rocket, stages: list[str] | None = None) -> VehicleModel:
    """VehicleModel for a rocket name/path/dict, optionally a subset of its stages.
    Named rockets are cached (models are read-only once built)."""
    if isinstance(rocket, VehicleModel):
        return rocket
    if isinstance(rocket, str):
        return _vehicle_cached(rocket, tuple(stages) if stages else None)
    spec = load(rocket)
    if stages:
        spec = spec.subset(stages)
    return VehicleModel(spec)


def make_site(cfg: dict | None, seed: int = 0) -> Site | None:
    if not cfg:
        return None
    cfg = dict(cfg)
    terrain = None
    tcfg = cfg.pop("terrain", None)
    if tcfg:
        if isinstance(tcfg, str):
            terrain = Terrain(terrain_preset(tcfg), tiles=int(cfg.pop("tiles", 4)), seed=seed)
        else:
            tcfg = dict(tcfg)
            base = terrain_preset(tcfg.pop("preset", "flat"))
            for k, v in tcfg.items():
                setattr(base, k, v)
            terrain = Terrain(base, tiles=int(cfg.pop("tiles", 4)), seed=seed)
    else:
        cfg.pop("tiles", None)
    plat = cfg.pop("platform", None)
    platform = Platform(**plat) if isinstance(plat, dict) else (Platform() if plat else None)
    return Site(terrain=terrain, platform=platform, **cfg)


def make_world(cfg: dict, seed: int = 0) -> World:
    body = bodies.get(cfg.get("body", "earth"))
    site = make_site(cfg.get("site"), seed)
    wind = WindModel(**cfg["wind"]) if cfg.get("wind") else WindModel()
    return World(body, site, theta0=float(cfg.get("theta0", 0.0)), wind=wind,
                 use_j2=bool(cfg.get("use_j2", True)))


def apply_dispersions(sim, rng: np.random.Generator, mask: np.ndarray, cfg: dict):
    """Per-environment plant randomisation (thrust, Isp, aero, wind, gusts)."""
    n = int(mask.sum())
    d = cfg.get("dispersions", {})
    sim.thrust_scale[mask] = 1.0 + rng.normal(0.0, d.get("thrust", 0.0), n)
    sim.isp_scale[mask] = 1.0 + rng.normal(0.0, d.get("isp", 0.0), n)
    sim.aero_scale[mask] = 1.0 + rng.normal(0.0, d.get("aero", 0.0), n)
    if "wind_scale" in d:
        sim.wind_scale[mask] = rng_range(rng, d["wind_scale"], n)
    if "wind_direction_deg" in d:
        sim.wind_dir[mask] = np.radians(rng_range(rng, d["wind_direction_deg"], n))
    eo = d.get("engine_out")
    if eo:
        # One engine of the first stage's outer ring fails (shuts down for good) at a
        # random time after the episode starts, with probability prob (Falcon 9 CRS-1:
        # an outer Merlin lost at T+79 s, the primary payload still reached orbit).
        # "group" (a throttle-group name) draws from that group's off-axis engines
        # instead, "min_radius" only from engines that far off the axis [m], and "count"
        # fails that many different ones at the same time (engines that do not relight
        # for a boostback).
        e = sim.vm.engines
        pool = sim.vm.eng_active[0] & (np.linalg.norm(e.pos[:, 1:], axis=1) > eo.get("min_radius", 1e-3))
        if eo.get("group") is not None:
            pool &= e.groups[:, sim.vm.group_names_global.index(eo["group"])]
        outer = np.nonzero(pool)[0]
        idx = np.nonzero(mask)[0]
        k = min(int(eo.get("count", 1)), len(outer))
        hit = rng.random(n) < eo.get("prob", 1.0)
        # (One engine: the draws in the order they always were, so runs repeat.)
        pick = outer[rng.integers(0, len(outer), n)] if (len(outer) and k == 1) else np.zeros(n, int)
        t_f = sim.t[idx] + rng_range(rng, eo.get("t", [60.0, 100.0]), n)
        if k == 1:
            sim.fail_t[idx[hit], pick[hit]] = t_f[hit]
        elif k > 1:
            for j in np.nonzero(hit)[0]:
                sim.fail_t[idx[j], rng.choice(outer, k, replace=False)] = t_f[j]


def group_min_throttle(vm, group: int) -> float:
    """Lowest throttle setting of the engines in a command channel."""
    e = vm.engines
    sel = e.groups[:, group]
    return float(e.min_throttle[sel].min()) if sel.any() else 0.0


# Landing-engine switch with hysteresis (a Schmitt trigger on the throttle action).
IGNITE_ABOVE = 0.25     # an engine that is off lights when a > 0.25
SHUTDOWN_BELOW = -0.5   # a lit engine shuts down when a < -0.5
LEVEL_FROM = 0.5        # while lit: minimum throttle up to a = 0.5, then linear to full at a = 1


def group_lit(sim, group: int) -> np.ndarray:
    """(N,) True where an engine of the command channel is burning."""
    sel = sim.vm.engines.groups[:, group]
    return sim.lit[:, sel].any(1) if sel.any() else np.zeros(sim.N, dtype=bool)


def throttle_from_action(a0: np.ndarray, min_throttle: float, lit: np.ndarray) -> np.ndarray:
    """Landing-engine action -> throttle command.

    An engine has a minimum throttle and a few ignitions. With a plain linear
    map, "off" is a sliver at -1: Gaussian exploration relights the engine
    every few steps until the ignitions are gone, and a regressed policy that
    outputs -0.98 lights it. Here an engine that is off lights only when
    a > 0.25, a lit engine shuts down only when a < -0.5, and while lit the
    throttle is minimum for a <= 0.5 rising linearly to full at a = 1.
    """
    a0 = np.clip(a0, -1.0, 1.0)
    on = np.where(lit, a0 >= SHUTDOWN_BELOW, a0 > IGNITE_ABOVE)
    level = min_throttle + (1.0 - min_throttle) * np.clip((a0 - LEVEL_FROM) / (1.0 - LEVEL_FROM), 0.0, 1.0)
    return np.where(on, level, 0.0)


def action_from_throttle(thr: np.ndarray, min_throttle: float) -> np.ndarray:
    """Inverse of ``throttle_from_action``: off -> -1, lit -> [0.5, 1]."""
    frac = np.clip((np.maximum(thr, min_throttle) - min_throttle) / max(1.0 - min_throttle, 1e-6), 0.0, 1.0)
    return np.where(thr > 0.0, LEVEL_FROM + (1.0 - LEVEL_FROM) * frac, -1.0)


class ThrustVectorDecoder:
    """Action -> Command through the inner attitude loop.

    The policy chooses a throttle and a thrust direction (body +x) as a tilt
    from a reference axis; the attitude controller turns it into gimbal, fin
    and RCS commands — the "end-effector" interface of the rocket robot.
    """

    def __init__(self, group: int = 0, max_tilt_deg: float = 30.0, gains=(1.2, 2.5, 0.25),
                 use_fins: bool = True):
        self.group = group
        self.max_tilt = np.radians(max_tilt_deg)
        self.att = AttitudeController(k_att=gains[0], k_rate=gains[1], max_rate=gains[2], use_fins=use_fins)

    def direction(self, ref: np.ndarray, e1: np.ndarray, e2: np.ndarray, a1, a2) -> np.ndarray:
        """Reference axis tilted by (a1, a2) * max_tilt toward e1 / e2."""
        t1 = np.asarray(a1) * self.max_tilt
        t2 = np.asarray(a2) * self.max_tilt
        return unit(ref + np.tan(t1)[:, None] * e1 + np.tan(t2)[:, None] * e2)

    def __call__(self, sim, throttle01: np.ndarray, d_des: np.ndarray, cmd: Command | None = None) -> Command:
        cmd = cmd or Command.zeros(sim.N)
        cmd.throttle[:, self.group] = throttle01
        g, f, r = self.att(sim, d_des)
        cmd.gimbal, cmd.fins, cmd.rcs = g, f, r
        return cmd


def body_axes_in(sim, M: np.ndarray) -> np.ndarray:
    """Body x and y axes expressed in a frame whose rows are M (N,3,3) -> (N,6)."""
    N = sim.N
    xb = quat_rotate(sim.q, np.tile([1.0, 0.0, 0.0], (N, 1)))
    yb = quat_rotate(sim.q, np.tile([0.0, 1.0, 0.0], (N, 1)))
    return np.concatenate([np.einsum("nij,nj->ni", M, xb), np.einsum("nij,nj->ni", M, yb)], 1)
