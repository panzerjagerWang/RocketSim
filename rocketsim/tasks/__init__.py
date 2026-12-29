# SPDX-License-Identifier: BSD-3-Clause
"""The six missions. ``make(name, **kw)`` builds a batched task."""
from __future__ import annotations

from .base import RocketTask, evaluate  # noqa: F401
from .conditions import evaluate_once  # noqa: F401

_REGISTRY = {
    "launch": ("launch", "LaunchTask"),
    "deploy": ("deploy", "DeployTask"),
    "recovery": ("recovery", "RecoveryTask"),
    "landing": ("planetary", "PlanetaryLandingTask"),
    "route": ("route", "RouteTask"),
    "belt": ("belt", "BeltTask"),
    "mission": ("mission", "MissionTask"),
}
ALIASES = {"takeoff": "launch", "satellite": "deploy", "planetary": "landing", "asteroid_belt": "belt",
           "interplanetary": "route", "1": "launch", "2": "deploy", "3": "recovery", "4": "landing",
           "5": "route", "6": "belt", "7": "mission", "earth_to_moon": "mission", "earth_to_mars": "mission"}


def get_class(name: str):
    import importlib
    key = ALIASES.get(name, name)
    if key not in _REGISTRY:
        raise ValueError(f"unknown task '{name}' (choose from {sorted(_REGISTRY)})")
    mod, cls = _REGISTRY[key]
    return getattr(importlib.import_module(f".{mod}", __name__), cls)


def make(name: str, **kw) -> RocketTask:
    return get_class(name)(**kw)


def names() -> list[str]:
    return list(_REGISTRY)
