# SPDX-License-Identifier: BSD-3-Clause
"""RocketSim — rockets as robots.

Build a rocket from parts (a YAML "rocket description", the rocket's URDF),
then fly it through six missions: launch to orbit, satellite deployment,
booster recovery, landing on other worlds, multi-body route planning and an
asteroid-belt traverse. Physics is batched NumPy (many environments per
step), with baseline guidance/control and reinforcement-learning interfaces.
"""
__version__ = "0.1.0"
