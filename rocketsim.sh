#!/usr/bin/env bash
# RocketSim — rockets as robots. Runs the in-tree package; no install step.
#   ./rocketsim.sh list | report | draw | urdf | run | train | imitate | curves | plan | benchmark | web | test
set -eo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"

if [ $# -eq 0 ]; then set -- --help; fi
exec "${ROCKETSIM_PY:-python3}" -m rocketsim "$@"
