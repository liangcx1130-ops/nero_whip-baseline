#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
export MUJOCO_GL=glfw
exec bash "$ROOT/run_mujoco.sh" replay_task.py --report "$ROOT/build/stacked_impulse_01/selected/run.json" --speed 1 --loop
