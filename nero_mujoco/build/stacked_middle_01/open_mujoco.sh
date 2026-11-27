#!/usr/bin/env bash
set -euo pipefail
export MUJOCO_GL=glfw
exec /home/email/Workspace/rope/nero_mujoco/.conda/envs/nero_mujoco4/bin/python /home/email/Workspace/rope/nero_mujoco/replay_task.py --report /home/email/Workspace/rope/nero_mujoco/build/stacked_middle_01/selected/run.json --speed 1 --loop
