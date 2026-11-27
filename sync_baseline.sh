#!/usr/bin/env bash
# Sync baseline files from both source directories into this monorepo
# without modifying or moving the original working directories.
set -euo pipefail

REPO_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
SRC_NERO="/home/email/Workspace/rope/nero_mujoco"
SRC_EXP="/home/email/Documents/ChatGPT/rope/stacked_release_experiment"

mkdir -p "$REPO_DIR/nero_mujoco" "$REPO_DIR/stacked_release_experiment"

# 1. Sync nero_mujoco source, configs, docs, tests, data (excluding envs & full build/)
rsync -a --delete \
  --exclude='.git/' \
  --exclude='.conda/' \
  --exclude='.venv*/' \
  --exclude='.omx/' \
  --exclude='.pytest_cache/' \
  --exclude='__pycache__/' \
  --exclude='*.pyc' \
  --exclude='MUJOCO_LOG.TXT' \
  --exclude='build/' \
  "$SRC_NERO/" "$REPO_DIR/nero_mujoco/"

# 2. Sync selected baseline artifacts from nero_mujoco/build/
mkdir -p \
  "$REPO_DIR/nero_mujoco/build/assets" \
  "$REPO_DIR/nero_mujoco/build/cube_5cm_current_pose_01" \
  "$REPO_DIR/nero_mujoco/build/stacked_middle_01/selected" \
  "$REPO_DIR/nero_mujoco/build/stacked_mass_01/selected" \
  "$REPO_DIR/nero_mujoco/build/stacked_impulse_01/selected"

rsync -a "$SRC_NERO/build/dual_nero_mujoco.urdf" "$SRC_NERO/build/build_report.json" "$REPO_DIR/nero_mujoco/build/"
rsync -a --delete "$SRC_NERO/build/assets/" "$REPO_DIR/nero_mujoco/build/assets/"

rsync -a \
  "$SRC_NERO/build/cube_5cm_current_pose_01/run.scene.xml" \
  "$SRC_NERO/build/cube_5cm_current_pose_01/run.scene.json" \
  "$REPO_DIR/nero_mujoco/build/cube_5cm_current_pose_01/"

rsync -a --include='*.py' --include='*.json' --include='*.md' --include='*.sh' --exclude='*' \
  "$SRC_NERO/build/stacked_middle_01/" "$REPO_DIR/nero_mujoco/build/stacked_middle_01/"
rsync -a \
  "$SRC_NERO/build/stacked_middle_01/selected/run.scene.xml" \
  "$SRC_NERO/build/stacked_middle_01/selected/run.scene.json" \
  "$REPO_DIR/nero_mujoco/build/stacked_middle_01/selected/"

rsync -a --include='*.py' --include='*.json' --include='*.md' --include='*.sh' --exclude='*' \
  "$SRC_NERO/build/stacked_mass_01/" "$REPO_DIR/nero_mujoco/build/stacked_mass_01/"
rsync -a \
  "$SRC_NERO/build/stacked_mass_01/selected/run.scene.xml" \
  "$SRC_NERO/build/stacked_mass_01/selected/run.scene.json" \
  "$SRC_NERO/build/stacked_mass_01/selected/result.json" \
  "$REPO_DIR/nero_mujoco/build/stacked_mass_01/selected/"

rsync -a --include='*.py' --include='*.json' --include='*.md' --include='*.sh' --exclude='*' \
  "$SRC_NERO/build/stacked_impulse_01/" "$REPO_DIR/nero_mujoco/build/stacked_impulse_01/"
rsync -a \
  "$SRC_NERO/build/stacked_impulse_01/selected/candidate.scene.xml" \
  "$SRC_NERO/build/stacked_impulse_01/selected/candidate.scene.json" \
  "$SRC_NERO/build/stacked_impulse_01/selected/run.scene.xml" \
  "$SRC_NERO/build/stacked_impulse_01/selected/run.scene.json" \
  "$SRC_NERO/build/stacked_impulse_01/selected/result.json" \
  "$SRC_NERO/build/stacked_impulse_01/selected/impact.csv" \
  "$SRC_NERO/build/stacked_impulse_01/selected/first_contact.png" \
  "$SRC_NERO/build/stacked_impulse_01/selected/after_200ms.png" \
  "$REPO_DIR/nero_mujoco/build/stacked_impulse_01/selected/"

# 3. Sync stacked_release_experiment (excluding __pycache__ and large recordings/animations)
rsync -a --delete \
  --exclude='__pycache__/' \
  --exclude='*.pyc' \
  --exclude='run.npz' \
  --exclude='ejection_states.npz' \
  --exclude='*_poses.npz' \
  --exclude='playback.html' \
  --exclude='playback.gif' \
  "$SRC_EXP/" "$REPO_DIR/stacked_release_experiment/"

echo "Sync complete:"
du -sh "$REPO_DIR/nero_mujoco" "$REPO_DIR/stacked_release_experiment" "$REPO_DIR"
