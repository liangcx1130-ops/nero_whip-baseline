#!/usr/bin/env bash
# Run project commands with the validated project-local Conda environment.
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PYTHON="$ROOT/.conda/envs/nero_mujoco4/bin/python"
if [[ ! -x "$PYTHON" ]]; then
    printf 'Missing environment. Run bash "%s/build/mujoco4_upgrade/upgrade.sh"\n' "$ROOT" >&2
    exit 1
fi
cd "$ROOT"
"$PYTHON" -c 'import mujoco; assert mujoco.__version__ == "4.0.0", "MuJoCo 4.0.0 required"'
exec "$PYTHON" "$@"
