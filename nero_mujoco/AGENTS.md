# Repository Guidelines

## Project Structure & Module Organization

This Python project converts AgileX Open Nero models for offline MuJoCo simulation.

- `prepare_urdf.py`: resolves meshes, prepares the collision-first URDF, and records conversion decisions.
- `check_model.py`: validates the imported model, joint mappings, and finite simulation state; optionally exports MJCF.
- `run_demo.py`: runs gravity-compensated hold and sine demonstrations and logs CSV output.
- `tests/test_prepare.py`: pytest conversion tests using temporary model fixtures.
- `build/`: generated URDF, mesh assets, reports, MJCF, and demo logs. Change conversion code rather than hand-editing generated files.

Keep the upstream `open_nero/` model repository and existing `nero_kinematics/` code separate from this project.

## Build, Test, and Development Commands

Use an isolated Python 3.10 or 3.11 environment. Run commands from the repository root:

```bash
python -m pip install -r requirements.txt
python -m pytest -q
python prepare_urdf.py --open-nero ../open_nero
python check_model.py --model build/dual_nero_mujoco.urdf
python run_demo.py --mode hold --duration 3 --headless
```

These install dependencies, run unit tests, generate the model, validate its import, and smoke-test simulation. Conversion requires upstream meshes; use `--nero-mesh-root /path/to/nero/meshes` when discovery fails. Graphical demonstrations require a desktop display.

## Coding Style & Naming Conventions

Follow existing Python conventions: four-space indentation, `snake_case` functions and variables, `UPPER_CASE` constants, and descriptive module names. Use `pathlib.Path` for filesystem paths and type hints consistent with nearby code. Preserve robot identifiers such as `left_joint1` through `right_joint7`. No formatter or linter configuration is currently provided.

## Testing Guidelines

Use pytest and name tests `test_*` in `tests/test_*.py`. Build isolated fixtures with `tmp_path`; cover successful conversion and explicit failures for missing joints or required meshes. No coverage threshold is configured. For model or controller changes, also run import validation and a headless hold demonstration. Unit tests alone do not establish physical accuracy.

## Commit & Pull Request Guidelines

Git history is unavailable in this checkout. Use concise, imperative commit subjects, such as `Fix missing collision mesh validation`. Describe the change, motivation, commands run, and validation results in pull requests. Link relevant issues and include screenshots for visual changes or logs for simulation changes.

## Simulation Boundaries

Keep execution offline: do not introduce CAN, SDK, or real-robot commands. Preserve upstream models. Document collision approximations and simulation-only torque limits; never present model consistency checks as hardware calibration.
