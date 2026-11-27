#!/usr/bin/env python3
"""Load a prepared Open Nero URDF into MuJoCo, verify 14 arm joints and step."""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
from prepare_urdf import ARM_JOINTS
from control import RobotController, contact_pairs, load_robot_model, step_checked


def load_and_check(model_path: Path, mjcf_out: Path | None = None) -> tuple:
    import mujoco
    model = load_robot_model(model_path)
    data = mujoco.MjData(model)
    print(f"Loaded: nq={model.nq}, nv={model.nv}, njnt={model.njnt}, nbody={model.nbody}, ngeom={model.ngeom}")
    for name in ARM_JOINTS:
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        if jid < 0:
            raise AssertionError(f"Missing joint in MuJoCo: {name}")
        if int(model.jnt_type[jid]) != int(mujoco.mjtJoint.mjJNT_HINGE):
            raise AssertionError(f"Not a 1-DOF hinge: {name}")
        lo, hi = model.jnt_range[jid]
        print(f"  {name:15} qpos={model.jnt_qposadr[jid]:2d}  dof={model.jnt_dofadr[jid]:2d}  range=({lo:+.3f}, {hi:+.3f})")
    mujoco.mj_forward(model, data)
    if not np.all(np.isfinite(data.qpos)) or not np.all(np.isfinite(data.qfrc_bias)):
        raise AssertionError("Non-finite initial state / gravity bias")
    if contact_pairs(model, data):
        raise AssertionError(f"Initial collision penetration: {contact_pairs(model, data)}")
    controller = RobotController(model)
    target = data.qpos[controller.qids].copy()
    for _ in range(round(10 / model.opt.timestep)):
        controller.apply(data, target)
        step_checked(model, data)
        if np.max(np.abs(data.qpos[controller.qids] - target)) > np.deg2rad(1):
            raise AssertionError("Hold error exceeds one degree")
    mujoco.mj_forward(model, data)
    print("FK body positions after 10-second hold:")
    for name in ("left_link7", "right_link7"):
        bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
        if bid < 0:
            raise AssertionError(f"Missing end body: {name}")
        print(f"  {name}: {data.xpos[bid].tolist()}")
    print(f"10-second native-servo hold max error: {np.max(np.abs(data.qpos[controller.qids]-target)):.3e}")
    if mjcf_out is not None:
        mjcf_out.parent.mkdir(parents=True, exist_ok=True)
        # Export of compiled geometry, not a validated physical robot model.
        mujoco.mj_saveLastXML(str(mjcf_out), model)
        print("Exported MJCF:", mjcf_out)
    return model, data


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, default=Path("build/dual_nero_mujoco.urdf"))
    parser.add_argument("--export-mjcf", type=Path, default=None)
    args = parser.parse_args()
    load_and_check(args.model, args.export_mjcf)


if __name__ == "__main__":
    main()
