"""Physical regression tests against the prepared robot, when assets exist."""
from pathlib import Path
import json

import mujoco
import numpy as np
import pytest

from control import RobotController, load_robot_model, step_checked


MODEL = Path(__file__).resolve().parents[1] / "build/dual_nero_mujoco.urdf"
pytestmark = pytest.mark.skipif(not MODEL.exists(), reason="Prepare upstream robot assets first")


@pytest.mark.parametrize("perturbation", ["none", "position", "velocity"])
def test_hold_recovers_from_disturbance(perturbation):
    model = load_robot_model(MODEL)
    data = mujoco.MjData(model)
    controller = RobotController(model)
    target = np.zeros(len(controller.joints))
    if perturbation == "position":
        data.qpos[controller.qids[controller.arm_indices]] = np.deg2rad(0.5)
    elif perturbation == "velocity":
        data.qvel[controller.dofs[controller.arm_indices]] = 0.05
    mujoco.mj_forward(model, data)
    assert all(c.dist > -0.001 for c in data.contact)
    peak = 0.0
    for _ in range(round(10 / model.opt.timestep)):
        controller.apply(data, target)
        step_checked(model, data)
        peak = max(peak, float(np.max(np.abs(data.qpos[controller.qids]))))
    assert np.max(np.abs(data.qpos[controller.qids])) < np.deg2rad(1)
    assert np.max(np.abs(data.qvel[controller.dofs])) < 0.01
    assert peak < np.deg2rad(2)


def test_bad_state_is_rejected():
    model = load_robot_model(MODEL)
    data = mujoco.MjData(model)
    data.qvel[0] = np.nan
    with pytest.raises(FloatingPointError):
        step_checked(model, data)


def test_feedforward_and_feedback_share_force_limit():
    model = load_robot_model(MODEL)
    data = mujoco.MjData(model)
    controller = RobotController(model)
    target = np.zeros(len(controller.joints))
    target[controller.arm_indices[1]] = 1.
    controller.apply(data, target, acceleration=np.zeros_like(target))
    step_checked(model, data)
    assert np.max(np.abs(data.actuator_force[controller.aids])) <= 20 + 1e-9
    assert np.max(np.abs(data.qfrc_applied)) == 0


def test_directional_ik_recovers_a_known_feasible_tool_pose():
    from tasks.common import ik_position
    model = load_robot_model(MODEL)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, 'left_grasp')
    position = data.site_xpos[sid].copy()
    direction = data.site_xmat[sid].reshape(3, 3)[:, 0].copy()
    jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, 'left_joint2')
    data.qpos[model.jnt_qposadr[jid]] += .01
    ik_position(model, data, 'left', position, direction=direction, orientation_axis=0)
    mujoco.mj_forward(model, data)
    assert np.linalg.norm(data.site_xpos[sid] - position) < .003
    assert data.site_xmat[sid].reshape(3, 3)[:, 0] @ direction > .999


def test_measured_mounting_datums_and_fixed_camera():
    settings = json.loads((MODEL.parents[1] / 'configs/robot.json').read_text())
    layout = settings['mounting']
    model = load_robot_model(MODEL)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    bases = []
    for side in ['left', 'right']:
        height = data.xanchor[model.joint(f'{side}_joint2').id, 2]
        assert height - layout['tabletop_z_m'] == pytest.approx(.585, abs=1e-9)
        bases.append(data.xpos[model.body(f'{side}_arm_base').id].copy())
        assert mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f'{side}_camera_stand_link') == -1
    assert np.linalg.norm(bases[0] - bases[1]) == pytest.approx(.2)
    assert data.xpos[model.body('frame_camera').id, 2] - layout['tabletop_z_m'] == pytest.approx(.63)
    assert model.body_jntnum[model.body('frame_camera').id] == 0
    optical_axis = -data.cam_xmat[model.camera('frame_rgb').id].reshape(3, 3)[:, 2]
    assert optical_axis[0] > 0 and optical_axis[2] < 0
    assert model.nu == 18
    legacy_settings = dict(settings)
    legacy_settings.pop('mounting')
    legacy = load_robot_model(MODEL, legacy_settings)
    for side in ['left', 'right']:
        assert model.body_subtreemass[model.body(f'{side}_gripper_base').id] < legacy.body_subtreemass[legacy.body(f'{side}_gripper_base').id]
