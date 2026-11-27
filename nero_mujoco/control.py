"""Offline robot model preparation and native, implicitly integrated PD servos."""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from prepare_urdf import ARM_JOINTS

ROOT = Path(__file__).resolve().parent


def robot_xml(path: Path, settings: dict | None = None) -> ET.Element:
    """Compile URDF without changing it; add explicit simulation-only settings."""
    path = path.resolve()
    settings = settings or json.loads((ROOT / "configs/robot.json").read_text())
    raw = mujoco.MjModel.from_xml_path(str(path))
    with tempfile.TemporaryDirectory(prefix="nero_compile_") as directory:
        compiled = Path(directory) / "robot.xml"
        mujoco.mj_saveLastXML(str(compiled), raw)
        root = ET.parse(compiled).getroot()
    compiler = root.find("compiler")
    if compiler is not None:
        compiler.attrib.pop("meshdir", None)
    for mesh in root.findall("asset/mesh"):
        filename = Path(mesh.attrib["file"])
        if not filename.is_absolute():
            mesh.set("file", str((path.parent / filename).resolve()))
    if settings.get('mounting'):
        from mounting import apply_mounting
        apply_mounting(root, settings['mounting'])
    option = root.find("option")
    if option is None:
        option = ET.SubElement(root, "option")
    option.set("timestep", str(settings["timestep_s"]))
    option.set("integrator", settings["integrator"])
    contact = root.find("contact")
    if contact is None:
        contact = ET.SubElement(root, "contact")
    bodies = {b.get("name"): b for b in root.findall(".//body")}
    for name in settings.get('visual_only_placeholder_bodies', []):
        if name in bodies:
            for geom in bodies[name].findall('geom'):
                geom.set('contype', '0')
                geom.set('conaffinity', '0')
    existing = {(e.get("body1"), e.get("body2")) for e in contact.findall("exclude")}
    for side in ("left", "right"):
        for first, second in settings["collision_exclusions_per_side"]:
            pair = (f"{side}_{first}", f"{side}_{second}")
            if all(name in bodies for name in pair) and pair not in existing:
                ET.SubElement(contact, "exclude", body1=pair[0], body2=pair[1])
        base = bodies.get(f"{side}_gripper_base")
        if base is not None and not base.findall(f"site[@name='{side}_grasp']"):
            ET.SubElement(base, "site", name=f"{side}_grasp", pos="0 0 0.1358",
                          size="0.006", rgba="0.1 1 0.2 1")
    actuator = root.find("actuator")
    if actuator is None:
        actuator = ET.SubElement(root, "actuator")
    actuated = {a.get("joint") for a in actuator}
    for joint in root.findall(".//body/joint"):
        name = joint.get("name", "")
        if name in ARM_JOINTS:
            group = "arm"
        elif "gripper_joint" in name:
            group = "gripper"
        elif name == "top_camera_stand_joint":
            group = "camera"
        else:
            continue
        params = settings[group]
        joint.set("armature", str(params["armature"]))
        joint.set("damping", str(params["damping"]))
        if name not in actuated:
            limit = params["force_limit"]
            ET.SubElement(actuator, "position", name=f"servo_{name}", joint=name,
                          kp=str(params["kp"]), kv=str(params["kv"]),
                          forcelimited="true", forcerange=f"{-limit} {limit}")
    return root


def load_robot_model(path: Path, settings: dict | None = None) -> mujoco.MjModel:
    root = robot_xml(path, settings)
    return mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))


class RobotController:
    """Native servo targets include feedforward within the actuator force cap."""

    def __init__(self, model: mujoco.MjModel):
        self.model = model
        self.joints = []
        self.aids = []
        for aid in range(model.nu):
            name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, aid) or ""
            if name.startswith("servo_"):
                self.aids.append(aid)
                self.joints.append(int(model.actuator_trnid[aid, 0]))
        self.aids = np.asarray(self.aids, dtype=int)
        self.qids = model.jnt_qposadr[self.joints]
        self.dofs = model.jnt_dofadr[self.joints]
        self.arm_indices = np.array([
            self.joints.index(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name))
            for name in ARM_JOINTS
        ])
        self.kp = model.actuator_gainprm[self.aids, 0]
        self.kv = -model.actuator_biasprm[self.aids, 2]

    def apply(self, data, target, velocity=None, acceleration=None):
        target = np.asarray(target, dtype=float)
        velocity = np.zeros_like(target) if velocity is None else np.asarray(velocity)
        if target.shape != self.qids.shape or not np.all(np.isfinite(target)):
            raise ValueError("Invalid robot target")
        if velocity.shape != target.shape or not np.all(np.isfinite(velocity)):
            raise ValueError("Invalid robot target velocity")
        # Only kinematics and RNE bias are needed here. A full mj_forward would
        # factor the long rope's inertia/constraint system twice per step.
        mujoco.mj_kinematics(self.model, data)
        mujoco.mj_comPos(self.model, data)
        mujoco.mj_comVel(self.model, data)
        mujoco.mj_rne(self.model, data, 0, data.qfrc_bias)
        feedforward = data.qfrc_bias[self.dofs]
        if acceleration is not None:
            acceleration = np.asarray(acceleration, dtype=float)
            if acceleration.shape != target.shape or not np.all(np.isfinite(acceleration)):
                raise ValueError("Invalid robot target acceleration")
            saved_acceleration = data.qacc.copy()
            data.qacc[:] = 0
            data.qacc[self.dofs] = acceleration
            inverse_force = np.empty(self.model.nv)
            mujoco.mj_rne(self.model, data, 1, inverse_force)
            data.qacc[:] = saved_acceleration
            feedforward = inverse_force[self.dofs]
        lower, upper = self.model.jnt_range[self.joints].T
        if np.any(target < lower - 1e-8) or np.any(target > upper + 1e-8):
            raise ValueError("Target exceeds robot joint limits")
        data.ctrl[self.aids] = target + (
            self.kv * velocity + feedforward
        ) / self.kp


def step_checked(model, data):
    """Reject invalid state and MuJoCo's automatic instability resets."""
    if not np.all(np.isfinite(data.qpos)) or not np.all(np.isfinite(data.qvel)):
        raise FloatingPointError("Non-finite simulation state")
    before_time = data.time
    before_warnings = np.array([w.number for w in data.warning])
    mujoco.mj_step(model, data)
    if data.time <= before_time or not np.all(np.isfinite(data.qpos)) or not np.all(np.isfinite(data.qvel)):
        raise FloatingPointError("Simulation reset or non-finite state")
    if np.any(np.array([w.number for w in data.warning]) > before_warnings):
        raise FloatingPointError("MuJoCo issued a simulation warning")


def contact_pairs(model, data, penetration=0.001):
    return [
        {"body1": mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, model.geom_bodyid[c.geom1]),
         "body2": mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, model.geom_bodyid[c.geom2]),
         "penetration_m": float(-c.dist)}
        for c in data.contact if c.dist < -penetration
    ]
