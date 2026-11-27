from __future__ import annotations
import mujoco
import numpy as np


def force_on_geom(contact, local_force, geom_id):
    """MuJoCo reports contact-frame force on geom2; return world force on one geom."""
    if geom_id not in (contact.geom1, contact.geom2):
        raise ValueError('Geometry is not part of this contact')
    world_force = np.asarray(contact.frame).reshape(3, 3).T @ np.asarray(local_force)[:3]
    return world_force if geom_id == contact.geom2 else -world_force


def contact_point_velocity(model, data, geom_id, position):
    """World velocity of a material point on a rigid geom, including rotation."""
    velocity = np.empty(6)
    mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_GEOM, geom_id, velocity, 0)
    return velocity[3:] + np.cross(velocity[:3], np.asarray(position) - data.geom_xpos[geom_id])


def smoothstep(t):
    t = float(np.clip(t, 0, 1))
    return t ** 3 * (10 - 15 * t + 6 * t * t)


def sample_path(path, progress):
    path = np.asarray(path)
    index = np.clip(progress, 0, 1) * (len(path) - 1)
    lower = min(int(index), len(path) - 2)
    p0, p1 = path[lower], path[lower + 1]
    difference = p1 - p0
    before = difference if lower == 0 else p0 - path[lower - 1]
    after = difference if lower + 2 == len(path) else path[lower + 2] - p1
    def slope(a, b):
        return np.divide(2 * a * b, a + b, out=np.zeros_like(a), where=a * b > 0)
    first, second = slope(before, difference), slope(difference, after)
    u = index - lower
    return (2*u**3 - 3*u**2 + 1)*p0 + (u**3 - 2*u**2 + u)*first + (-2*u**3 + 3*u**2)*p1 + (u**3 - u**2)*second


def ik_position(model, data, side, position, tolerance=.003, direction=None, orientation_axis=2):
    """Bounded local position IK; failure is explicit, without moving the object."""
    joints = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f'{side}_joint{i}') for i in range(1, 8)]
    qs, vs = model.jnt_qposadr[joints], model.jnt_dofadr[joints]
    sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, f'{side}_grasp')
    jac = np.zeros((3, model.nv))
    rotation_jac = np.zeros_like(jac)
    if orientation_axis not in (0, 1, 2):
        raise ValueError('Orientation axis must be 0, 1 or 2')
    if direction is not None and (not np.all(np.isfinite(direction)) or np.linalg.norm(direction) <= 0):
        raise ValueError('Invalid grasp direction')
    desired_direction = None if direction is None else np.asarray(direction) / np.linalg.norm(direction)
    for _ in range(400):
        mujoco.mj_kinematics(model, data)
        mujoco.mj_comPos(model, data)
        error = np.asarray(position) - data.site_xpos[sid]
        direction_error = np.zeros(3)
        if desired_direction is not None:
            z = data.site_xmat[sid].reshape(3, 3)[:, orientation_axis]
            cross = np.cross(z, desired_direction)
            sine = np.linalg.norm(cross)
            cosine = np.clip(z @ desired_direction, -1, 1)
            if sine > 1e-8:
                direction_error = cross / sine * np.arctan2(sine, cosine)
            elif cosine < 0:
                axis = np.cross(z, np.eye(3)[np.argmin(np.abs(z))])
                direction_error = axis / np.linalg.norm(axis) * np.pi
        if np.linalg.norm(error) < tolerance and np.linalg.norm(direction_error) < .03:
            return data.qpos[qs].copy()
        mujoco.mj_jacSite(model, data, jac, rotation_jac, sid)
        j = jac[:, vs]
        residual = error
        if desired_direction is not None:
            j = np.vstack((j, .15 * (np.eye(3) - np.outer(z, z)) @ rotation_jac[:, vs]))
            residual = np.r_[error, .15 * direction_error]
        active = np.ones(len(qs), dtype=bool)
        delta = np.zeros(len(qs))
        for _ in range(len(qs)):
            reduced = j[:, active]
            delta[:] = 0
            delta[active] = reduced.T @ np.linalg.solve(reduced @ reduced.T + .0005 * np.eye(len(residual)), residual)
            blocked = ((data.qpos[qs] <= model.jnt_range[joints, 0] + .01001) & (delta < 0)) | ((data.qpos[qs] >= model.jnt_range[joints, 1] - .01001) & (delta > 0))
            if not np.any(blocked & active):
                break
            active &= ~blocked
        data.qpos[qs] = np.clip(data.qpos[qs] + np.clip(delta, -.08, .08),
                                model.jnt_range[joints, 0] + .01, model.jnt_range[joints, 1] - .01)
    raise ValueError(f'{side} IK failed; position error {np.linalg.norm(error):.4f}m, direction error {np.rad2deg(np.linalg.norm(direction_error)):.2f}deg')


def reach_bound(model, side):
    """Triangle-inequality sphere about joint 1; inside still needs IK and collision checks."""
    bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f'{side}_gripper_base')
    joint = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f'{side}_joint1')
    if joint < 0:
        raise ValueError('Missing first arm joint')
    base = model.jnt_bodyid[joint]
    sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, f'{side}_grasp')
    radius = np.linalg.norm(model.site_pos[sid]) + np.linalg.norm(model.jnt_pos[joint])
    while bid != base:
        radius += np.linalg.norm(model.body_pos[bid])
        bid = model.body_parentid[bid]
        if bid == 0:
            raise ValueError('Missing arm-base ancestry')
    data = mujoco.MjData(model); mujoco.mj_forward(model, data)
    return data.xanchor[joint].copy(), float(radius)
