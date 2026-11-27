"""Set a bounded initial rope curve without changing the physical model."""
from __future__ import annotations

import math

import mujoco
import numpy as np

from control import contact_pairs
from rope_model import rotation_x


def apply_layout(model, data, manifest, azimuth_deg, bend_deg):
    """Place an unstretched, zero-velocity rope at t=0; retain every arm pose.

    Azimuth is measured from world +Y toward +X. Bend spreads segment
    azimuths symmetrically about that direction; each segment retains its
    compiled axial spacing. Curvature can store bending energy, so zero
    axial strain does not claim zero total initial elastic energy.
    """
    if (not np.all(np.isfinite([azimuth_deg, bend_deg]))
            or not 0 <= azimuth_deg <= 90 or not -60 <= bend_deg <= 60):
        raise ValueError('Layout requires azimuth 0..90 and bend -60..60 degrees')
    if abs(float(data.time)) > 1e-12 or np.any(data.qvel != 0.):
        raise ValueError('Initial rope layout requires t=0 and zero velocity')
    count = int(manifest['rope']['segments'])
    material = manifest['material']
    length = float(material['length_m'])
    radius = float(material['diameter_m'])/2
    if count < 2 or not math.isfinite(length) or length <= 0 or not math.isfinite(radius) or radius <= 0:
        raise ValueError('Layout requires positive rope length/radius and at least two segments')
    mujoco.mj_kinematics(model, data)
    grasp = data.site('right_grasp').xpos.copy()
    table = model.geom('table').id
    if not np.allclose(data.geom_xmat[table].reshape(3, 3), np.eye(3), atol=1e-12):
        raise ValueError('Initial tabletop layout requires an axis-aligned table')
    top = float(data.geom_xpos[table, 2]+model.geom_size[table, 2])
    tip_height = top+radius+.001
    dz = (tip_height-grasp[2])/length
    if abs(dz) >= 1:
        raise ValueError('Initial TCP cannot support the requested tabletop rope layout')
    angles = np.radians(azimuth_deg+bend_deg*(np.arange(count)/(count-1)-.5))
    horizontal = math.sqrt(1-dz*dz)
    directions = np.column_stack((horizontal*np.sin(angles), horizontal*np.cos(angles), np.full(count, dz)))
    spacing = length/count
    vertices = grasp+np.vstack((np.zeros(3), np.cumsum(directions*spacing, axis=0)))
    quaternions = np.array([rotation_x(direction) for direction in directions])
    initial = data.qpos.copy()
    try:
        free = model.jnt_qposadr[model.joint('rope_free').id]
        data.qpos[free:free+3] = grasp
        data.qpos[free+3:free+7] = quaternions[0]
        for i in range(1, count):
            body = model.body(f'rope_{i}').id
            inverse_rest = model.body_quat[body].copy(); inverse_rest[1:] *= -1
            inverse_previous = quaternions[i-1].copy(); inverse_previous[1:] *= -1
            relative = np.empty(4); joint_rotation = np.empty(4)
            mujoco.mju_mulQuat(relative, inverse_previous, quaternions[i])
            mujoco.mju_mulQuat(joint_rotation, inverse_rest, relative)
            bend = model.jnt_qposadr[model.joint(f'rope_bend_{i}').id]
            data.qpos[bend:bend+4] = joint_rotation/np.linalg.norm(joint_rotation)
            data.qpos[model.jnt_qposadr[model.joint(f'rope_stretch_{i}').id]] = 0.
        mujoco.mj_forward(model, data)
        origins = np.array([data.body(f'rope_{i}').xpos.copy() for i in range(count)])
        maximum_error = float(np.linalg.norm(origins-vertices[:-1], axis=1).max())
        start_error = float(np.linalg.norm(data.site('rope_start').xpos-vertices[0]))
        tip_error = float(np.linalg.norm(data.site('rope_end').xpos-vertices[-1]))
        if max(maximum_error, start_error, tip_error) > 1e-8:
            raise ValueError('Compiled rope layout does not match the requested vertices/attachment')
        collisions = contact_pairs(model, data)
        if collisions:
            raise ValueError(f'Initial rope layout collision: {collisions[0]}')
    except (ValueError, RuntimeError):
        data.qpos[:] = initial
        mujoco.mj_forward(model, data)
        raise
    return dict(azimuth_deg_from_world_y=float(azimuth_deg), bend_deg=float(bend_deg),
        initial_state_only=True, mid_simulation_state_reset=False,
        zero_initial_velocity=True, zero_initial_axial_strain=True,
        bending_energy_may_be_nonzero=bool(bend_deg),
        rope_length_m=length, segment_spacing_m=spacing,
        tip_center_height_m=tip_height, tip_surface_table_clearance_m=.001,
        first_tangent_world=directions[0].tolist(), last_tangent_world=directions[-1].tolist(),
        vertices_world_m=vertices.tolist(), maximum_compiled_vertex_error_m=maximum_error,
        start_error_m=start_error, tip_error_m=tip_error)
