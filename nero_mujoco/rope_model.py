"""Extensible articulated rope/ribbon prototypes with explicit material assumptions."""
from __future__ import annotations
import json
import math
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parent


def load_material(name):
    if name not in ('cotton', 'nylon', 'cloth'):
        raise ValueError('Material must be cotton, nylon or cloth')
    material = json.loads((ROOT / 'configs/materials' / f'{name}.json').read_text())
    for key in ('length_m', 'linear_density_kg_m', 'axial_rigidity_n', 'axial_damping_ns_m'):
        if not math.isfinite(material[key]) or material[key] <= 0:
            raise ValueError(f'Invalid material parameter: {key}')
    return material


def vector(values):
    return ' '.join(f'{float(v):.12g}' for v in values)


def resample(points, length, count):
    distance = np.r_[0, np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
    if distance[-1] < length - 1e-6:
        raise ValueError('Initial curve is shorter than requested rope')
    s = np.linspace(0, length, count + 1)
    return np.column_stack([np.interp(s, distance, points[:, i]) for i in range(3)])


def initial_curve(start, end, task, length, count, bow_direction=1, lateral_offset=.065, shape='table'):
    start, end = np.asarray(start, dtype=float), np.asarray(end, dtype=float)
    if shape == 'hanging':
        if task != 'whip':
            raise ValueError('Single-ended hanging shape requires the whip task')
        return start + np.linspace(0, length, count + 1)[:, None] * [0., 0., -1.]
    if shape == 'catenary':
        span = np.linalg.norm((end - start)[:2])
        if task != 'retrieve' or span <= 0 or length <= np.linalg.norm(end - start) or abs(end[2] - start[2]) > .02:
            raise ValueError('Catenary requires separated, nearly level endpoints and sufficient rope length')
        low, high = 1e-8, 20.
        for _ in range(60):
            u = (low + high) / 2
            if np.sinh(u) / u < length / span:
                low = u
            else:
                high = u
        u = (low + high) / 2
        a = span / (2 * u)
        arc = np.linspace(-length / 2, length / 2, count + 1)
        points = np.zeros((count + 1, 3))
        points[:, :2] = (start[:2] + end[:2]) / 2 + np.arcsinh(arc / a)[:, None] * a * ((end - start)[:2] / span)
        points[:, 2] = np.linspace(start[2], end[2], count + 1) + a * (np.sqrt(1 + (arc / a) ** 2) - np.cosh(u))
        return points
    if shape != 'table':
        raise ValueError('Unknown initial rope shape')
    t = np.linspace(0, 1, 10001)
    if task == 'retrieve':
        # Smooth U; wide initial hand spacing keeps the bow on the near side.
        if np.linalg.norm(end - start) >= length:
            raise ValueError('Rope too short for two-hand span')
        low, high = 0., length * 2
        for _ in range(45):
            bow = (low + high) / 2
            points = start[None, :] * (1 - t[:, None]) + end[None, :] * t[:, None]
            points[:, 0] += bow_direction * bow * np.sin(np.pi * t)
            points[:, 2] -= .08 * np.sin(np.pi * t)
            arc = np.linalg.norm(np.diff(points, axis=0), axis=1).sum()
            if arc < length:
                low = bow
            else:
                high = bow
        return resample(points, length, count)
    angle = t * 20
    # Monotone x avoids self-crossings; the outgoing tangent clears the wrist camera.
    points = np.column_stack((start[0] + .12 * angle,
                              lateral_offset + (start[1] - lateral_offset) * np.exp(-angle),
                              start[2] - .13 * (1 - np.exp(-angle * .5)) ** 2))
    return resample(points, length, count)


def rotation_x(direction):
    direction = np.asarray(direction, dtype=float)
    norm = np.linalg.norm(direction)
    if not np.isfinite(norm) or norm <= 0:
        raise ValueError('Invalid rope segment direction')
    quat = np.empty(4)
    mujoco.mju_quatZ2Vec(quat, direction / norm)
    # Convert local +x to direction via +z-to-direction followed by x-to-z.
    result = np.empty(4)
    mujoco.mju_mulQuat(result, quat, np.array([math.sqrt(.5), 0., -math.sqrt(.5), 0.]))
    return result


def add_rope(root, material, start, end, task, segment_length=.02, points=None, grasp_type='point', bow_direction=1, lateral_offset=.065, initial_shape='table', initial_roll_rad=0., holding_arm='left'):
    if holding_arm not in ('left', 'right'):
        raise ValueError('Unknown holding arm')
    if not math.isfinite(initial_roll_rad):
        raise ValueError('Initial rope roll must be finite')
    count = math.ceil(material['length_m'] / segment_length)
    if count < 4 or count > 1000:
        raise ValueError('Rope requires 4..1000 segments')
    length = material['length_m'] / count
    damping_scale = material.get('damping_reference_length_m', .02) / length
    points = initial_curve(start, end, task, material['length_m'], count, bow_direction, lateral_offset, initial_shape) if points is None else np.asarray(points)
    if points.shape != (count + 1, 3) or not np.all(np.isfinite(points)):
        raise ValueError('Invalid initial rope curve')
    world = root.find('worldbody')
    parent = world
    previous = None
    for i in range(count):
        direction = points[i + 1] - points[i]
        quat = rotation_x(direction / np.linalg.norm(direction))
        rolled = np.empty(4)
        mujoco.mju_mulQuat(rolled, quat, np.array([math.cos(initial_roll_rad / 2), math.sin(initial_roll_rad / 2), 0., 0.]))
        quat = rolled
        if previous is None:
            first_frame = quat.copy()
            local = quat
            position = points[i]
        else:
            inv = previous.copy(); inv[1:] *= -1
            local = np.empty(4); mujoco.mju_mulQuat(local, inv, quat)
            position = [length, 0, 0]
        body = ET.SubElement(parent, 'body', name=f'rope_{i}', pos=vector(position), quat=vector(local))
        if i == 0:
            ET.SubElement(body, 'freejoint', name='rope_free')
            ET.SubElement(body, 'site', name='rope_start', pos='0 0 0', size='.004')
        else:
            armature = material['angular_armature_factor'] * material['linear_density_kg_m'] * length ** 3
            ET.SubElement(body, 'joint', name=f'rope_bend_{i}', type='ball', damping=str(material['angular_damping_nms'] * damping_scale), armature=str(armature))
            ET.SubElement(body, 'joint', name=f'rope_stretch_{i}', type='slide', axis='1 0 0',
                          stiffness=str(material['axial_rigidity_n'] / length),
                          damping=str(material['axial_damping_ns_m'] * damping_scale), limited='true',
                          range=f'{-length * .15} {length * .3}')
        attributes = dict(name=f'rope_geom_{i}', mass=str(material['linear_density_kg_m'] * length),
                          rgba=vector(material['color']), friction=vector(material['friction']),
                          solref='.002 1', solimp='.95 .99 .001')
        if material['shape'] == 'ribbon':
            ET.SubElement(body, 'geom', type='box', pos=vector([length / 2, 0, 0]),
                          size=vector([length / 2, material['width_m'] / 2, material['thickness_m'] / 2]), **attributes)
        else:
            ET.SubElement(body, 'geom', type='capsule', fromto=f'0 0 0 {length} 0 0',
                          size=str(material['diameter_m'] / 2), **attributes)
        if i == count - 1:
            ET.SubElement(body, 'site', name='rope_end', pos=vector([length, 0, 0]), size='.005', rgba='1 1 0 1')
        parent = body
        previous = quat
    equality = root.find('equality')
    if equality is None:
        equality = ET.SubElement(root, 'equality')
    if grasp_type not in ('point', 'clamped'):
        raise ValueError('Unknown grasp approximation')
    tag = 'connect' if grasp_type == 'point' else 'weld'
    extra = {} if tag == 'connect' else {'torquescale': '.02'}
    holder = holding_arm if task == 'whip' else 'left'
    ET.SubElement(equality, tag, name=f'{holder}_grasp_constraint', site1=f'{holder}_grasp', site2='rope_start', solref='.004 1', **extra)
    if task == 'retrieve':
        ET.SubElement(equality, tag, name='right_grasp_constraint', site1='right_grasp', site2='rope_end', solref='.004 1', **extra)
    contact = root.find('contact')
    if contact is None:
        contact = ET.SubElement(root, 'contact')
    # Capsule end caps overlap along a straight rod when ds < diameter.
    # These are neighboring pieces of one material volume, not self-contact.
    local_neighbors = math.ceil(material['diameter_m'] / length) if material['shape'] == 'round' else 1
    for i in range(count):
        for j in range(i + 2, min(count, i + local_neighbors + 1)):
            ET.SubElement(contact, 'exclude', body1=f'rope_{i}', body2=f'rope_{j}')
    # Endpoints occupy the pregrasped finger region; exclude only that local contact.
    bodies = {body.get('name') for body in root.findall('.//body')}
    grip_segments = min(count, math.ceil(material.get('grasp_exclusion_length_m', .08) / length))
    grasp_regions = [(holder, range(grip_segments))]
    if task == 'retrieve':
        grasp_regions.append(('right', range(count - grip_segments, count)))
    for side, indices in grasp_regions:
        for i in indices:
            for part in ('gripper_base', 'gripper_link1', 'gripper_link2'):
                if f'{side}_{part}' in bodies:
                    ET.SubElement(contact, 'exclude', body1=f'rope_{i}', body2=f'{side}_{part}')
    return {'segments': count, 'segment_length_m': length,
            'mass_kg': material['linear_density_kg_m'] * material['length_m'],
            'initial_curve_arc_length_m': float(np.linalg.norm(np.diff(points, axis=0), axis=1).sum()),
            'first_frame_quat': first_frame.tolist(),
            'last_frame_quat': previous.tolist(),
            'initial_lateral_offset_m': lateral_offset,
            'initial_shape': initial_shape,
            'initial_roll_rad': initial_roll_rad,
            'self_contact_local_neighbor_skip': local_neighbors,
            'self_contact_max_excluded_gap_m': max(0, local_neighbors - 1) * length,
            'grasp_exclusion_length_m': grip_segments * length,
            'damping_reference_length_m': material.get('damping_reference_length_m', .02),
            'grasp_model': f'{grasp_type} endpoint constraints; friction grasp pending'}


class RopePhysics:
    """Directional bending about a straight reference, plus optional normal drag."""
    def __init__(self, model, material):
        self.model = model
        self.material = material
        self.bends = []
        self.body_ids = []
        self.geoms = []
        count = sum((mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, i) or '').startswith('rope_')
                    for i in range(model.nbody))
        self.length = material['length_m'] / count
        for i in range(count):
            self.body_ids.append(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f'rope_{i}'))
            self.geoms.append(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f'rope_geom_{i}'))
            if i:
                jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f'rope_bend_{i}')
                bid = self.body_ids[-1]
                reference = model.body_quat[bid].copy(); reference[1:] *= -1
                self.bends.append((model.jnt_qposadr[jid], model.jnt_dofadr[jid], reference))
        self.stiffness = np.array(material['bending_rigidity_nm2']) / self.length

    def apply(self, data):
        data.qfrc_applied[:] = 0
        for q, v, reference in self.bends:
            angle = np.empty(3)
            mujoco.mju_subQuat(angle, data.qpos[q:q + 4], reference)
            data.qfrc_applied[v:v + 3] = -self.stiffness * angle
        if self.material['shape'] == 'ribbon':
            for bid, gid in zip(self.body_ids, self.geoms):
                velocity = np.empty(6)
                mujoco.mj_objectVelocity(self.model, data, mujoco.mjtObj.mjOBJ_GEOM, gid, velocity, 0)
                normal = data.geom_xmat[gid].reshape(3, 3)[:, 2]
                speed = float(velocity[3:] @ normal)
                force = -.5 * self.material['air_density_kg_m3'] * self.material['drag_coefficient'] * self.material['width_m'] * self.length * abs(speed) * speed * normal
                mujoco.mj_applyFT(self.model, data, force, np.zeros(3), data.geom_xpos[gid], bid, data.qfrc_applied)

    def metrics(self, data):
        stretch = [data.qpos[self.model.jnt_qposadr[j]] for j in range(self.model.njnt)
                   if (mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_JOINT, j) or '').startswith('rope_stretch_')]
        return {'extension_m': float(sum(stretch)),
                'max_segment_strain': float(max([abs(x) / self.length for x in stretch], default=0))}

    def forward_extent(self, data):
        starts = data.xpos[self.body_ids]
        directions = data.xmat[self.body_ids].reshape(-1, 3, 3)[:, :, 0]
        ends = starts + self.length * directions
        return float(max(np.max(starts[:, 0]), np.max(ends[:, 0])))
