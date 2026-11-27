"""Joint-keyframe references authored in MuJoCo; physics validation remains separate."""
from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from build_scene import read_scene_manifest, snapshot_scene
from control import RobotController, contact_pairs
from tasks.common import smoothstep

LEFT_JOINTS = [f'left_joint{i}' for i in range(1, 8)]
RIGHT_JOINTS = [f'right_joint{i}' for i in range(1, 8)]


def reference_slopes(positions, times):
    """Shape-preserving cubic Hermite slopes on nonuniform timestamps (PCHIP)."""
    q, t = np.asarray(positions, dtype=float), np.asarray(times, dtype=float)
    h = np.diff(t)
    secant = np.diff(q, axis=0) / h[:, None]
    slopes = np.zeros_like(q)
    if len(q) == 2:
        slopes[:] = secant[0]
        return slopes
    same = secant[:-1] * secant[1:] > 0
    w1, w2 = (2 * h[1:] + h[:-1])[:, None], (h[1:] + 2 * h[:-1])[:, None]
    reciprocal = np.divide(w1, secant[:-1], out=np.zeros_like(secant[:-1]), where=same)
    reciprocal += np.divide(w2, secant[1:], out=np.zeros_like(secant[1:]), where=same)
    slopes[1:-1] = np.divide(w1 + w2, reciprocal, out=np.zeros_like(reciprocal), where=same)
    for index, ha, hb, a, b in [(0, h[0], h[1], secant[0], secant[1]),
                                (-1, h[-1], h[-2], secant[-1], secant[-2])]:
        endpoint = ((2 * ha + hb) * a - ha * b) / (ha + hb)
        endpoint = np.where(np.sign(endpoint) != np.sign(a), 0., endpoint)
        endpoint = np.where((np.sign(a) != np.sign(b)) & (abs(endpoint) > 3 * abs(a)), 3 * a, endpoint)
        slopes[index] = endpoint
    return slopes


def reference_peak_speeds(q, t, interpolation):
    h = np.diff(t)[:, None]
    if interpolation == 'quintic_stop_at_keyframes':
        return np.max(1.875 * abs(np.diff(q, axis=0)) / h, axis=1)
    if interpolation != 'pchip':
        raise ValueError('Unsupported interpolation')
    v = reference_slopes(q, t)
    a = 2 * q[:-1] - 2 * q[1:] + h * (v[:-1] + v[1:])
    b = -3 * q[:-1] + 3 * q[1:] - h * (2 * v[:-1] + v[1:])
    u = np.divide(-b, 3 * a, out=np.zeros_like(a), where=abs(a) > 1e-15)
    interior = abs((3 * a * u**2 + 2 * b * u) / h + v[:-1])
    peak = np.maximum(abs(v[:-1]), abs(v[1:]))
    peak = np.maximum(peak, np.where((u > 0) & (u < 1), interior, 0.))
    return peak.max(axis=1)


def sample_reference(positions, times, time, interpolation='quintic_stop_at_keyframes', slopes=None):
    times = np.asarray(times, dtype=float)
    positions = np.asarray(positions, dtype=float)
    i = int(np.clip(np.searchsorted(times, time, side='right') - 1, 0, len(times) - 2))
    h = times[i + 1] - times[i]
    u = float(np.clip((time - times[i]) / h, 0, 1))
    if interpolation == 'pchip':
        slopes = reference_slopes(positions, times) if slopes is None else np.asarray(slopes)
        return ((2*u**3 - 3*u**2 + 1)*positions[i] + (u**3 - 2*u**2 + u)*h*slopes[i]
                + (-2*u**3 + 3*u**2)*positions[i + 1] + (u**3 - u**2)*h*slopes[i + 1])
    if interpolation != 'quintic_stop_at_keyframes':
        raise ValueError('Unsupported interpolation')
    weight = smoothstep(u)
    return positions[i] * (1 - weight) + positions[i + 1] * weight


def validate_reference(positions, times, limits, maximum_speed, interpolation='quintic_stop_at_keyframes'):
    q, t = np.asarray(positions, dtype=float), np.asarray(times, dtype=float)
    if q.ndim != 2 or q.shape[0] < 2 or q.shape[1] != len(limits) or t.shape != (len(q),):
        raise ValueError('Need at least two poses, matching times and named joints')
    if not np.all(np.isfinite(q)) or not np.all(np.isfinite(t)) or t[0] != 0 or np.any(np.diff(t) <= 0):
        raise ValueError('Poses must be finite; times must start at zero and strictly increase')
    if not math.isfinite(maximum_speed) or maximum_speed <= 0:
        raise ValueError('Maximum speed must be finite and positive')
    if np.any(q < limits[:, 0] - 1e-9) or np.any(q > limits[:, 1] + 1e-9):
        raise ValueError('Demonstration exceeds joint position limits')
    # Quintic easing has maximum derivative 1.875, with zero endpoint velocity.
    peak = reference_peak_speeds(q, t, interpolation)
    if np.any(peak > maximum_speed + 1e-9):
        i = int(np.argmax(peak))
        required = np.diff(t)[i] * peak[i] / maximum_speed
        raise ValueError(f'Segment {i + 1} is too fast; use at least {required:.3f} seconds')


def load_demonstration(path, maximum_arm_speed=None):
    path = Path(path).resolve()
    obj = json.loads(path.read_text())
    names = obj.get('joint_names')
    if (obj.get('schema_version') != 1 or names not in (LEFT_JOINTS, RIGHT_JOINTS) or
            obj.get('angle_unit') != 'rad' or obj.get('time_unit') != 's' or
            obj.get('interpolation') not in ('quintic_stop_at_keyframes', 'pchip')):
        raise ValueError('Unsupported demonstration schema, joints, units or interpolation')
    source = (path.parent / obj['source_scene']).resolve()
    manifest = read_scene_manifest(source)
    if manifest['task'] != 'whip' or obj['source_scene_sha256'] != manifest['xml_sha256']:
        raise ValueError('Demonstration source scene changed or is not a whip scene')
    model = mujoco.MjModel.from_xml_path(str(source))
    arm = 'left' if names == LEFT_JOINTS else 'right'
    if arm != manifest['scene']['whip'].get('holding_arm', 'left') or obj.get('arm', arm) != arm:
        raise ValueError('Demonstration arm does not match the physical rope attachment')
    joints = [model.joint(name).id for name in names]
    validate_reference(obj['positions_rad'], obj['times_s'], model.jnt_range[joints],
                       manifest['scene'].get('maximum_arm_speed_rad_s', 5.) if maximum_arm_speed is None else maximum_arm_speed, obj['interpolation'])
    action_start = obj.get('action_start_s', 0.)
    if not math.isfinite(action_start) or not 0 <= action_start < obj['times_s'][-1]:
        raise ValueError('Action start must be inside the demonstration time range')
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.key('initial').id)
    if not np.allclose(obj['positions_rad'][0], data.qpos[model.jnt_qposadr[joints]], atol=1e-8, rtol=0):
        raise ValueError('First pose must match the recorded pregrasped initial state')
    return obj, source, manifest


def pose_editor_model(source, tcp_target=False):
    """A kinematic editor with seven control sliders, a fixed other arm, and no rope."""
    source = Path(source).resolve()
    manifest = read_scene_manifest(source)
    if manifest['task'] != 'whip':
        raise ValueError('Teaching currently supports the left-arm whip task')
    if manifest['scene']['whip'].get('holding_arm', 'left') != 'left':
        raise ValueError('This pose editor supports left-arm scenes; use the CSV importer for right-arm demonstrations')
    physical = mujoco.MjModel.from_xml_path(str(source))
    original = mujoco.MjData(physical)
    mujoco.mj_resetDataKeyframe(physical, original, physical.key('initial').id)
    root = ET.parse(source).getroot()
    for tag in ('keyframe', 'equality'):
        element = root.find(tag)
        if element is not None:
            root.remove(element)
    for parent in list(root.iter()):
        for child in list(parent):
            if child.tag == 'body' and child.get('name', '').startswith('rope_'):
                parent.remove(child)
            elif child.tag == 'freejoint':
                parent.remove(child)
    contact = root.find('contact')
    if contact is not None:
        for item in list(contact):
            if any(value.startswith('rope_') for value in item.attrib.values()):
                contact.remove(item)
    for mesh in root.findall('asset/mesh'):
        mesh.set('file', str((source.parent / mesh.get('file')).resolve()))
    actuator = root.find('actuator')
    for item in list(actuator):
        name = item.get('joint')
        if name not in LEFT_JOINTS:
            actuator.remove(item)
        else:
            lo, hi = physical.jnt_range[physical.joint(name).id]
            item.set('ctrlrange', f'{lo} {hi}')
            item.set('ctrllimited', 'true')
    if tcp_target:
        mujoco.mj_kinematics(physical, original)
        position = original.site_xpos[physical.site('left_grasp').id]
        target = ET.SubElement(root.find('worldbody'), 'body', name='teach_tcp_target',
                               mocap='true', pos=' '.join(map(str, position)))
        # Native mouse perturbations use the body's inertial frame. Keep its
        # origin at the TCP instead of the asymmetric decorative axes' centroid.
        ET.SubElement(target, 'inertial', pos='0 0 0', mass='.001', diaginertia='1e-6 1e-6 1e-6')
        ET.SubElement(target, 'geom', name='teach_tcp_handle', type='sphere', size='.025',
                      rgba='.1 .9 .3 .8', contype='0', conaffinity='0')
        for name, endpoint, color in [('x', '.08 0 0', '1 .2 .2 1'),
                                       ('y', '0 .08 0', '.2 1 .2 1'),
                                       ('z', '0 0 .08', '.2 .4 1 1')]:
            ET.SubElement(target, 'geom', name=f'teach_tcp_{name}', type='capsule', size='.004',
                          fromto=f'0 0 0 {endpoint}', rgba=color, contype='0', conaffinity='0')
    model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding='unicode'))
    data = mujoco.MjData(model)
    for j in range(model.njnt):
        name = model.joint(j).name
        old = physical.joint(name).id
        data.qpos[model.jnt_qposadr[j]] = original.qpos[physical.jnt_qposadr[old]]
    qids = model.jnt_qposadr[[model.joint(name).id for name in LEFT_JOINTS]]
    data.ctrl[:] = data.qpos[model.jnt_qposadr[model.actuator_trnid[:, 0]]]
    mujoco.mj_forward(model, data)
    return model, data, qids


def robot_collisions(model, data):
    return [c for c in contact_pairs(model, data) if
            not any((c[k] or '').startswith('rope_') for k in ('body1', 'body2')) and
            any((c[k] or '').startswith(('left_', 'right_')) for k in ('body1', 'body2'))]


def validate_path(model, data, qids, positions, times, maximum_speed, arm='left', interpolation='quintic_stop_at_keyframes'):
    positions, times = np.asarray(positions, dtype=float), np.asarray(times, dtype=float)
    joints = [model.joint(f'{arm}_joint{i}').id for i in range(1, 8)]
    validate_reference(positions, times, model.jnt_range[joints], maximum_speed, interpolation)
    slopes = reference_slopes(positions, times) if interpolation == 'pchip' else None
    initial = data.qpos.copy()
    try:
        # At the 5 rad/s cap, this gives no more than .01 rad per pose check.
        for time in np.linspace(0., times[-1], max(2, math.ceil(times[-1] / .002) + 1)):
            data.qpos[:] = initial
            data.qpos[qids] = sample_reference(positions, times, time, interpolation, slopes)
            mujoco.mj_kinematics(model, data)
            mujoco.mj_collision(model, data)
            collisions = robot_collisions(model, data)
            if collisions:
                raise ValueError(f'Path collision near {time:.3f}s: {collisions[0]}')
    finally:
        data.qpos[:] = initial
        mujoco.mj_forward(model, data)


def write_demonstration(path, source, positions, times, overwrite=False):
    path, source = Path(path).resolve(), Path(source).resolve()
    if path.suffix != '.json':
        raise ValueError('Demonstration output must have a .json suffix')
    csv_path = path.with_suffix('.csv')
    if path in (source, source.with_suffix('.json')):
        raise ValueError('Demonstration output would overwrite its source scene')
    if not overwrite and (path.exists() or csv_path.exists()):
        raise FileExistsError('Demonstration output already exists; choose a new recording directory')
    model, data, qids = pose_editor_model(source)
    manifest = read_scene_manifest(source)
    maximum_speed = manifest['scene'].get('maximum_arm_speed_rad_s', 5.)
    validate_path(model, data, qids, positions, times, maximum_speed)
    if not np.allclose(positions[0], data.qpos[qids], atol=1e-8, rtol=0):
        raise ValueError('Keep the initial pregrasped pose as the first keyframe')
    import os
    obj = {'schema_version': 1, 'task': 'whip', 'arm': 'left', 'origin': 'mujoco_kinematic_pose_editor',
           'joint_names': LEFT_JOINTS, 'angle_unit': 'rad', 'time_unit': 's',
           'interpolation': 'quintic_stop_at_keyframes', 'times_s': np.asarray(times).tolist(),
           'positions_rad': np.asarray(positions).tolist(),
           'source_scene': os.path.relpath(source, path.parent), 'source_scene_sha256': manifest['xml_sha256'],
           'validation': {'robot_path_checked': True, 'physics_replay_completed': False, 'trained': False}}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + '\n')
    with csv_path.open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['time_s', *[name + '_rad' for name in LEFT_JOINTS]])
        sample_times = np.unique(np.r_[np.arange(0., times[-1], .01), times[-1]])
        for time in sample_times:
            writer.writerow([time, *sample_reference(positions, times, time)])
    return obj


def prepare_demonstration_scene(demo_path, output_directory, report_path=None, maximum_arm_speed=None):
    """Derive a frozen motion scene without changing the recorded physical model."""
    obj, source, original = load_demonstration(demo_path, maximum_arm_speed)
    protected = {Path(demo_path).resolve(), Path(demo_path).with_suffix('.csv').resolve(),
                 source, source.with_suffix('.json')}
    outputs = [Path(output_directory) / 'motion.scene.xml', Path(output_directory) / 'motion.scene.json']
    if report_path is not None:
        report = Path(report_path)
        outputs += [report, *[report.with_suffix(suffix) for suffix in ('.csv', '.npz', '.scene.xml', '.scene.json')]]
    if any(path.resolve() in protected for path in outputs):
        raise ValueError('Replay output would overwrite the demonstration or its source scene')
    model = mujoco.MjModel.from_xml_path(str(source))
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.key('initial').id)
    names = obj['joint_names']
    arm = 'left' if names == LEFT_JOINTS else 'right'
    qids = model.jnt_qposadr[[model.joint(name).id for name in names]]
    speed_limit = original['scene'].get('maximum_arm_speed_rad_s', 5.) if maximum_arm_speed is None else maximum_arm_speed
    validate_path(model, data, qids, obj['positions_rad'], obj['times_s'], speed_limit, arm, obj['interpolation'])
    controller = RobotController(model)
    path = np.tile(data.qpos[controller.qids], (len(obj['times_s']), 1))
    indices = [controller.joints.index(model.joint(name).id) for name in names]
    path[:, indices] = obj['positions_rad']
    scene, manifest = snapshot_scene(source, Path(output_directory) / 'motion.json')
    manifest['scene']['maximum_arm_speed_rad_s'] = speed_limit
    parameters = manifest['scene']['whip']
    parameters.update(motion_source='demonstration', demonstration_times_s=obj['times_s'],
                      demonstration_interpolation=obj['interpolation'],
                      strike_start_s=obj.get('action_start_s', 0.),
                      strike_duration_s=obj['times_s'][-1] - obj.get('action_start_s', 0.))
    manifest['scene']['duration_s'] = obj['times_s'][-1] + 1.
    manifest['waypoints'] = {'demonstration': path.tolist()}
    if obj['interpolation'] == 'pchip':
        manifest['waypoints']['demonstration_slopes'] = reference_slopes(path, obj['times_s']).tolist()
    manifest['demonstration'] = {'file': str(Path(demo_path).resolve()),
                                 'sha256': hashlib.sha256(Path(demo_path).read_bytes()).hexdigest(),
                                 'origin': obj['origin'], 'physics_validated': False, 'trained': False}
    if 'import' in obj:
        manifest['demonstration']['import'] = obj['import']
    manifest['demonstration']['swing_count'] = obj.get('swing_count', 1)
    for key in ('retargeting', 'recoil', 'residual'):
        if key in obj:
            manifest['demonstration'][key] = obj[key]
    manifest['trajectory_preflight'] = 'demonstration joint limits, speed and robot/environment swept path checked; rope dynamics require replay'
    scene.with_suffix('.json').write_text(json.dumps(manifest, indent=2, allow_nan=False) + '\n')
    return scene
