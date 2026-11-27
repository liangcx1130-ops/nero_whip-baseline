#!/usr/bin/env python3
"""Lower the outgoing TCP of a frozen whip reference without changing its clock."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import mujoco
import numpy as np

from build_scene import read_scene_manifest, snapshot_scene
from control import RobotController
from demonstrations import reference_slopes, validate_path
from tasks.common import ik_position, smoothstep


def lower_whip(source, output, drop, start_phase=.76, end_phase=.90):
    source, output = Path(source).resolve(), Path(output).resolve()
    manifest = read_scene_manifest(source)
    if manifest['task'] != 'whip' or manifest['scene']['whip'].get('motion_source') != 'demonstration':
        raise ValueError('Expected a frozen demonstration-based whip scene')
    if not math.isfinite(drop) or drop <= 0 or not 0 <= start_phase < end_phase <= 1:
        raise ValueError('Need a positive finite drop and 0 <= start phase < end phase <= 1')
    if output.with_suffix('.scene.xml') == source:
        raise ValueError('Choose a new output; preserve the original scene')
    model = mujoco.MjModel.from_xml_path(str(source))
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.key('initial').id)
    initial = data.qpos.copy()
    controller = RobotController(model)
    settings = manifest['scene']['whip']
    arm = settings.get('holding_arm', 'left')
    joints = [model.joint(f'{arm}_joint{i}').id for i in range(1, 8)]
    indices = [controller.joints.index(j) for j in joints]
    qids = model.jnt_qposadr[joints]
    sid = model.site(f'{arm}_grasp').id
    times = np.asarray(settings['demonstration_times_s'])
    reference = np.asarray(manifest['waypoints']['demonstration'])
    path = reference.copy()
    before, after, errors = [], [], []
    for i, (time, pose) in enumerate(zip(times, reference)):
        data.qpos[:] = initial
        data.qpos[controller.qids] = pose
        mujoco.mj_kinematics(model, data)
        origin = data.site_xpos[sid].copy()
        weight = smoothstep((time / times[-1] - start_phase) / (end_phase - start_phase))
        target = origin - [0., 0., drop * weight]
        if weight > 0:
            path[i, indices] = ik_position(model, data, arm, target, tolerance=.0001)
        mujoco.mj_kinematics(model, data)
        actual = data.site_xpos[sid].copy()
        before.append(origin.tolist()); after.append(actual.tolist())
        errors.append(float(np.linalg.norm(actual - target)))
    data.qpos[:] = initial
    maximum = manifest['scene'].get('maximum_arm_speed_rad_s', 5.)
    validate_path(model, data, qids, path[:, indices], times, maximum, arm, settings['demonstration_interpolation'])
    scene, result = snapshot_scene(source, output)
    result['waypoints']['demonstration'] = path.tolist()
    if settings['demonstration_interpolation'] == 'pchip':
        result['waypoints']['demonstration_slopes'] = reference_slopes(path, times).tolist()
    result['tcp_lowering'] = {'parent_scene': str(source), 'parent_scene_sha256': manifest['xml_sha256'],
                              'requested_drop_m': drop, 'start_phase': start_phase, 'end_phase': end_phase,
                              'maximum_position_error_m': max(errors), 'original_tcp_positions_m': before,
                              'lowered_tcp_positions_m': after, 'time_scale': 1.,
                              'trajectory_sha256': hashlib.sha256(path.tobytes()).hexdigest(),
                              'initial_pose_unchanged': bool(np.array_equal(path[0], reference[0])),
                              'swing_count': 1, 'trained': False}
    result['status'] = 'downward TCP residual; requires new physics validation'
    result['demonstration']['physics_validated'] = False
    result['demonstration']['trained'] = False
    scene.with_suffix('.json').write_text(json.dumps(result, indent=2) + '\n')
    return scene


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scene', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--drop', type=float, required=True, help='Downward TCP displacement in metres')
    parser.add_argument('--start-phase', type=float, default=.76)
    parser.add_argument('--end-phase', type=float, default=.90)
    args = parser.parse_args()
    print(lower_whip(args.scene, args.output, args.drop, args.start_phase, args.end_phase))


if __name__ == '__main__':
    main()
