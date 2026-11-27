#!/usr/bin/env python3
"""Import an offline Nero GUI joint recording with explicit units and arm mapping."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import shutil

import mujoco
import numpy as np

from build_scene import build_scene, read_scene_manifest
from control import ROOT, load_robot_model
from demonstrations import reference_peak_speeds, validate_path


def read_nero_csv(path, time_unit='ms', angle_unit='rad'):
    if time_unit not in ('ms', 's') or angle_unit not in ('rad', 'deg'):
        raise ValueError('Unsupported CSV units')
    columns = ['timestamp', *[f'j{i}' for i in range(7)], 'gripper']
    with Path(path).open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream)
        if not set(columns).issubset(reader.fieldnames or []):
            raise ValueError('CSV requires timestamp,j0,j1,j2,j3,j4,j5,j6,gripper')
        rows = [[float(row[key]) for key in columns] for row in reader]
    values = np.asarray(rows, dtype=float)
    if values.ndim != 2 or len(values) < 2 or not np.all(np.isfinite(values)):
        raise ValueError('CSV needs at least two finite samples')
    times = (values[:, 0] - values[0, 0]) * (.001 if time_unit == 'ms' else 1.)
    if np.any(np.diff(times) <= 0):
        raise ValueError('CSV timestamps must strictly increase')
    positions = values[:, 1:8] * (np.pi / 180 if angle_unit == 'deg' else 1.)
    return times, positions, values[:, 8]


def import_recording(source, directory, arm, time_unit='ms', angle_unit='rad',
                     limit_policy='reject', material='nylon'):
    if arm not in ('left', 'right') or limit_policy not in ('reject', 'project'):
        raise ValueError('Unknown arm or joint-limit policy')
    source, directory = Path(source).resolve(), Path(directory).resolve()
    times, raw, gripper = read_nero_csv(source, time_unit, angle_unit)
    directory.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(source, directory / 'original.csv')
    model = load_robot_model(ROOT / 'build/dual_nero_mujoco.urdf')
    names = [f'{arm}_joint{i}' for i in range(1, 8)]
    limits = model.jnt_range[[model.joint(name).id for name in names]]
    adjusted = np.clip(raw, limits[:, 0], limits[:, 1])
    changed = np.any(abs(adjusted - raw) > 1e-9, axis=1)
    exceeded = np.maximum(limits[:, 0] - raw, raw - limits[:, 1])
    peak = reference_peak_speeds(raw, times, 'pchip')
    audit = {'source': str(source), 'source_sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
             'arm': arm, 'mapping': dict(zip([f'j{i}' for i in range(7)], names)),
             'input_time_unit': time_unit, 'input_angle_unit': angle_unit,
             'sample_count': len(times), 'duration_s': float(times[-1]),
             'median_sample_interval_s': float(np.median(np.diff(times))),
             'joint_limits_rad': limits.tolist(), 'raw_joint_min_rad': raw.min(0).tolist(),
             'raw_joint_max_rad': raw.max(0).tolist(), 'raw_joint_limits_valid': not bool(changed.any()),
             'out_of_limit_samples': int(changed.sum()), 'maximum_limit_excess_deg': float(np.rad2deg(max(0., exceeded.max()))),
             'raw_reference_peak_speed_rad_s': float(peak.max()),
             'limit_policy': limit_policy, 'trajectory_modified': bool(changed.any() and limit_policy == 'project'),
             'gripper_input_range': [float(gripper.min()), float(gripper.max())],
             'gripper_model': 'recorded opening preserved in original.csv; ideal point endpoint constraint retained',
             'controller': 'PD with velocity reference and gravity/Coriolis feedforward; measured-position acceleration feedforward disabled',
             'physics_validated': False, 'trained': False}
    audit_path = directory / 'import_report.json'
    def save_audit():
        audit_path.write_text(json.dumps(audit, indent=2, allow_nan=False) + '\n')
    save_audit()
    if changed.any() and limit_policy == 'reject':
        audit['status'] = 'rejected_joint_limits'
        save_audit()
        return audit
    positions = adjusted if limit_policy == 'project' else raw.copy()
    audit['maximum_adjustment_rad'] = np.max(abs(positions - raw), axis=0).tolist()
    config = json.loads((ROOT / 'configs/scene.json').read_text())
    # Sample-and-hold encoder feedback is not an acceleration command. Its
    # second differences can saturate inverse-dynamics feedforward actuators.
    config['acceleration_feedforward'] = False
    # Keep the inactive arm in the already validated whip avoidance posture.
    initial = dict(config['initial_joint_angles_rad'])
    initial.update(config['whip'].get('initial_joint_angles_rad', {}))
    initial[arm] = positions[0].tolist()
    config['whip']['initial_joint_angles_rad'] = initial
    config['whip'].pop('initial_grasp_position_m', None)
    config['whip']['holding_arm'] = arm
    # The user's first TCP is close to the tabletop: initialize an unwrapped
    # draped curve rather than hanging a long rope through the table.
    config['whip']['initial_shape'] = 'table'
    trajectory = {'positions_rad': positions.tolist(), 'times_s': times.tolist(), 'interpolation': 'pchip'}
    try:
        scene = build_scene('whip', material, output=directory / 'source.xml', scene_config=config,
                            joint_trajectory=trajectory)
        physical = mujoco.MjModel.from_xml_path(str(scene.resolve()))
        data = mujoco.MjData(physical)
        mujoco.mj_resetDataKeyframe(physical, data, physical.key('initial').id)
        qids = physical.jnt_qposadr[[physical.joint(name).id for name in names]]
        validate_path(physical, data, qids, positions, times, config['maximum_arm_speed_rad_s'], arm, 'pchip')
    except (ValueError, RuntimeError) as exc:
        audit.update(status='rejected_scene_or_path', error=str(exc))
        save_audit()
        return audit
    manifest = read_scene_manifest(scene)
    obj = {'schema_version': 1, 'task': 'whip', 'arm': arm, 'origin': 'nero_gui_csv',
           'joint_names': names, 'angle_unit': 'rad', 'time_unit': 's', 'interpolation': 'pchip',
           'times_s': times.tolist(), 'positions_rad': positions.tolist(),
           'source_scene': os.path.relpath(scene, directory), 'source_scene_sha256': manifest['xml_sha256'],
           'import': audit.copy(),
           'validation': {'robot_path_checked': True, 'physics_replay_completed': False, 'trained': False}}
    demo = directory / 'demo.json'
    demo.write_text(json.dumps(obj, indent=2, allow_nan=False) + '\n')
    audit.update(status='imported', demonstration=str(demo), initial_rope_shape='table', material=material)
    save_audit()
    return audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('csv', type=Path)
    parser.add_argument('--arm', choices=['left', 'right'], required=True)
    parser.add_argument('--time-unit', choices=['ms', 's'], required=True)
    parser.add_argument('--angle-unit', choices=['rad', 'deg'], required=True)
    parser.add_argument('--limit-policy', choices=['reject', 'project'], default='reject',
                        help='project creates a separately labelled in-limit derivative; never changes model limits')
    parser.add_argument('--material', choices=['cotton', 'nylon', 'cloth'], default='nylon')
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    audit = import_recording(args.csv, args.output_dir, args.arm, args.time_unit, args.angle_unit,
                             args.limit_policy, args.material)
    print(json.dumps(audit, indent=2))
    if audit['status'] != 'imported':
        raise SystemExit(1)


if __name__ == '__main__':
    main()
