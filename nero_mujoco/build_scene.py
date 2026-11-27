#!/usr/bin/env python3
"""Generate native-servo NERO scenes; outputs include reproducible parameter snapshots."""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from control import ROOT, RobotController, contact_pairs, robot_xml
from rope_model import add_rope, initial_curve, load_material, vector
from tasks.common import ik_position, reach_bound


def read_scene_manifest(path):
    path = Path(path)
    manifest = json.loads(path.with_suffix('.json').read_text())
    if hashlib.sha256(path.read_bytes()).hexdigest() != manifest['xml_sha256']:
        raise ValueError('Scene XML does not match its parameter snapshot; rebuild it')
    for filename, expected in manifest.get('asset_sha256', {}).items():
        asset = (path.parent / filename).resolve()
        if hashlib.sha256(asset.read_bytes()).hexdigest() != expected:
            raise ValueError(f'Scene mesh changed since generation: {filename}')
    return manifest


def snapshot_scene(path, report_path):
    """Keep each run's XML and settings independent of later scene regeneration."""
    path, report_path = Path(path).resolve(), Path(report_path).resolve()
    if report_path in (path, path.with_suffix('.json')):
        raise ValueError('Report would overwrite the input scene or its manifest')
    manifest = read_scene_manifest(path)
    target = report_path.with_suffix('.scene.xml')
    if target == path:
        return path, manifest
    target.parent.mkdir(parents=True, exist_ok=True)
    tree = ET.parse(path)
    assets = {}
    for mesh in tree.getroot().findall('asset/mesh'):
        if 'file' not in mesh.attrib:
            continue
        asset = (path.parent / mesh.attrib['file']).resolve()
        relative = os.path.relpath(asset, target.parent)
        mesh.set('file', relative)
        assets[relative] = hashlib.sha256(asset.read_bytes()).hexdigest()
    tree.write(target, encoding='utf-8', xml_declaration=True)
    manifest['source_scene_xml_sha256'] = manifest['xml_sha256']
    manifest['source_scene_path'] = str(path)
    manifest['xml_sha256'] = hashlib.sha256(target.read_bytes()).hexdigest()
    manifest['asset_sha256'] = assets
    target.with_suffix('.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    return target, manifest


def validate_action_timing(config, task):
    parameters = config[task]
    phases = ['prepare']
    if task == 'whip':
        if 'launch_start_s' in parameters:
            phases.append('launch')
        phases.append('strike')
    else:
        phases.append('throw')
        if 'capture_start_s' in parameters:
            phases.append('capture')
        if 'lower_start_s' in parameters:
            phases.append('lower')
        phases.append('pull')
    previous_end = 0.
    for phase in phases:
        start = float(parameters.get(f'{phase}_start_s', float('nan')))
        duration = float(parameters.get(f'{phase}_duration_s', float('nan')))
        if not np.isfinite(start) or not np.isfinite(duration) or duration <= 0 or start < previous_end - 1e-9:
            raise ValueError(f'{task} {phase}: phases need finite, positive durations and non-overlapping times')
        previous_end = start + duration


def build_scene(task='whip', material_name='cotton', source=None, output=None, segment_length=None, timestep=None, scene_config=None, joint_trajectory=None):
    if task not in ('whip', 'retrieve'):
        raise ValueError('Task must be whip or retrieve')
    source = Path(source or ROOT / 'build/dual_nero_mujoco.urdf')
    variant = '' if segment_length is None and timestep is None else f'_ds{segment_length or 0.02:g}_dt{timestep or 0.0002:g}'
    output = Path(output or ROOT / 'build/scenes' / f'{task}_{material_name}{variant}.xml')
    config = json.loads((ROOT / 'configs/scene.json').read_text()) if scene_config is None else json.loads(json.dumps(scene_config))
    # Task-local target dimensions keep the retrieve scene independent of whip.
    for key in ('cube_size_m', 'cube_mass_kg'):
        if key in config[task]:
            config[key] = config[task][key]
        if not np.isfinite(config[key]) or config[key] <= 0:
            raise ValueError(f'{key} must be positive and finite')
    if joint_trajectory is None:
        validate_action_timing(config, task)
    elif task != 'whip':
        raise ValueError('Imported joint trajectories currently support whip only')
    holder = config['whip'].get('holding_arm', 'left')
    if holder not in ('left', 'right'):
        raise ValueError('Unknown whip holding arm')
    config['initial_joint_angles_rad'].update(config[task].get('initial_joint_angles_rad', {}))
    pedestal = float(config[task].get('pedestal_height_m', 0.))
    if not np.isfinite(pedestal) or pedestal < 0:
        raise ValueError('Pedestal height must be finite and nonnegative')
    if pedestal:
        config['cube_position_m'][2] = config['table_top_m'] + pedestal + config['cube_size_m'] / 2
    material = load_material(material_name)
    transverse_half_size = material['width_m'] / 2 if material['shape'] == 'ribbon' else material['diameter_m'] / 2
    lateral_offset = config['cube_position_m'][1] + config['cube_size_m'] / 2 + transverse_half_size + config.get('initial_rope_cube_clearance_m', .006)
    material['length_m'] = config[task].get('rope_length_m', material['length_m'])
    if segment_length is not None:
        if not np.isfinite(segment_length) or segment_length <= 0:
            raise ValueError('segment length must be positive and finite')
        config['segment_length_m'] = segment_length
    if timestep is not None:
        if not np.isfinite(timestep) or timestep <= 0:
            raise ValueError('timestep must be positive and finite')
        config['timestep_s'] = timestep
    robot_settings = json.loads((ROOT / 'configs/robot.json').read_text())
    if robot_settings.get('mounting') and not np.isclose(config['table_top_m'], robot_settings['mounting']['tabletop_z_m']):
        raise ValueError('Scene tabletop must match the measured mounting reference')
    root = robot_xml(source, robot_settings)
    root.set('model', f'nero_{task}_{material_name}')
    root.find('option').set('timestep', str(config['timestep_s']))
    root.find('option').set('cone', 'elliptic')
    root.find('option').set('solver', 'Newton')
    root.find('option').set('iterations', '100')
    root.find('option').set('tolerance', '1e-9')
    base_model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding='unicode'))
    data = mujoco.MjData(base_model)
    for side, angles in config['initial_joint_angles_rad'].items():
        for i, angle in enumerate(angles, 1):
            j = mujoco.mj_name2id(base_model, mujoco.mjtObj.mjOBJ_JOINT, f'{side}_joint{i}')
            data.qpos[base_model.jnt_qposadr[j]] = angle
    if task == 'retrieve':
        for side, point in config['retrieve']['initial_grasp_positions_m'].items():
            angles = ik_position(base_model, data, side, point)
            config['initial_joint_angles_rad'][side] = angles.tolist()
    elif 'initial_grasp_position_m' in config['whip'] and joint_trajectory is None:
        angles = ik_position(base_model, data, holder, config['whip']['initial_grasp_position_m'])
        config['initial_joint_angles_rad'][holder] = angles.tolist()
    mujoco.mj_forward(base_model, data)
    start, end = [data.site_xpos[mujoco.mj_name2id(base_model, mujoco.mjtObj.mjOBJ_SITE, f'{side}_grasp')].copy()
                  for side in ('left', 'right')]
    grasp_directions = {}
    if config.get('grasp_orientation', False):
        import math
        points = initial_curve(start, end, task, material['length_m'], math.ceil(material['length_m'] / config['segment_length_m']),
                               config['retrieve'].get('initial_bow_direction', 1) if task == 'retrieve' else 1, lateral_offset, config[task].get('initial_shape', 'table'))
        grasp_directions['left'] = points[1] - points[0]
        if task == 'retrieve':
            grasp_directions['right'] = points[-2] - points[-1]
        for side, position in [('left', start), ('right', end)]:
            if side in grasp_directions:
                angles = ik_position(base_model, data, side, position, direction=grasp_directions[side], orientation_axis=config.get('grasp_axis', 2))
                config['initial_joint_angles_rad'][side] = angles.tolist()
        mujoco.mj_forward(base_model, data)
        start, end = [data.site_xpos[mujoco.mj_name2id(base_model, mujoco.mjtObj.mjOBJ_SITE, f'{side}_grasp')].copy() for side in ('left', 'right')]
    hand_frames = {side: data.xquat[mujoco.mj_name2id(base_model, mujoco.mjtObj.mjOBJ_BODY, f'{side}_gripper_base')].copy()
                   for side in ('left', 'right')}
    controller = RobotController(base_model)
    initial_robot = data.qpos[controller.qids].copy()
    waypoints = {}
    def cartesian_path(label, destinations):
        interpolation = config[task].get(f'{label}_path_interpolation', 'cartesian')
        if interpolation not in ('cartesian', 'joint'):
            raise ValueError(f'{label}: path interpolation must be cartesian or joint')
        if interpolation == 'joint' and config.get('grasp_orientation', False):
            raise ValueError('Joint interpolation cannot enforce a fixed grasp direction along the path')
        mujoco.mj_kinematics(base_model, data)
        origins = {side: data.site_xpos[mujoco.mj_name2id(base_model, mujoco.mjtObj.mjOBJ_SITE, f'{side}_grasp')].copy()
                   for side in destinations}
        path = [data.qpos[controller.qids].tolist()]
        for fraction in np.linspace(0, 1, 41)[1:]:
            for side, destination in destinations.items():
                desired = origins[side] + fraction * (destination - origins[side])
                try:
                    ik_position(base_model, data, side, desired, tolerance=config.get('ik_position_tolerance_m', .003), direction=grasp_directions.get(side), orientation_axis=config.get('grasp_axis', 2))
                except ValueError as exc:
                    raise ValueError(f'{label} path at {fraction:.3f}, {side} target {desired.tolist()}: {exc}') from exc
            path.append(data.qpos[controller.qids].tolist())
        if interpolation == 'joint':
            path = np.linspace(path[0], path[-1], len(path)).tolist()
        return path
    if joint_trajectory is not None:
        from demonstrations import reference_slopes, validate_reference
        q = np.asarray(joint_trajectory['positions_rad'], dtype=float)
        times = np.asarray(joint_trajectory['times_s'], dtype=float)
        interpolation = joint_trajectory.get('interpolation', 'pchip')
        names = [f'{holder}_joint{i}' for i in range(1, 8)]
        ids = [base_model.joint(name).id for name in names]
        validate_reference(q, times, base_model.jnt_range[ids], config['maximum_arm_speed_rad_s'], interpolation)
        indices = [controller.joints.index(j) for j in ids]
        if not np.allclose(q[0], initial_robot[indices], atol=1e-8, rtol=0):
            raise ValueError('Imported trajectory must start at the configured initial pose')
        path = np.tile(initial_robot, (len(times), 1))
        path[:, indices] = q
        waypoints['demonstration'] = path.tolist()
        if interpolation == 'pchip':
            waypoints['demonstration_slopes'] = reference_slopes(path, times).tolist()
        config['whip'].update(motion_source='demonstration', demonstration_times_s=times.tolist(),
                              demonstration_interpolation=interpolation, strike_start_s=0., strike_duration_s=float(times[-1]))
        config['duration_s'] = float(times[-1]) + 1.
    elif task == 'retrieve':
        phases = [('prepare', config['retrieve'].get('prepare_displacement_m', 0.)),
                  ('throw', config['retrieve']['forward_displacement_m'])]
        if 'capture_start_s' in config['retrieve']:
            phases.append(('capture', config['retrieve'].get('capture_forward_displacement_m', config['retrieve']['forward_displacement_m'])))
        if 'lower_start_s' in config['retrieve']:
            phases.append(('lower', config['retrieve']['lower_forward_displacement_m']))
        phases.append(('pull', config['retrieve']['return_displacement_m']))
        for label, displacement in phases:
            destinations = {}
            for side, point in [('left', start), ('right', end)]:
                sign = 1 if side == 'left' else -1
                if label == 'pull':
                    spread = sign * config['retrieve']['pull_spread_m']
                elif label in ('throw', 'capture', 'lower'):
                    inward = config['retrieve'].get(f'{label}_inward_m', config['retrieve']['throw_inward_m'])
                    spread = -sign * inward
                else:
                    spread = sign * config['retrieve']['prepare_spread_m']
                lift = config['retrieve'].get(f'{label}_lift_m', config['retrieve']['throw_lift_m'])
                lateral = config['retrieve'].get(f'{label}_lateral_offset_m', 0.)
                desired = point + [displacement, spread + lateral, lift]
                destinations[side] = desired
            waypoints[label] = cartesian_path(label, destinations)
    else:
        phases = [('prepare', config['whip']['prepare_displacement_m'])]
        if 'launch_start_s' in config['whip']:
            phases.append(('launch', config['whip']['launch_displacement_m']))
        phases.append(('strike', config['whip']['strike_displacement_m']))
        for label, offset in phases:
            origin = start if holder == 'left' else end
            waypoints[label] = cartesian_path(label, {holder: origin + offset})
        # Reverse the validated outbound corridor instead of choosing a new IK branch.
        waypoints['recover'] = waypoints['strike'][::-1]
        for label, _ in phases[-2::-1]:
            waypoints['recover'] += waypoints[label][-2::-1]
    world = root.find('worldbody')
    ET.SubElement(world, 'light', pos='0 0 3', dir='0 0 -1', diffuse='.8 .8 .8')
    ET.SubElement(world, 'geom', name='ground', type='plane', pos='0 0 -.08', size='4 4 .1', rgba='.2 .25 .3 1')
    ET.SubElement(world, 'geom', name='table', type='box',
                  pos=vector([config['table_center_x_m'], 0, config['table_top_m'] - .03]),
                  size=vector(config['table_half_size_xy_m'] + [.03]), rgba='.5 .45 .35 1', friction='.5 .005 .0001', solref='.002 1', solimp='.95 .99 .001')
    if pedestal:
        ET.SubElement(world, 'geom', name='target_pedestal', type='box',
                      pos=vector([*config['cube_position_m'][:2], config['table_top_m'] + pedestal / 2]),
                      size=vector(config[task].get('pedestal_half_size_xy_m', [.1, .1]) + [pedestal / 2]),
                      rgba='.32 .36 .4 1', friction=vector(config['cube_friction']))
    cube = ET.SubElement(world, 'body', name='cube', pos=vector(config['cube_position_m']))
    ET.SubElement(cube, 'freejoint', name='cube_free')
    half = config['cube_size_m'] / 2
    ET.SubElement(cube, 'geom', name='cube_geom', type='box', size=vector([half] * 3),
                  mass=str(config['cube_mass_kg']), friction=vector(config['cube_friction']), rgba='.65 .35 .12 1', solref='.002 1', solimp='.95 .99 .001')
    ET.SubElement(cube, 'site', name='cube_center', size='.005', rgba='1 1 1 1')
    grasp_type = config.get('grasp_constraint', 'point')
    rope_start = end if task == 'whip' and holder == 'right' else start
    rope_info = add_rope(root, material, rope_start, end, task, config['segment_length_m'], grasp_type=grasp_type, holding_arm=holder,
                         bow_direction=config['retrieve'].get('initial_bow_direction', 1) if task == 'retrieve' else 1,
                         lateral_offset=lateral_offset, initial_shape=config[task].get('initial_shape', 'table'),
                         initial_roll_rad=config[task].get('ribbon_initial_roll_rad', 0.) if material['shape'] == 'ribbon' else 0.)
    if grasp_type == 'clamped':
        frames = [(holder, 'first_frame_quat')] if task == 'whip' else [('left', 'first_frame_quat'), ('right', 'last_frame_quat')]
        for side, key in frames:
            inverse = hand_frames[side].copy(); inverse[1:] *= -1
            local = np.empty(4)
            mujoco.mju_mulQuat(local, inverse, np.array(rope_info[key]))
            root.find(f".//site[@name='{side}_grasp']").set('quat', vector(local))
        config['grasp_model'] = 'pregrasped clamped endpoint weld constraints; friction grasp not validated'
    # Use one documented task-contact response on both sides of a collision;
    # averaging a fast rope with a slow imported robot geom would soften impact.
    for geom in root.findall('.//geom'):
        geom.set('solref', f"{config.get('contact_time_constant_s', .001)} 1")
        geom.set('solimp', '.98 .995 .0001')
    model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding='unicode'))
    qpos = model.qpos0.copy()
    for side, angles in config['initial_joint_angles_rad'].items():
        for i, angle in enumerate(angles, 1):
            j = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f'{side}_joint{i}')
            qpos[model.jnt_qposadr[j]] = angle
    probe = mujoco.MjData(model)
    full_controller = RobotController(model)
    probe.qpos[:] = qpos
    mujoco.mj_forward(model, probe)
    initial_penetrations = contact_pairs(model, probe)
    if initial_penetrations:
        raise ValueError(f'Initial scene penetration exceeds 1mm: {initial_penetrations[0]}')
    for label, path in waypoints.items():
        if label == 'demonstration_slopes':
            continue
        for index, pose in enumerate(path):
            probe.qpos[:] = qpos
            probe.qpos[full_controller.qids] = pose
            mujoco.mj_kinematics(model, probe)
            mujoco.mj_collision(model, probe)
            violations = [p for p in contact_pairs(model, probe, .002)
                          if not any((p[k] or '').startswith('rope_') for k in ('body1', 'body2'))
                          and any((p[k] or '').startswith(('left_', 'right_')) for k in ('body1', 'body2'))]
            if violations:
                raise ValueError(f'Robot path collision in {label}[{index}]: {violations[0]}')
    keyframe = ET.SubElement(root, 'keyframe')
    ET.SubElement(keyframe, 'key', name='initial', qpos=vector(qpos))
    visual = root.find('visual')
    if visual is None:
        visual = ET.SubElement(root, 'visual')
    ET.SubElement(visual, 'global', offwidth='1280', offheight='720')
    ET.SubElement(world, 'camera', name='overview', pos='1.8 -1.8 2.0', xyaxes='.78 .62 0 -.25 .32 .91')
    output.parent.mkdir(parents=True, exist_ok=True)
    for mesh in root.findall('asset/mesh'):
        mesh.set('file', os.path.relpath(mesh.attrib['file'], output.parent.resolve()))
    ET.indent(root, space='  ')
    ET.ElementTree(root).write(output, encoding='utf-8', xml_declaration=True)
    # Re-load the exact saved artifact before reporting it as generated.
    mujoco.MjModel.from_xml_path(str(output.resolve()))
    bounds = {}
    for side in ('left', 'right'):
        center, radius = reach_bound(base_model, side)
        bounds[side] = {'center_m': center.tolist(), 'radius_m': radius,
                        'reference_joint': f'{side}_joint1',
                        'method': 'triangle inequality from first joint anchor to grasp site'}
    report = {'task': task, 'material': material, 'scene': config, 'rope': rope_info,
              'robot_settings': robot_settings,
              'waypoints': waypoints, 'reach_bounds': bounds,
              'xml_sha256': hashlib.sha256(output.read_bytes()).hexdigest(),
              'source_urdf': str(source.resolve()), 'source_sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
              'mujoco_version': mujoco.__version__, 'status': 'generated, task success not yet validated',
              'trajectory_preflight': 'all generated joint-path samples checked against robot and environment; dynamic rope collisions still require simulation',
              'limitations': [f'{grasp_type} endpoint constraints; friction grasp pending', 'unidentified material stiffness and friction',
                              'segmented ribbon approximation', 'full IRP training not implemented']}
    report['asset_sha256'] = {mesh.attrib['file']: hashlib.sha256((output.parent / mesh.attrib['file']).read_bytes()).hexdigest()
                              for mesh in root.findall('asset/mesh') if 'file' in mesh.attrib}
    output.with_suffix('.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--task', choices=['whip', 'retrieve', 'all'], default='all')
    parser.add_argument('--material', choices=['cotton', 'nylon', 'cloth', 'all'], default='all')
    parser.add_argument('--model', type=Path, default=ROOT / 'build/dual_nero_mujoco.urdf')
    parser.add_argument('--config', type=Path, help='Scene JSON; defaults to configs/scene.json')
    parser.add_argument('--segment-length', type=float)
    parser.add_argument('--dt', type=float)
    args = parser.parse_args()
    for task in (['whip', 'retrieve'] if args.task == 'all' else [args.task]):
        for material in (['cotton', 'nylon', 'cloth'] if args.material == 'all' else [args.material]):
            config = None if args.config is None else json.loads(args.config.read_text())
            print(build_scene(task, material, args.model, segment_length=args.segment_length, timestep=args.dt, scene_config=config))


if __name__ == '__main__':
    main()
