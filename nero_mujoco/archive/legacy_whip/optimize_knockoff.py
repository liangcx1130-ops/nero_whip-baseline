#!/usr/bin/env python3
"""Retarget the recorded preparation into collision-checked whipping strokes."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from build_scene import snapshot_scene
from control import ROOT, RobotController
from demonstrations import (load_demonstration, prepare_demonstration_scene,
                            reference_peak_speeds, reference_slopes, robot_collisions)
from run_task import run_scene, apply_arm_force_limit
from tasks.common import ik_position, smoothstep
from tasks.whip import search_score


def stroke_kinematics(path, duration):
    """Probe the actual PCHIP path, including its internal curvature."""
    q = np.asarray(path)
    times = np.linspace(0., duration, len(q))
    slopes = reference_slopes(q, times)
    for time in np.linspace(0., duration, 2 * len(q) - 1):
        i = min(int(np.searchsorted(times, time, side='right') - 1), len(q) - 2)
        h = times[i + 1] - times[i]
        u = (time - times[i]) / h
        delta = q[i + 1] - q[i]
        a = h * slopes[i]
        b = 3 * delta - h * (2 * slopes[i] + slopes[i + 1])
        c = -2 * delta + h * (slopes[i] + slopes[i + 1])
        yield q[i] + a*u + b*u*u + c*u**3, (a + 2*b*u + 3*c*u*u)/h, (2*b + 6*c*u)/h**2


def make_stroke(demo_path, directory, strike_z, strike_seconds, maximum_speed=8.,
                strike_x=.68, strike_interpolation='cartesian', direct=False, stroke_feedforward=False, upward=False, strike_y=None, maximum_torque=None,
                cartesian_tolerance=.003):
    directory = Path(directory)
    obj, original, _ = load_demonstration(demo_path)
    if obj['arm'] != 'right':
        raise ValueError('This retargeting profile is for the supplied right-arm recording')
    source, manifest = snapshot_scene(original, directory / 'retarget.json')
    if maximum_torque is not None:
        apply_arm_force_limit(source, manifest, maximum_torque)
    model = mujoco.MjModel.from_xml_path(str(source.resolve()))
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.key('initial').id)
    right = model.jnt_qposadr[[model.joint(name).id for name in obj['joint_names']]]
    left = model.jnt_qposadr[[model.joint(f'left_joint{i}').id for i in range(1, 8)]]
    # The unused arm must clear the front whipping corridor. Only its initial
    # posture changes; meshes, object, pedestal, rope and actuator caps do not.
    settings = json.loads((ROOT / 'configs/scene.json').read_text())
    parked = settings['retrieve']['initial_joint_angles_rad']['left']
    data.qpos[left] = parked
    mujoco.mj_forward(model, data)
    if robot_collisions(model, data):
        raise ValueError('Inactive arm parking pose collides')
    tree = ET.parse(source)
    tree.getroot().find("keyframe/key[@name='initial']").set('qpos', ' '.join(map(str, data.qpos)))
    tree.write(source, encoding='utf-8', xml_declaration=True)
    manifest['xml_sha256'] = hashlib.sha256(source.read_bytes()).hexdigest()
    manifest['scene']['initial_joint_angles_rad']['left'] = parked
    manifest['scene']['whip']['initial_joint_angles_rad']['left'] = parked
    manifest['initialization_changes'] = {'inactive_left_arm': 'validated side parking posture', 'right_start': 'unchanged recorded pose'}
    source.with_suffix('.json').write_text(json.dumps(manifest, indent=2) + '\n')
    raw_times, raw_q = np.asarray(obj['times_s']), np.asarray(obj['positions_rad'])
    keep = raw_times <= (.15 if upward else 5.8)
    times, positions = raw_times[keep].tolist(), raw_q[keep].tolist()
    data.qpos[right] = positions[-1]
    phases = [('side_prepare', [.25, -.50, 1.45], 1.),
              ('front_prepare', [.30, -.15, 1.515], 1.),
              ('backswing', [.15, -.10, 1.595], .7),
              ('launch', [.48, -.05, 1.455], .35),
              ('strike', [strike_x, -.02, strike_z], strike_seconds)]
    if direct:
        phases = [phase for phase in phases if phase[0] != 'launch']
    if upward:
        phases = [('low_prepare', [.25, -.50, 1.15], 1.2),
                  ('backswing', [.20, -.50, 1.10], .4),
                  ('strike', [strike_x, -.15, strike_z], strike_seconds)]
    if strike_y is not None:
        phases[-1][1][1] = strike_y
    phase_report = []
    action_start = None
    for name, target, requested in phases:
        mujoco.mj_kinematics(model, data)
        origin = data.site_xpos[model.site('right_grasp').id].copy()
        path = [np.array(positions[-1])]
        try:
            if name == 'strike' and strike_interpolation == 'joint':
                start_pose = path[0]
                end_pose = ik_position(model, data, 'right', target, tolerance=.003)
                path = [start_pose + smoothstep(f) * (end_pose - start_pose) for f in np.linspace(0., 1., 41)]
            else:
                for fraction in np.linspace(0., 1., 41)[1:]:
                    if name == 'strike':
                        fraction = smoothstep(fraction)
                    pose = ik_position(model, data, 'right', origin + fraction * (np.asarray(target) - origin),
                                       tolerance=cartesian_tolerance if name == 'strike' else .003)
                    path.append(pose.copy())
        except ValueError as exc:
            raise ValueError(f'{name} target {target}: {exc}') from exc
        duration = requested
        peak = reference_peak_speeds(np.array(path), np.linspace(0., duration, len(path)), 'pchip').max()
        if peak > maximum_speed * .9:
            duration *= peak / (maximum_speed * .9)
        estimated_force = None
        if direct and name == 'strike':
            # Retiming respects the existing actuator caps, instead of raising
            # torque to make a fast posture appear trackable.
            probe = mujoco.MjData(model); probe.qpos[:] = data.qpos
            controller = RobotController(model)
            joints = [model.joint(name).id for name in obj['joint_names']]
            dofs = model.jnt_dofadr[joints]
            aids = [controller.aids[controller.joints.index(joint)] for joint in joints]
            delta = np.asarray(path[-1]) - np.asarray(path[0])
            inverse = np.empty(model.nv)
            for _ in range(25):
                estimated_force = 0.
                samples = stroke_kinematics(path, duration) if strike_interpolation == 'cartesian' else (
                    (path[0] + smoothstep(f)*delta,
                     (30*f**2 - 60*f**3 + 30*f**4)*delta/duration,
                     (60*f - 180*f**2 + 120*f**3)*delta/duration**2)
                    for f in np.linspace(0., 1., 81))
                for position, velocity, acceleration in samples:
                    probe.qpos[right] = position
                    probe.qvel[:] = 0.; probe.qacc[:] = 0.
                    probe.qvel[dofs] = velocity
                    probe.qacc[dofs] = acceleration
                    mujoco.mj_kinematics(model, probe); mujoco.mj_comPos(model, probe); mujoco.mj_comVel(model, probe)
                    mujoco.mj_rne(model, probe, 1, inverse)
                    estimated_force = max(estimated_force, float(abs(inverse[dofs]).max()))
                if estimated_force <= .9 * model.actuator_forcerange[aids, 1].min():
                    break
                duration *= 1.1
            else:
                raise ValueError('Cannot retime strike within existing actuator torque caps')
        start = times[-1]
        if name == 'strike':
            action_start = start
        if name == 'strike' and stroke_feedforward:
            manifest['scene']['acceleration_feedforward_start_reference_s'] = start
        times.extend((start + np.linspace(0., duration, len(path))[1:]).tolist())
        positions.extend(np.asarray(path[1:]).tolist())
        phase_report.append({'name': name, 'target_m': target, 'requested_duration_s': requested,
                             'duration_s': duration, 'ik_position_tolerance_m': (cartesian_tolerance if name == 'strike' and strike_interpolation == 'cartesian' else .003),
                             'achieved_target_m': data.site_xpos[model.site('right_grasp').id].tolist(),
                             'estimated_peak_inverse_dynamics_torque_nm': estimated_force,
                             'interpolation': strike_interpolation if name == 'strike' else 'cartesian'})
    obj.update(origin='recorded_preparation_with_IK_optimized_whip', times_s=times, positions_rad=positions,
               action_start_s=action_start, swing_count=1,
               source_scene=os.path.relpath(source, directory), source_scene_sha256=manifest['xml_sha256'],
               retargeting={'parent_demo': str(Path(demo_path).resolve()), 'preserved_prefix_end_s': float(raw_times[keep][-1]),
                            'phases': phase_report, 'inactive_left_arm_parked': True,
                            'swing_count': 1, 'stroke_direction': ('forward_horizontal' if upward and abs(strike_z - 1.10) < .05
                                                                 else 'forward_upward' if upward else 'forward_downward'),
                            'maximum_simulation_speed_rad_s': maximum_speed})
    obj['validation'] = {'robot_path_checked': False, 'physics_replay_completed': False, 'trained': False}
    path = directory / 'demo.json'
    source.with_suffix('.json').write_text(json.dumps(manifest, indent=2) + '\n')
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + '\n')
    return path, times[-1] + 3.


def candidate(job):
    demo, directory, height, seconds, *extra = job
    strike_x = extra[0] if extra else .68
    interpolation = extra[1] if len(extra) > 1 else 'cartesian'
    direct = extra[2] if len(extra) > 2 else False
    feedforward = extra[3] if len(extra) > 3 else False
    upward = extra[4] if len(extra) > 4 else False
    strike_y = extra[5] if len(extra) > 5 else None
    torque = extra[6] if len(extra) > 6 else None
    tolerance = extra[7] if len(extra) > 7 else .003
    maximum_speed = extra[8] if len(extra) > 8 else 8.
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    try:
        path, duration = make_stroke(demo, directory, height, seconds, maximum_speed=maximum_speed, strike_x=strike_x, strike_interpolation=interpolation, direct=direct, stroke_feedforward=feedforward, upward=upward, strike_y=strike_y, maximum_torque=torque, cartesian_tolerance=tolerance)
        scene = prepare_demonstration_scene(path, directory / 'model', directory / 'run.json', maximum_speed)
        result = run_scene(scene, directory / 'run.json', duration=duration, headless=True, record_frames=True,
                           maximum_arm_speed=maximum_speed, whip_goal='knock_off', maximum_arm_torque=torque)
        valid = result['numerically_valid'] and result['completed']
        return {'directory': str(directory), 'strike_z_m': height, 'requested_strike_seconds': seconds,
                'strike_x_m': strike_x, 'strike_interpolation': interpolation,
                'valid': valid, 'task_success': result['task_success'], 'outcome': result['outcome'],
                'score': search_score(result['metrics'], result['task_success']) if valid else 1000.,
                'metrics': result['metrics']}
    except (ValueError, RuntimeError, OSError) as exc:
        return {'directory': str(directory), 'valid': False, 'task_success': False, 'outcome': str(exc), 'score': 2000.}


def make_recoil(demo_path, directory, delay, pullback, seconds=.3):
    """Append a real arm recoil to the single-ended recorded whip, without binding the cube."""
    directory = Path(directory)
    obj, source, _ = load_demonstration(demo_path, 8.)
    if obj['arm'] != 'right':
        raise ValueError('Recoil profile requires a right-arm recording')
    model = mujoco.MjModel.from_xml_path(str(source))
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.key('initial').id)
    ids = model.jnt_qposadr[[model.joint(name).id for name in obj['joint_names']]]
    positions, times = np.asarray(obj['positions_rad']), np.asarray(obj['times_s'])
    data.qpos[ids] = positions[-1]
    mujoco.mj_forward(model, data)
    target = data.site_xpos[model.site('right_grasp').id] + [-pullback, 0., .06]
    end = ik_position(model, data, 'right', target, tolerance=.003)
    fractions = np.linspace(0., 1., 41)
    path = np.array([positions[-1] + smoothstep(f) * (end - positions[-1]) for f in fractions])
    peak = reference_peak_speeds(path, fractions * seconds, 'pchip').max()
    seconds *= max(1., peak / 7.2)
    onset = float(times[-1] + delay)
    new_times = np.r_[times, onset, onset + fractions[1:] * seconds]
    new_positions = np.vstack([positions, positions[-1], path[1:]])
    obj.update(origin='recorded_whip_with_arm_recoil', swing_count=2,
               times_s=new_times.tolist(), positions_rad=new_positions.tolist(),
               source_scene=os.path.relpath(source, directory),
               recoil={'parent_demo': str(Path(demo_path).resolve()), 'delay_after_reference_s': delay,
                       'pullback_m': pullback, 'lift_m': .06, 'duration_s': seconds,
                       'target_tcp_m': target.tolist(), 'cube_binding': False})
    obj['validation'] = {'robot_path_checked': False, 'physics_replay_completed': False, 'trained': False}
    path = directory / 'demo.json'
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + '\n')
    return path, float(new_times[-1] + 3.)


def recoil_candidate(job):
    demo, directory, delay, pullback = job
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    try:
        path, duration = make_recoil(demo, directory, delay, pullback)
        scene = prepare_demonstration_scene(path, directory / 'model', directory / 'run.json', 8.)
        report = run_scene(scene, directory / 'run.json', duration=duration, record_frames=True,
                           maximum_arm_speed=8., whip_goal='knock_off')
        valid = report['numerically_valid'] and report['completed']
        return {'directory': str(directory), 'delay_s': delay, 'pullback_m': pullback,
                'valid': valid, 'task_success': report['task_success'], 'outcome': report['outcome'],
                'score': search_score(report['metrics'], report['task_success']) if valid else 1000.,
                'metrics': report['metrics']}
    except (ValueError, RuntimeError, OSError) as exc:
        return {'directory': str(directory), 'valid': False, 'task_success': False, 'outcome': str(exc), 'score': 2000.}


def wrist_candidate(job):
    demo, directory, joint, start, seconds, shoulder, lateral, *extra = job
    fixed = extra[0] if extra else None
    limit = 5. if fixed is not None else 8.
    directory = Path(directory); directory.mkdir(parents=True, exist_ok=False)
    try:
        obj, source, _ = load_demonstration(demo, 8.)
        if obj['arm'] != 'right':
            raise ValueError('Wrist profile requires the recorded right-arm hit reference')
        times = np.asarray(obj['times_s']); q = np.asarray(obj['positions_rad'])
        weight = np.array([smoothstep((t / times[-1] - .61) / .15) for t in times])
        q[:, 0] += shoulder * weight
        q[:, 1] += lateral * weight
        cocking = np.array([smoothstep((t - 3.) / 1.4) for t in times])
        if fixed is None:
            cock, end = (-.4, .6) if joint == 6 else (-.5, .5)
            snap = np.array([smoothstep((t - start) / seconds) for t in times])
            q[:, joint - 1] += cock * cocking + (end - cock) * snap
        else:
            cock, end = 0., fixed
            q[:, joint - 1] += fixed * cocking
        obj.update(origin='coordinated_single_swing_wrist_flick' if fixed is None else 'single_swing_fixed_wrist_pose', swing_count=1, action_start_s=4.5,
                   source_scene=os.path.relpath(source, directory), positions_rad=q.tolist(),
                   wrist_flick={'parent_demo': str(Path(demo).resolve()), 'joint': joint,
                                'cock_rad': cock, 'end_rad': end, 'start_s': start, 'duration_s': seconds,
                                'fixed_wrist_offset_rad': fixed,
                                'additional_joint1_rad': shoulder, 'additional_joint2_rad': lateral})
        obj['validation'] = {'robot_path_checked': False, 'physics_replay_completed': False, 'trained': False}
        path = directory / 'demo.json'; path.write_text(json.dumps(obj, indent=2) + '\n')
        scene = prepare_demonstration_scene(path, directory / 'model', directory / 'run.json', limit)
        report = run_scene(scene, directory / 'run.json', duration=11.6, record_frames=True,
                           maximum_arm_speed=limit, whip_goal='knock_off')
        valid = report['numerically_valid'] and report['completed']
        return {'directory': str(directory), 'valid': valid, 'task_success': report['task_success'],
                'outcome': report['outcome'], 'wrist_flick': obj['wrist_flick'],
                'score': search_score(report['metrics'], report['task_success']) if valid else 1000., 'metrics': report['metrics']}
    except (ValueError, RuntimeError, OSError) as exc:
        return {'directory': str(directory), 'valid': False, 'task_success': False, 'outcome': str(exc), 'score': 2000.}


def smoothed_candidate(job):
    demo, directory, time_scale = job
    directory = Path(directory); directory.mkdir(parents=True, exist_ok=False)
    try:
        obj, original, _ = load_demonstration(demo, 8.)
        source, manifest = snapshot_scene(original, directory / 'smoothed_source.json')
        manifest['scene']['acceleration_feedforward'] = True
        source.with_suffix('.json').write_text(json.dumps(manifest, indent=2) + '\n')
        raw = np.asarray(obj['positions_rad']); raw_times = np.asarray(obj['times_s'])
        kernel = np.exp(-.5 * (np.arange(-5, 6) / 3.)**2); kernel /= kernel.sum()
        padded = np.pad(raw, ((5, 5), (0, 0)), mode='edge')
        q = np.column_stack([np.convolve(padded[:, j], kernel, mode='valid') for j in range(7)])
        q[0] = raw[0]
        smoothing_delta = np.max(abs(q - raw), axis=0).tolist()
        weight = np.array([smoothstep((t / raw_times[-1] - .61) / .15) for t in raw_times])
        q[:, 0] += .5 * weight; q[:, 1] -= .08 * weight
        obj.update(origin='smoothed_single_swing_reference', swing_count=1,
                   action_start_s=float(raw_times[-1] * .60 * time_scale),
                   positions_rad=q.tolist(), times_s=(raw_times * time_scale).tolist(),
                   source_scene=os.path.relpath(source, directory), source_scene_sha256=manifest['xml_sha256'],
                   smoothing={'method': '11-sample Gaussian weighted average; sigma=3 samples',
                              'maximum_joint_change_rad': smoothing_delta, 'first_pose_preserved': True,
                              'time_scale': time_scale, 'joint1_offset_rad': .5, 'joint2_offset_rad': -.08})
        obj['validation'] = {'robot_path_checked': False, 'physics_replay_completed': False, 'trained': False}
        path = directory / 'demo.json'; path.write_text(json.dumps(obj, indent=2) + '\n')
        scene = prepare_demonstration_scene(path, directory / 'model', directory / 'run.json', 8.)
        report = run_scene(scene, directory / 'run.json', duration=11.6, record_frames=True,
                           maximum_arm_speed=8., maximum_arm_torque=40., whip_goal='knock_off')
        valid = report['numerically_valid'] and report['completed']
        return {'directory': str(directory), 'time_scale': time_scale, 'valid': valid,
                'task_success': report['task_success'], 'outcome': report['outcome'],
                'score': search_score(report['metrics'], report['task_success']) if valid else 1000., 'metrics': report['metrics']}
    except (ValueError, RuntimeError, OSError) as exc:
        return {'directory': str(directory), 'valid': False, 'task_success': False, 'outcome': str(exc), 'score': 2000.}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--demonstration', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=3)
    parser.add_argument('--family', choices=['initial', 'reach', 'direct', 'direct_ff', 'upward', 'upward_aim', 'wrist', 'wrist_pose', 'torque', 'sidearm', 'sidearm_search', 'sidearm_force', 'fast_sidearm', 'fast_fine', 'sideways', 'cartesian_low', 'cartesian_reach', 'smooth'], default='initial')
    args = parser.parse_args()
    if args.workers <= 0:
        parser.error('workers must be positive')
    args.output_dir.mkdir(parents=True, exist_ok=False)
    variants = ([('nominal', 1.245, .3), ('lower', 1.12, .3), ('higher', 1.35, .3), ('fast', 1.245, .2)]
                if args.family == 'initial' else
                [('reach070', 1.08, .22, .70, 'joint'), ('reach071', 1.08, .22, .71, 'joint'),
                 ('reach070_low', 1.0, .22, .70, 'joint')])
    jobs = [(args.demonstration, args.output_dir / name, *parameters) for name, *parameters in variants]
    runner = candidate
    if args.family in ('direct', 'direct_ff'):
        jobs = [(args.demonstration, args.output_dir / name, z, .3, x, 'joint', True, args.family == 'direct_ff')
                for name, x, z in [('direct_nominal', .68, 1.245), ('direct_low', .70, 1.08), ('direct_high', .65, 1.30)]]
    if args.family == 'upward':
        jobs = [(args.demonstration, args.output_dir / name, z, .3, x, 'joint', True, True, True)
                for name, x, z in [('up_high', .55, 1.48), ('up_mid', .60, 1.40), ('up_low', .62, 1.35)]]
    if args.family == 'upward_aim':
        jobs = [(args.demonstration, args.output_dir / name, z, .3, x, 'joint', True, True, True, y)
                for name, x, y, z in [('aim_y010', .60, -.10, 1.40), ('aim_y005', .60, -.05, 1.40),
                                       ('aim_high', .55, -.10, 1.46)]]
    if args.family == 'wrist':
        jobs = [(args.demonstration, args.output_dir / name, *values) for name, *values in
                [('pitch_early', 6, 5.5, .35, .12, 0.), ('pitch_late', 6, 5.8, .3, .08, 0.),
                 ('side_flick', 7, 5.8, .32, 0., -.10)]]
        runner = wrist_candidate
    if args.family == 'wrist_pose':
        jobs = [(args.demonstration, args.output_dir / f'pitch{pitch}_side{side}', 6, 5.5, .35, 0., side, pitch)
                for pitch in (.2, .3, .4) for side in (-.02, -.04)]
        runner = wrist_candidate
    if args.family == 'torque':
        jobs = [(args.demonstration, args.output_dir / f'{name}_nm{torque}', z, .25, x,
                 'joint', True, True, False, None, torque)
                for torque in (30., 40.) for name, x, z in [('nominal', .68, 1.245), ('lower', .70, 1.08)]]
    if args.family == 'sidearm':
        jobs = [(args.demonstration, args.output_dir / name, z, .3, x, 'joint', True, True, True, y, 40.)
                for name, x, y, z in [('flat065', .65, -.10, 1.10), ('flat070', .70, -.10, 1.10),
                                       ('rising070', .70, -.15, 1.20)]]
    if args.family == 'smooth':
        jobs = [(args.demonstration, args.output_dir / f'scale_{scale}', scale) for scale in (.72, .60, .55)]
        runner = smoothed_candidate
    if args.family == 'sidearm_search':
        jobs = [(args.demonstration, args.output_dir / f'z{z}_y{y}_t{seconds}',
                 z, seconds, .70, 'joint', True, True, True, y, 40.)
                for z in (1.15, 1.20, 1.25) for y in (-.10, -.20) for seconds in (.18, .40)]
    if args.family == 'sidearm_force':
        jobs = [(args.demonstration, args.output_dir / f'z{z}_nm{torque}',
                 z, .18, .70, 'joint', True, True, True, -.15, torque)
                for z in (1.15, 1.20, 1.25) for torque in (60., 80.)]
    if args.family == 'cartesian_low':
        jobs = [(args.demonstration, args.output_dir / f'z{z}_t{seconds}',
                 z, seconds, .70, 'cartesian', True, True, True, -.15, 40., .0001)
                for z in (1.00, 1.05, 1.10) for seconds in (.45, .60)]
    if args.family == 'cartesian_reach':
        jobs = [(args.demonstration, args.output_dir / f'x{x}_z{z}',
                 z, .45, x, 'cartesian', True, True, True, -.15, 80., .0001)
                for x, z in ((.74, 1.05), (.74, 1.10), (.73, 1.15))]
    if args.family == 'fast_sidearm':
        jobs = [(args.demonstration, args.output_dir / f'z{z}_y{y}',
                 z, .18, .70, 'joint', True, True, True, y, 80., .003, 12.)
                for z in (1.15, 1.20, 1.25) for y in (-.10, -.15, -.20)]
    if args.family == 'fast_fine':
        jobs = [(args.demonstration, args.output_dir / f'z{z}_y{y}',
                 z, .18, .70, 'joint', True, True, True, y, 80., .003, 12.)
                for z in (1.18, 1.20, 1.22) for y in (-.18, -.20, -.22)
                if (z, y) != (1.20, -.20)]
    if args.family == 'sideways':
        jobs = [(args.demonstration, args.output_dir / f'z{z}_y{y}',
                 z, .25, .60, 'joint', True, True, True, y, 80., .003, 12.)
                for z in (1.05, 1.15) for y in (.10, .20)]
    results = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for future in as_completed([pool.submit(runner, job) for job in jobs]):
            result = future.result(); results.append(result)
            print(json.dumps({k: v for k, v in result.items() if k != 'metrics'}), flush=True)
    results.sort(key=lambda x: x['score'])
    (args.output_dir / 'summary.json').write_text(json.dumps({'scope': 'IK retargeting; no neural training or hardware calibration',
        'results': results, 'any_success': any(r['task_success'] for r in results)}, indent=2) + '\n')
    if not any(r['task_success'] for r in results):
        raise SystemExit(1)


if __name__ == '__main__':
    main()
