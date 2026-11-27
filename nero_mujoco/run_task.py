#!/usr/bin/env python3
"""Run generated NERO rope tasks; report task failure separately from numerical validity."""
from __future__ import annotations
import argparse
import contextlib
import hashlib
import json
import math
from pathlib import Path
import time
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from build_scene import build_scene, read_scene_manifest, snapshot_scene
from control import ROOT, RobotController, contact_pairs, step_checked
from rope_model import RopePhysics
from tasks import retrieve, whip
from tasks.forward_strike import ForwardStrikeMonitor
from tasks.common import force_on_geom, ik_position, contact_point_velocity
from demonstrations import reference_peak_speeds
from prepare_urdf import ARM_JOINTS

RUNTIME_SOURCE_SHA256 = {
    name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
    for name in ['control.py', 'mounting.py', 'rope_model.py', 'run_task.py', 'build_scene.py',
                 'tasks/common.py', 'tasks/whip.py', 'tasks/retrieve.py', 'tasks/forward_strike.py', 'demonstrations.py']
}

def evaluate_initial_reach(manifest):
    center = np.asarray(manifest['scene']['cube_position_m'])
    # Bounding sphere of the entire cube makes the outside test conservative.
    cube_radius = math.sqrt(3) * manifest['scene']['cube_size_m'] / 2
    return all(np.linalg.norm(center - np.asarray(b['center_m'])) - cube_radius > b['radius_m']
               for b in manifest['reach_bounds'].values())


def apply_arm_force_limit(scene, manifest, torque):
    """Explicit simulation actuator override on a generated snapshot only."""
    if not math.isfinite(torque) or torque <= 0:
        raise ValueError('Simulation arm torque limit must be positive and finite')
    original = ET.parse(manifest['source_urdf']).getroot()
    efforts = [float(j.find('limit').get('effort')) for j in original.findall('joint') if j.get('name') in ARM_JOINTS]
    if not efforts or torque > min(efforts):
        raise ValueError('Simulation torque override exceeds the source URDF effort reference')
    tree = ET.parse(scene)
    for actuator in tree.getroot().findall('actuator/*'):
        if actuator.get('joint') in ARM_JOINTS:
            actuator.set('forcelimited', 'true')
            actuator.set('forcerange', f'{-torque} {torque}')
    tree.write(scene, encoding='utf-8', xml_declaration=True)
    baseline = manifest.get('arm_force_override', {}).get('baseline_nm', manifest['robot_settings']['arm']['force_limit'])
    manifest['arm_force_override'] = {'baseline_nm': baseline, 'simulation_limit_nm': torque,
                                    'source_urdf_effort_reference_nm': min(efforts), 'hardware_validated': False}
    manifest['robot_settings']['arm']['force_limit'] = torque
    manifest['scene']['simulation_arm_force_limit_nm'] = torque
    manifest['xml_sha256'] = hashlib.sha256(Path(scene).read_bytes()).hexdigest()
    Path(scene).with_suffix('.json').write_text(json.dumps(manifest, indent=2) + '\n')


def configure_whip_run(manifest, waypoints, model, controller, speed_factor=None,
                       maximum_arm_speed=None, minimum_displacement=None, whip_goal='knock_off'):
    """Apply run-local settings; reference timestamps and source scenes stay intact."""
    config = manifest['scene']
    p = config['whip']
    previous_factor = p.get('speed_factor', 1.)
    factor = previous_factor if speed_factor is None else speed_factor
    maximum = config.get('maximum_arm_speed_rad_s', 5.) if maximum_arm_speed is None else maximum_arm_speed
    threshold = p.get('minimum_displacement_m', .005) if minimum_displacement is None else minimum_displacement
    if any(not math.isfinite(value) or value <= 0 for value in (factor, previous_factor, maximum, threshold)):
        raise ValueError('Speed factor, speed limit and displacement threshold must be positive and finite')
    if whip_goal not in ('knock_off', 'displacement', 'forward_hit'):
        raise ValueError('Unknown whip goal')
    if whip_goal in ('knock_off', 'forward_hit') and manifest.get('demonstration', {}).get('swing_count', 1) != 1:
        raise ValueError('Knock-off evaluation requires one swing')
    if p.get('motion_source') == 'demonstration':
        end = p['demonstration_times_s'][-1]
        q = waypoints['demonstration'][:, controller.arm_indices]
        peak = float(reference_peak_speeds(q, np.asarray(p['demonstration_times_s']),
                     p.get('demonstration_interpolation', 'quintic_stop_at_keyframes')).max()) * factor
    else:
        end = p['strike_start_s'] + p['strike_duration_s'] + 3.
        # Sample the existing composed Hermite/time-easing reference at 1 ms.
        # Dynamic speed checks remain active at every simulation step.
        probe_config = dict(config, whip=dict(p, speed_factor=factor))
        grid = np.linspace(0, end / factor, max(2, math.ceil(end / factor / .001) + 1))
        path = np.array([whip.target_at(t, None, None, probe_config, waypoints) for t in grid])
        peak = float(np.max(abs(np.diff(path[:, controller.arm_indices], axis=0)) / np.diff(grid)[:, None]))
    if peak > maximum + 1e-8:
        raise ValueError(f'Reference peak speed {peak:.3f} rad/s exceeds {maximum:.3f} rad/s; reduce --speed-factor or explicitly set a simulation --max-arm-speed')
    tail = max(0., config['duration_s'] - end / previous_factor)
    if whip_goal == 'knock_off':
        tail = max(tail, 2.)
    config['duration_s'] = end / factor + tail
    config['maximum_arm_speed_rad_s'] = maximum
    p.update(speed_factor=factor, minimum_displacement_m=threshold,
             success_criterion=('first_forward_distal_hit' if whip_goal == 'forward_hit' else
                               'knock_off_pedestal' if whip_goal == 'knock_off' else
                               'final_horizontal_displacement_after_first_action_rope_contact'))
    if whip_goal == 'forward_hit' and p.get('first_forward_window_s') is None:
        raise ValueError('forward_hit requires an explicit first_forward_window_s in the frozen experiment')
    p.setdefault('off_pedestal_hold_s', .2)
    manifest['whip_run_settings'] = {
        'speed_factor': factor, 'reference_peak_speed_rad_s': peak,
        'maximum_arm_speed_rad_s': maximum, 'source_arm_speed_limit_rad_s': 5.,
        'simulation_speed_override': maximum > 5., 'hardware_speed_validated': False,
        'minimum_displacement_m': threshold, 'displacement_reference': 'first rope contact in action window',
        'success_criterion': p['success_criterion'], 'off_pedestal_hold_s': p['off_pedestal_hold_s'],
        'displacement_axes': 'world XY', 'displacement_measurement': 'net at observation end',
        'rope_contact_required': True, 'robot_cube_contact_allowed': False}


def run_scene(scene_path, output, duration=None, headless=True, seed=0, perturbation_deg=0., record_frames=False,
              speed_factor=None, maximum_arm_speed=None, minimum_displacement=None, whip_goal='knock_off', maximum_arm_torque=None, observer_factory=None):
    scene_path, output = Path(scene_path), Path(output)
    if output.with_suffix('.scene.xml').resolve() == scene_path.resolve():
        raise ValueError('Choose a new output path; this run would overwrite its input snapshot')
    if not math.isfinite(perturbation_deg) or perturbation_deg < 0:
        raise ValueError('perturbation must be nonnegative and finite')
    scene_path, manifest = snapshot_scene(scene_path, output)
    torque = manifest['scene'].get('simulation_arm_force_limit_nm') if maximum_arm_torque is None else maximum_arm_torque
    if torque is not None:
        if manifest['task'] != 'whip':
            raise ValueError('Torque override is currently limited to whip experiments')
        apply_arm_force_limit(scene_path, manifest, torque)
    model = mujoco.MjModel.from_xml_path(str(scene_path.resolve()))
    data = mujoco.MjData(model)
    key = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, 'initial')
    if key < 0:
        raise ValueError('Scene has no initial keyframe')
    mujoco.mj_resetDataKeyframe(model, data, key)
    controller = RobotController(model)
    physics = RopePhysics(model, manifest['material'])
    initial = data.qpos[controller.qids].copy()
    rng = np.random.default_rng(seed)
    data.qpos[controller.qids[controller.arm_indices]] += np.deg2rad(perturbation_deg) * rng.uniform(-1, 1, 14)
    mujoco.mj_forward(model, data)
    # Only the object contacts the table at t=0; robot and rope penetrations must be visible.
    initial_penetrations = contact_pairs(model, data)
    cube_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, 'cube')
    cube_gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, 'cube_geom')
    cube_start = data.xpos[cube_bid].copy()
    rope_ids = set(physics.geoms)
    waypoints = {k: np.array(v) for k, v in manifest['waypoints'].items()}
    if any(v.ndim != 2 or v.shape[1] != len(controller.joints) for v in waypoints.values()):
        raise ValueError('Scene uses an older task-path format; rebuild it with the current generator')
    config = manifest['scene']
    if manifest['task'] == 'whip':
        configure_whip_run(manifest, waypoints, model, controller, speed_factor, maximum_arm_speed, minimum_displacement, whip_goal)
        # Freeze the actual evaluation and timing settings beside this run.
        scene_path.with_suffix('.json').write_text(json.dumps(manifest, indent=2, allow_nan=False) + '\n')
    elif any(value is not None for value in (speed_factor, maximum_arm_speed, minimum_displacement)):
        raise ValueError('Whip speed/displacement overrides do not apply to retrieve')
    duration = config['duration_s'] if duration is None else duration
    if not math.isfinite(duration) or duration <= 0:
        raise ValueError('duration must be positive and finite')
    if manifest['task'] == 'whip':
        manifest['planned_task_duration_s'] = config['duration_s']
        config['duration_s'] = duration
        manifest['whip_run_settings']['observation_duration_s'] = duration
        scene_path.with_suffix('.json').write_text(json.dumps(manifest, indent=2, allow_nan=False) + '\n')
    primitive = whip if manifest['task'] == 'whip' else retrieve
    if manifest['task'] == 'whip':
        factor = config['whip']['speed_factor']
        action_start = config['whip']['strike_start_s'] / factor
        action_end = (duration if config['whip'].get('motion_source') == 'demonstration' else
                      (config['whip']['strike_start_s'] + config['whip']['strike_duration_s'] + 1) / factor)
    else:
        action_start, action_end = config['retrieve']['throw_start_s'], duration
    metrics = {'rope_cube_impulse_ns': 0., 'rope_cube_contact_time_s': 0., 'robot_cube_contacts': 0,
               'initial_outside_reach_bound': evaluate_initial_reach(manifest),
               'initial_rope_before_target': bool(manifest['task'] != 'retrieve' or
                   physics.forward_extent(data) < config['cube_position_m'][0] - config['cube_size_m'] / 2 - config.get('initial_rope_cube_clearance_m', .006)),
               'final_grasp_ik_feasible': False, 'peak_arm_error_deg': 0., 'peak_arm_speed_rad_s': 0.,
               'saturation_joint_steps': 0, 'peak_segment_strain': 0., 'peak_grasp_error_m': 0.}
    metrics['minimum_rope_cube_center_distance_m'] = None
    metrics['furthest_rope_x_m'] = None
    metrics['post_action_rope_cube_impulse_ns'] = 0.
    metrics['post_action_contact_time_s'] = 0.
    metrics['pulling_impulse_ns'] = 0.
    metrics['first_rope_cube_contact_s'] = None
    metrics['peak_penetration_m'] = 0.
    metrics['cube_position_at_first_action_contact_m'] = None
    metrics['pre_action_rope_cube_impulse_ns'] = 0.
    if manifest['task'] == 'whip':
        metrics.update(peak_arm_acceleration_rad_s2=0., peak_arm_torque_nm=0.,
                       robot_nonrope_penetration_checks=0,
                       first_action_contact_s=None, first_action_contact_rope_geom=None,
                       first_action_contact_rope_velocity_world_m_s=None,
                       first_outgoing_contact_s=None, outgoing_rope_cube_impulse_ns=0.)
    pedestal_monitor = (whip.PedestalMonitor(model, data, config, metrics)
                        if manifest['task'] == 'whip' and whip_goal in ('knock_off', 'forward_hit') else None)
    forward_monitor = (ForwardStrikeMonitor(model, physics.geoms, config['whip'], metrics)
                       if manifest['task'] == 'whip' else None)
    diagnostic_data = mujoco.MjData(model) if record_frames and forward_monitor is not None else None
    diagnostics = []
    diagnostic_times = []
    action_checked = False
    valid = True
    failure = None
    trace = []
    frames = []
    frame_velocities = []
    frame_times = []
    rope_frames = []
    cube_frames = []
    output.parent.mkdir(parents=True, exist_ok=True)
    viewer_cm = contextlib.nullcontext(None)
    if not headless:
        from mujoco import viewer
        viewer_cm = viewer.launch_passive(model, data)
    holder = config['whip'].get('holding_arm', 'left') if manifest['task'] == 'whip' else 'left'
    observer = observer_factory(model, data, manifest, controller, physics, output) if observer_factory is not None else None
    site_pairs = [(f'{holder}_grasp', 'rope_start')]
    if manifest['task'] == 'retrieve':
        site_pairs.append(('right_grasp', 'rope_end'))
    site_ids = [(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, a), mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, b)) for a, b in site_pairs]
    previous_target = initial.copy()
    previous_velocity = np.zeros_like(initial)
    start = time.monotonic()
    completed = True
    terminal_reason = None
    try:
        if initial_penetrations:
            raise RuntimeError('Initial penetration exceeds 1mm')
        with viewer_cm as viewer:
            if viewer is not None:
                mounting = manifest['robot_settings'].get('mounting', {})
                focus_height = config['table_top_m'] + .75 * mounting.get('second_axis_above_table_m', .4)
                viewer.cam.lookat[:] = [cube_start[0] / 2, cube_start[1], focus_height]
                viewer.cam.distance = 2.2
                viewer.cam.azimuth = -55
                viewer.cam.elevation = -25
            for step in range(math.ceil(duration / model.opt.timestep)):
                if pedestal_monitor is not None and not action_checked and data.time >= action_start:
                    metrics['cube_on_pedestal_at_action_start'] = pedestal_monitor.has_top_support(data)
                    action_checked = True
                if manifest['task'] == 'retrieve' and data.time >= config['retrieve']['pull_start_s']:
                    far_face = config['cube_position_m'][0] + config['cube_size_m'] / 2
                    if metrics['furthest_rope_x_m'] is not None and metrics['furthest_rope_x_m'] < far_face:
                        terminal_reason = 'cast_short'
                        break
                target = primitive.target_at(data.time, initial, controller.arm_indices, config, waypoints)
                velocity = (target - previous_target) / model.opt.timestep
                acceleration = (velocity - previous_velocity) / model.opt.timestep
                acceleration_enabled = config.get('acceleration_feedforward', True)
                acceleration_start = config.get('acceleration_feedforward_start_reference_s')
                if not acceleration_enabled and acceleration_start is not None:
                    reference_time = data.time * (config['whip']['speed_factor'] if manifest['task'] == 'whip' else 1.)
                    acceleration_enabled = reference_time >= acceleration_start
                controller.apply(data, target, velocity, acceleration if acceleration_enabled else None)
                physics.apply(data)
                has_contact = False
                for index, contact in enumerate(data.contact):
                    if cube_gid not in (contact.geom1, contact.geom2):
                        continue
                    other = contact.geom2 if contact.geom1 == cube_gid else contact.geom1
                    if other in rope_ids:
                        has_contact = True
                        if metrics['first_rope_cube_contact_s'] is None:
                            metrics['first_rope_cube_contact_s'] = float(data.time)
                        force = np.zeros(6)
                        mujoco.mj_contactForce(model, data, index, force)
                        metrics['rope_cube_impulse_ns'] += max(0., float(force[0])) * model.opt.timestep
                        if data.time < action_start:
                            metrics['pre_action_rope_cube_impulse_ns'] += max(0., float(force[0])) * model.opt.timestep
                        if action_start <= data.time <= action_end:
                            if metrics['cube_position_at_first_action_contact_m'] is None:
                                metrics['cube_position_at_first_action_contact_m'] = data.xpos[cube_bid].copy().tolist()
                            metrics['post_action_rope_cube_impulse_ns'] += max(0., float(force[0])) * model.opt.timestep
                            if manifest['task'] == 'whip' and force[0] > 0:
                                point_velocity = contact_point_velocity(model, data, other, contact.pos)
                                if metrics['first_action_contact_s'] is None:
                                    metrics['first_action_contact_s'] = float(data.time)
                                    metrics['first_action_contact_rope_geom'] = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, other)
                                    metrics['first_action_contact_rope_velocity_world_m_s'] = point_velocity.tolist()
                                if point_velocity[0] > 0:
                                    metrics['outgoing_rope_cube_impulse_ns'] += float(force[0]) * model.opt.timestep
                                    if metrics['first_outgoing_contact_s'] is None:
                                        metrics['first_outgoing_contact_s'] = float(data.time)
                        if manifest['task'] == 'retrieve' and data.time >= config['retrieve']['pull_start_s']:
                            cube_force = force_on_geom(contact, force, cube_gid)
                            metrics['pulling_impulse_ns'] += max(0., -float(cube_force[0])) * model.opt.timestep
                    else:
                        body_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, model.geom_bodyid[other]) or ''
                        if body_name.startswith(('left_', 'right_')):
                            metrics['robot_cube_contacts'] += 1
                metrics['rope_cube_contact_time_s'] += model.opt.timestep if has_contact else 0.
                if has_contact and data.time >= action_start:
                    metrics['post_action_contact_time_s'] += model.opt.timestep
                pre_step_qvel = data.qvel.copy() if forward_monitor is not None else None
                pre_step_qpos = data.qpos.copy() if observer is not None else None
                step_checked(model, data)
                if observer is not None:
                    observer.update(data, pre_step_qpos, pre_step_qvel, target, step)
                if forward_monitor is not None:
                    forward_monitor.update(data, pre_step_qvel, action_start)
                    metrics['peak_arm_acceleration_rad_s2'] = max(metrics['peak_arm_acceleration_rad_s2'],
                        float(np.max(abs((data.qvel[controller.dofs[controller.arm_indices]] -
                            pre_step_qvel[controller.dofs[controller.arm_indices]]) / model.opt.timestep))))
                    metrics['peak_arm_torque_nm'] = max(metrics['peak_arm_torque_nm'],
                        float(np.max(abs(data.actuator_force[controller.aids[controller.arm_indices]]))))
                    if record_frames and step % max(1, round(.002 / model.opt.timestep)) == 0:
                        diagnostic_data.qpos[:] = data.qpos
                        mujoco.mj_kinematics(model, diagnostic_data)
                        diagnostics.append(np.vstack((diagnostic_data.site_xpos[model.site(f"{holder}_grasp").id],
                            diagnostic_data.site_xpos[model.site("rope_start").id], diagnostic_data.geom_xpos[physics.geoms],
                            diagnostic_data.site_xpos[model.site("rope_end").id])).copy())
                        diagnostic_times.append(float(data.time))
                if pedestal_monitor is not None:
                    pedestal_monitor.update(data, metrics)
                penetration = max((-c.dist for c in data.contact), default=0.)
                metrics['peak_penetration_m'] = max(metrics['peak_penetration_m'], float(penetration))
                if penetration > config.get('maximum_penetration_m', .004):
                    raise RuntimeError(f"Dynamic collision penetration exceeds {config.get('maximum_penetration_m', .004) * 1000:g}mm")
                previous_target = target
                previous_velocity = velocity
                error = np.max(np.abs(target[controller.arm_indices] - data.qpos[controller.qids[controller.arm_indices]]))
                speed = np.max(np.abs(data.qvel[controller.dofs[controller.arm_indices]]))
                metrics['peak_arm_error_deg'] = max(metrics['peak_arm_error_deg'], float(np.rad2deg(error)))
                metrics['peak_arm_speed_rad_s'] = max(metrics['peak_arm_speed_rad_s'], float(speed))
                metrics['saturation_joint_steps'] += int(np.count_nonzero(np.abs(data.actuator_force[controller.aids]) >= model.actuator_forcerange[controller.aids, 1] * .999))
                if error > np.deg2rad(config.get('maximum_arm_error_deg', 20)) or speed > config.get('maximum_arm_speed_rad_s', 20):
                    raise RuntimeError('Robot tracking failed during task')
                if step % max(1, round(.02 / model.opt.timestep)) == 0:
                    mujoco.mj_forward(model, data)
                    rope_metrics = physics.metrics(data)
                    metrics['peak_segment_strain'] = max(metrics['peak_segment_strain'], rope_metrics['max_segment_strain'])
                    grasp_error = max(np.linalg.norm(data.site_xpos[a] - data.site_xpos[b]) for a, b in site_ids)
                    metrics['peak_grasp_error_m'] = max(metrics['peak_grasp_error_m'], float(grasp_error))
                    distance = float(np.min(np.linalg.norm(data.geom_xpos[physics.geoms] - data.xpos[cube_bid], axis=1)))
                    forward = physics.forward_extent(data)
                    metrics['minimum_rope_cube_center_distance_m'] = min(metrics['minimum_rope_cube_center_distance_m'] if metrics['minimum_rope_cube_center_distance_m'] is not None else distance, distance)
                    metrics['furthest_rope_x_m'] = max(metrics['furthest_rope_x_m'] if metrics['furthest_rope_x_m'] is not None else forward, forward)
                    if grasp_error > config.get('maximum_grasp_error_m', .03) or rope_metrics['max_segment_strain'] > config.get('maximum_segment_strain', .32):
                        raise RuntimeError('Grasp or axial deformation exceeds prototype validity limits')
                    if forward_monitor is not None:
                        metrics['robot_nonrope_penetration_checks'] += sum(
                            any((pair[k] or '').startswith(('left_', 'right_')) for k in ('body1','body2'))
                            and not any((pair[k] or '').startswith('rope_') for k in ('body1','body2'))
                            for pair in contact_pairs(model, data))
                    trace.append([data.time, *data.xpos[cube_bid], rope_metrics['extension_m'], error, grasp_error])
                    if record_frames:
                        frames.append(data.qpos.copy())
                        frame_velocities.append(data.qvel.copy())
                        frame_times.append(float(data.time))
                        rope_frames.append(np.vstack((data.site_xpos[site_ids[0][1]], data.geom_xpos[physics.geoms],
                                                      data.site_xpos[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, 'rope_end')])).copy())
                        cube_frames.append(data.xpos[cube_bid].copy())
                    if viewer is not None:
                        if not viewer.is_running():
                            completed = False
                            break
                        viewer.sync()
                if viewer is not None:
                    delay = start + data.time - time.monotonic()
                    if delay > 0:
                        time.sleep(delay)
    except (RuntimeError, FloatingPointError) as exc:
        valid = False
        failure = str(exc)
    mujoco.mj_forward(model, data)
    if pedestal_monitor is not None:
        pedestal_monitor.update(data, metrics)
    metrics['cube_initial_position_m'] = cube_start.tolist()
    metrics['cube_final_position_m'] = data.xpos[cube_bid].tolist()
    metrics['cube_displacement_m'] = float(np.linalg.norm(data.xpos[cube_bid] - cube_start))
    metrics['cube_horizontal_displacement_m'] = float(np.linalg.norm(data.xpos[cube_bid, :2] - cube_start[:2]))
    first_contact_position = metrics['cube_position_at_first_action_contact_m']
    metrics['cube_post_contact_horizontal_displacement_m'] = (0. if first_contact_position is None else
        float(np.linalg.norm(data.xpos[cube_bid, :2] - np.asarray(first_contact_position)[:2])))
    # A reachable sphere alone is not enough: test a candidate grasp with IK and robot collision checks.
    for side in ('left', 'right'):
        b = manifest['reach_bounds'][side]
        if np.linalg.norm(data.xpos[cube_bid] - b['center_m']) > b['radius_m']:
            continue
        probe = mujoco.MjData(model); probe.qpos[:] = data.qpos
        candidate = data.xpos[cube_bid] + [0, 0, config['cube_size_m'] / 2 + .02]
        try:
            ik_position(model, probe, side, candidate)
            mujoco.mj_forward(model, probe)
            robot_collisions = [c for c in contact_pairs(model, probe) if
                                (c['body1'] or '').startswith(('left_', 'right_')) or
                                (c['body2'] or '').startswith(('left_', 'right_'))]
            if not robot_collisions:
                metrics['final_grasp_ik_feasible'] = True
        except ValueError:
            pass
    if forward_monitor is not None:
        forward_monitor.finalize(config['whip']['minimum_impulse_ns'])
        knock_config = dict(config, whip=dict(config['whip'], success_criterion='knock_off_pedestal'))
        metrics['knock_off_success'] = bool(whip.outcome(metrics, knock_config)[0])
    success, reason = primitive.outcome(metrics, config)
    initial_valid = not initial_penetrations
    valid = valid and initial_valid
    if initial_penetrations:
        failure = failure or 'Initial penetration exceeds 1mm'
    episode_complete = completed and (terminal_reason is not None or data.time >= duration - model.opt.timestep)
    report = {'task': manifest['task'], 'material': manifest['material']['name'], 'seed': seed,
              'numerically_valid': bool(valid), 'completed': bool(episode_complete),
              'task_success': bool(success and valid and episode_complete and terminal_reason != 'cast_short'),
              'outcome': failure or ('cast_short' if terminal_reason == 'cast_short' else reason),
              'termination': 'invalid_simulation' if not valid else terminal_reason or 'time_limit', 'requested_duration_s': duration,
              'sim_time_s': float(data.time), 'wall_time_s': time.monotonic() - start,
              'scene_path': str(scene_path.resolve()), 'report_path': str(output.resolve()),
              'metrics': metrics, 'initial_penetrations': initial_penetrations,
              'final_penetrations': contact_pairs(model, data),
              'scene_xml_sha256': manifest['xml_sha256'], 'mujoco_version': mujoco.__version__,
              'source_scene_xml_sha256': manifest.get('source_scene_xml_sha256', manifest['xml_sha256']),
              'parameter_snapshot': manifest,
              'grasp_model': config['grasp_model'], 'material_calibrated': False,
              'scope': 'scripted prototype, not learned IRP or validated physical grasp'}
    if forward_monitor is not None:
        report['first_forward_hit_success'] = bool(metrics['first_forward_hit'] and valid and episode_complete
            and not metrics['robot_cube_contacts'] and not metrics['robot_nonrope_penetration_checks']
            and metrics['pre_action_rope_cube_impulse_ns'] < config['whip']['minimum_impulse_ns'])
        report['knock_off_success'] = bool(metrics['knock_off_success'] and valid and episode_complete)
    report['runtime_source_sha256'] = RUNTIME_SOURCE_SHA256
    if 'arm_force_override' in manifest:
        report['arm_force_override'] = manifest['arm_force_override']
    if 'whip_run_settings' in manifest:
        report['whip_run_settings'] = manifest['whip_run_settings']
    if 'demonstration' in manifest:
        report['scope'] = 'demonstration reference replay with rope physics; no learned policy or hardware validation'
        report['demonstration'] = manifest['demonstration']
    if manifest.get('diagnostic_only'):
        report.update(diagnostic_only=True, eligible_as_final_result=False,
                      diagnostic_physics_outcome=report['outcome'], outcome='diagnostic_collision_disabled_only',
                      task_success=False, first_forward_hit_success=False, knock_off_success=False)
    if observer is not None:
        observer.finish(data, report)
    output.write_text(json.dumps(report, indent=2, allow_nan=False), encoding='utf-8')
    np.savetxt(output.with_suffix('.csv'), np.asarray(trace).reshape(-1, 7), delimiter=',',
               header='t,cube_x,cube_y,cube_z,rope_extension_m,arm_error_rad,grasp_error_m', comments='')
    if record_frames:
        np.savez_compressed(output.with_suffix('.npz'), qpos=np.array(frames), qvel=np.array(frame_velocities), timestep_s=.02,
                            diagnostic_positions_m=np.array(diagnostics),
                            diagnostic_times_s=np.array(diagnostic_times),
                            times_s=np.array(frame_times), rope_positions_m=np.array(rope_frames),
                            cube_positions_m=np.array(cube_frames),
                            simulation_end_time_s=float(data.time),
                            material_s=np.r_[0., (np.arange(len(physics.geoms)) + .5) / len(physics.geoms), 1.],
                            scene_xml_sha256=manifest['xml_sha256'])
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--task', choices=['whip', 'retrieve'], default='whip')
    parser.add_argument('--material', choices=['cotton', 'nylon', 'cloth'], default='nylon')
    parser.add_argument('--config', type=Path, help='Scene JSON used when generating a new scene')
    parser.add_argument('--duration', type=float)
    parser.add_argument('--scene', type=Path, help='Run an existing scene or frozen run snapshot without rebuilding')
    parser.add_argument('--demonstration', type=Path, help='Replay a recorded whip demonstration in its frozen scene')
    parser.add_argument('--dt', type=float)
    parser.add_argument('--segment-length', type=float)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--perturb-deg', type=float, default=0)
    parser.add_argument('--headless', action='store_true')
    parser.add_argument('--record-frames', action='store_true')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--require-success', action='store_true')
    parser.add_argument('--speed-factor', type=float, help='Whip motion speed multiplier; 1.1 means 10 percent faster')
    parser.add_argument('--max-arm-speed', type=float, help='Explicit simulation arm-speed limit in rad/s; source reference is 5')
    parser.add_argument('--minimum-displacement', type=float, help='Whip final post-contact horizontal displacement threshold in metres; default .005')
    parser.add_argument('--whip-goal', choices=['knock_off', 'displacement', 'forward_hit'], default='knock_off',
                        help='Choose independent distal first-forward hit, knock-off (default), or legacy displacement goal')
    parser.add_argument('--max-arm-torque', type=float, help='Explicit simulation arm torque cap in Nm; not a hardware rating')
    args = parser.parse_args()
    if args.demonstration is not None:
        from demonstrations import load_demonstration, prepare_demonstration_scene
        if any(value is not None for value in (args.scene, args.config, args.dt, args.segment_length)) or args.task != 'whip':
            parser.error('--demonstration uses its frozen whip scene; omit scene/config/resolution overrides')
        _, _, manifest = load_demonstration(args.demonstration, args.max_arm_speed)
        task, material = 'whip', manifest['material']['name']
        output = args.output or args.demonstration.parent / 'replay.json'
        scene = prepare_demonstration_scene(args.demonstration, output.parent / (output.stem + '_demo_model'), output, args.max_arm_speed)
    elif args.scene is not None:
        if args.dt is not None or args.segment_length is not None or args.config is not None:
            parser.error('Scene overrides require rebuilding; omit --scene when using --dt, --segment-length or --config')
        scene = args.scene
        manifest = read_scene_manifest(scene)
        task, material = manifest['task'], manifest['material']['name']
    else:
        config = None if args.config is None else json.loads(args.config.read_text())
        scene = build_scene(args.task, args.material, segment_length=args.segment_length, timestep=args.dt, scene_config=config)
        task, material = args.task, args.material
    if args.demonstration is None:
        output = args.output or ROOT / 'build/runs' / f'{task}_{material}_{args.seed}.json'
    result = run_scene(scene, output, args.duration, args.headless, args.seed, args.perturb_deg, args.record_frames,
                       args.speed_factor, args.max_arm_speed, args.minimum_displacement, args.whip_goal, args.max_arm_torque)
    print(json.dumps({k: v for k, v in result.items() if k != 'parameter_snapshot'}, indent=2))
    if not result['numerically_valid'] or not result['completed'] or (args.require_success and not result['task_success']):
        raise SystemExit(1)


if __name__ == '__main__':
    main()
