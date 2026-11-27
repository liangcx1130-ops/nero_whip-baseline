#!/usr/bin/env python3
"""Raw CSV pose preview in an unchanged scene; NOT a torque-driven validation."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import shutil

import mujoco
import numpy as np

from build_scene import read_scene_manifest, snapshot_scene
from control import RobotController, step_checked
from demonstrations import reference_slopes, sample_reference
from import_nero_csv import read_nero_csv
from rope_model import RopePhysics
from tasks.common import smoothstep


def reference_state(time, times, q, slopes):
    """Original joint PCHIP and its analytic velocity, with constant end holds."""
    if time < 0:
        return q[0].copy(), np.zeros(q.shape[1])
    if time >= times[-1]:
        return q[-1].copy(), np.zeros(q.shape[1])
    i = int(np.clip(np.searchsorted(times, time, side='right')-1, 0, len(times)-2))
    h = times[i+1]-times[i]
    u = (time-times[i])/h
    a = 2*q[i]-2*q[i+1]+h*(slopes[i]+slopes[i+1])
    b = -3*q[i]+3*q[i+1]-h*(2*slopes[i]+slopes[i+1])
    velocity = (3*a*u*u+2*b*u)/h+slopes[i]
    return sample_reference(q, times, time, 'pchip', slopes), velocity


def robot_reference(time, initial, indices, times, q, slopes, transition):
    target = initial.copy(); velocity = np.zeros_like(initial)
    if time < transition:
        u = float(np.clip(time/transition, 0., 1.))
        target[indices] += smoothstep(u)*(q[0]-initial[indices])
        velocity[indices] = (30*u*u-60*u**3+30*u**4)/transition*(q[0]-initial[indices])
    else:
        target[indices], velocity[indices] = reference_state(time-transition, times, q, slopes)
    return target, velocity


def preview(csv_path, scene_path, output_dir, transition=4., tail=1., arm='right',
            time_unit='ms', angle_unit='rad', motion_speed=1.):
    """Prescribe robot poses, integrate rope/environment, never certify feasibility.

    CSV angles, including model-limit violations, remain unchanged. Robot state is
    externally prescribed at every step; its discarded dynamic response is NOT
    evidence of controller tracking. All model parameters and initial state stay
    equal to the input scene. A separate labelled prefix connects to the first pose.
    """
    if not math.isfinite(transition) or transition <= 0 or not math.isfinite(tail) or tail < 0:
        raise ValueError('Transition must be positive and tail must be nonnegative')
    if not math.isfinite(motion_speed) or motion_speed <= 0:
        raise ValueError('Motion speed must be positive and finite')
    csv_path, scene_path, output = Path(csv_path).resolve(), Path(scene_path).resolve(), Path(output_dir).resolve()
    csv_times, q, gripper = read_nero_csv(csv_path, time_unit, angle_unit)
    # Retime the robot reference before physics integration; keep the solver
    # timestep, transition, final hold and saved-state playback speed unchanged.
    times = csv_times / motion_speed
    source_manifest = read_scene_manifest(scene_path)
    holder = source_manifest['scene']['whip'].get('holding_arm', 'left')
    if source_manifest['task'] != 'whip' or holder != arm:
        raise ValueError('CSV arm must match the unchanged scene rope attachment')
    if source_manifest.get('diagnostic_only'):
        raise ValueError('Use a full-collision scene as input')
    protected = {str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in (csv_path, scene_path, scene_path.with_suffix('.json'))}
    output.mkdir(parents=True, exist_ok=False)
    shutil.copy2(csv_path, output/'original.csv')
    scene, manifest = snapshot_scene(scene_path, output/'run.json')
    source_model = mujoco.MjModel.from_xml_path(str(scene_path))
    model = mujoco.MjModel.from_xml_path(str(scene))
    fields = ('body_pos', 'body_quat', 'body_mass', 'body_inertia', 'geom_pos', 'geom_quat',
        'geom_size', 'geom_friction', 'geom_contype', 'geom_conaffinity', 'geom_solref', 'geom_solimp',
        'jnt_range', 'jnt_stiffness', 'dof_armature', 'dof_damping', 'eq_data', 'exclude_signature',
        'key_qpos', 'actuator_gainprm', 'actuator_biasprm', 'actuator_forcerange')
    invariants = {name:bool(np.array_equal(getattr(source_model, name), getattr(model, name))) for name in fields}
    invariants.update(timestep=source_model.opt.timestep == model.opt.timestep,
                      integrator=source_model.opt.integrator == model.opt.integrator,
                      solver=source_model.opt.solver == model.opt.solver)
    if not all(invariants.values()):
        raise RuntimeError('Scene snapshot changed physical properties')
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.key('initial').id)
    controller = RobotController(model)
    physics = RopePhysics(model, manifest['material'])
    initial = data.qpos[controller.qids].copy()
    joints = [model.joint(f'{arm}_joint{i}').id for i in range(1, 8)]
    indices = [controller.joints.index(j) for j in joints]
    limits = model.jnt_range[joints]
    excess = np.maximum(limits[:, 0]-q, q-limits[:, 1])
    audit = dict(source_csv=str(csv_path), source_sha256=protected[str(csv_path)], arm=arm,
        input_time_unit=time_unit, input_angle_unit=angle_unit, samples=len(times),
        csv_duration_s=float(csv_times[-1]), motion_duration_s=float(times[-1]),
        motion_speed_factor=motion_speed, transition_prefix_s=transition, final_hold_s=tail,
        raw_joint_samples_preserved=True, trajectory_clipped=False,
        maximum_raw_limit_excess_rad=np.maximum(excess.max(axis=0), 0.).tolist(),
        out_of_limit_samples=int(np.any(excess > 1e-9, axis=1).sum()),
        gripper_input_range=[float(gripper.min()), float(gripper.max())],
        gripper_policy='Keep both grippers at the input scene positions; original opening retained in CSV, no guessed unit/width mapping',
        motion_mode='externally prescribed robot qpos/qvel; rope/environment integrated with MuJoCo',
        controller_note='Existing bounded servos run, but robot dynamic response is overridden. Servo targets alone are clipped to original limits; displayed robot poses are never clipped.',
        eligible_as_physics_validation=False)
    manifest.update(diagnostic_only=True, eligible_as_final_result=False,
        pose_preview=dict(**audit, physical_scene_invariants=invariants),
        trajectory_preflight='Raw angles deliberately preserved for pose visualization; not controller-executable or physically validated')
    scene.with_suffix('.json').write_text(json.dumps(manifest, indent=2)+'\n')
    slopes = reference_slopes(q, times)
    duration = transition+float(times[-1])+tail
    frame_every = max(1, round(.01/model.opt.timestep))
    positions, velocities, stamps, robot_targets = [], [], [], []
    steps = 0; failure = None; maximum_grasp_error = 0.; maximum_penetration = 0.
    tcp = model.site(f'{arm}_grasp').id; rope_start = model.site('rope_start').id
    lower, upper = model.jnt_range[controller.joints].T
    try:
        for step in range(math.ceil(duration/model.opt.timestep)):
            target, velocity = robot_reference(float(data.time), initial, indices, times, q, slopes, transition)
            data.qpos[controller.qids] = target
            data.qvel[controller.dofs] = velocity
            # Preserve actuator parameters/caps, while distinguishing them from
            # the external kinematic drive used to reproduce the raw angles.
            controller.apply(data, np.clip(target, lower, upper), velocity)
            physics.apply(data)
            step_checked(model, data)
            steps += 1
            target, velocity = robot_reference(float(data.time), initial, indices, times, q, slopes, transition)
            data.qpos[controller.qids] = target
            data.qvel[controller.dofs] = velocity
            maximum_penetration = max(maximum_penetration, max((-float(c.dist) for c in data.contact), default=0.))
            if step % frame_every == 0 or step == math.ceil(duration/model.opt.timestep)-1:
                mujoco.mj_forward(model, data)
                positions.append(data.qpos.copy()); velocities.append(data.qvel.copy()); stamps.append(float(data.time))
                robot_targets.append(target[indices].copy())
                maximum_grasp_error = max(maximum_grasp_error, float(np.linalg.norm(data.site_xpos[tcp]-data.site_xpos[rope_start])))
    except (RuntimeError, FloatingPointError) as exc:
        failure = str(exc)
    report = dict(task='whip', scope='RAW CSV POSE PREVIEW ONLY; externally driven robot, not a dynamics/constraint validation',
        scene_path=str(scene), report_path=str(output/'run.json'), diagnostic_only=True,
        eligible_as_final_result=False, task_success=False, numerically_valid=failure is None,
        completed=failure is None and data.time >= duration-model.opt.timestep,
        sim_time_s=float(data.time), csv_motion_start_s=transition, csv_motion_end_s=transition+float(times[-1]),
        physics_steps=steps, rope_physics_apply_calls=steps, failure=failure,
        pose_preview=audit, physical_scene_invariants=invariants,
        maximum_sampled_grasp_error_m=maximum_grasp_error, maximum_contact_penetration_m=maximum_penetration,
        interpretation='Contact/limit anomalies are retained, never used to certify task success. Only raw robot pose reproduction is claimed.',
        source_preserved={name:hashlib.sha256(Path(name).read_bytes()).hexdigest()==digest for name,digest in protected.items()},
        scene_xml_sha256=manifest['xml_sha256'], mujoco_version=mujoco.__version__)
    np.savez_compressed(output/'run.npz', qpos=positions, qvel=velocities, times_s=stamps,
        timestep_s=.01, simulation_end_time_s=float(data.time), scene_xml_sha256=manifest['xml_sha256'])
    np.savez_compressed(output/'reference.npz', csv_time_s=csv_times, motion_time_s=times, csv_q_rad=q,
        recorded_gripper=gripper, playback_times_s=stamps, playback_right_q_rad=robot_targets)
    # A view of the actual saved CSV interval, without replaying the transition.
    selection = (np.asarray(stamps) >= transition) & (np.asarray(stamps) <= transition+times[-1])
    if int(selection.sum()) >= 2:
        motion = dict(report, scene_path='run.scene.xml', report_path=str(output/'csv_motion.json'),
            playback_interval_s=[float(np.asarray(stamps)[selection][0]), float(np.asarray(stamps)[selection][-1])],
            playback_note='CSV interval extracted from the SAME continuous run; no state reset or second physics solve')
        np.savez_compressed(output/'csv_motion.npz', qpos=np.asarray(positions)[selection],
            qvel=np.asarray(velocities)[selection], times_s=np.asarray(stamps)[selection],
            timestep_s=.01, simulation_end_time_s=float(data.time), scene_xml_sha256=manifest['xml_sha256'])
        (output/'csv_motion.json').write_text(json.dumps(motion, indent=2, allow_nan=False)+'\n')
        report['csv_only_replay_report'] = str(output/'csv_motion.json')
    (output/'run.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    if not all(report['source_preserved'].values()):
        raise RuntimeError('Protected input changed')
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--csv', type=Path, required=True)
    parser.add_argument('--scene', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--transition', type=float, default=4.)
    parser.add_argument('--tail', type=float, default=1.)
    parser.add_argument('--arm', choices=['left','right'], default='right')
    parser.add_argument('--time-unit', choices=['ms','s'], default='ms')
    parser.add_argument('--angle-unit', choices=['rad','deg'], default='rad')
    parser.add_argument('--motion-speed', type=float, default=1.,
                        help='Robot CSV motion speed factor; retimes the reference before simulation')
    args = parser.parse_args()
    result = preview(args.csv, args.scene, args.output_dir, args.transition, args.tail,
                     args.arm, args.time_unit, args.angle_unit, args.motion_speed)
    print(json.dumps(result, indent=2))
    if not result['completed']:
        raise SystemExit(1)
