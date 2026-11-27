#!/usr/bin/env python3
"""Evaluate one independent whip reference. No optimizer and no parameter search."""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import math
from pathlib import Path
import tempfile

import mujoco
import numpy as np

# Reuse this pure, already-tested geometry routine; no legacy trajectory is loaded.
from archive.legacy_whip.aim_whip import capsule_box_distance
from build_scene import read_scene_manifest
from environment_diagnostics import box_edges, capsule_edge_clearances, point_edges
from parametric_whip import (DEFAULT_CONFIG, PARAMETERS, TrajectoryError, generate,
                             load_config, parameters, write_json)
from run_task import run_scene
from tasks.common import force_on_geom


class WhipRecorder:
    """Native-step constraints and distances, 2 ms synchronized trajectory logs."""
    def __init__(self, model, data, manifest, controller, physics, output):
        self.model, self.controller = model, controller
        self.output = Path(output)
        self.plan = manifest['parametric_whip']
        self.config = self.plan['config']
        self.phases = self.plan['phases']
        self.window = manifest['scene']['whip']['first_forward_window_s']
        self.direction = np.array(self.plan['direction_world'])
        self.geoms = np.array(physics.geoms, dtype=int)
        self.rope = {int(g): i for i, g in enumerate(self.geoms)}
        self.first_distal = math.floor(len(self.geoms)*.75)
        self.distal = self.geoms[self.first_distal:]
        self.cube = model.geom('cube_geom').id
        self.table = model.geom('table').id
        self.pedestal = model.geom('target_pedestal').id
        self.cube_body = int(model.geom_bodyid[self.cube])
        self.cube_start = data.geom_xpos[self.cube].copy()
        self.pedestal_top = data.geom_xpos[self.pedestal, 2]+model.geom_size[self.pedestal, 2]
        self.tcp = model.site('right_grasp').id
        self.tip = model.site('rope_end').id
        self.starts, self.ends, _ = box_edges(data.geom_xpos[self.table], model.geom_size[self.table])
        self.edge_band = 2*float(model.geom_size[self.geoms, 0].max())
        self.target_data = mujoco.MjData(model)
        self.jac = np.zeros((3, model.nv))
        self.native_step = 0
        self.sample_every = max(1, round(self.config['measurement_step_s']/model.opt.timestep))
        self.rows = []
        self.contact_counts = {}
        self.contact_peaks = {}
        self.first_contacts = {}
        self.maximum_limit = 0.
        self.maximum_arm_limit = 0.
        self.first_limit = None
        self.maximum_speed = 0.
        self.maximum_torque_fraction = 0.
        self.maximum_tracking = 0.
        self.maximum_acceleration = 0.
        self.saturation_steps = 0
        self.maximum_displacement = 0.
        self.maximum_cube_speed = 0.
        self.fell = False
        self.minimum_gap = math.inf
        self.minimum_edge_gap = math.inf
        self.closest = None
        self.maximum_distal_speed = 0.
        self.effective_impulse = np.zeros(3)
        self.first_cube_contact = None
        self.right_joints = [model.joint(f'right_joint{i}').id for i in range(1, 8)]
        self.right_indices = [controller.joints.index(j) for j in self.right_joints]
        self.qids = model.jnt_qposadr[self.right_joints]
        self.dofs = model.jnt_dofadr[self.right_joints]
        self.limited = np.array([j for j in controller.joints if model.jnt_limited[j]], dtype=int)
        self.arm_joints = np.array([j for j in self.limited if model.joint(int(j)).name.startswith(('left_joint', 'right_joint'))])
        # Never accept a collision-disabled diagnostic source as an evaluation candidate.
        if manifest.get('diagnostic_only'):
            raise ValueError('Diagnostic collision-disabled scenes are ineligible')
        for g in self.geoms:
            for other in (self.cube, self.table, self.pedestal):
                if not ((model.geom_contype[g]&model.geom_conaffinity[other]) or
                        (model.geom_contype[other]&model.geom_conaffinity[g])):
                    raise ValueError('Required rope/environment collision pair is disabled')
        self.stream = gzip.open(self.output.with_suffix('.contacts.csv.gz'), 'wt', newline='')
        self.writer = csv.writer(self.stream)
        self.writer.writerow(['time_s', 'category', 'geom1', 'geom2', 'normal_force_n', 'force_on_rope_x', 'force_on_rope_y', 'force_on_rope_z'])

    def velocity(self, data, point, body, qvel):
        mujoco.mj_jac(self.model, data, self.jac, None, point, int(body))
        return (self.jac@qvel).copy()

    def update(self, data, pre_qpos, pre_qvel, target, step):
        model, controller = self.model, self.controller
        dt = model.opt.timestep
        t = max(0., float(data.time)-dt)
        self.native_step += 1
        q = data.qpos[model.jnt_qposadr[self.limited]]
        limits = model.jnt_range[self.limited]
        violation = np.maximum(limits[:, 0]-q, q-limits[:, 1])
        maximum = float(max(0., violation.max()))
        if maximum > self.maximum_limit:
            self.maximum_limit = maximum
            j = int(self.limited[int(np.argmax(violation))])
            if self.first_limit is None and maximum > 1e-9:
                self.first_limit = dict(time_s=float(data.time), joint=model.joint(j).name,
                    type='m' if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_SLIDE else 'rad', violation=maximum)
        arm_q = data.qpos[model.jnt_qposadr[self.arm_joints]]
        al = model.jnt_range[self.arm_joints]
        self.maximum_arm_limit = max(self.maximum_arm_limit, float(np.maximum(al[:, 0]-arm_q, arm_q-al[:, 1]).max()), 0.)
        self.maximum_speed = max(self.maximum_speed, float(abs(data.qvel[controller.dofs[controller.arm_indices]]).max()))
        self.maximum_tracking = max(self.maximum_tracking, float(abs(data.qpos[controller.qids[controller.arm_indices]]-target[controller.arm_indices]).max()))
        self.maximum_acceleration = max(self.maximum_acceleration, float(abs((data.qvel[self.dofs]-pre_qvel[self.dofs])/dt).max()))
        caps = np.maximum(abs(model.actuator_forcerange[controller.aids]), 1e-12).max(axis=1)
        fraction = abs(data.actuator_force[controller.aids])/caps
        self.maximum_torque_fraction = max(self.maximum_torque_fraction, float(fraction.max()))
        self.saturation_steps += int(np.any(fraction >= .999))
        displacement = float(np.linalg.norm(data.geom_xpos[self.cube, :2]-self.cube_start[:2]))
        self.maximum_displacement = max(self.maximum_displacement, displacement)
        cube_velocity = self.velocity(data, data.geom_xpos[self.cube], self.cube_body, pre_qvel)
        self.maximum_cube_speed = max(self.maximum_cube_speed, float(np.linalg.norm(cube_velocity[:2])))
        extent = abs(data.geom_xmat[self.cube].reshape(3, 3))@model.geom_size[self.cube]
        self.fell |= bool(data.geom_xpos[self.cube, 2]+extent[2] < self.pedestal_top-.01)
        in_cast = self.window[0] <= t <= self.window[1]
        for i, contact in enumerate(data.contact):
            a, b = int(contact.geom1), int(contact.geom2)
            force = np.zeros(6); mujoco.mj_contactForce(model, data, i, force)
            if force[0] < self.config['force_threshold_n']:
                continue
            ar, br = a in self.rope, b in self.rope
            category = None
            world = np.zeros(3)
            if ar != br:
                rope, other = (a, b) if ar else (b, a)
                name = model.geom(other).name or ''
                body = model.body(int(model.geom_bodyid[other])).name or ''
                world = force_on_geom(contact, force, rope)
                if other == self.cube:
                    category = 'preparatory_rope_cube' if t < self.window[0] else 'rope_cube'
                    v = self.velocity(data, contact.pos, model.geom_bodyid[rope], pre_qvel)
                    projected = float((v-cube_velocity)@self.direction)
                    if self.first_cube_contact is None:
                        self.first_cube_contact = dict(time_s=t, segment=self.rope[rope], velocity_world_m_s=v.tolist(), projected_relative_speed_m_s=projected, in_first_cast=in_cast)
                    if in_cast and self.rope[rope] >= self.first_distal and projected > .01:
                        self.effective_impulse -= world*dt
                elif body.startswith(('right_', 'left_')) or body == 'base_link':
                    category = 'rope_arm'
                elif other == self.table:
                    gap, _ = point_edges(contact.pos, self.starts, self.ends)
                    category = 'rope_table_edge' if gap <= self.edge_band else 'rope_table_during_cast' if in_cast else 'rope_table_support'
                elif other == self.pedestal:
                    category = 'rope_pedestal'
                else:
                    category = 'rope_other_environment'
            elif not ar and not br:
                bodies = [model.body(int(model.geom_bodyid[g])).name or '' for g in (a, b)]
                if any(n.startswith(('right_', 'left_')) or n == 'base_link' for n in bodies):
                    category = 'robot_self_or_environment'
            if category:
                self.contact_counts[category] = self.contact_counts.get(category, 0)+1
                self.contact_peaks[category] = max(self.contact_peaks.get(category, 0.), float(force[0]))
                self.first_contacts.setdefault(category, dict(time_s=t, geom1=model.geom(a).name or str(a),
                    geom2=model.geom(b).name or str(b), normal_force_n=float(force[0])))
                self.writer.writerow([t, category, a, b, float(force[0]), *world])
        if in_cast:
            axes = data.geom_xmat[self.distal].reshape(-1, 3, 3)[:, :, 2]
            gaps, points = capsule_box_distance(data.geom_xpos[self.distal], axes,
                model.geom_size[self.distal, 1], model.geom_size[self.distal, 0],
                data.geom_xpos[self.cube], data.geom_xmat[self.cube].reshape(3, 3), model.geom_size[self.cube])
            index = int(np.argmin(gaps))
            if gaps[index] < self.minimum_gap:
                g = self.distal[index]
                self.minimum_gap = float(gaps[index])
                v = self.velocity(data, points[index], model.geom_bodyid[g], pre_qvel)
                self.closest = dict(time_s=t, segment=int(index+self.first_distal), axis_point_world_m=points[index].tolist(),
                    material_velocity_world_m_s=v.tolist(), speed_m_s=float(np.linalg.norm(v)),
                    projected_relative_speed_m_s=float((v-cube_velocity)@self.direction))
        if step % self.sample_every:
            return
        self.target_data.qpos[:] = pre_qpos
        self.target_data.qpos[controller.qids] = target
        mujoco.mj_kinematics(model, self.target_data)
        velocities = np.array([self.velocity(data, data.geom_xpos[g], model.geom_bodyid[g], pre_qvel) for g in self.distal])
        if in_cast:
            self.maximum_distal_speed = max(self.maximum_distal_speed, float(np.linalg.norm(velocities, axis=1).max()))
        axes = data.geom_xmat[self.geoms].reshape(-1, 3, 3)[:, :, 2]
        edge_gap = float(capsule_edge_clearances(data.geom_xpos[self.geoms], axes,
            model.geom_size[self.geoms, 1], model.geom_size[self.geoms, 0], self.starts, self.ends).min())
        self.minimum_edge_gap = min(self.minimum_edge_gap, edge_gap)
        self.rows.append(dict(time_s=t, target_q=target[self.right_indices].copy(), actual_q=pre_qpos[self.qids].copy(),
            actual_qvel=pre_qvel[self.dofs].copy(), actual_torque=data.actuator_force[controller.aids[self.right_indices]].copy(),
            target_tcp_m=self.target_data.site_xpos[self.tcp].copy(), actual_tcp_m=data.site_xpos[self.tcp].copy(),
            actual_tcp_velocity_m_s=self.velocity(data, data.site_xpos[self.tcp], model.site_bodyid[self.tcp], pre_qvel),
            distal_positions_m=data.geom_xpos[self.distal].copy(), distal_velocities_m_s=velocities,
            tip_m=data.site_xpos[self.tip].copy(), tip_velocity_m_s=self.velocity(data, data.site_xpos[self.tip], model.site_bodyid[self.tip], pre_qvel),
            cube_m=data.geom_xpos[self.cube].copy(), cube_velocity_m_s=cube_velocity, edge_gap_m=edge_gap,
            first_cast_distal_gap_m=float(gaps.min()) if in_cast else np.nan))

    def finish(self, data, report):
        self.stream.close()
        if self.rows:
            np.savez_compressed(self.output.with_suffix('.motion.npz'), **{k:np.array([r[k] for r in self.rows]) for k in self.rows[0]})
        forbidden = {k:v for k, v in self.contact_counts.items() if k not in ('rope_cube', 'rope_table_support')}
        violations = []
        if self.maximum_limit > 1e-9:
            violations.append('actual_joint_limit_excursion')
        if self.maximum_speed > report['parameter_snapshot']['scene']['maximum_arm_speed_rad_s']+1e-8:
            violations.append('actual_joint_speed')
        if self.maximum_torque_fraction > 1+1e-8:
            violations.append('actuator_force_cap')
        if self.maximum_tracking > np.deg2rad(self.config.get('maximum_tracking_error_deg', 5.)):
            violations.append('tracking_error')
        if forbidden:
            violations.extend(forbidden)
        report['parametric_measurements'] = dict(native_steps=self.native_step, native_step_s=self.model.opt.timestep,
            trajectory_sample_s=self.sample_every*self.model.opt.timestep,
            maximum_joint_limit_violation=self.maximum_limit, maximum_arm_limit_violation_rad=self.maximum_arm_limit,
            first_joint_limit_violation=self.first_limit, maximum_joint_speed_rad_s=self.maximum_speed,
            maximum_torque_cap_fraction=self.maximum_torque_fraction, saturation_steps=self.saturation_steps,
            maximum_tracking_error_rad=self.maximum_tracking, maximum_actual_acceleration_rad_s2=self.maximum_acceleration,
            contact_counts=self.contact_counts, contact_peaks_n=self.contact_peaks, first_contacts=self.first_contacts,
            forbidden_contacts=forbidden, constraint_violations=violations,
            minimum_distal_cube_surface_gap_m=self.minimum_gap if np.isfinite(self.minimum_gap) else None,
            closest_approach=self.closest, minimum_sampled_edge_gap_m=self.minimum_edge_gap if np.isfinite(self.minimum_edge_gap) else None,
            maximum_distal_speed_m_s=self.maximum_distal_speed, maximum_cube_horizontal_displacement_m=self.maximum_displacement,
            maximum_cube_horizontal_speed_m_s=self.maximum_cube_speed, cube_fell_below_pedestal=self.fell,
            first_cube_contact=self.first_cube_contact, first_cast_positive_incidence_impulse_world_ns=self.effective_impulse.tolist(),
            measurement_note='Distances at native pre-solve pose; velocities use pre-solve qvel. Edge gaps and motion sampled separately. Negative capsule/box gap means overlap, not penetration depth. Impulse is a simple incidence-window diagnostic, not an onset-latched scoring impulse.')


def summarize(report):
    m, original = report['parametric_measurements'], report['metrics']
    required_end = report['parameter_snapshot']['parametric_whip']['phases']['end']
    full_motion = report['sim_time_s'] >= required_end-m['native_step_s']*.5
    complete = bool(report['completed'] and report['numerically_valid'] and full_motion)
    violations = list(m['constraint_violations'])
    if not complete:
        violations.append('incomplete_or_invalid_full_motion')
    if report.get('diagnostic_only', False):
        violations.append('diagnostic_scene_ineligible')
    valid = complete and not violations
    first = bool(original['first_forward_hit'])
    off = bool(original['cube_off_pedestal'] and original['cube_off_pedestal_duration_s'] >= report['parameter_snapshot']['scene']['whip']['off_pedestal_hold_s'])
    # Conservative causal gate: return/unqualified block contacts must not manufacture a fall.
    fall_time = original.get('cube_first_off_pedestal_s')
    return_assisted = any(not e['eligible_first_forward'] and (fall_time is None or e['time_s'] <= fall_time)
                          for e in original['contact_events'])
    success = bool(valid and first and off and m['cube_fell_below_pedestal'] and report['knock_off_success'] and not return_assisted)
    gap = m['minimum_distal_cube_surface_gap_m']
    score = ((100. if success else 0.) + 5*m['maximum_cube_horizontal_displacement_m']-(gap if gap is not None else 10.)) if valid else -1000000.-len(m['constraint_violations'])
    return dict(generation_success=True, kinematic_feasible=True, completed=report['completed'],
        full_motion_observed=bool(full_motion),
        numerically_valid=report['numerically_valid'], motion_constraints_satisfied=valid,
        constraint_violations=violations, rope_arm_contact='rope_arm' in m['contact_counts'],
        table_edge_interference='rope_table_edge' in m['contact_counts'],
        minimum_distal_cube_distance_m=gap, closest_approach=m['closest_approach'],
        maximum_distal_speed_m_s=m['maximum_distal_speed_m_s'],
        maximum_cube_horizontal_displacement_m=m['maximum_cube_horizontal_displacement_m'],
        maximum_cube_horizontal_speed_m_s=m['maximum_cube_horizontal_speed_m_s'],
        first_forward_hit=first, return_assisted=return_assisted, cube_left_pedestal=off,
        cube_fell=m['cube_fell_below_pedestal'], success=success, score=float(score), constraints=m,
        v1_motion_validated=bool(valid and m['maximum_distal_speed_m_s'] > .1),
        report_path=report['report_path'], replay_path=report['report_path'],
        motion_path=str(Path(report['report_path']).with_suffix('.motion.npz')),
        trajectory_path=str(Path(report['report_path']).parent/'trajectory/trajectory.json'))


def evaluate(theta, output_dir=None, config_path=DEFAULT_CONFIG, *, headless=True, plots=False):
    """Return a finite JSON-serializable result for one six-dimensional candidate.

    With no output_dir, use a unique retained directory under build/parametric_whip.
    Invalid input/kinematics is an explicit failure result. Operational failures such
    as existing output paths and corrupt files propagate instead of being scored.
    """
    config = load_config(config_path)
    if output_dir is None:
        parent = DEFAULT_CONFIG.parents[1]/'build/parametric_whip'
        parent.mkdir(parents=True, exist_ok=True)
        output = Path(tempfile.mkdtemp(prefix='evaluation_', dir=parent))
    else:
        output = Path(output_dir).resolve()
        output.mkdir(parents=True, exist_ok=False)
    try:
        values = parameters(theta, config)
        scene = generate(values, output/'trajectory', config)
    except TrajectoryError as exc:
        result = dict(generation_success=False, kinematic_feasible=False, motion_constraints_satisfied=False,
            success=False, v1_motion_validated=False, score=-2000000., failure_stage=exc.stage,
            failure_reason=str(exc), replay_path=None, trajectory_path=None, report_path=None,
            completed=False, numerically_valid=False, full_motion_observed=False,
            constraint_violations=[str(exc)], rope_arm_contact=None, table_edge_interference=None,
            minimum_distal_cube_distance_m=None, closest_approach=None, maximum_distal_speed_m_s=None,
            maximum_cube_horizontal_displacement_m=None, maximum_cube_horizontal_speed_m_s=None,
            first_forward_hit=False, return_assisted=False, cube_left_pedestal=False, cube_fell=False)
        write_json(output/'result.json', result)
        return result
    plan = read_scene_manifest(scene)['parametric_whip']
    report = run_scene(scene, output/'run.json', duration=plan['phases']['end'], headless=headless,
        record_frames=True, whip_goal='knock_off', observer_factory=WhipRecorder)
    result = summarize(report)
    result['theta'] = values
    result['phases'] = plan['phases']
    result['initial_state_sha256'] = plan['initial_state_sha256']
    result['result_path'] = str((output/'result.json').resolve())
    result['source_sha256'] = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in
        [DEFAULT_CONFIG.parents[1]/name for name in ('control.py', 'rope_model.py', 'run_task.py', 'tasks/common.py',
            'parametric_whip.py', 'evaluate_parametric_whip.py', 'environment_diagnostics.py',
            'archive/legacy_whip/aim_whip.py', 'configs/scene.json', 'configs/robot.json', 'configs/materials/nylon.json')] + [Path(config_path).resolve()]}
    write_json(output/'result.json', result)
    if plots and Path(result['motion_path']).exists():
        from plot_parametric_whip import plot
        result['plots'] = plot(output)
        write_json(output/'result.json', result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=DEFAULT_CONFIG)
    parser.add_argument('--theta', nargs=6, type=float, metavar=PARAMETERS)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--viewer', action='store_true')
    parser.add_argument('--no-plots', action='store_true')
    args = parser.parse_args()
    theta = args.theta if args.theta is not None else load_config(args.config)['parameters']
    result = evaluate(theta, args.output_dir, args.config, headless=not args.viewer, plots=not args.no_plots)
    print(json.dumps({k:v for k, v in result.items() if k not in ('constraints', 'source_sha256')}, indent=2))
    if not result['v1_motion_validated']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
