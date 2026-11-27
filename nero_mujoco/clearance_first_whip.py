#!/usr/bin/env python3
"""Demonstration-based clearance trials with an explicitly downward finish."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import math
from pathlib import Path

import mujoco
import numpy as np

from archive.legacy_whip.aim_whip import rotate_toward
from build_scene import read_scene_manifest
from demonstration_rope_layout import apply_layout
from optimize_nero_demonstration import CSV, SOURCE, SPEED, SearchObserver, ease, generate, write_json
from run_task import run_scene


def elevation(vector):
    vector = np.asarray(vector)
    return float(np.degrees(np.arctan2(vector[2], np.linalg.norm(vector[:2]))))


def posture(model, data):
    shoulder = data.xanchor[model.joint('right_joint1').id]
    elbow = data.xanchor[model.joint('right_joint3').id]
    tcp = data.site('right_grasp').xpos
    axis = data.site('right_grasp').xmat.reshape(3, 3)[:, 2]
    return dict(joint1_deg=float(np.degrees(data.qpos[model.jnt_qposadr[model.joint('right_joint1').id]])),
        upper_arm_elevation_deg=elevation(elbow-shoulder),
        shoulder_tcp_elevation_deg=elevation(tcp-shoulder), tool_elevation_deg=elevation(axis))


def downward(metrics):
    return bool(52. <= metrics['joint1_deg'] <= 72.
        and metrics['upper_arm_elevation_deg'] <= -15.
        and metrics['shoulder_tcp_elevation_deg'] <= -15.
        and metrics['tool_elevation_deg'] <= -10.)


def solve_soft_pose(model, data, qids, dofs, sid, position, axis_goal, preferred, orientation_goal=None):
    """Damped position/axis IK, with a soft preference for the demonstrated pose."""
    joints = [model.joint(f'right_joint{i}').id for i in range(1, 8)]
    limits = model.jnt_range[joints]
    deviation = np.array([.35, .5, .8, .6, .9, .9, .9])
    lower = np.maximum(limits[:, 0]+.01, preferred-deviation)
    upper = np.minimum(limits[:, 1]-.01, preferred+deviation)
    data.qpos[qids] = np.clip(data.qpos[qids], lower, upper)
    jp = np.zeros((3, model.nv)); jr = np.zeros_like(jp)
    for _ in range(100):
        mujoco.mj_kinematics(model, data); mujoco.mj_comPos(model, data)
        current_matrix = data.site_xmat[sid].reshape(3, 3)
        current = current_matrix[:, 2]
        if orientation_goal is None:
            cross = np.cross(current, axis_goal)
            sine = float(np.linalg.norm(cross))
            angle = math.acos(float(np.clip(current@axis_goal, -1., 1.)))
            rotation_error = cross*angle/max(sine, 1e-12)
            angular_projection = np.eye(3)-np.outer(current,current)
        else:
            # World-frame SO(3) logarithm includes roll, which an axis-only
            # objective leaves free to rotate the gripper into the rope.
            quaternion = np.empty(4)
            mujoco.mju_mat2Quat(quaternion,(np.asarray(orientation_goal)@current_matrix.T).ravel())
            if quaternion[0] < 0.:
                quaternion *= -1.
            sine = float(np.linalg.norm(quaternion[1:]))
            angle = 2*math.atan2(sine,float(quaternion[0]))
            rotation_error = quaternion[1:]*angle/max(sine,1e-12)
            angular_projection = np.eye(3)
        error = position-data.site_xpos[sid]
        if np.linalg.norm(error) < .0008 and angle < .02:
            break
        mujoco.mj_jacSite(model, data, jp, jr, sid)
        jac = np.vstack((jp[:, dofs], .12*angular_projection@jr[:, dofs], .025*np.eye(7)))
        residual = np.r_[error, .12*rotation_error, .025*(preferred-data.qpos[qids])]
        delta = np.linalg.solve(jac.T@jac+1e-5*np.eye(7), jac.T@residual)
        if np.linalg.norm(delta) < 1e-6:
            break
        data.qpos[qids] = np.clip(data.qpos[qids]+np.clip(delta, -.035, .035), lower, upper)
    mujoco.mj_kinematics(model, data)
    return data.qpos[qids].copy()


def coupled_reference(model, source_times, recorded, settings):
    joints = [model.joint(f'right_joint{i}').id for i in range(1, 8)]
    qids, dofs = model.jnt_qposadr[joints], model.jnt_dofadr[joints]
    sid = model.site('right_grasp').id
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.key('initial').id)
    initial = data.qpos.copy()
    path = recorded.copy()
    preferred_path = recorded.copy()
    shoulder_weight = ease((source_times-1.)/1.)*(1-ease((source_times-5.5)/1.3))
    preferred_path[:, 1] += settings.get('shoulder_clearance_rad', 0.)*shoulder_weight
    active = np.zeros(len(path), dtype=bool)
    preparation = ease((source_times-1.5)/2.)*(1-ease((source_times-6.2)/1.3))
    orientation = ease((source_times-3.6)/.9)*(1-ease((source_times-7.8)/1.2))
    forward = ease((source_times-6.5)/.8)*(1-ease((source_times-8.2)/.8))
    tilt = settings['tilt_deg']; inward = settings['inward_m']
    lift = settings['prepare_lift_m']; forward_lift = settings['forward_lift_m']
    previous_delta = np.zeros(7)
    for i, (t, q) in enumerate(zip(source_times, preferred_path)):
        path[i] = q
        if t >= 9. or not (preparation[i]*(abs(inward)+abs(lift)) or orientation[i]*tilt
                           or forward[i]*forward_lift or shoulder_weight[i]*abs(settings.get('shoulder_clearance_rad', 0.))):
            continue
        active[i] = True
        data.qpos[:] = initial; data.qpos[qids] = q
        mujoco.mj_kinematics(model, data)
        position = data.site_xpos[sid].copy()
        position += [0., inward*preparation[i], lift*preparation[i]+forward_lift*forward[i]]
        axis = data.site_xmat[sid].reshape(3, 3)[:, 2].copy()
        desired = np.array([axis[0], axis[1], -.5]); desired /= np.linalg.norm(desired)
        axis_goal = rotate_toward(axis, desired, math.radians(tilt)*orientation[i])
        data.qpos[qids] = q+previous_delta
        path[i] = solve_soft_pose(model, data, qids, dofs, sid, position, axis_goal, q)
        previous_delta = path[i]-q
    residual = path-recorded
    width = min(21, len(path) if len(path) % 2 else len(path)-1)
    kernel = np.ones(width)/width
    for _ in range(2):
        for col in range(7):
            residual[:, col] = np.convolve(residual[:, col], kernel, mode='same')
    residual[~active] = 0.
    residual *= (1-ease((source_times-8.)/1.))[:, None]
    path = recorded+residual
    limits = model.jnt_range[joints]
    projected = np.clip(path, limits[:, 0]+.01, limits[:, 1]-.01)
    projection = float(np.max(abs(projected-path)))
    path[active] = projected[active]
    path[source_times >= 9.] = recorded[source_times >= 9.]
    residual = path-recorded
    if np.max(abs(residual)) > 1.4:
        raise ValueError('Coupled correction exceeds 1.4 rad from the demonstrated pose')
    data.qpos[:] = initial; data.qpos[qids] = path[-1]
    mujoco.mj_kinematics(model, data)
    terminal = posture(model, data)
    if not downward(terminal):
        raise ValueError(f'Reference finish is not obliquely downward: {terminal}')
    # Audit the final smoothed reference, not the unsmoothed IK intermediate.
    maximum_tcp_change = 0.
    for q, changed in zip(recorded, path):
        data.qpos[qids] = q; mujoco.mj_kinematics(model, data)
        old = data.site_xpos[sid].copy()
        data.qpos[qids] = changed; mujoco.mj_kinematics(model, data)
        maximum_tcp_change = max(maximum_tcp_change, float(np.linalg.norm(data.site_xpos[sid]-old)))
    if maximum_tcp_change > .25:
        raise ValueError('Coupled correction changes the TCP corridor by more than .25 m')
    audit = dict(clearance_settings=settings, terminal_reference=terminal,
        terminal_reference_downward=True, terminal_source_restored_from_s=9.,
        terminal_reference_exactly_restored=bool(np.array_equal(path[source_times >= 9.], recorded[source_times >= 9.])),
        maximum_coupled_joint_change_rad=float(np.max(abs(residual))),
        coupled_joint_rms_change_rad=float(np.sqrt(np.mean(residual**2))),
        maximum_tcp_change_m=maximum_tcp_change,
        maximum_smoothed_limit_projection_rad=projection,
        joint_smoothing_source_window_s=float(width*np.median(np.diff(source_times))),
        clearance_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    return path, audit


def generate_candidate(settings, directory):
    required = {'tilt_deg', 'inward_m', 'prepare_lift_m', 'forward_lift_m', 'layout_deg', 'bend_deg'}
    if set(settings) not in (required, required|{'shoulder_clearance_rad'}) or not np.all(np.isfinite(list(settings.values()))):
        raise ValueError('Need six finite clearance parameters and optional shoulder_clearance_rad')
    bounds = {'tilt_deg':(0., 75.), 'inward_m':(0., .16), 'prepare_lift_m':(0., .12),
              'forward_lift_m':(0., .2), 'layout_deg':(0., 90.), 'bend_deg':(-60., 60.),
              'shoulder_clearance_rad':(-.3, 0.)}
    if any(not low <= settings.get(key, 0.) <= high for key,(low,high) in bounds.items()):
        raise ValueError('Clearance parameter exceeds bounds')
    return generate([0., 0., 0., 0., 0., 0., settings['layout_deg']], directory,
        reference_transform=lambda model,t,q:coupled_reference(model,t,q,settings),
        layout_transform=lambda model,data,manifest:apply_layout(model,data,manifest,settings['layout_deg'],settings['bend_deg']))


class ClearanceRecorder(SearchObserver):
    def __init__(self, model, data, manifest, controller, physics, output):
        super().__init__(model, data, manifest, controller, physics, output)
        self.hold_start = manifest['scene']['whip']['demonstration_times_s'][-1]
        self.downward_samples = 0; self.downward_failures = 0
        self.terminal_extremes = {}
        self.impulses = {}
        self.collision_audit_end = self.window[1]
        self.duration = manifest['scene']['duration_s']
        self.posture_probe = mujoco.MjData(model)

    def update(self, data, pre_qpos, pre_qvel, target, step):
        super().update(data, pre_qpos, pre_qvel, target, step)
        model = self.model; time = float(data.time)-model.opt.timestep
        if time <= self.collision_audit_end:
            for index, contact in enumerate(data.contact):
                a,b = int(contact.geom1),int(contact.geom2)
                if not ((a in self.rope) ^ (b in self.rope)):
                    continue
                other = b if a in self.rope else a
                if other == self.cube:
                    continue
                body = model.body(int(model.geom_bodyid[other])).name or ''
                if body.startswith(('left_', 'right_')):
                    category = 'rope_robot'
                elif other == self.table:
                    edge = min(abs(abs(contact.pos[:2]-data.geom_xpos[self.table,:2])-model.geom_size[self.table,:2])) < .012
                    if edge:category = 'rope_table_edge'
                    elif self.window[0] <= time <= self.window[1]:category = 'rope_table_during_forward'
                    else:continue
                else:
                    category = 'rope_other_environment'
                mujoco.mj_contactForce(model, data, index, self.force)
                if self.force[0] >= .001:
                    self.impulses[category] = self.impulses.get(category, 0.)+float(self.force[0])*model.opt.timestep
        if data.time >= self.hold_start:
            # Kinematics in the solver buffers precede the integrated qpos.
            # Use a separate object so this audit does not disturb dynamics.
            probe = self.posture_probe; probe.qpos[:] = data.qpos
            mujoco.mj_kinematics(model, probe)
            metrics = posture(model, probe)
            self.downward_samples += 1; self.downward_failures += not downward(metrics)
            for key,value in metrics.items():
                extent = self.terminal_extremes.setdefault(key, [value,value])
                extent[0] = min(extent[0],value); extent[1] = max(extent[1],value)

    def finish(self, data, report):
        super().finish(data, report)
        report['clearance_stage'] = dict(forbidden_normal_impulses_ns=self.impulses,
            full_window_clear=not bool(self.impulses),
            terminal_downward_samples=self.downward_samples,
            terminal_downward_failures=self.downward_failures,
            terminal_downward=bool(self.downward_samples and not self.downward_failures),
            terminal_extremes=self.terminal_extremes,
            terminal_sampling_s=self.model.opt.timestep,
            hold_start_s=self.hold_start,
            scope='Clearance and downward-finish stage; target contact is secondary')


def evaluate_candidate(job):
    settings, directory = job
    directory = Path(directory)
    if directory.exists():
        raise FileExistsError('Choose a new clearance output directory')
    try:
        scene, audit = generate_candidate(settings, directory)
        report = run_scene(scene, directory/'run.json', record_frames=True,
            whip_goal='forward_hit', observer_factory=ClearanceRecorder)
        stage = report['clearance_stage']
        valid = bool(report['completed'] and report['numerically_valid'])
        passed = bool(valid and stage['full_window_clear'] and stage['terminal_downward']
            and report['search_measurements']['maximum_actual_joint_limit_excess_rad'] <= .01)
        impulses = stage['forbidden_normal_impulses_ns']
        score = sum(np.log1p(value) for value in impulses.values())
        score += .1*audit['coupled_joint_rms_change_rad']
        if not valid:score += 100.
        if not stage['terminal_downward']:score += 50.
        result = dict(directory=str(directory.resolve()), settings=settings, valid=valid,
            clearance_and_downward_passed=passed, score=float(score), outcome=report['outcome'],
            stage=stage, first_forward_hit=report['first_forward_hit_success'],
            maximum_actual_joint_limit_excess_rad=report['search_measurements']['maximum_actual_joint_limit_excess_rad'],
            peak_tracking_error_deg=report['metrics']['peak_arm_error_deg'],
            peak_arm_speed_rad_s=report['metrics']['peak_arm_speed_rad_s'])
    except (ValueError, RuntimeError, OSError) as exc:
        result = dict(directory=str(directory.resolve()), settings=settings, valid=False,
            clearance_and_downward_passed=False, score=200., outcome=str(exc))
    directory.mkdir(parents=True, exist_ok=True)
    write_json(directory/'result.json', result)
    return result


def trial_settings():
    baseline = dict(tilt_deg=0., inward_m=0., prepare_lift_m=0., forward_lift_m=0., layout_deg=45., bend_deg=0.)
    return [baseline,
        dict(baseline, tilt_deg=45.),
        dict(baseline, tilt_deg=30., inward_m=.04, forward_lift_m=.06, layout_deg=15., bend_deg=30.),
        dict(baseline, tilt_deg=45., inward_m=.04, prepare_lift_m=.04, forward_lift_m=.08, layout_deg=75., bend_deg=-30.),
        dict(baseline, tilt_deg=30., inward_m=.04, prepare_lift_m=.04, layout_deg=45., bend_deg=40.),
        dict(baseline, inward_m=.04, prepare_lift_m=.04, forward_lift_m=.08, layout_deg=15., bend_deg=-30.),
        dict(baseline, layout_deg=45., bend_deg=40.),
        dict(baseline, layout_deg=45., bend_deg=-40.)]


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--preflight-only', action='store_true')
    parser.add_argument('--settings', type=Path, help='Evaluate a saved clearance settings JSON instead of the default trials')
    args = parser.parse_args()
    if args.workers < 1:parser.error('Workers must be positive')
    args.output_dir.mkdir(parents=True, exist_ok=False)
    (args.output_dir/'clearance_source.py').write_bytes(Path(__file__).read_bytes())
    protected = {str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in (CSV,SOURCE,SOURCE.with_suffix('.json'))}
    results = []
    trials = [json.loads(args.settings.read_text())] if args.settings is not None else trial_settings()
    if args.preflight_only:
        for i,settings in enumerate(trials):
            try:
                scene,audit = generate_candidate(settings,args.output_dir/f'candidate_{i:02d}')
                result = dict(settings=settings,preflight_passed=True,scene=str(scene),audit=audit)
            except (ValueError,RuntimeError,OSError) as exc:
                result = dict(settings=settings,preflight_passed=False,outcome=str(exc))
            results.append(result);print(json.dumps(result),flush=True)
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            jobs = [(settings,args.output_dir/f'candidate_{i:02d}') for i,settings in enumerate(trials)]
            for future in as_completed([pool.submit(evaluate_candidate,job) for job in jobs]):
                results.append(future.result())
                print(json.dumps(results[-1]),flush=True)
                write_json(args.output_dir/'summary.json',dict(results=sorted(results,key=lambda r:(r['score'],r['directory']))))
    preserved = {p:hashlib.sha256(Path(p).read_bytes()).hexdigest()==digest for p,digest in protected.items()}
    if not all(preserved.values()):raise RuntimeError('Protected source changed')
    write_json(args.output_dir/'summary.json',dict(results=results,source_preserved=preserved,
        preflight_only=args.preflight_only,goal='Clearance first; retain raw obliquely downward finish'))
