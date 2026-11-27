#!/usr/bin/env python3
"""Offline bounded residual search preserving the recorded Nero whip phases."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import math
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from archive.legacy_whip.aim_whip import capsule_box_distance
from build_scene import read_scene_manifest, snapshot_scene
from control import RobotController, contact_pairs
from demonstrations import reference_slopes, sample_reference, validate_path
from import_nero_csv import read_nero_csv
from rope_model import rotation_x
from run_task import run_scene

ROOT = Path(__file__).resolve().parent
CSV = ROOT/'data/demonstrations/nero_right_rope.csv'
SOURCE = ROOT/'build/parametric_whip/v1_final/run.scene.xml'
NAMES = ('yaw', 'pitch', 'roll', 'forearm', 'wrist', 'advance', 'layout')
BOUNDS = np.array([[-.15, .65], [-.20, .15], [-.20, .20], [-.20, .20],
                   [-.10, .10], [0., .30], [0., 90.]])
SPEED = 1.5
WINDOW = [7./SPEED, 9./SPEED]


def ease(values):
    u = np.clip(values, 0., 1.)
    return u**3*(10-15*u+6*u*u)


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')


def residual_reference(raw, times, limits, theta):
    theta = np.asarray(theta, dtype=float)
    if theta.shape != (len(NAMES),) or not np.all(np.isfinite(theta)) or np.any(theta < BOUNDS[:, 0]) or np.any(theta > BOUNDS[:, 1]):
        raise ValueError('Candidate parameters exceed the declared finite bounds')
    q = np.array(raw, copy=True)
    # The original recording violates J4's lower model limit. Only this named
    # correction is projected; out-of-range search candidates are rejected.
    q[:, 3] = np.maximum(q[:, 3], limits[3, 0]+.01)
    corrected = q.copy()
    weight = ease((times-6.)/2.2)
    phase_weight = ease((times-6.)/1.2) * (1-ease((times-8.2)/.6))
    slopes = reference_slopes(corrected, times)
    if theta[5]:
        q[:, 1] = [sample_reference(corrected, times, t+theta[5]*w, 'pchip', slopes)[1]
                   for t, w in zip(times, phase_weight)]
    q[:, [0, 1, 2, 4, 5]] += weight[:, None]*theta[:5]
    if np.any(q < limits[:, 0]) or np.any(q > limits[:, 1]):
        raise ValueError('Residual exceeds original joint limits')
    changes = q-corrected
    audit = dict(maximum_limit_correction_rad=np.max(abs(corrected-raw), axis=0).tolist(),
        residual_rms_rad=float(np.sqrt(np.mean(changes**2))),
        maximum_residual_rad=float(np.max(abs(changes))),
        preparation_preserved_before_source_s=6.,
        preparation_bitwise_equal=bool(np.array_equal(q[times <= 6.], corrected[times <= 6.])),
        maximum_change_from_resampled_source_rad=np.max(abs(q-raw), axis=0).tolist())
    return q, times/SPEED, audit


def generate(theta, directory, reference_transform=None, layout_transform=None):
    directory = Path(directory).resolve()
    directory.mkdir(parents=True, exist_ok=False)
    source_manifest = read_scene_manifest(SOURCE)
    source_model = mujoco.MjModel.from_xml_path(str(SOURCE))
    joints = [source_model.joint(f'right_joint{i}').id for i in range(1, 8)]
    qids = source_model.jnt_qposadr[joints]
    original_times, raw, gripper = read_nero_csv(CSV)
    # Encoder holds and quantization cause narrow PCHIP velocity spikes at 1.5x.
    # Resample at 20 ms in source time, retain duration/endpoints and audit the
    # approximation against EVERY original sample; never raise the speed cap.
    source_times = np.unique(np.r_[np.arange(0., original_times[-1], .02), original_times[-1]])
    original_slopes = reference_slopes(raw, original_times)
    resampled = np.array([sample_reference(raw, original_times, t, 'pchip', original_slopes) for t in source_times])
    resampled_slopes = reference_slopes(resampled, source_times)
    reconstructed = np.array([sample_reference(resampled, source_times, t, 'pchip', resampled_slopes) for t in original_times])
    approximation = float(np.max(abs(reconstructed-raw)))
    if approximation > .03:
        raise ValueError('Resampling changes the source path by more than .03 rad')
    q, times, audit = residual_reference(resampled, source_times, source_model.jnt_range[joints], theta)
    if reference_transform is not None:
        q, transform_audit = reference_transform(source_model, source_times, q)
        audit.update(transform_audit)
    audit.update(source_resample_step_s=.02, maximum_resampling_error_rad=approximation)
    final_slopes = reference_slopes(q, source_times)
    aligned = np.array([sample_reference(q, source_times, t, 'pchip', final_slopes) for t in original_times])
    audit['maximum_total_change_from_raw_rad'] = np.max(abs(aligned-raw), axis=0).tolist()
    scene, manifest = snapshot_scene(SOURCE, directory/'candidate.json')
    data = mujoco.MjData(source_model)
    mujoco.mj_resetDataKeyframe(source_model, data, source_model.key('initial').id)
    data.qpos[qids] = q[0]
    mujoco.mj_kinematics(source_model, data)
    grasp = data.site('right_grasp').xpos.copy()
    table = source_model.geom('table').id
    top = data.geom_xpos[table, 2]+source_model.geom_size[table, 2]
    length = manifest['material']['length_m']
    dz = (top+manifest['material']['diameter_m']/2+.001-grasp[2])/length
    if abs(dz) >= 1:
        raise ValueError('Initial TCP cannot support a straight tabletop rope')
    angle = math.radians(float(theta[6]))
    direction = np.array([math.sqrt(1-dz*dz)*math.sin(angle), math.sqrt(1-dz*dz)*math.cos(angle), dz])
    free = source_model.jnt_qposadr[source_model.joint('rope_free').id]
    data.qpos[free:free+3] = grasp
    data.qpos[free+3:free+7] = rotation_x(direction)
    for i in range(1, manifest['rope']['segments']):
        inverse = source_model.body(f'rope_{i}').quat.copy(); inverse[1:] *= -1
        bend = source_model.jnt_qposadr[source_model.joint(f'rope_bend_{i}').id]
        data.qpos[bend:bend+4] = inverse
        data.qpos[source_model.jnt_qposadr[source_model.joint(f'rope_stretch_{i}').id]] = 0.
    layout_audit = None
    if layout_transform is not None:
        layout_audit = layout_transform(source_model, data, manifest)
    mujoco.mj_forward(source_model, data)
    expected_tip = grasp+length*direction if layout_audit is None else np.asarray(layout_audit['vertices_world_m'][-1])
    if np.linalg.norm(data.site('rope_start').xpos-grasp) > 1e-9 or np.linalg.norm(data.site('rope_end').xpos-expected_tip) > 1e-8:
        raise ValueError('Initial layout changed attachment or rope length')
    collisions = contact_pairs(source_model, data)
    if collisions:
        raise ValueError(f'Initial collision: {collisions[0]}')
    validate_path(source_model, data, qids, q, times,
                  manifest['scene']['maximum_arm_speed_rad_s'], 'right', 'pchip')
    tree = ET.parse(scene)
    tree.getroot().find("keyframe/key[@name='initial']").set('qpos', ' '.join(format(float(x), '.17g') for x in data.qpos))
    tree.write(scene, encoding='utf-8', xml_declaration=True)
    manifest['xml_sha256'] = hashlib.sha256(scene.read_bytes()).hexdigest()
    controller = RobotController(source_model)
    path = np.tile(data.qpos[controller.qids], (len(times), 1))
    indices = [controller.joints.index(j) for j in joints]
    path[:, indices] = q
    manifest['waypoints'] = dict(demonstration=path.tolist(), demonstration_slopes=reference_slopes(path, times).tolist())
    config = manifest['scene']
    config.update(duration_s=float(times[-1])+1., acceleration_feedforward=False)
    config.pop('acceleration_feedforward_start_reference_s', None)
    config['whip'].update(motion_source='demonstration', demonstration_times_s=times.tolist(),
        demonstration_interpolation='pchip', holding_arm='right', speed_factor=1.,
        strike_start_s=WINDOW[0], strike_duration_s=float(times[-1])-WINDOW[0],
        first_forward_window_s=WINDOW, strike_direction_world=[1., 0., 0.])
    config['whip']['initial_joint_angles_rad'] = {'right': q[0].tolist()}
    config['whip'].pop('initial_grasp_position_m', None)
    manifest.pop('diagnostic_only', None)
    provenance = dict(parameters=dict(zip(NAMES, map(float, theta))), motion_speed_factor=SPEED,
        source_csv=str(CSV), source_csv_sha256=hashlib.sha256(CSV.read_bytes()).hexdigest(),
        source_scene=str(SOURCE), source_scene_sha256=source_manifest['xml_sha256'],
        source_code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        first_forward_window_s=WINDOW,
        initial_rope_direction=direction.tolist() if layout_audit is None else layout_audit['first_tangent_world'],
        initial_rope_layout=layout_audit,
        zero_initial_rope_velocity=True, zero_initial_axial_strain=True,
        controller_mode='Measured CSV: bounded native servos, velocity reference and gravity/Coriolis; acceleration feedforward disabled',
        phases_source_s=dict(lift=[0., 6.], backswing=[6., 7.], forward=[7., 8.6], observation=[8.6, float(original_times[-1])]),
        **audit)
    manifest['demonstration_optimization'] = provenance
    scene.with_suffix('.json').write_text(json.dumps(manifest, indent=2)+'\n')
    np.savez_compressed(directory/'reference.npz', source_times_s=original_times, times_s=times,
        raw_q_rad=raw, positions_rad=q, resampled_source_times_s=source_times, gripper=gripper)
    write_json(directory/'candidate.json', provenance)
    return scene, provenance


class SearchObserver:
    """Sampled geometric guidance plus native-step contact/limit audits."""
    def __init__(self, model, data, manifest, controller, physics, output):
        self.model, self.controller = model, controller
        self.distal = np.array(physics.geoms[math.floor(len(physics.geoms)*.75):])
        self.rope = set(physics.geoms)
        self.cube = model.geom('cube_geom').id
        self.table = model.geom('table').id
        self.pedestal = model.geom('target_pedestal').id
        self.window = manifest['scene']['whip']['first_forward_window_s']
        self.minimum_gap, self.closest = float('inf'), None
        self.contact_counts = {}
        self.first_contacts = {}
        self.arm_joints = [model.joint(f'{side}_joint{i}').id for side in ('left', 'right') for i in range(1, 8)]
        self.maximum_limit_excess = 0.
        self.sample_every = max(1, round(.01/model.opt.timestep))
        self.force = np.zeros(6)

    def update(self, data, pre_qpos, pre_qvel, target, step):
        model = self.model
        time = float(data.time)-model.opt.timestep
        values = data.qpos[model.jnt_qposadr[self.arm_joints]]
        limits = model.jnt_range[self.arm_joints]
        self.maximum_limit_excess = max(self.maximum_limit_excess, float(np.max(np.maximum(limits[:, 0]-values, values-limits[:, 1]))))
        for index, contact in enumerate(data.contact):
            a, b = int(contact.geom1), int(contact.geom2)
            if not ((a in self.rope) ^ (b in self.rope)):
                continue
            other = b if a in self.rope else a
            body = model.body(int(model.geom_bodyid[other])).name or ''
            category = None
            if body.startswith(('left_', 'right_')):
                category = 'rope_robot'
            elif other == self.pedestal:
                category = 'rope_pedestal'
            elif other == self.table:
                distances = np.abs(np.abs(contact.pos[:2]-data.geom_xpos[self.table, :2])-model.geom_size[self.table, :2])
                if min(distances) < .012:
                    category = 'rope_table_edge'
                elif self.window[0] <= time <= self.window[1]:
                    category = 'rope_table_during_forward'
            elif other != self.cube:
                category = 'rope_other_environment'
            if category:
                mujoco.mj_contactForce(model, data, index, self.force)
                if self.force[0] >= .001:
                    self.contact_counts[category] = self.contact_counts.get(category, 0)+1
                    self.first_contacts.setdefault(category, dict(time_s=time, geom1=model.geom(a).name,
                        geom2=model.geom(b).name, force_n=float(self.force[0])))
        if step % self.sample_every or not self.window[0] <= time <= self.window[1]:
            return
        gaps, points = capsule_box_distance(data.geom_xpos[self.distal],
            data.geom_xmat[self.distal].reshape(-1, 3, 3)[:, :, 2],
            model.geom_size[self.distal, 1], model.geom_size[self.distal, 0],
            data.geom_xpos[self.cube], data.geom_xmat[self.cube].reshape(3, 3), model.geom_size[self.cube])
        i = int(np.argmin(gaps))
        if gaps[i] < self.minimum_gap:
            self.minimum_gap = float(gaps[i])
            self.closest = dict(time_s=time, segment=model.geom(int(self.distal[i])).name,
                axis_point_world_m=points[i].tolist(), cube_world_m=data.geom_xpos[self.cube].tolist())

    def finish(self, data, report):
        contact = report['metrics'].get('first_forward_contact')
        cutoff = contact['time_s'] if contact is not None else self.window[1]
        interfering = {name:event for name,event in self.first_contacts.items() if event['time_s'] <= cutoff}
        report['search_measurements'] = dict(minimum_distal_surface_gap_m=self.minimum_gap if np.isfinite(self.minimum_gap) else None,
            closest_approach=self.closest, sampling_s=self.sample_every*self.model.opt.timestep,
            maximum_actual_joint_limit_excess_rad=self.maximum_limit_excess,
            native_step_contact_counts=self.contact_counts, first_contacts=self.first_contacts,
            clean_before_first_hit=not interfering, clearance_assessment_end_s=cutoff,
            interfering_first_contacts=interfering)


def promotion_status(report):
    measurement = report['search_measurements']
    valid = bool(report['numerically_valid'] and report['completed'])
    clean = measurement['clean_before_first_hit']
    limits_valid = measurement['maximum_actual_joint_limit_excess_rad'] <= .01
    hit = bool(valid and report['first_forward_hit_success'] and clean and limits_valid)
    return valid, clean, limits_valid, hit


def ranking_key(result):
    return result['score'], result['directory']


def evaluate(job):
    theta, directory, perturbation, seed = job
    directory = Path(directory)
    if directory.exists():
        raise FileExistsError('Choose a new candidate directory; existing results are preserved')
    try:
        scene, provenance = generate(theta, directory)
        report = run_scene(scene, directory/'run.json', headless=True, record_frames=True,
            whip_goal='forward_hit', observer_factory=SearchObserver,
            perturbation_deg=perturbation, seed=seed)
        measurement = report['search_measurements']
        gap = measurement['minimum_distal_surface_gap_m']
        # Soft joint constraints can overshoot slightly; expose rather than
        # reinterpret them as strict hardware-limit validation.
        valid, clean, limits_valid, hit = promotion_status(report)
        score = (gap if gap is not None else 3.) + .04*provenance['residual_rms_rad']
        score += 0.5*(not clean) + .5*(not limits_valid)
        score -= 5.*hit
        score -= .2*bool(valid and report['first_forward_hit_success'])
        if not valid:
            score += 100.
        result = dict(directory=str(directory.resolve()), parameters=list(map(float, theta)),
            completed=report['completed'], valid=bool(valid), clean=clean,
            joint_limits_within_001_rad=limits_valid, first_forward_hit=hit,
            raw_first_forward_hit=report['first_forward_hit_success'], score=float(score),
            minimum_gap_m=gap, outcome=report['outcome'], measurements=measurement,
            peak_tracking_error_deg=report['metrics']['peak_arm_error_deg'],
            peak_arm_speed_rad_s=report['metrics']['peak_arm_speed_rad_s'],
            first_forward_contact=report['metrics']['first_forward_contact'],
            first_forward_impulse_ns=report['metrics']['first_forward_distal_normal_impulse_ns'],
            cube_displacement_m=report['metrics']['cube_horizontal_displacement_m'])
    except (ValueError, RuntimeError, OSError) as exc:
        result = dict(directory=str(directory.resolve()), parameters=list(map(float, theta)),
            valid=False, first_forward_hit=False, score=200., outcome=str(exc))
    directory.mkdir(parents=True, exist_ok=True)
    write_json(directory/'result.json', result)
    return result


def search(output, budget=32, workers=4, seed=20261102):
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    (output/'optimizer_source.py').write_bytes(Path(__file__).read_bytes())
    rng = np.random.default_rng(seed)
    seeds = [[0., 0., 0., 0., 0., 0., a] for a in (15., 45., 75., 90.)]
    seeds += [[yaw, pitch, 0., 0., 0., advance, angle]
              for yaw, pitch, advance, angle in [(.5,-.08,0.,45.),(.35,0.,0.,75.),
                  (.5,-.08,.15,15.),(.5,.08,.15,75.)]]
    results = []
    protected = {str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in (CSV, SOURCE, SOURCE.with_suffix('.json'))}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        while len(results) < budget:
            batch = []
            for _ in range(min(workers, budget-len(results))):
                index = len(results)+len(batch)
                if index < len(seeds):
                    theta = np.array(seeds[index])
                else:
                    elite = sorted([r for r in results if r['valid']], key=ranking_key)[:4]
                    if not elite or index % 5 == 0:
                        theta = rng.uniform(BOUNDS[:, 0], BOUNDS[:, 1])
                    else:
                        center = np.asarray(elite[int(rng.integers(len(elite)))]['parameters'])
                        scale = .18 if index < budget*.65 else .07
                        theta = np.clip(center+rng.normal(size=len(NAMES))*(BOUNDS[:, 1]-BOUNDS[:, 0])*scale,
                                        BOUNDS[:, 0], BOUNDS[:, 1])
                batch.append(pool.submit(evaluate, (theta, output/f'candidate_{index:03d}', 0., seed+index)))
            for future in as_completed(batch):
                result = future.result()
                results.append(result)
                print(json.dumps({k:v for k,v in result.items() if k not in ('measurements',)}, ensure_ascii=False), flush=True)
            ranked = sorted(results, key=ranking_key)
            preserved = {p:hashlib.sha256(Path(p).read_bytes()).hexdigest()==digest for p,digest in protected.items()}
            if not all(preserved.values()):
                raise RuntimeError('Protected source input changed')
            write_json(output/'summary.json', dict(budget=budget, evaluated=len(results), seed=seed,
                parameter_names=NAMES, bounds=BOUNDS.tolist(), motion_speed_factor=SPEED,
                source_preserved=preserved, results=ranked,
                any_clean_first_forward_hit=any(r['first_forward_hit'] for r in results)))
    return ranked


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--budget', type=int, default=32)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--seed', type=int, default=20261102)
    parser.add_argument('--theta', type=float, nargs=len(NAMES), metavar=NAMES,
                        help='Evaluate one candidate in parameter order instead of searching')
    args = parser.parse_args()
    if args.budget < 1 or args.workers < 1:
        parser.error('Budget and workers must be positive')
    if args.theta is not None:
        result = evaluate((args.theta, args.output_dir, 0., args.seed))
        print(json.dumps(result, indent=2))
        if not result['valid']:
            raise SystemExit(1)
    else:
        search(args.output_dir, args.budget, args.workers, args.seed)
