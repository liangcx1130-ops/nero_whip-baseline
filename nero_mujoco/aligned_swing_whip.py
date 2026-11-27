#!/usr/bin/env python3
"""Align the recorded launch path with the vertical plane toward the target."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import partial
import hashlib
import json
from pathlib import Path

import mujoco
import numpy as np

import cem_demonstration as cem
import first_swing_whip as swing
import world_plane_whip as world
from clearance_first_whip import downward, posture
from demonstration_rope_layout import apply_layout
from optimize_nero_demonstration import ease, generate, write_json


NAMES = ('plane_alignment_gain', 'launch_height_change_m')
BOUNDS = np.array([[0., 2.], [-.2, .15]])


def parameters(values):
    values = np.asarray(values, dtype=float)
    if (values.shape != (2,) or not np.all(np.isfinite(values))
            or np.any(values < BOUNDS[:, 0]) or np.any(values > BOUNDS[:, 1])):
        raise ValueError('Need two bounded aligned-path parameters')
    return values


def validate_smoothing(smoothing_samples):
    if (not isinstance(smoothing_samples, int) or smoothing_samples < 5
            or smoothing_samples > 61 or smoothing_samples % 2 == 0):
        raise ValueError('Smoothing window must be an odd integer from 5 to 61')


def validate_aim(lateral_aim_m):
    if not np.isfinite(lateral_aim_m) or abs(lateral_aim_m) > .08:
        raise ValueError('Lateral aim must be within -.08 to .08 m')


def transform(model, times, recorded, values, smoothing_samples=41, lateral_aim_m=0.):
    validate_smoothing(smoothing_samples)
    validate_aim(lateral_aim_m)
    strength, height = parameters(values)
    source = world.SOURCE_PROFILE/'reference.npz'
    with np.load(source, allow_pickle=False) as reference:
        if not np.array_equal(times, reference['resampled_source_times_s']):
            raise ValueError('Reviewed reference timestamps differ')
        base = reference['positions_rad'].copy()
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.key('initial').id)
    initial = data.qpos.copy()
    ids = [model.joint(f'right_joint{i}').id for i in range(1, 8)]
    qids, dofs = model.jnt_qposadr[ids], model.jnt_dofadr[ids]
    site = model.site('right_grasp').id
    limits = model.jnt_range[ids]
    anchor_index = int(np.argmin(abs(times-7.)))
    data.qpos[qids] = base[anchor_index]
    mujoco.mj_kinematics(model, data)
    anchor = data.site_xpos[site, :2].copy()
    direction = data.geom_xpos[model.geom('cube_geom').id, :2]-anchor
    direction /= np.linalg.norm(direction)
    weight = ease((times-4.5)/1.5)*(1-ease((times-8.3)/1.5))
    launch = ease((times-6.5)/.7)*(1-ease((times-8.3)/1.5))
    correction = np.zeros_like(base)
    previous = np.zeros(7)
    goals = np.full((len(base), 3), np.nan)
    if strength or height or lateral_aim_m:
        for i, value in enumerate(weight):
            if not value:
                continue
            data.qpos[:] = initial
            data.qpos[qids] = base[i]
            mujoco.mj_kinematics(model, data)
            goals[i] = data.site_xpos[site].copy()
            relative = goals[i, :2]-anchor
            aligned = anchor+float(relative@direction)*direction
            goals[i, :2] += strength*value*(aligned-goals[i, :2])
            goals[i, 1] += lateral_aim_m*launch[i]
            goals[i, 2] += height*launch[i]
            preferred = np.clip(base[i]+previous, limits[:, 0]+.01, limits[:, 1]-.01)
            data.qpos[qids] = preferred
            solved = world.solve_position(model, data, qids, dofs, site, goals[i], base[i], limits)
            correction[i] = solved-base[i]
            previous = correction[i]
        solutions = base+correction
        kernel = np.ones(smoothing_samples)/smoothing_samples
        for _ in range(2):
            for joint in range(7):
                solutions[:, joint] = np.convolve(solutions[:, joint], kernel, mode='same')
        correction = solutions-base
    # Blend joint redundancy back as the spatial request decays.
    path = base + correction*weight[:, None]
    if np.any(path < limits[:, 0]) or np.any(path > limits[:, 1]):
        raise ValueError('Aligned path exceeds physical joint limits')
    if not np.array_equal(path[times <= 4.5], base[times <= 4.5]):
        raise ValueError('Aligned path changed frozen prefix')
    if not np.array_equal(path[times >= 9.8], base[times >= 9.8]):
        raise ValueError('Aligned path changed terminal tail')
    maximum_change = 0.
    core_error = 0.
    core_plane_errors = []
    for i, (old, new) in enumerate(zip(base, path)):
        data.qpos[qids] = old
        mujoco.mj_kinematics(model, data)
        original = data.site_xpos[site].copy()
        data.qpos[qids] = new
        mujoco.mj_kinematics(model, data)
        position = data.site_xpos[site].copy()
        maximum_change = max(maximum_change, float(np.linalg.norm(position-original)))
        if 6.5 <= times[i] <= 8.:
            relative = position[:2]-anchor
            core_plane_errors.append(abs(float(relative[0]*direction[1]-relative[1]*direction[0])))
            if np.isfinite(goals[i, 0]):
                core_error = max(core_error, float(np.linalg.norm(position-goals[i])))
    if maximum_change > .4:
        raise ValueError('Aligned path exceeds experimental .4 m displacement range')
    if not downward(posture(model, data)):
        raise ValueError('Aligned path violates downward finish')
    with np.load(cem.BASE/'reference.npz', allow_pickle=False) as original:
        rms = float(np.sqrt(np.mean((path-original['positions_rad'])**2)))
    return path, dict(aligned_path_parameters=dict(zip(NAMES, map(float, values))),
        reviewed_reference=str(source), reviewed_reference_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        accepted_joint_rms_change_rad=rms, preparation_start_source_s=4.5,
        maximum_reviewed_tcp_change_m=maximum_change, experimental_tcp_range_m=.4,
        plane_anchor_source_s=float(times[anchor_index]),
        target_plane_anchor_xy_m=anchor.tolist(), target_plane_direction_xy=direction.tolist(),
        core_position_error_m=core_error, maximum_core_plane_error_m=max(core_plane_errors),
        smoothing_samples=smoothing_samples,
        lateral_aim_world_y_m=float(lateral_aim_m),
        intermediate_tool_orientation='position-only IK', terminal_reference=posture(model, data),
        terminal_reference_downward=True)


def generate_candidate(theta, directory, layout=45., bend=40., smoothing_samples=41, lateral_aim_m=0.):
    values = parameters(theta)
    validate_smoothing(smoothing_samples)
    validate_aim(lateral_aim_m)
    scene, audit = generate([0., 0., 0., 0., 0., 0., layout], directory,
        reference_transform=lambda m, t, q: transform(m, t, q, values, smoothing_samples, lateral_aim_m),
        layout_transform=lambda m, d, f: apply_layout(m, d, f, layout, bend))
    manifest = json.loads(scene.with_suffix('.json').read_text())
    manifest['scene']['whip']['first_forward_window_s'] = cem.WINDOW
    manifest['scene']['duration_s'] = manifest['scene']['whip']['demonstration_times_s'][-1]+2.
    manifest['demonstration_optimization']['first_forward_window_s'] = cem.WINDOW
    audit['first_forward_window_s'] = cem.WINDOW
    write_json(scene.with_suffix('.json'), manifest)
    write_json(Path(directory)/'candidate.json', audit)
    return scene, audit


def evaluate(job, smoothing_samples=41, lateral_aim_m=0.):
    generator = partial(generate_candidate, smoothing_samples=smoothing_samples,
                        lateral_aim_m=lateral_aim_m)
    result = cem.evaluate(job, candidate_generator=generator,
                          observer_factory=swing.FirstSwingRecorder)
    return swing.score_result(result)


def run(output, workers=3):
    if workers < 1:
        raise ValueError('Need workers>=1')
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    samples = [[.5, 0.], [1., 0.], [1., -.08]]
    protected = [cem.CSV, cem.SOURCE, cem.SOURCE.with_suffix('.json'),
                 cem.BASE/'reference.npz', world.SOURCE_PROFILE/'reference.npz',
                 world.SOURCE_PROFILE/'run.json']
    hashes = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in protected}
    for name in ('aligned_swing_whip.py', 'first_swing_whip.py', 'world_plane_whip.py',
                 'cem_demonstration.py', 'clearance_first_whip.py', 'rear_clearance.py',
                 'optimize_nero_demonstration.py', 'demonstration_rope_layout.py'):
        (output/name).write_bytes((cem.ROOT/name).read_bytes())
    write_json(output/'config.json', dict(samples=samples, names=NAMES,
        score_version=swing.VERSION, workers=workers, protected_sha256=hashes,
        intermediate_orientation='free within position IK', experimental_tcp_range_m=.4,
        return_contacts_contribute_to_score=False))
    results = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(evaluate, (p, output/f'candidate_{i:02d}', 45., 40., 0., 20261113))
                   for i, p in enumerate(samples)]
        for future in as_completed(futures):
            result = future.result()
            results.append(result)
            write_json(output/'summary.json', dict(status='running', results=results))
            print(json.dumps(dict(trial=Path(result['directory']).name, valid=result['valid'],
                contact=result['first_swing_contact'], clean_contact=result['contact_goal_passed'],
                gap=result['first_swing_gap_m'], interference=result['first_swing_interference_ns'])), flush=True)
    checks = {p: hashlib.sha256(Path(p).read_bytes()).hexdigest() == h for p, h in hashes.items()}
    if not all(checks.values()):
        raise RuntimeError('Protected input changed')
    write_json(output/'summary.json', dict(status='complete', results=results, source_preserved=checks))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=3)
    args = parser.parse_args()
    run(args.output_dir, args.workers)
