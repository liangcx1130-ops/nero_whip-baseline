#!/usr/bin/env python3
"""Coordinate preparation timing and steering on an existing joint path."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path

import mujoco
import numpy as np

import cem_demonstration as cem
import first_swing_whip as swing
from clearance_first_whip import downward, posture
from demonstration_rope_layout import apply_layout
from demonstrations import reference_slopes, sample_reference
from optimize_nero_demonstration import ease, generate, write_json


PROFILE = swing.PROFILE.parent
NAMES = ('preparation_delay_source_s', 'steering_advance_source_s')


def source_clocks(times, values):
    values = np.asarray(values, dtype=float)
    if (values.shape != (2,) or not np.all(np.isfinite(values))
            or not 0. <= values[0] <= .3 or not -.1 <= values[1] <= .3):
        raise ValueError('Need preparation delay 0..0.3 and steering advance -0.1..0.3 s')
    preparation = ease((times-4.5)/1.)*(1-ease((times-6.)/1.))
    steering = ease((times-6.2)/1.2)*(1-ease((times-8.5)/1.2))
    body_clock = times-values[0]*preparation
    steering_clock = times+values[1]*steering
    if np.any(np.diff(body_clock) <= 0.) or np.any(np.diff(steering_clock) <= 0.):
        raise ValueError('Source clocks must be monotone')
    return body_clock, steering_clock


def transform(model, times, recorded, values):
    body_clock, steering_clock = source_clocks(times, values)
    source = PROFILE/'reference.npz'
    with np.load(source, allow_pickle=False) as reference:
        if not np.array_equal(times, reference['resampled_source_times_s']):
            raise ValueError('Source timestamps differ')
        base = reference['positions_rad'].copy()
    slopes = reference_slopes(base, times)
    path = np.array([sample_reference(base, times, t, 'pchip', slopes) for t in body_clock])
    path[:, 1] = [sample_reference(base, times, t, 'pchip', slopes)[1] for t in steering_clock]
    if not np.array_equal(path[times <= 4.5], base[times <= 4.5]):
        raise ValueError('Timing changed frozen prefix')
    if not np.array_equal(path[times >= 9.8], base[times >= 9.8]):
        raise ValueError('Timing changed downward terminal tail')
    ids = [model.joint(f'right_joint{i}').id for i in range(1, 8)]
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.key('initial').id)
    qids = model.jnt_qposadr[ids]
    data.qpos[qids] = path[-1]
    mujoco.mj_kinematics(model, data)
    if not downward(posture(model, data)):
        raise ValueError('Timing violates downward finish')
    with np.load(cem.BASE/'reference.npz', allow_pickle=False) as original:
        rms = float(np.sqrt(np.mean((path-original['positions_rad'])**2)))
    return path, dict(retiming_parameters=dict(zip(NAMES, map(float, values))),
        retiming_reference=str(source), retiming_reference_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        minimum_body_clock_rate=float(np.min(np.diff(body_clock)/np.diff(times))),
        minimum_steering_clock_rate=float(np.min(np.diff(steering_clock)/np.diff(times))),
        accepted_joint_rms_change_rad=rms, preparation_start_source_s=4.5,
        terminal_reference=posture(model, data), terminal_reference_downward=True)


def generate_candidate(theta, directory, layout=45., bend=40.):
    source_clocks(np.array([0., 4.5, 7., 9.8, 10.5]), theta)
    scene, audit = generate([0., 0., 0., 0., 0., 0., layout], directory,
        reference_transform=lambda m, t, q: transform(m, t, q, theta),
        layout_transform=lambda m, d, f: apply_layout(m, d, f, layout, bend))
    manifest = json.loads(scene.with_suffix('.json').read_text())
    manifest['scene']['whip']['first_forward_window_s'] = cem.WINDOW
    manifest['scene']['duration_s'] = manifest['scene']['whip']['demonstration_times_s'][-1]+2.
    manifest['demonstration_optimization']['first_forward_window_s'] = cem.WINDOW
    audit['first_forward_window_s'] = cem.WINDOW
    write_json(scene.with_suffix('.json'), manifest)
    write_json(Path(directory)/'candidate.json', audit)
    return scene, audit


def evaluate(job):
    result = cem.evaluate(job, candidate_generator=generate_candidate,
                          observer_factory=swing.FirstSwingRecorder)
    return swing.score_result(result)


def run(output, workers=6):
    if workers < 1:
        raise ValueError('Need workers>=1')
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    samples = [[delay, advance] for delay in (0., .15, .3) for advance in (.15, .3)]
    protected = [cem.CSV, cem.SOURCE, cem.SOURCE.with_suffix('.json'),
                 cem.BASE/'reference.npz', PROFILE/'reference.npz', PROFILE/'run.json']
    hashes = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in protected}
    for name in ('retimed_first_swing.py', 'first_swing_whip.py', 'cem_demonstration.py',
                 'clearance_first_whip.py', 'rear_clearance.py',
                 'optimize_nero_demonstration.py', 'demonstration_rope_layout.py', 'demonstrations.py'):
        (output/name).write_bytes((cem.ROOT/name).read_bytes())
    write_json(output/'config.json', dict(samples=samples, names=NAMES,
        score_version=swing.VERSION, workers=workers, protected_sha256=hashes,
        return_contacts_contribute_to_score=False, motion_speed=cem.SPEED))
    results = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(evaluate, (p, output/f'candidate_{i:02d}', 45., 40., 0., 20261118))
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
    parser.add_argument('--workers', type=int, default=6)
    args = parser.parse_args()
    run(args.output_dir, args.workers)
