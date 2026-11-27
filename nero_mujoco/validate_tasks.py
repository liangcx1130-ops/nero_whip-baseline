#!/usr/bin/env python3
"""Reproducible task batches and resolution checks; failed trials remain in denominators."""
from __future__ import annotations
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import math
from pathlib import Path
import numpy as np

from build_scene import build_scene
from control import ROOT
from run_task import run_scene


def compare_trajectories(base, other):
    """Align by material coordinate and actual simulation time, then compare 3D shape."""
    with np.load(base, allow_pickle=False) as a, np.load(other, allow_pickle=False) as b:
        if len(a['times_s']) < 2 or len(b['times_s']) < 2:
            return {'passed': False, 'reason': 'insufficient trajectory samples'}
        start = max(a['times_s'][0], b['times_s'][0])
        end = min(a['times_s'][-1], b['times_s'][-1])
        if end <= start:
            return {'passed': False, 'reason': 'no common trajectory window'}
        times = np.linspace(start, end, max(2, int(np.ceil((end - start) / .02)) + 1))
        required_end = min(float(a['simulation_end_time_s']) if 'simulation_end_time_s' in a else a['times_s'][-1],
                           float(b['simulation_end_time_s']) if 'simulation_end_time_s' in b else b['times_s'][-1])
        coverage_complete = end >= required_end - .021
        coordinate = np.linspace(0, 1, 101)
        aligned = []
        cubes = []
        for recording in [a, b]:
            shapes = np.array([np.column_stack([np.interp(coordinate, recording['material_s'], frame[:, axis])
                                                for axis in range(3)]) for frame in recording['rope_positions_m']])
            aligned.append(np.column_stack([np.interp(times, recording['times_s'], shapes[:, s, axis])
                                             for s in range(101) for axis in range(3)]).reshape(len(times), 101, 3))
            cubes.append(np.column_stack([np.interp(times, recording['times_s'], recording['cube_positions_m'][:, axis]) for axis in range(3)]))
        difference = np.linalg.norm(aligned[0] - aligned[1], axis=2)
        cube_error = np.linalg.norm(cubes[0] - cubes[1], axis=1)
        return {'passed': bool(coverage_complete and np.max(difference) <= .01 and np.max(cube_error) <= .005),
                'time_window_s': [float(start), float(end)], 'coverage_complete': bool(coverage_complete),
                'maximum_rope_point_error_m': float(np.max(difference)),
                'rms_rope_point_error_m': float(np.sqrt(np.mean(difference ** 2))),
                'maximum_cube_position_error_m': float(np.max(cube_error)),
                'rope_tolerance_m': .01, 'cube_tolerance_m': .005}


def trial(job):
    scene, output, duration, seed, perturb = job
    try:
        result = run_scene(scene, output, duration=duration, seed=seed, perturbation_deg=perturb)
        return {key: result[key] for key in ('task', 'material', 'seed', 'numerically_valid', 'completed', 'task_success', 'outcome', 'metrics')}
    except Exception as exc:
        result = {'task': Path(scene).stem.split('_')[0], 'material': Path(scene).stem.split('_')[1],
                'seed': seed, 'numerically_valid': False, 'completed': False, 'task_success': False,
                'outcome': f'{type(exc).__name__}: {exc}', 'metrics': {}}
        Path(output).parent.mkdir(parents=True, exist_ok=True)
        Path(output).write_text(json.dumps(result, indent=2), encoding='utf-8')
        return result


def batch(tasks, materials, count, workers, duration, segment_length, timestep, output):
    jobs = []
    for task in tasks:
        for material in materials:
            scene = build_scene(task, material, segment_length=segment_length, timestep=timestep)
            for seed in range(count):
                jobs.append((str(scene), str(output / f'{task}_{material}_{seed}.json'), duration, seed, .1))
    results = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(trial, job) for job in jobs]
        for future in as_completed(futures):
            result = future.result(); results.append(result)
            print(f"{len(results)}/{len(jobs)} {result['task']} {result['material']} seed={result['seed']}: {result['outcome']}", flush=True)
    groups = []
    for task in tasks:
        for material in materials:
            rows = [r for r in results if r['task'] == task and r['material'] == material]
            groups.append({'task': task, 'material': material, 'trials': len(rows),
                           'numerically_valid': sum(r['numerically_valid'] and r['completed'] for r in rows),
                           'successes': sum(r['task_success'] for r in rows),
                           'success_rate': sum(r['task_success'] for r in rows) / len(rows),
                           'failure_reasons': {reason: sum(r['outcome'] == reason for r in rows) for reason in sorted({r['outcome'] for r in rows if not r['task_success']})}})
    report = {'duration_s': duration, 'segment_length_m': segment_length, 'timestep_s': timestep,
              'perturbation_deg': .1, 'optimization_budget': 'same fixed scripted primitive, no learned model or per-trial search',
              'groups': groups, 'trials': results, 'material_calibrated': False,
              'status': 'prototype batch; not physical calibration or convergence acceptance'}
    output.mkdir(parents=True, exist_ok=True)
    (output / 'summary.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(groups, indent=2))
    return report


def convergence(task, material, duration, segment_length, timestep, output):
    output.mkdir(parents=True, exist_ok=True)
    scene_config = json.loads((ROOT / 'configs/scene.json').read_text())
    reports = []
    for tag, ds, dt in [('base', segment_length, timestep), ('half_dt', segment_length, timestep / 2), ('half_ds', segment_length / 2, timestep)]:
        scene = build_scene(task, material, output=output / 'models' / f'{tag}.xml', segment_length=ds, timestep=dt, scene_config=scene_config)
        reports.append(run_scene(scene, output / f'{tag}.json', duration=duration, record_frames=True))
    checks = []
    for report in reports[1:]:
        values = []
        for key, atol in [('cube_displacement_m', .001), ('post_action_rope_cube_impulse_ns', .0001), ('furthest_rope_x_m', .005)]:
            a, b = reports[0]['metrics'][key], report['metrics'][key]
            within = a is not None and b is not None and abs(a - b) <= max(atol, .1 * max(abs(a), abs(b)))
            values.append({'metric': key, 'base': a, 'refined': b, 'within_tolerance': within})
        tag = 'half_dt' if len(checks) == 0 else 'half_ds'
        try:
            trajectory = compare_trajectories(output / 'base.npz', output / f'{tag}.npz')
        except (KeyError, ValueError) as exc:
            trajectory = {'passed': False, 'reason': str(exc)}
        checks.append({'values': values, 'trajectory': trajectory,
                       'same_task_outcome': reports[0]['task_success'] == report['task_success']})
    snapshot = reports[0]['parameter_snapshot']
    full_duration = snapshot.get('planned_task_duration_s', snapshot['scene']['duration_s'])
    result = {'task': task, 'material': material, 'duration_s': duration,
              'full_task_duration': duration >= full_duration,
              'passed': bool(duration >= full_duration and all(r['numerically_valid'] and r['completed'] for r in reports) and all(c['same_task_outcome'] and c['trajectory']['passed'] and all(v['within_tolerance'] for v in c['values']) for c in checks)),
              'task_success_all_resolutions': all(r['task_success'] for r in reports),
              'checks': checks, 'scope': '50Hz sampled 3D rope shape, cube trajectory, displacement, impulse and forward envelope; physical calibration remains independent'}
    (output / 'convergence.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps(result, indent=2))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--task', choices=['whip', 'retrieve', 'all'], default='all')
    parser.add_argument('--material', choices=['cotton', 'nylon', 'cloth', 'all'], default='all')
    parser.add_argument('--trials', type=int, default=20)
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--duration', type=float, default=8.)
    parser.add_argument('--segment-length', type=float, default=.04)
    parser.add_argument('--dt', type=float, default=.0002)
    parser.add_argument('--convergence', action='store_true')
    parser.add_argument('--output', type=Path, default=ROOT / 'build/validation')
    args = parser.parse_args()
    if not all(math.isfinite(x) for x in [args.duration, args.segment_length, args.dt]) or min(args.trials, args.workers, args.duration, args.segment_length, args.dt) <= 0:
        parser.error('counts, time and resolution must be positive')
    if args.convergence:
        if args.task == 'all' or args.material == 'all':
            parser.error('Select one task and material for convergence')
        result = convergence(args.task, args.material, args.duration, args.segment_length, args.dt, args.output)
        if not result['passed']:
            raise SystemExit(1)
    else:
        result = batch(['whip', 'retrieve'] if args.task == 'all' else [args.task],
              ['cotton', 'nylon', 'cloth'] if args.material == 'all' else [args.material],
              args.trials, args.workers, args.duration, args.segment_length, args.dt, args.output)
        if not all(r['numerically_valid'] and r['completed'] for r in result['trials']):
            raise SystemExit(1)


if __name__ == '__main__':
    main()
