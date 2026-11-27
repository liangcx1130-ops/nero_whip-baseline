#!/usr/bin/env python3
"""Bounded offline residual search around a frozen demonstration; no neural training."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path

import numpy as np

from demonstrations import load_demonstration, prepare_demonstration_scene
from run_task import run_scene
from tasks.common import smoothstep
from tasks.whip import search_score


def candidate(job):
    demo_path, directory, time_scale, shoulder_offset, *extra = job
    joint2_offset = extra[0] if extra else 0.
    run_settings = extra[1] if len(extra) > 1 else {}
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    try:
        obj, source, _ = load_demonstration(demo_path)
        times = np.asarray(obj['times_s'])
        positions = np.asarray(obj['positions_rad'])
        # Preserve the full recorded preparation. Add a smooth joint residual
        # during the later swing, holding it afterwards without an abrupt jump.
        weight = np.array([smoothstep((t / times[-1] - .61) / .15) for t in times])
        positions[:, 0] += shoulder_offset * weight
        positions[:, 1] += joint2_offset * weight
        obj.update(origin='bounded_demonstration_residual_search', positions_rad=positions.tolist(),
                   times_s=(times * time_scale).tolist(), source_scene=os.path.relpath(source, directory),
                   residual={'time_scale': time_scale, 'joint1_offset_rad': shoulder_offset,
                             'joint2_offset_rad': joint2_offset,
                             'run_settings': run_settings,
                             'parent_demo': str(Path(demo_path).resolve()),
                             'parent_sha256': hashlib.sha256(Path(demo_path).read_bytes()).hexdigest()})
        obj['validation'] = {'robot_path_checked': False, 'physics_replay_completed': False, 'trained': False}
        path = directory / 'demo.json'
        path.write_text(json.dumps(obj, indent=2, allow_nan=False) + '\n')
        scene = prepare_demonstration_scene(path, directory / 'model', directory / 'run.json')
        result = run_scene(scene, directory / 'run.json', record_frames=True, **run_settings)
        valid = result['numerically_valid'] and result['completed']
        return {'directory': str(directory), 'time_scale': time_scale, 'joint1_offset_rad': shoulder_offset,
                'joint2_offset_rad': joint2_offset,
                'valid': valid, 'task_success': result['task_success'], 'outcome': result['outcome'],
                'run_settings': run_settings,
                'score': search_score(result['metrics'], result['task_success']) if valid else 1000.,
                'metrics': result['metrics']}
    except (ValueError, RuntimeError, OSError) as exc:
        return {'directory': str(directory), 'time_scale': time_scale, 'joint1_offset_rad': shoulder_offset,
                'joint2_offset_rad': joint2_offset,
                'valid': False, 'task_success': False, 'outcome': str(exc), 'score': 2000.}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--demonstration', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--family', choices=['initial', 'alignment', 'lateral', 'speed_alignment', 'knock_off', 'first_pass'], default='initial')
    args = parser.parse_args()
    if args.workers < 1:
        parser.error('--workers must be positive')
    load_demonstration(args.demonstration)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    variations = {
        'initial': [('faster', .75, 0.), ('aim', 1., .35), ('faster_aim', .75, .35)],
        'alignment': [('yaw_050', .75, .5), ('fast_yaw_050', .72, .5), ('fast_yaw_055', .72, .55)],
        'lateral': [('joint2_m004', .72, .5, -.04), ('joint2_m008', .72, .5, -.08)],
        'speed_alignment': [('s105_joint2_m006', .72, .5, -.06),
                            ('s105_joint2_m005', .72, .5, -.05),
                            ('s105_joint2_m004', .72, .5, -.04)],
        'knock_off': [(f'j1_{a:.2f}_j2_{b:.2f}', .72, a, b)
                     for a in (.50, .52) for b in (-.10, -.08, -.06)],
        'first_pass': [(f'j1_{a:.2f}_j2_{b:.2f}', .72, a, b)
                       for a in (.45, .47, .49) for b in (-.10, -.08)],
    }[args.family]
    jobs = [(args.demonstration, args.output_dir / label, *parameters) for label, *parameters in variations]
    if args.family == 'speed_alignment':
        settings = {'speed_factor': 1.05, 'maximum_arm_speed': 6., 'minimum_displacement': .005, 'duration': 11.6}
        jobs = [(*job, settings) for job in jobs]
    elif args.family in ('knock_off', 'first_pass'):
        jobs = [(*job, {'duration': 11.6, 'whip_goal': 'knock_off'}) for job in jobs]
    results = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for future in as_completed([pool.submit(candidate, job) for job in jobs]):
            result = future.result()
            results.append(result)
            print(json.dumps({k: v for k, v in result.items() if k != 'metrics'}), flush=True)
    results.sort(key=lambda x: x['score'])
    report = {'scope': 'bounded residual candidates; no trained network or physical calibration', 'budget': len(jobs),
              'family': args.family,
              'demonstration': str(args.demonstration.resolve()), 'results': results,
              'any_success': any(r['task_success'] for r in results)}
    (args.output_dir / 'summary.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    if not report['any_success']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
