#!/usr/bin/env python3
"""Bounded scripted-action search. No target binding, neural policy or parameter promotion."""
from __future__ import annotations
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path

from build_scene import build_scene
from control import ROOT
from run_task import run_scene
from tasks.whip import search_score


def candidate(job):
    task, material, config, folder, ds, dt = job
    folder = Path(folder); folder.mkdir(parents=True, exist_ok=True)
    try:
        scene = build_scene(task, material, output=folder / 'scene.xml', segment_length=ds, timestep=dt, scene_config=config)
        report = run_scene(scene, folder / 'run.json', record_frames=True)
        metric = report['metrics']
        score = 1000. if not report['numerically_valid'] or not report['completed'] else metric['minimum_rope_cube_center_distance_m']
        if task == 'whip' and report['numerically_valid'] and report['completed']:
            score = search_score(metric, report['task_success'])
        elif report['task_success']:
            score -= 10
        return {'candidate': str(folder), 'score': score, 'task_success': report['task_success'],
                'valid': report['numerically_valid'] and report['completed'], 'outcome': report['outcome'], 'metrics': metric}
    except Exception as exc:
        return {'candidate': str(folder), 'score': 2000., 'task_success': False, 'valid': False, 'outcome': str(exc)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--task', choices=['whip', 'retrieve'], required=True)
    parser.add_argument('--material', choices=['cotton', 'nylon', 'cloth'], default='nylon')
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--segment-length', type=float, default=.04)
    parser.add_argument('--dt', type=float, default=.0002)
    parser.add_argument('--clamped', action='store_true', help='Evaluate rigidly held endpoints instead of freely pivoting point grasps')
    parser.add_argument('--family', choices=['motion', 'reach'], default='motion', help='Reach family also explores rope length and lift clearance for retrieval')
    parser.add_argument('--output', type=Path, default=ROOT / 'build/search')
    args = parser.parse_args()
    if args.workers < 1:
        parser.error('workers must be positive')
    base = json.loads((ROOT / 'configs/scene.json').read_text())
    jobs = []
    if args.task == 'whip':
        variations = [(-.1, .3, .3), (-.15, .3, .3), (-.1, .35, .3), (-.15, .35, .3)]
    elif args.family == 'reach':
        variations = [(1.45, 0., .48), (1.5, 0., .48), (1.5, .05, .55), (1.55, .05, .55)]
    else:
        variations = [(.35, .2, .55), (.35, .2, .7), (.4, .2, .55), (.4, .2, .7)]
    for i, (first, second, duration) in enumerate(variations):
        config = json.loads(json.dumps(base))
        if args.clamped:
            config['grasp_constraint'] = 'clamped'
        if args.task == 'whip':
            config['whip']['prepare_displacement_m'] = [first, 0., .08]
            config['whip']['launch_duration_s'] = second
            config['whip']['strike_start_s'] = config['whip']['launch_start_s'] + second + .1
            config['whip']['strike_duration_s'] = duration
        elif args.family == 'reach':
            config['retrieve']['rope_length_m'] = first
            config['retrieve']['prepare_lift_m'] = second
            config['retrieve']['throw_duration_s'] = duration
        else:
            config['retrieve']['forward_displacement_m'] = first
            config['retrieve']['throw_inward_m'] = second
            config['retrieve']['throw_duration_s'] = duration
        if args.task == 'retrieve':
            shift = duration - base['retrieve']['throw_duration_s']
            for phase in ('capture', 'lower', 'pull'):
                key = f'{phase}_start_s'
                if key in config['retrieve']:
                    config['retrieve'][key] += shift
        jobs.append((args.task, args.material, config, str(args.output / f'{args.task}_{args.material}_{args.family}_{i}'), args.segment_length, args.dt))
    results = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for future in as_completed([pool.submit(candidate, job) for job in jobs]):
            result = future.result(); results.append(result)
            print(json.dumps({k:v for k,v in result.items() if k != 'metrics'}), flush=True)
    results.sort(key=lambda r: r['score'])
    args.output.mkdir(parents=True, exist_ok=True)
    report = {'task': args.task, 'material': args.material, 'family': args.family, 'budget': len(jobs), 'results': results,
              'best_candidate': results[0]['candidate'], 'any_success': any(r['task_success'] for r in results),
              'scope': 'bounded coarse scripted search; refinement and repeatability validation required'}
    (args.output / f'{args.task}_{args.material}_search.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    if not report['any_success']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
