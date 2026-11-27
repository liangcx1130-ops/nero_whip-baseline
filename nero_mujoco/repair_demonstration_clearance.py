#!/usr/bin/env python3
"""Isolated preparation-clearance probes around a CSV-derived candidate."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
from pathlib import Path

import numpy as np

import optimize_nero_demonstration as optimizer
from optimize_nero_demonstration import SearchObserver as ClearanceObserver


def preparation_pulse(q, source_times, wrist, shoulder):
    if not np.isfinite([wrist, shoulder]).all() or not 0 <= wrist <= 1.1 or not -.3 <= shoulder <= 0:
        raise ValueError('Preparation correction exceeds bounds')
    corrected = q.copy()
    wrist_weight = optimizer.ease((source_times-3.5)/1.)*(1-optimizer.ease((source_times-5.8)/1.))
    shoulder_weight = optimizer.ease((source_times-1.)/1.)*(1-optimizer.ease((source_times-5.5)/1.3))
    corrected[:, 5] += wrist*wrist_weight
    corrected[:, 1] += shoulder*shoulder_weight
    return corrected


def evaluate_probe(job):
    theta, directory, wrist, shoulder, perturbation, seed = job
    original = optimizer.residual_reference
    original_observer = optimizer.SearchObserver

    def reference(raw, times, limits, parameters):
        q, motion_times, audit = original(raw, times, limits, parameters)
        q = preparation_pulse(q, times, wrist, shoulder)
        audit.update(preparation_clearance=dict(wrist_pulse_rad=wrist, shoulder_pulse_rad=shoulder,
            zero_before_source_s=1., zero_after_source_s=6.8,
            source_module_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),
            preparation_bitwise_equal=not bool(wrist or shoulder))
        return q, motion_times, audit

    optimizer.residual_reference = reference
    optimizer.SearchObserver = ClearanceObserver
    try:
        result = optimizer.evaluate((theta, directory, perturbation, seed))
    finally:
        optimizer.residual_reference = original
        optimizer.SearchObserver = original_observer
    result['preparation_clearance'] = dict(wrist_pulse_rad=wrist, shoulder_pulse_rad=shoulder)
    measurement = result.get('measurements', {})
    if measurement:
        result['clean'] = measurement['clean_before_first_hit']
        result['first_forward_hit'] = bool(result['valid'] and result['raw_first_forward_hit']
            and result['clean'] and result['joint_limits_within_001_rad'])
    optimizer.write_json(Path(directory)/'result.json', result)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--large-wrist', action='store_true', help='Probe wider wrist clearance within unchanged model limits')
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    theta = [.5, .08, 0., 0., 0., .15, 75.]
    settings = [(0., 0.), (.2, 0.), (.4, 0.), (.3, -.2)]
    if args.large_wrist:
        settings = [(.8, 0.), (1.1, 0.), (.8, -.2), (1.1, -.2)]
    jobs = [(theta, args.output_dir/f'probe_{i:02d}', w, s, 0., 20261103+i)
            for i,(w,s) in enumerate(settings)]
    results = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for future in as_completed([pool.submit(evaluate_probe, job) for job in jobs]):
            result = future.result(); results.append(result)
            print(result, flush=True)
            optimizer.write_json(args.output_dir/'summary.json', dict(results=results))
