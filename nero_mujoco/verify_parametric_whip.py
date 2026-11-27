#!/usr/bin/env python3
"""Bounded V1 verification: one identical repeat and six kinematic parameter checks."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from evaluate_parametric_whip import evaluate
from parametric_whip import DEFAULT_CONFIG, generate, load_config, write_json
from rope_model import RopePhysics


def verify(baseline_dir, output_dir, config_path=DEFAULT_CONFIG):
    baseline = Path(baseline_dir).resolve()
    output = Path(output_dir).resolve()
    original = json.loads((baseline/'result.json').read_text())
    if not original['v1_motion_validated']:
        raise ValueError('Baseline must pass V1 motion constraints')
    for filename, expected in original['source_sha256'].items():
        if hashlib.sha256(Path(filename).read_bytes()).hexdigest() != expected:
            raise ValueError(f'Baseline source changed; generate a fresh baseline: {filename}')
    output.mkdir(parents=True, exist_ok=False)
    config = load_config(config_path)
    theta = original['theta']
    calls = 0
    original_apply = RopePhysics.apply
    def counted(physics, data):
        nonlocal calls
        calls += 1
        return original_apply(physics, data)
    RopePhysics.apply = counted
    try:
        repeated = evaluate(theta, output/'repeat', config_path, plots=False)
    finally:
        RopePhysics.apply = original_apply
    if not repeated['v1_motion_validated']:
        raise ValueError(f'Repeat failed motion validation: {repeated}')
    a, b = [np.load(p/'run.npz', allow_pickle=False) for p in (baseline, output/'repeat')]
    qa, qb = [np.load(p/'trajectory/reference.npz', allow_pickle=False) for p in (baseline, output/'repeat')]
    qpos_diff = float(abs(a['qpos']-b['qpos']).max())
    qvel_diff = float(abs(a['qvel']-b['qvel']).max())
    native_steps = repeated['constraints']['native_steps']
    repeat_check = dict(initial_state_equal=original['initial_state_sha256'] == repeated['initial_state_sha256'],
        reference_q_bitwise_equal=bool(np.array_equal(qa['right_q'], qb['right_q'])),
        qpos_bitwise_equal=bool(np.array_equal(a['qpos'], b['qpos'])),
        qvel_bitwise_equal=bool(np.array_equal(a['qvel'], b['qvel'])),
        maximum_qpos_difference=qpos_diff, maximum_qvel_difference=qvel_diff,
        rope_physics_apply_calls=calls, native_steps=native_steps,
        accepted=bool(qpos_diff <= 1e-10 and qvel_diff <= 1e-10 and calls == native_steps and
                      original['initial_state_sha256'] == repeated['initial_state_sha256']))
    checks = []
    for name, step in [('A', .01), ('dy', .01), ('dz', .01), ('T_forward', .05), ('T_brake', .05), ('phi_wrist', .05)]:
        lower, upper = config['bounds'][name]
        delta = step if theta[name]+step <= upper else -step
        changed = dict(theta); changed[name] += delta
        scene = generate(changed, output/'parameters'/name, config)
        q = np.load(scene.parent/'reference.npz', allow_pickle=False)
        common_q = np.array([np.interp(qa['time_s'], q['time_s'], q['right_q'][:, i]) for i in range(7)]).T
        difference = float(abs(common_q-qa['right_q']).max())
        common_tcp = np.array([np.interp(qa['time_s'], q['time_s'], q['desired_tcp_m'][:, i]) for i in range(3)]).T
        boundary_difference = float(np.linalg.norm(common_tcp-qa['desired_tcp_m'], axis=1).max())
        checks.append(dict(parameter=name, delta=delta, reference_scene=str(scene),
            maximum_joint_difference_at_common_times_rad=difference,
            maximum_TCP_difference_at_common_times_m=boundary_difference,
            endpoint_TCP_delta_m=(q['desired_tcp_m'][-1]-qa['desired_tcp_m'][-1]).tolist(),
            total_duration_delta_s=float(q['time_s'][-1]-qa['time_s'][-1]),
            initial_qpos_bitwise_equal=bool(np.array_equal(q['initial_qpos'], qa['initial_qpos'])),
            changed=bool(difference > 1e-4 and boundary_difference > 1e-4)))
    summary = dict(repeat=repeat_check, parameter_checks=checks,
        all_checks_passed=bool(repeat_check['accepted'] and all(c['changed'] and c['initial_qpos_bitwise_equal'] for c in checks)),
        budget='One identical full simulation repeat; six deterministic single-parameter kinematic checks; no optimization or simulation search')
    write_json(output/'verification.json', summary)
    print(json.dumps(summary, indent=2))
    if not summary['all_checks_passed']:
        raise ValueError('V1 verification failed; inspect verification.json')
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline-dir', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--config', type=Path, default=DEFAULT_CONFIG)
    args = parser.parse_args()
    verify(args.baseline_dir, args.output_dir, args.config)
