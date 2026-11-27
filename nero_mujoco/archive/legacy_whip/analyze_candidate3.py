"""Summarize isolated candidate-3 native-step diagnostics without re-simulation."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np

from archive.legacy_whip.diagnose_candidate3 import CANDIDATE
from archive.legacy_whip.search_target_layout import write_json


def analyze(output):
    output = Path(output)
    evidence = {}
    impacts = {}
    for label in ('full_collision', 'no_rope_pedestal_DIAGNOSTIC'):
        base = output / label / 'run.json'
        report = json.loads(base.read_text())
        impact = json.loads(base.with_suffix('.impact.json').read_text())
        impacts[label] = impact
        states = np.load(base.with_suffix('.arm_native.npz'))
        model = mujoco.MjModel.from_xml_path(str(base.with_suffix('.scene.xml').resolve()))
        q, t = states['actual_q'], states['time_s']
        j = model.joint('right_joint4').id
        lower, upper = model.jnt_range[j]
        violation = np.maximum(lower - q[:, 3], q[:, 3] - upper)
        active = (violation > 1e-9) & (t <= 6.35)
        starts = np.flatnonzero(active & ~np.r_[False, active[:-1]])
        ends = np.flatnonzero(active & ~np.r_[active[1:], False])
        episodes = [dict(start_s=float(t[a]), end_s=float(t[b]),
                         maximum_violation_rad=float(violation[a:b+1].max()),
                         minimum_target_rad=float(states['target_q'][a:b+1, 3].min()))
                    for a, b in zip(starts, ends)]
        contacts = report['target_search_safety']['forbidden_contact_episodes']
        arms = [e for e in contacts if e['category'] == 'robot_arm']
        phase_summary = {}
        for name, a, b in [('preparation', 0., 4.146), ('backswing', 4.146, 4.802),
                            ('forward', 4.802, 5.808), ('braking', 5.808, 6.470)]:
            selected = [e for e in arms if e['start_s'] < b and e['last_time_s'] >= a]
            phase_summary[name] = dict(episodes_intersecting=len(selected),
                peak_normal_force_n=max((e['maximum_normal_force_n'] for e in selected), default=0.),
                bodies=sorted({e['environment_body'] for e in selected}))
        pedestal = [e for e in impact['contact_material_points']
                    if e['environment'] == 'target_pedestal' and e['normal_force_n'] >= .001]
        evidence[label] = dict(first_forward_contact=report['metrics']['first_forward_contact'],
            raw_first_forward_hit=report['metrics']['first_forward_hit'],
            normal_impulse_ns=report['metrics']['first_forward_distal_normal_impulse_ns'],
            completed=report['completed'], numerically_valid=report['numerically_valid'],
            first_pedestal_material_point=pedestal[0] if pedestal else None,
            first_arm_contact=arms[0] if arms else None, arm_by_measured_C_phase=phase_summary,
            joint4_episodes=episodes, worst_joint4=dict(time_s=float(t[np.argmax(violation)]),
                actual_rad=float(q[np.argmax(violation), 3]), violation_rad=float(violation.max())),
            wall_time_s=report['wall_time_s'])
    a, b = [impacts[k]['native_states'] for k in impacts]
    divergence = next((x['time_s'] for x, y in zip(a, b)
                       if x['post_qpos'] != y['post_qpos'] or x['post_qvel'] != y['post_qvel']), None)
    original = np.load(CANDIDATE.parent / 'run.npz')
    repeated = np.load(output / 'full_collision/run.npz')
    ablations = np.load(output / 'no_rope_pedestal_DIAGNOSTIC/run.npz')
    saved_prefix = original['times_s'] < 5.9154
    comparisons = dict(
        original_candidate_repeat_qpos_bitwise_equal=bool(np.array_equal(original['qpos'], repeated['qpos'])),
        original_candidate_repeat_qvel_bitwise_equal=bool(np.array_equal(original['qvel'], repeated['qvel'])),
        ablation_saved_prefix_qpos_equal=bool(np.array_equal(original['qpos'][saved_prefix], ablations['qpos'][saved_prefix])),
        ablation_saved_prefix_qvel_equal=bool(np.array_equal(original['qvel'][saved_prefix], ablations['qvel'][saved_prefix])),
        first_native_window_post_state_divergence_s=divergence,
        phase_boundary_note='C measured TCP boundaries; phase intersections are not disjoint episode counts')
    # Material-point and segment-center velocities are separate observables.
    witnesses = []
    for t in (5.9152, 5.9154, 5.9168, 5.9170, 5.9190):
        rows = []
        for label, impact in impacts.items():
            state = min(impact['native_states'], key=lambda s: abs(s['time_s'] - t))
            rows.append(dict(label=label, time_s=state['time_s'],
                             segments={str(i): state['segments'][i] for i in (30, 33, 42)}))
        witnesses.append(rows)
    result = dict(runs=evidence, comparisons=comparisons, center_velocity_witnesses=witnesses,
                  interpretation='Ablation isolates rope/pedestal effects from t=0; raw hits remain diagnostic and unsafe.')
    write_json(output / 'analysis.json', result)
    print(json.dumps(dict(comparisons=comparisons,
        runs={k: {f: v[f] for f in ('raw_first_forward_hit', 'normal_impulse_ns', 'worst_joint4', 'joint4_episodes')}
              for k, v in evidence.items()}), indent=2))
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    analyze(parser.parse_args().directory)
