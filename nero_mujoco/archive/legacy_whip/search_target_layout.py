#!/usr/bin/env python3
"""Bounded target-only search on the frozen C whip; never changes robot motion."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from control import ROOT
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from build_scene import read_scene_manifest, snapshot_scene
from run_task import run_scene
from target_search_observer import TargetSearchRecorder


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')


def relocate(source, output, center):
    """Translate the free block and fixed pedestal together, preserving support."""
    center = np.asarray(center, dtype=float)
    if center.shape != (3,) or not np.isfinite(center).all():
        raise ValueError('Target center must be a finite 3-vector')
    original = read_scene_manifest(source)
    old = np.array(original['scene']['cube_position_m'])
    if abs(center[2]-old[2]) > 1e-12:
        raise ValueError('Keep pedestal on the original tabletop; vertical translation is unsupported')
    target = Path(output).resolve().with_suffix('.scene.xml')
    if target.exists() or target.with_suffix('.json').exists() or target == Path(source).resolve():
        raise ValueError('Use a new independent scene path')
    scene, manifest = snapshot_scene(source, output)
    model = mujoco.MjModel.from_xml_path(str(scene))
    tree = ET.parse(scene)
    body = tree.getroot().find(".//body[@name='cube']")
    pedestal = tree.getroot().find(".//geom[@name='target_pedestal']")
    if body is None or pedestal is None:
        raise ValueError('Frozen block and pedestal required')
    delta = center-old
    body.set('pos', ' '.join(map(str, center)))
    pedestal.set('pos', ' '.join(map(str, np.fromstring(pedestal.get('pos'),sep=' ')+delta)))
    adr = model.jnt_qposadr[model.joint('cube_free').id]
    for key in tree.getroot().findall('keyframe/key'):
        q = np.fromstring(key.get('qpos'), sep=' ')
        q[adr:adr+3] += delta
        key.set('qpos', ' '.join(map(str,q)))
    tree.write(scene, encoding='utf-8', xml_declaration=True)
    manifest['xml_sha256'] = digest(scene)
    manifest['scene']['cube_position_m'] = center.tolist()
    manifest['target_layout_experiment'] = dict(parent_scene=str(Path(source).resolve()),
        parent_xml_sha256=digest(source), parent_manifest_sha256=digest(Path(source).with_suffix('.json')),
        translation_m=delta.tolist(), motion_unchanged=True, physics_unchanged=True,
        target_center_world_m=center.tolist(), pedestal_translation_m=delta.tolist())
    write_json(scene.with_suffix('.json'), manifest)
    return scene


def propose(states, manifest, model, config):
    """Seed cube interiors from measured distal material points, rank and diversify."""
    times, positions, velocities = (states[k] for k in ['time_s','positions_m','velocities_m_s'])
    old = np.array(manifest['scene']['cube_position_m'])
    half = manifest['scene']['cube_size_m']/2
    table = model.geom('table').id
    pedestal = model.geom('target_pedestal').id
    table_half = model.geom_size[table,:2]
    margin = model.geom_size[pedestal,:2]+config['table_edge_margin_m']
    bounds = np.array([model.geom_pos[table,:2]-table_half+margin,
                       model.geom_pos[table,:2]+table_half-margin])
    seeds = []
    for i, t in enumerate(times):
        for j, segment in enumerate(states['segment_indices']):
            for k in range(3):
                p, v = positions[i,j,k], velocities[i,j,k]
                speed = float(np.linalg.norm(v)); horizontal = float(np.linalg.norm(v[:2]))
                if speed < config['minimum_speed_m_s'] or v[0] < config['minimum_forward_speed_m_s']:
                    continue
                if horizontal/speed < config['minimum_horizontal_fraction'] or abs(p[2]-old[2]) > half-.004:
                    continue
                # Place the measured point inside the cube footprint, slightly
                # downstream. Actual onset/impulse comes only from a fresh solve.
                xy = p[:2]+config['downstream_offset_m']*v[:2]/horizontal
                if np.any(xy < bounds[0]) or np.any(xy > bounds[1]):
                    continue
                normal_speed = float(max(abs(v[0]), abs(v[1])))
                seeds.append(dict(center_world_m=[*map(float,xy),float(old[2])],
                    seed_time_s=float(t), seed_segment=int(segment), seed_point=k,
                    seed_position_m=p.tolist(), seed_velocity_m_s=v.tolist(),
                    seed_speed_m_s=speed, score=normal_speed*horizontal/speed))
    seeds.sort(key=lambda s:-s['score'])
    selected = []
    for seed in seeds:
        if all(np.linalg.norm(np.array(seed['center_world_m'])-s['center_world_m']) >=
               config['candidate_spacing_m'] for s in selected):
            selected.append(seed)
            if len(selected) >= config['maximum_candidates']:
                break
    return selected, dict(raw_seed_count=len(seeds), supported_center_xy_bounds_m=bounds.tolist(),
        position_policy='XY translations only; whole pedestal inside table with fixed edge margin; unchanged Z, sizes and material',
        ranking='Estimated incoming face-normal speed times horizontal velocity fraction; spatial diversity; complete physics decides')


def evaluate(report):
    m, safety = report['metrics'], report['target_search_safety']
    contact = m['first_forward_contact']
    reasons = []
    if not report['completed'] or not report['numerically_valid']:
        reasons.append('incomplete_or_invalid_simulation')
    if not m['first_forward_hit']:
        reasons.append('no_effective_first_forward_distal_contact')
    if safety['maximum_joint_limit_violation_rad'] > 1e-9:
        reasons.append('actual_joint_limit_excursion')
    if safety['forbidden_contact_episodes']:
        reasons.append('forbidden_rope_environment_contact')
    if safety['abnormal_nonrope_contacts'] or m['robot_cube_contacts']:
        reasons.append('robot_environment_contact')
    if not report['first_forward_hit_success'] and m['first_forward_hit']:
        reasons.append('existing_task_validity_gate_failed')
    # A setup/preparation collision with the block cannot manufacture a first hit.
    window_start = m['first_forward_window_s'][0]
    if any(e['time_s'] < window_start for e in m['contact_events']):
        reasons.append('block_contact_before_first_forward_window')
    return dict(feasible=not reasons, rejection_reasons=reasons,
        raw_first_forward_hit=bool(m['first_forward_hit']),
        first_forward_contact=contact,
        pre_contact_speed_m_s=float(np.linalg.norm(contact['pre_contact_velocity_world_m_s'])) if contact else None,
        first_forward_distal_normal_impulse_ns=m['first_forward_distal_normal_impulse_ns'],
        all_first_forward_normal_impulse_ns=m['first_forward_normal_impulse_ns'],
        completed=report['completed'], numerically_valid=report['numerically_valid'],
        maximum_joint_limit_violation_rad=safety['maximum_joint_limit_violation_rad'],
        first_joint_limit_violation=safety['first_joint_limit_violation'],
        forbidden_contact_episode_count=len(safety['forbidden_contact_episodes']),
        report=report['report_path'])


def run(config_path, output):
    config_path, output = Path(config_path), Path(output)
    config = json.loads(config_path.read_text())
    if config.get('schema_version') != 1 or not 1 <= config['search']['maximum_candidates'] <= 24:
        raise ValueError('Unsupported config or candidate budget (1..24)')
    if output.exists():
        raise ValueError('Output exists; choose a new directory to preserve experiments')
    source = ROOT/config['source_scene']
    if digest(source) != config['source_scene_sha256'] or digest(source.with_suffix('.json')) != config['source_manifest_sha256']:
        raise ValueError('Frozen C scene or motion manifest changed')
    manifest = read_scene_manifest(source)
    if manifest.get('diagnostic_only'):
        raise ValueError('Collision-disabled diagnostic source is ineligible')
    if config['duration_s'] < manifest['scene']['whip']['first_forward_window_s'][1]:
        raise ValueError('Duration must cover complete first forward window')
    output.mkdir(parents=True)
    write_json(output/'experiment.json', config)
    baseline = run_scene(source, output/'baseline/run.json', duration=config['duration_s'],
        headless=True, record_frames=True, whip_goal='forward_hit', observer_factory=TargetSearchRecorder)
    states = np.load(output/'baseline/run.distal.npz', allow_pickle=False)
    model = mujoco.MjModel.from_xml_path(str(source.resolve()))
    candidates, policy = propose(states, manifest, model, config['search'])
    write_json(output/'proposals.json', dict(candidates=candidates, policy=policy))
    results = []
    for i, seed in enumerate(candidates):
        directory = output/f'candidate_{i:02d}'
        scene = relocate(source, directory/'target', seed['center_world_m'])
        report = run_scene(scene, directory/'run.json', duration=config['duration_s'],
            headless=True, record_frames=True, whip_goal='forward_hit', observer_factory=TargetSearchRecorder)
        result = dict(candidate_index=i, **seed, **evaluate(report))
        results.append(result)
        write_json(directory/'result.json', result)
        write_json(output/'results.json', results)
        print(json.dumps({k:result[k] for k in ['candidate_index','center_world_m','raw_first_forward_hit',
            'feasible','rejection_reasons','first_forward_distal_normal_impulse_ns']}), flush=True)
    feasible = [r for r in results if r['feasible']]
    best = max(feasible,key=lambda r:r['first_forward_distal_normal_impulse_ns'],default=None)
    diagnostic_best = max(results,key=lambda r:r['first_forward_distal_normal_impulse_ns'],default=None)
    # Repeat the best feasible candidate with identical initial conditions. A failed
    # repeat vetoes baseline status; no trajectory or physics adjustments follow.
    repeated = None
    if best is not None:
        repeated_report = run_scene(Path(best['report']).with_suffix('.scene.xml'), output/'repeat/run.json',
            duration=config['duration_s'],headless=True,record_frames=True,whip_goal='forward_hit',
            observer_factory=TargetSearchRecorder)
        repeated = evaluate(repeated_report)
        a,b = [np.load(p,allow_pickle=False) for p in [Path(best['report']).with_suffix('.npz'),output/'repeat/run.npz']]
        repeated['qpos_bitwise_equal'] = bool(np.array_equal(a['qpos'],b['qpos']))
    preserved = digest(source)==config['source_scene_sha256'] and digest(source.with_suffix('.json'))==config['source_manifest_sha256']
    summary = dict(source_scene=str(source),source_preserved=preserved,
        source_xml_sha256=digest(source),source_manifest_sha256=digest(source.with_suffix('.json')),
        source_code_sha256={p:digest(ROOT/p) for p in ['archive/legacy_whip/search_target_layout.py','target_search_observer.py','run_task.py','environment_diagnostics.py']},
        baseline=evaluate(baseline),search_policy=policy,maximum_candidates=config['search']['maximum_candidates'],
        tested_candidates=len(results),candidates=results,best_feasible=best,repeat=repeated,
        success_baseline=bool(best and repeated['feasible'] and repeated['qpos_bitwise_equal']),
        best_rejected_diagnostic=diagnostic_best if best is None else None,
        stop_reason='bounded_measured_workspace_budget_exhausted' if not best else 'bounded_search_completed_and_best_repeated',
        interpretation='Raw contact is not acceptance. Existing C limit/arm interference is a veto; no robot motion/physics changes permitted. No inference of impossibility outside this bounded search.')
    write_json(output/'summary.json', summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--experiment-config',type=Path,default=ROOT/'archive/legacy_whip/configs/whip_target_layout.json')
    parser.add_argument('--output-dir',type=Path,required=True)
    args = parser.parse_args()
    summary = run(args.experiment_config,args.output_dir)
    print(json.dumps(dict(success_baseline=summary['success_baseline'],
        tested_candidates=summary['tested_candidates'], summary=str(args.output_dir/'summary.json')),indent=2))


if __name__ == '__main__':
    main()
