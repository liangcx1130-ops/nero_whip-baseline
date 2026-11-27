"""Repeat the selected candidate and check sensitivity to a halved timestep."""
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from build.stacked_impulse_01.search import OUT, DEFAULT, ImpactAudit, build_candidate, score_report
from run_task import run_scene


def run_check(job):
    name, parameters, duration, record, timestep = job
    folder = OUT/name
    folder.mkdir(exist_ok=False)
    scene = build_candidate(parameters, folder)
    if timestep:
        tree = ET.parse(scene)
        tree.getroot().find('option').set('timestep', str(timestep))
        tree.write(scene, encoding='unicode')
        manifest = json.loads(scene.with_suffix('.json').read_text())
        manifest['xml_sha256'] = hashlib.sha256(scene.read_bytes()).hexdigest()
        manifest['numerical_timestep_check_s'] = timestep
        scene.with_suffix('.json').write_text(json.dumps(manifest, indent=2)+'\n')
    report = run_scene(scene, folder/'run.json', duration=duration, headless=True,
                       record_frames=record, seed=20261109, observer_factory=ImpactAudit)
    windows = report['short_impact_audit']['windows_s']
    balance_error = max(float(np.linalg.norm(w['momentum_balance_error_ns'])) for w in windows.values())
    assert balance_error < 1e-6, balance_error
    assert all(w['elapsed_s'] >= float(span)-1e-6 for span,w in windows.items())
    result = dict(name=name, parameters=parameters, **score_report(report),
        valid=report['numerically_valid'], completed=report['completed'],
        ejected=report['stacked_target_ejected_success'],
        momentum_balance_max_error_ns=balance_error, report=str(folder/'run.json'))
    folder.joinpath('result.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result),flush=True)
    return result


def main():
    summary = json.loads(OUT.joinpath('cem_summary.json').read_text())
    best = summary['best']
    assert best['feasible']
    jobs = [('selected', best['parameters'], None, True, None),
            ('half_step', best['parameters'], 6.35, False, .0001),
            ('control_forces', DEFAULT, 6., False, None)]
    results = []
    with ProcessPoolExecutor(max_workers=3) as pool:
        for future in as_completed([pool.submit(run_check, job) for job in jobs]):
            results.append(future.result())
    selected = next(row for row in results if row['name']=='selected')
    assert selected['valid'] and selected['completed']
    assert selected['feasible'], 'Full-episode collision check rejected the short-horizon winner'
    control = next(row for row in results if row['name']=='control_forces')
    coarse_control = next(row for row in summary['results'] if row['name']=='control')
    assert abs(control['early_displacement_m']-coarse_control['early_displacement_m']) < 1e-10
    assert abs(selected['early_displacement_m']-best['early_displacement_m']) < 1e-10
    config = json.loads(OUT.joinpath('config.json').read_text())
    preserved = {p:hashlib.sha256(Path(p).read_bytes()).hexdigest()==h for p,h in config['protected_sha256'].items()}
    assert all(preserved.values())
    OUT.joinpath('verification.json').write_text(json.dumps(dict(selected_search=best,
        checks=results, source_preserved=preserved, search_trials=len(summary['results']),
        full_episode_verified=True, force_impulse_balance_verified=True),indent=2)+'\n')


if __name__ == '__main__':
    assert mujoco.__version__ == '4.0.0'
    main()
