"""Run a preserved-gesture baseline and two height corrections against layer three."""
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
from run_task import run_scene
from stacked_whip import build_stacked_scene, DEFAULT_SOURCE
from tasks.stacked_whip import StackHitMonitor

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]


def run(lift):
    folder = OUT/f'lift_{int(lift):02d}'
    folder.mkdir(exist_ok=False)
    scene,manifest = build_stacked_scene(DEFAULT_SOURCE,folder/'candidate.json',3,lift)
    print('Preflight',lift,flush=True)
    report = run_scene(scene,folder/'run.json',headless=True,record_frames=True,
                       seed=20261109,observer_factory=StackHitMonitor)
    row = dict(directory=str(folder),lift_deg=lift,valid=report['numerically_valid'],
        completed=report['completed'],hit=report['stacked_target_hit_success'],
        outcome=report['outcome'],audit=report['stack_hit_audit'])
    (folder/'result.json').write_text(json.dumps(row,indent=2)+'\n')
    print('Finished',lift,row['valid'],row['completed'],row['hit'],row['outcome'],flush=True)
    return row


def main():
    protected = [DEFAULT_SOURCE,DEFAULT_SOURCE.with_suffix('.json'),
        ROOT/'build/cube_5cm_current_pose_01/run.json',ROOT/'build/cube_5cm_current_pose_01/run.npz',
        ROOT/'AGENTS.md',ROOT/'data/demonstrations/nero_right_rope.csv']
    hashes = {str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in protected}
    (OUT/'config.json').write_text(json.dumps(dict(lift_degrees=[0.,6.,10.],target_index=3,
        protected_sha256=hashes),indent=2)+'\n')
    rows = []
    with ProcessPoolExecutor(max_workers=3) as pool:
        for future in as_completed([pool.submit(run,lift) for lift in (0.,6.,10.)]):
            rows.append(future.result())
            (OUT/'summary.json').write_text(json.dumps(dict(status='running',results=rows),indent=2)+'\n')
    checks = {p:hashlib.sha256(Path(p).read_bytes()).hexdigest()==h for p,h in hashes.items()}
    assert all(checks.values())
    (OUT/'summary.json').write_text(json.dumps(dict(status='complete',results=rows,source_preserved=checks),indent=2)+'\n')

if __name__ == '__main__':
    main()
