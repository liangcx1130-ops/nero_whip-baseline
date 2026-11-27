#!/usr/bin/env python3
"""Run a protected small-angle scan and report geometry separately from acceptance."""
from __future__ import annotations
import argparse
from concurrent.futures import ProcessPoolExecutor,as_completed
import hashlib
import json
from pathlib import Path

from control import ROOT

from archive.legacy_whip.aim_whip import AimRecorder,generate
from run_task import run_scene
from archive.legacy_whip.analyze_aim_whip import summarize


def trial(job):
    source,directory,degrees,family,rise,fall=job
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    try:
        scene=generate(source,directory/'candidate',degrees,family,tuple(rise),tuple(fall))
        result=run_scene(scene,directory/'run.json',duration=9.,record_frames=True,whip_goal='forward_hit',observer_factory=AimRecorder)
        result['aim_source_sha256']=hashlib.sha256(Path(__file__).with_name('aim_whip.py').read_bytes()).hexdigest()
        (directory/'run.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
        return dict(report=str((directory/'run.json').resolve()),completed=result['completed'],numerically_valid=result['numerically_valid'])
    except (ValueError,RuntimeError) as exc:
        result=dict(directory=str(directory),completed=False,numerically_valid=False,error=str(exc))
        (directory/'preflight_failure.json').write_text(json.dumps(result,indent=2)+'\n')
        return result


def run(config_path,output,workers=2):
    config=json.loads(Path(config_path).read_text());source=ROOT/config['source_scene'];output=Path(output)
    if config.get('schema_version')!=1:raise ValueError('Unsupported experiment config')
    for path,key in [(source,'source_scene_sha256'),(source.with_suffix('.json'),'source_manifest_sha256')]:
        if hashlib.sha256(path.read_bytes()).hexdigest()!=config[key]:raise ValueError(f'C source changed: {path}')
    if not 1<=workers<=4:raise ValueError('Use 1..4 workers')
    jobs=[(source,output/'baseline',0.,'tcp_fixed',config['rise_s'],config['fall_s'])]
    jobs += [(source,output/f"{c['family']}_{c['degrees']}",c['degrees'],c['family'],config['rise_s'],config['fall_s']) for c in config['candidates']]
    outcomes=[]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for future in as_completed([pool.submit(trial,job) for job in jobs]):
            result=future.result();outcomes.append(result);print(json.dumps(result),flush=True)
    baseline=output/'baseline/run.json'
    summaries=[summarize(r['report'],baseline) for r in outcomes if 'report' in r]
    for item in summaries:
        path=Path(item['report']);raw=json.loads(path.read_text())
        raw['underlying_native_task_success']=raw['task_success']
        raw['orientation_trial_no_anomaly']=item['forward_phase_no_anomaly']
        raw['qualified_first_forward_hit']=item['qualified_first_forward_hit']
        raw['whole_motion_accepted']=bool(item['qualified_first_forward_hit'] and item['whole_motion_no_anomaly'])
        raw['task_success']=item['qualified_first_forward_hit']
        path.write_text(json.dumps(raw,indent=2,allow_nan=False)+'\n')
    report=dict(config=str(Path(config_path).resolve()),config_sha256=hashlib.sha256(Path(config_path).read_bytes()).hexdigest(),
                outcomes=outcomes,summaries=summaries,trained=False,
                any_qualified_first_forward_hit=any(s['qualified_first_forward_hit'] for s in summaries),
                whole_motion_accepted=any(s['qualified_first_forward_hit'] and s['whole_motion_no_anomaly'] for s in summaries))
    (output/'scan_summary.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--config',type=Path,required=True)
    parser.add_argument('--output-dir',type=Path,required=True);parser.add_argument('--workers',type=int,default=2)
    args=parser.parse_args();run(args.config,args.output_dir,args.workers)
