#!/usr/bin/env python3
"""Bounded repair and backswing-direction experiments around reviewed motions."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path

import numpy as np

import cem_demonstration as cem
import two_stage_whip as two
from optimize_nero_demonstration import write_json


NAMES = two.NAMES+('preparation_roll_rad','backswing_j2_deg','backswing_j3_deg',
                   'backswing_start_source_s','backswing_hold_source_s')
BOUNDS = np.vstack((two.BOUNDS,[[-.4,.1],[-8.,8.],[-8.,8.],[4.8,5.8],[.2,.7]]))
ROOT = cem.ROOT
VIEWED = ROOT/'build/two_stage_whip/cem_01/g00_00/result.json'
REPAIR = ROOT/'build/two_stage_whip/cem_01/g01_03/result.json'
FAMILY = 'reviewed-motion-backswing-and-repair-v1'
ACTIVE = np.array([0,1,2,4,6,8,9,10])
STD = np.array([.006,1.5,1.5,0.,.08,0.,.15,0.,2.,2.,.1,0.])


def seed(path):
    return np.r_[json.loads(Path(path).read_text())['two_stage_parameters'],-.2,0.,0.,5.2,.4]


def parameters(values):
    values = np.asarray(values,dtype=float)
    if (values.shape!=(12,) or not np.all(np.isfinite(values))
            or np.any(values<BOUNDS[:,0]) or np.any(values>BOUNDS[:,1])):
        raise ValueError('Need twelve bounded continuation parameters')
    base,forward = two.parameters(values[:7])
    base[3] = float(values[7])
    back = dict(joint_offsets_deg=[0.,float(values[8]),float(values[9]),0.,0.,0.,0.],
        start_s=float(values[10]),rise_s=.7,hold_s=float(values[11]),fall_s=.8)
    cem.validate_backswing_correction(back)
    return base,forward,back


def evaluate(job):
    values,directory,seed_value = job
    base,forward,back = parameters(values)
    result = cem.evaluate((base,directory,45.,40.,0.,seed_value,4.5,1.5,'x',forward,back))
    result['continuation_parameters'] = list(map(float,values))
    result['trajectory_family'] = FAMILY
    write_json(Path(directory)/'result.json',result)
    return result


def screen_samples():
    a,b = seed(VIEWED),seed(REPAIR)
    samples = [a,b]
    for lift in (.14,.15,.16):
        p=b.copy();p[0]=lift;samples.append(p)
    for roll in (-.3,-.1):
        p=b.copy();p[0]=.16;p[7]=roll;samples.append(p)
    for j2 in (-6.,-3.,3.,6.):
        p=a.copy();p[8]=j2;samples.append(p)
    for j3 in (-4.,4.):
        p=a.copy();p[9]=j3;samples.append(p)
    for j2 in (-3.,3.):
        p=a.copy();p[8]=j2;p[10]=5.6;samples.append(p)
    for j2 in (-3.,3.):
        p=a.copy();p[8:10]=[j2,4.];samples.append(p)
    p=a.copy();p[8]=3.;p[10]=4.8;samples.append(p)
    return samples


def beam_order(results, beam):
    if beam in ('clearance','target'):
        return two.beam_order(results,target=beam=='target')
    if beam!='repair':
        raise ValueError('Unknown proposal beam')
    valid = [r for r in results if r['valid'] and r.get('hard_constraints_passed',False)]
    mild = [r for r in valid if r['impulses_ns'].get('rope_robot',0.)<=.01]
    return sorted(mild or valid,key=lambda r:(not r['feasible'],
        r['impulses_ns'].get('rope_table_edge',0.)>0.,r['impulses_ns'].get('rope_table_edge',0.),
        r['impulses_ns'].get('rope_robot',0.),r['violation'],r['outgoing_gap_m'],r['directory']))


def profile_order(results,beam,mean):
    inactive=np.setdiff1d(np.arange(12),ACTIVE)
    matching=[r for r in results if np.array_equal(
        np.asarray(r['continuation_parameters'])[inactive],mean[inactive])]
    return beam_order(matching,beam)


def run(output,workers=12,rounds=2,population=12,seed_value=20261106,screen_source=None):
    if workers<1 or rounds<0 or population<6:
        raise ValueError('Need workers>=1, rounds>=0, population>=6')
    files = ['continue_whip.py','cem_demonstration.py','two_stage_whip.py','clearance_first_whip.py',
             'rear_clearance.py','optimize_nero_demonstration.py','demonstration_rope_layout.py']
    protected = [cem.CSV,cem.SOURCE,cem.SOURCE.with_suffix('.json'),cem.BASE/'reference.npz',cem.BASE/'run.json',
                 VIEWED,REPAIR,VIEWED.parent/'reference.npz',REPAIR.parent/'reference.npz']
    hashes = {str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in protected}
    reused = []
    if screen_source is not None:
        prior_dir = Path(screen_source).resolve()
        config=json.loads((prior_dir/'config.json').read_text());prior=json.loads((prior_dir/'summary.json').read_text())
        if (prior['status']!='complete' or not all(prior['source_preserved'].values())
                or config['protected_sha256']!=hashes or config['family']!=FAMILY
                or any((prior_dir/name).read_bytes()!=(ROOT/name).read_bytes() for name in files if name!='continue_whip.py')
                or two.trajectory_signature((prior_dir/'continue_whip.py').read_text())
                    !=two.trajectory_signature(Path(__file__).read_text())):
            raise ValueError('Incomplete or incompatible continuation screen')
        reused=prior['results']
    output=Path(output).resolve();output.mkdir(parents=True,exist_ok=False)
    for name in files:(output/name).write_bytes((ROOT/name).read_bytes())
    write_json(output/'config.json',dict(family=FAMILY,names=NAMES,bounds=BOUNDS.tolist(),
        seed=seed_value,workers=workers,rounds=rounds,population=population,protected_sha256=hashes,
        screen_source=str(screen_source) if screen_source is not None else None,
        active_names=[NAMES[i] for i in ACTIVE],motion_speed=cem.SPEED,
        score_version=cem.EVALUATOR_VERSION,repair_beam_is_not_promotion=True))
    results=list(reused);history=[];rng=np.random.default_rng(seed_value)
    beams=('clearance','target','repair')

    def save(status):
        write_json(output/'summary.json',dict(status=status,results=results,history=history,
            best=min(results,key=cem.rank_result) if results else None,
            beams={b:beam_order(results,b)[:3] for b in beams}))

    def batch(pool,samples,label):
        futures=[pool.submit(evaluate,(p,output/f'{label}_{i:02d}',seed_value)) for i,p in enumerate(samples)]
        current=[]
        for f in as_completed(futures):
            r=f.result();current.append(r);results.append(r);results.sort(key=lambda x:x['directory']);save(label)
            print(json.dumps(dict(trial=Path(r['directory']).name,valid=r['valid'],feasible=r['feasible'],
                hit=r.get('first_forward_hit',False),gap=r.get('outgoing_gap_m'),
                impulses=r.get('impulses_ns',{}),outcome=r['outcome'])),flush=True)
        return current

    with ProcessPoolExecutor(max_workers=workers) as pool:
        if not reused:batch(pool,screen_samples(),'screen')
        viable=beam_order(results,'repair')
        if not viable:rounds=0
        means={b:np.array((beam_order(results,b) or viable)[0]['continuation_parameters']) for b in beams} if viable else {}
        stds={b:STD.copy() for b in beams}
        for generation in range(rounds):
            if any(r['promoted'] for r in results):break
            samples=[]
            for index,b in enumerate(beams):
                n=population//3+(index<population%3)
                proposed=np.clip(rng.normal(means[b],stds[b],(n,12)),BOUNDS[:,0],BOUNDS[:,1])
                proposed[0]=profile_order(results,b,means[b])[0]['continuation_parameters']
                inactive=np.setdiff1d(np.arange(12),ACTIVE)
                proposed[:,inactive]=means[b][inactive]
                samples.extend(proposed)
            current=batch(pool,samples,f'g{generation:02d}')
            for b in beams:
                selected=profile_order(current,b,means[b])
                if selected:
                    elites=np.array([r['continuation_parameters'] for r in selected[:3]])
                    means[b][ACTIVE]=.35*means[b][ACTIVE]+.65*elites[:,ACTIVE].mean(axis=0)
                    stds[b][ACTIVE]=np.maximum(.03*np.ptp(BOUNDS[ACTIVE],axis=1),
                        np.sqrt(.35*stds[b][ACTIVE]**2+.65*elites[:,ACTIVE].var(axis=0)))
                else:
                    stds[b][ACTIVE]=np.minimum(1.3*stds[b][ACTIVE],.4*np.ptp(BOUNDS[ACTIVE],axis=1))
            history.append(dict(generation=generation,means={b:means[b].tolist() for b in beams},
                stds={b:stds[b].tolist() for b in beams},valid=sum(r['valid'] for r in current),
                feasible=sum(r['feasible'] for r in current)));save(f'g{generation:02d}_complete')
    checks={p:hashlib.sha256(Path(p).read_bytes()).hexdigest()==h for p,h in hashes.items()}
    if not all(checks.values()):raise RuntimeError('Protected input changed')
    save('complete');summary=json.loads((output/'summary.json').read_text());summary['source_preserved']=checks
    write_json(output/'summary.json',summary);return summary


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir',type=Path,required=True)
    parser.add_argument('--workers',type=int,default=12)
    parser.add_argument('--rounds',type=int,default=2)
    parser.add_argument('--population',type=int,default=12)
    parser.add_argument('--seed',type=int,default=20261106)
    parser.add_argument('--screen-source',type=Path)
    args=parser.parse_args();run(args.output_dir,args.workers,args.rounds,args.population,args.seed,args.screen_source)
