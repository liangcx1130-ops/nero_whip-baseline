#!/usr/bin/env python3
"""Separate backswing preparation and forward shoulder/elbow corrections offline."""
from __future__ import annotations

import argparse
import ast
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path

import numpy as np

import cem_demonstration as cem
from optimize_nero_demonstration import write_json


NAMES = ('preparation_lift_m','forward_j1_deg','forward_j2_deg','forward_j3_deg',
         'forward_start_source_s','forward_hold_source_s','j4_start_source_s')
BOUNDS = np.array([[.08,.20],[-10.,15.],[-8.,8.],[-12.,12.],
                   [6.2,7.2],[.2,.9],[7.2,8.4]])
STD = np.array([.02,3.,2.,3.,.12,.12,.25])
CONTROL = np.array([.16,0.,0.,0.,6.5,.7,8.4])
FAMILY = 'independent-forward-joint-pulse-v1'


def trajectory_signature(source):
    """Fingerprint this driver's parameter semantics, independent of CLI changes."""
    names = {'NAMES','BOUNDS','CONTROL','FAMILY','parameters','evaluate'}
    nodes = []
    for node in ast.parse(source).body:
        if isinstance(node,ast.FunctionDef) and node.name in names:
            nodes.append(node)
        elif isinstance(node,ast.Assign) and any(isinstance(t,ast.Name) and t.id in names for t in node.targets):
            nodes.append(node)
    return hashlib.sha256(ast.dump(ast.Module(body=nodes,type_ignores=[])).encode()).hexdigest()


def parameters(values):
    values = np.asarray(values,dtype=float)
    if (values.shape != (7,) or not np.all(np.isfinite(values))
            or np.any(values<BOUNDS[:,0]) or np.any(values>BOUNDS[:,1])):
        raise ValueError('Need seven bounded two-stage parameters')
    lift,j1,j2,j3,start,hold,j4_start = values
    pulse = dict(joint_offsets_deg=[j1,j2,j3,0.,0.,0.,0.],
                 start_s=start,rise_s=.7,hold_s=hold,fall_s=.8)
    cem.validate_forward_correction(pulse)
    base = [lift,0.,0.,-.2,10.,j4_start,1.2,0.]
    return base,pulse


def evaluate(job):
    values,directory,seed,layout,bend = job
    base,pulse = parameters(values)
    result = cem.evaluate((base,directory,layout,bend,0.,seed,4.5,1.5,'x',pulse))
    result['two_stage_parameters'] = list(map(float,values))
    result['trajectory_family'] = FAMILY
    write_json(Path(directory)/'result.json',result)
    return result


def exploration_pool(results):
    valid = [r for r in results if r['valid'] and r.get('hard_constraints_passed',False)]
    clean_robot = [r for r in valid if not r.get('impulses_ns',{}).get('rope_robot',0.)]
    return clean_robot or valid


def beam_order(results, target=False):
    """Target beam preserves aiming hypotheses; it never changes promotion gates."""
    pool = exploration_pool(results)
    if target:
        return sorted(pool,key=lambda r:(not r['feasible'],not r['first_forward_hit'],
            r['outgoing_gap_m'],r['violation'],r['directory']))
    return sorted(pool,key=lambda r:(cem.rank_result(r),r['directory']))


def sensitivity_samples():
    samples = [CONTROL.copy()]
    for index,offsets in ((1,[-10.,-5.,5.,10.]),(2,[-4.,4.]),(3,[-6.,6.])):
        for offset in offsets:
            p = CONTROL.copy(); p[index] = offset; samples.append(p)
    for j2 in (-4.,4.):
        p = CONTROL.copy(); p[1:3] = [5.,j2]; samples.append(p)
    for start in (6.2,7.):
        p = CONTROL.copy(); p[1] = 5.; p[4] = start; samples.append(p)
    for lift in (.12,.20):
        p = CONTROL.copy(); p[0] = lift; p[1] = 5.; samples.append(p)
    p = CONTROL.copy(); p[1] = 5.; p[6] = 7.6; samples.append(p)
    return samples


def run(output, workers=12, rounds=2, population=12, seed=20261105, layout=45., bend=40., screen_source=None):
    if workers<1 or rounds<0 or population<6:
        raise ValueError('Need workers>=1, rounds>=0, population>=6')
    if not (0<=layout<=90 and -60<=bend<=60):
        raise ValueError('Invalid initial rope family')
    protected = [cem.CSV,cem.SOURCE,cem.SOURCE.with_suffix('.json'),cem.BASE/'reference.npz',cem.BASE/'run.json']
    hashes = {str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in protected}
    reused = []
    if screen_source is not None:
        screen_source = Path(screen_source).resolve()
        config = json.loads((screen_source/'config.json').read_text())
        prior = json.loads((screen_source/'summary.json').read_text())
        if (prior['status']!='complete' or not all(prior['source_preserved'].values())
                or config['protected_sha256']!=hashes or config['family']!=FAMILY
                or config['score_version']!=cem.EVALUATOR_VERSION
                or config['layout_deg']!=layout or config['bend_deg']!=bend
                or any((screen_source/name).read_bytes()!=(cem.ROOT/name).read_bytes()
                       for name in ('cem_demonstration.py','clearance_first_whip.py','rear_clearance.py',
                                    'optimize_nero_demonstration.py','demonstration_rope_layout.py'))
                or trajectory_signature((screen_source/'two_stage_whip.py').read_text())
                    !=trajectory_signature(Path(__file__).read_text())):
            raise ValueError('Warm-start source is incomplete or incompatible')
        reused = prior['results']
    output = Path(output).resolve(); output.mkdir(parents=True,exist_ok=False)
    for name in ('two_stage_whip.py','cem_demonstration.py','clearance_first_whip.py',
                 'rear_clearance.py','optimize_nero_demonstration.py','demonstration_rope_layout.py'):
        (output/name).write_bytes((cem.ROOT/name).read_bytes())
    write_json(output/'config.json',dict(family=FAMILY,names=NAMES,bounds=BOUNDS.tolist(),
        seed=seed,workers=workers,rounds=rounds,population=population,layout_deg=layout,bend_deg=bend,
        protected_sha256=hashes,forward_pulse_rise_s=.7,forward_pulse_fall_s=.8,
        motion_speed=cem.SPEED,score_version=cem.EVALUATOR_VERSION,
        screen_source=str(screen_source) if screen_source is not None else None,
        exploration='Separate clearance and outgoing-target beams; final native gates unchanged'))
    rng = np.random.default_rng(seed)
    results = list(reused); history = []

    def save(status):
        write_json(output/'summary.json',dict(status=status,results=results,history=history,
            best=min(results,key=cem.rank_result) if results else None,
            clearance_beam=beam_order(results)[:3],target_beam=beam_order(results,True)[:3]))

    def batch(pool, samples, prefix):
        jobs = [(p,output/f'{prefix}_{i:02d}',seed,layout,bend) for i,p in enumerate(samples)]
        futures = [pool.submit(evaluate,job) for job in jobs]
        batch_results = []
        for future in as_completed(futures):
            r = future.result(); batch_results.append(r); results.append(r)
            results.sort(key=lambda x:x['directory'])
            save(prefix)
            print(json.dumps(dict(trial=Path(r['directory']).name,valid=r['valid'],
                feasible=r['feasible'],hit=r.get('first_forward_hit',False),
                gap=r.get('outgoing_gap_m'),outcome=r['outcome'])),flush=True)
        return batch_results

    with ProcessPoolExecutor(max_workers=workers) as pool:
        if not reused:
            batch(pool,sensitivity_samples(),'sensitivity')
        save('sensitivity_complete')
        if not exploration_pool(results):
            rounds = 0
        stds = [STD.copy(),STD.copy()]
        means = [np.array(beam_order(results,target)[0]['two_stage_parameters'])
                 for target in (False,True)] if exploration_pool(results) else []
        for generation in range(rounds):
            if any(r['promoted'] for r in results):
                break
            samples = []
            for beam in range(2):
                count = population//2 if beam==0 else population-population//2
                proposed = np.clip(rng.normal(means[beam],stds[beam],(count,7)),BOUNDS[:,0],BOUNDS[:,1])
                proposed[0] = beam_order(results,bool(beam))[0]['two_stage_parameters']
                samples.extend(proposed)
            current = batch(pool,samples,f'g{generation:02d}')
            for beam in range(2):
                ordered = beam_order(current,bool(beam))
                if ordered:
                    elites = np.array([r['two_stage_parameters'] for r in ordered[:3]])
                    means[beam] = .35*means[beam]+.65*elites.mean(axis=0)
                    stds[beam] = np.maximum(.04*np.ptp(BOUNDS,axis=1),
                        np.sqrt(.35*stds[beam]**2+.65*elites.var(axis=0)))
                else:
                    stds[beam] = np.minimum(1.3*stds[beam],.5*np.ptp(BOUNDS,axis=1))
            history.append(dict(generation=generation,means=[m.tolist() for m in means],
                stds=[s.tolist() for s in stds],valid=sum(r['valid'] for r in current),
                feasible=sum(r['feasible'] for r in current)))
            save(f'g{generation:02d}_complete')
    checks = {p:hashlib.sha256(Path(p).read_bytes()).hexdigest()==h for p,h in hashes.items()}
    if not all(checks.values()):
        raise RuntimeError('Protected input changed')
    save('complete')
    summary = json.loads((output/'summary.json').read_text())
    summary['source_preserved'] = checks
    write_json(output/'summary.json',summary)
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir',type=Path,required=True)
    parser.add_argument('--workers',type=int,default=12)
    parser.add_argument('--rounds',type=int,default=2)
    parser.add_argument('--population',type=int,default=12)
    parser.add_argument('--seed',type=int,default=20261105)
    parser.add_argument('--layout-deg',type=float,default=45.)
    parser.add_argument('--bend-deg',type=float,default=40.)
    parser.add_argument('--screen-source',type=Path)
    args = parser.parse_args()
    run(args.output_dir,args.workers,args.rounds,args.population,args.seed,args.layout_deg,args.bend_deg,args.screen_source)
