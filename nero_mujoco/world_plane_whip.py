#!/usr/bin/env python3
"""Rotate the reviewed arm path in world XY using bounded joint IK, offline."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import math
from pathlib import Path

import mujoco
import numpy as np

import cem_demonstration as cem
from clearance_first_whip import downward, posture, solve_soft_pose
from demonstration_rope_layout import apply_layout
from optimize_nero_demonstration import ease, generate, write_json


SOURCE_PROFILE=cem.ROOT/'build/continue_whip/cem_01/g01_09'
WIDTH=41


def solve_position(model, data, qids, dofs, site, goal, preferred, limits):
    jacobian = np.zeros((3, model.nv))
    data.qpos[qids] = np.clip(data.qpos[qids], limits[:, 0]+.01, limits[:, 1]-.01)
    for _ in range(100):
        mujoco.mj_kinematics(model, data)
        mujoco.mj_comPos(model, data)
        error = goal-data.site_xpos[site]
        if np.linalg.norm(error) < .0008:
            break
        mujoco.mj_jacSite(model, data, jacobian, None, site)
        active = jacobian[:, dofs]
        delta = np.linalg.solve(active.T@active+.0002*np.eye(7),
            active.T@error+.0001*(preferred-data.qpos[qids]))
        data.qpos[qids] = np.clip(data.qpos[qids]+np.clip(delta, -.035, .035),
                                 limits[:, 0]+.01, limits[:, 1]-.01)
    return data.qpos[qids].copy()


def transform(model,times,recorded,angle_deg,position_only=False):
    if not np.isfinite(angle_deg) or not -30.<=angle_deg<=30.:
        raise ValueError('World-plane angle must be finite and within +/-30 degrees')
    with np.load(SOURCE_PROFILE/'reference.npz',allow_pickle=False) as ref:
        if not np.array_equal(times,ref['resampled_source_times_s']):
            raise ValueError('Reviewed profile timestamps differ')
        base=ref['positions_rad'].copy()
    data=mujoco.MjData(model);mujoco.mj_resetDataKeyframe(model,data,model.key('initial').id)
    initial=data.qpos.copy();mujoco.mj_kinematics(model,data)
    anchor=data.xpos[model.body('right_arm_base').id].copy()
    ids=[model.joint(f'right_joint{i}').id for i in range(1,8)]
    qids,dofs=model.jnt_qposadr[ids],model.jnt_dofadr[ids];sid=model.site('right_grasp').id
    weights=ease((times-4.5)/1.5)*(1-ease((times-8.6)/1.2))
    support=ease((times-4.5)/.3)*(1-ease((times-9.5)/.3))
    width = WIDTH
    if position_only:
        support=ease((times-4.5)/.6)*(1-ease((times-9.2)/.6))
        width = 21
    correction=np.zeros_like(base);previous=np.zeros(7)
    goals=np.full((len(base),3),np.nan)
    if angle_deg:
        for i,w in enumerate(weights):
            if not w:continue
            angle=math.radians(angle_deg)*w;c,s=math.cos(angle),math.sin(angle)
            rotation=np.array([[c,-s,0.],[s,c,0.],[0.,0.,1.]])
            data.qpos[:]=initial;data.qpos[qids]=base[i];mujoco.mj_kinematics(model,data)
            goals[i]=anchor+rotation@(data.site_xpos[sid]-anchor)
            axis=rotation@data.site_xmat[sid].reshape(3,3)[:,2]
            data.qpos[qids]+=previous
            if position_only:
                solved=solve_position(model,data,qids,dofs,sid,goals[i],base[i],model.jnt_range[ids])
            else:
                solved=solve_soft_pose(model,data,qids,dofs,sid,goals[i],axis,base[i])
            correction[i]=solved-base[i];previous=correction[i]
        for _ in range(2):
            for j in range(7):correction[:,j]=np.convolve(correction[:,j],np.ones(width)/width,mode='same')
    path=base+correction*support[:,None]
    if not np.array_equal(path[times<=4.5],base[times<=4.5]):
        raise ValueError('World-plane correction changed frozen prefix')
    if not np.array_equal(path[times>=9.8],base[times>=9.8]):
        raise ValueError('World-plane correction changed terminal reference')
    if np.any(path<model.jnt_range[ids,0]) or np.any(path>model.jnt_range[ids,1]):
        raise ValueError('World-plane correction exceeds original joint limits')
    maximum_change=0.;maximum_error=0.;core_error=0.
    for i,(old,new) in enumerate(zip(base,path)):
        data.qpos[qids]=old;mujoco.mj_kinematics(model,data);position=data.site_xpos[sid].copy()
        data.qpos[qids]=new;mujoco.mj_kinematics(model,data)
        maximum_change=max(maximum_change,float(np.linalg.norm(data.site_xpos[sid]-position)))
        if np.isfinite(goals[i,0]):
            error=float(np.linalg.norm(data.site_xpos[sid]-goals[i]));maximum_error=max(maximum_error,error)
            if 6.5<=times[i]<=8.:core_error=max(core_error,error)
    # This family explicitly broadens the earlier experimental Cartesian
    # corridor; all original physical joint/speed/torque/collision limits remain.
    if maximum_change>.35:
        raise ValueError('World-plane correction exceeds .35 m from reviewed profile')
    if not downward(posture(model,data)):
        raise ValueError('World-plane correction violates downward finish')
    with np.load(cem.BASE/'reference.npz',allow_pickle=False) as ref:
        accepted=ref['positions_rad']
        rms=float(np.sqrt(np.mean((path-accepted)**2)))
    return path,dict(world_plane_angle_deg=float(angle_deg),world_plane_anchor_m=anchor.tolist(),
        world_plane_reference=str(SOURCE_PROFILE/'reference.npz'),
        world_plane_reference_sha256=hashlib.sha256((SOURCE_PROFILE/'reference.npz').read_bytes()).hexdigest(),
        world_plane_smoothing_samples=width,world_plane_reference_tcp_corridor_m=.35,
        world_plane_ik_mode='position_only' if position_only else 'position_and_axis',
        maximum_reviewed_tcp_change_m=maximum_change,maximum_world_target_position_error_m=maximum_error,
        maximum_core_world_target_position_error_m=core_error,accepted_joint_rms_change_rad=rms,
        preparation_start_source_s=4.5,preparation_bitwise_preserved_before_source_s=4.5,
        terminal_reference=posture(model,data),terminal_reference_downward=True)


def generate_candidate(theta,directory,layout=45.,bend=40.,position_only=False):
    values=np.asarray(theta,dtype=float)
    if values.shape!=(1,) or not np.all(np.isfinite(values)) or abs(values[0])>30.:
        raise ValueError('Need one bounded world-plane angle')
    scene,audit=generate([0.,0.,0.,0.,0.,0.,layout],directory,
        reference_transform=lambda m,t,q:transform(m,t,q,float(values[0]),position_only),
        layout_transform=lambda m,d,f:apply_layout(m,d,f,layout,bend))
    manifest=json.loads(scene.with_suffix('.json').read_text())
    manifest['scene']['whip']['first_forward_window_s']=cem.WINDOW
    manifest['scene']['duration_s']=manifest['scene']['whip']['demonstration_times_s'][-1]+2.
    manifest['demonstration_optimization']['first_forward_window_s']=cem.WINDOW
    manifest['demonstration_optimization']['world_plane_envelope_source_s']=[4.5,6.,8.6,9.8]
    audit['first_forward_window_s']=cem.WINDOW
    audit['world_plane_envelope_source_s']=[4.5,6.,8.6,9.8]
    with (SOURCE_PROFILE/'candidate.json').open() as source:
        audit['phases_source_s']=json.load(source)['phases_source_s']
    manifest['demonstration_optimization']['phases_source_s']=audit['phases_source_s']
    write_json(scene.with_suffix('.json'),manifest);write_json(Path(directory)/'candidate.json',audit)
    return scene,audit


def evaluate(job):
    return cem.evaluate(job,candidate_generator=generate_candidate)


def run(output,angles=(10.,20.,30.),workers=3):
    if workers<1 or not angles or any(not np.isfinite(a) or abs(a)>30 for a in angles):
        raise ValueError('Need finite angles within +/-30 and workers>=1')
    output=Path(output).resolve();output.mkdir(parents=True,exist_ok=False)
    protected=[cem.CSV,cem.SOURCE,cem.SOURCE.with_suffix('.json'),cem.BASE/'reference.npz',cem.BASE/'run.json',
               SOURCE_PROFILE/'reference.npz',SOURCE_PROFILE/'run.json']
    hashes={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in protected}
    for name in ('world_plane_whip.py','cem_demonstration.py','optimize_nero_demonstration.py',
                 'clearance_first_whip.py','rear_clearance.py','demonstration_rope_layout.py'):
        (output/name).write_bytes((cem.ROOT/name).read_bytes())
    write_json(output/'config.json',dict(angles_deg=list(angles),workers=workers,
        motion_speed=cem.SPEED,protected_sha256=hashes,
        corridor='.35 m relative to repaired reviewed profile; original physical limits unchanged'))
    results=[]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures=[pool.submit(evaluate,([a],output/f'angle_{i:02d}',45.,40.,0.,20261110)) for i,a in enumerate(angles)]
        for future in as_completed(futures):
            r=future.result();results.append(r);write_json(output/'summary.json',dict(status='running',results=results))
            print(json.dumps(r),flush=True)
    checks={p:hashlib.sha256(Path(p).read_bytes()).hexdigest()==h for p,h in hashes.items()}
    if not all(checks.values()):raise RuntimeError('Protected input changed')
    write_json(output/'summary.json',dict(status='complete',results=results,source_preserved=checks))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir',type=Path,required=True)
    parser.add_argument('--angles',type=float,nargs='+',default=[10.,20.,30.])
    parser.add_argument('--workers',type=int,default=3)
    args=parser.parse_args();run(args.output_dir,args.angles,args.workers)
