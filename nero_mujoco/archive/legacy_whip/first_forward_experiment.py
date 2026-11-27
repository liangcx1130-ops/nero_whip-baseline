#!/usr/bin/env python3
"""Isolated, single-parameter late-swing residual experiments on a frozen scene."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import hashlib
import numpy as np
import mujoco
from build_scene import snapshot_scene, read_scene_manifest
from control import ROOT, RobotController
from demonstrations import reference_slopes, validate_path, sample_reference
from run_task import run_scene
from tasks.common import ik_position


def peak_reference_acceleration(path, times):
    slopes=reference_slopes(path,times)
    h=np.diff(times)[:,None]
    a=2*path[:-1]-2*path[1:]+h*(slopes[:-1]+slopes[1:])
    b=-3*path[:-1]+3*path[1:]-h*(2*slopes[:-1]+slopes[1:])
    return float(np.maximum(abs(2*b/h**2),abs((6*a+2*b)/h**2)).max())


def generate(source, output, joint=None, offset=0., start=5.2, end=6.05, mode="offset", cartesian_delta=None, evaluation=None):
    original = read_scene_manifest(source)
    if original['task'] != 'whip' or original['scene']['whip'].get('motion_source') != 'demonstration':
        raise ValueError('Expected a frozen whip demonstration')
    if joint is not None and joint not in range(1, 8):
        raise ValueError('Joint must be 1..7')
    if not np.isfinite([offset, start, end]).all() or not 0 <= start < end:
        raise ValueError('Need finite offset and increasing times')
    model = mujoco.MjModel.from_xml_path(str(Path(source).resolve()))
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.key('initial').id)
    controller = RobotController(model)
    settings = original['scene']['whip']
    arm = settings.get('holding_arm', 'right')
    ids = [controller.joints.index(model.joint(f'{arm}_joint{i}').id) for i in range(1, 8)]
    times = np.array(settings['demonstration_times_s'])
    path = np.array(original['waypoints']['demonstration'])
    old = path.copy()
    u = np.clip((times / settings.get('speed_factor', 1.) - start)/(end-start),0,1)
    weight = u**3 * (10 - 15*u + 6*u*u)
    if mode not in ('offset', 'advance', 'cartesian'):
        raise ValueError('mode must be offset, advance or cartesian')
    if mode == 'advance' and joint is None:
        raise ValueError('Joint advance requires a selected joint')
    allowed_evaluation={'first_forward_window_s','strike_direction_world','distal_fraction'}
    if evaluation is not None and set(evaluation)!=allowed_evaluation:
        raise ValueError('Evaluation config must contain only phase, direction and distal fraction')
    cartesian_errors=[]
    if mode == 'cartesian':
        delta=np.asarray(cartesian_delta,dtype=float)
        if delta.shape!=(3,) or not np.isfinite(delta).all() or np.linalg.norm(delta)>.12:
            raise ValueError('Cartesian residual must be a finite 3-vector within 12cm')
        sid=model.site(f'{arm}_grasp').id
        initial=data.qpos.copy()
        for i,(pose,w) in enumerate(zip(old,weight)):
            if w==0:continue
            data.qpos[:]=initial;data.qpos[controller.qids]=pose
            mujoco.mj_kinematics(model,data)
            target=data.site_xpos[sid].copy()+delta*w
            if i > 0:
                data.qpos[controller.qids[ids]] += path[i-1,ids]-old[i-1,ids]
            path[i,ids]=ik_position(model,data,arm,target,tolerance=.0001)
            mujoco.mj_kinematics(model,data)
            cartesian_errors.append(float(np.linalg.norm(data.site_xpos[sid]-target)))
        data.qpos[:]=initial
    elif joint is not None:
        if mode == 'offset':
            path[:,ids[joint-1]] += offset*weight
        else:
            slopes = reference_slopes(old,times)
            sampled = np.array([sample_reference(old,times,t + offset*w,'pchip',slopes)
                                for t,w in zip(times,weight)])
            path[:,ids[joint-1]] = sampled[:,ids[joint-1]]
    validate_path(model,data,controller.qids[ids],path[:,ids],times,
                  original['scene']['maximum_arm_speed_rad_s'],arm,'pchip')
    baseline_acceleration=peak_reference_acceleration(old[:,controller.arm_indices],times)
    candidate_acceleration=peak_reference_acceleration(path[:,controller.arm_indices],times)
    if candidate_acceleration > baseline_acceleration + 1e-6:
        raise ValueError('Candidate exceeds the baseline reference acceleration envelope')
    if Path(output).resolve().with_suffix('.scene.xml') == Path(source).resolve():
        raise ValueError('Choose a new output; preserve the source scene')
    scene, manifest = snapshot_scene(source, output)
    manifest['waypoints']['demonstration'] = path.tolist()
    manifest['waypoints']['demonstration_slopes'] = reference_slopes(path,times).tolist()
    # Baseline first cast: accelerating arm 5.2--5.9, braking 5.9--6.2,
    # distal rope still sweeps toward target across Y after TCP brakes.
    manifest['scene']['whip'].update(evaluation or dict(first_forward_window_s=[5.2,6.35],
        strike_direction_world=[1.,0.,0.],distal_fraction=.25))
    manifest['first_forward_experiment'] = dict(parent_scene=str(Path(source).resolve()),
        parent_sha256=hashlib.sha256(Path(source).read_bytes()).hexdigest(),
        joint=joint,offset=offset,mode=mode,start_s=start,end_s=end,
        cartesian_delta_m=cartesian_delta,maximum_cartesian_ik_error_m=max(cartesian_errors,default=0.),
        maximum_joint_change_rad=float(abs(path-old).max()),
        baseline_reference_peak_acceleration_rad_s2=baseline_acceleration,
        candidate_reference_peak_acceleration_rad_s2=candidate_acceleration,
        direction_basis='fixed world +X: robot front toward target; positive Y alone is insufficient',
        phase_basis='first main arm cast starts near 5.2s; first distal sweep ends by 6.35s, before later oscillations',
        acceleration_limit_note='No hardware acceleration limit is provided; reference and actual acceleration reported, not certified')
    scene.with_suffix('.json').write_text(json.dumps(manifest,indent=2)+'\n')
    return scene


def run(job, duration=9.):
    source, directory, joint, offset, *timing = job
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    try:
        scene=generate(source,directory/'candidate',joint,offset,*(timing or [5.2,6.05]))
        r=run_scene(scene,directory/'run.json',duration=duration,record_frames=True,whip_goal='forward_hit')
        result={k:r[k] for k in ['numerically_valid','completed','outcome']}
        result['metrics']=r['metrics']
    except (ValueError,RuntimeError) as e:
        result=dict(numerically_valid=False,completed=False,outcome=str(e))
    result.update(directory=str(directory),joint=joint,parameter=offset,
                  mode=timing[2] if len(timing)>2 else 'offset',duration_s=duration)
    (directory/'result.json').write_text(json.dumps(result,indent=2)+'\n')
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    source_group=parser.add_mutually_exclusive_group(required=True)
    source_group.add_argument('--scene',type=Path)
    source_group.add_argument('--experiment-config',type=Path)
    parser.add_argument('--output-dir',type=Path,required=True)
    parser.add_argument('--duration',type=float)
    parser.add_argument('--joint',type=int)
    parser.add_argument('--offset',type=float,default=0.,help='rad for offset; seconds for advance')
    parser.add_argument('--mode',choices=['offset','advance','cartesian'],default='offset')
    parser.add_argument('--cartesian-delta',type=float,nargs=3)
    parser.add_argument('--start',type=float,default=5.2)
    parser.add_argument('--end',type=float,default=6.05)
    args=parser.parse_args()
    if args.experiment_config is not None:
        if (args.joint is not None or args.offset!=0. or args.mode!='offset' or
                args.start!=5.2 or args.end!=6.05 or args.cartesian_delta is not None):
            parser.error('Use motion settings from the experiment config without CLI motion overrides')
        config=json.loads(args.experiment_config.read_text())
        if config.get('schema_version')!=1 or config.get('goal')!='first_forward_distal_hit':
            parser.error('Unsupported experiment config')
        source=ROOT/config['source_scene']
        if hashlib.sha256(source.read_bytes()).hexdigest()!=config['source_scene_sha256']:
            parser.error('Experiment baseline changed')
        motion=config['motion']
        job=(source,args.output_dir,motion['joint'],motion['offset'],motion['start_s'],
             motion['end_s'],motion['mode'],motion.get('cartesian_delta'),config['evaluation'])
        duration=config['duration_s'] if args.duration is None else args.duration
    else:
        job=(args.scene,args.output_dir,args.joint,args.offset,args.start,args.end,args.mode,args.cartesian_delta)
        duration=9. if args.duration is None else args.duration
    print(json.dumps(run(job,duration),indent=2))

if __name__=='__main__':main()
