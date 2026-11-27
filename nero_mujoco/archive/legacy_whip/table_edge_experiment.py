#!/usr/bin/env python3
"""Frozen A/B/C experiments for the original whip's rope/table-edge interference."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
from build_scene import snapshot_scene, read_scene_manifest
from environment_diagnostics import EnvironmentRecorder
from run_task import run_scene
from control import ROOT, RobotController
from demonstrations import reference_slopes, validate_path
from archive.legacy_whip.first_forward_experiment import peak_reference_acceleration


ORIGINAL = ROOT/'build/verification/first_forward/final/baseline/run.scene.xml'
CURRENT = ROOT/'build/verification/first_forward/final/selected/run.scene.xml'


def collision_matrix(model):
    c,a=model.geom_contype,model.geom_conaffinity
    return ((c[:,None]&a[None,:])!=0)|((a[:,None]&c[None,:])!=0)


def diagnostic_without_rope_table(source, output):
    """Disable exactly this pair family; prove all other bit-mask pairs unchanged."""
    path,manifest=snapshot_scene(source,output)
    model=mujoco.MjModel.from_xml_path(str(path))
    table=model.geom('table').id
    rope=[i for i in range(model.ngeom) if model.geom(i).name.startswith('rope_geom_')]
    if not np.all(model.geom_contype==1) or not np.all(model.geom_conaffinity==1) or model.npair:
        raise ValueError('Diagnostic masks require this frozen all-1 model without explicit pairs')
    before=collision_matrix(model)
    tree=ET.parse(path)
    for geom in tree.getroot().findall('.//geom'):
        name=geom.get('name','')
        if name=='table':geom.set('contype','4');geom.set('conaffinity','5')
        elif name.startswith('rope_geom_'):geom.set('contype','2');geom.set('conaffinity','3')
    tree.write(path,encoding='utf-8',xml_declaration=True)
    changed=mujoco.MjModel.from_xml_path(str(path))
    expected=before.copy();expected[rope,table]=False;expected[table,rope]=False
    if not np.array_equal(collision_matrix(changed),expected):
        raise RuntimeError('Diagnostic filter unexpectedly changed other collision families')
    manifest.update(xml_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),diagnostic_only=True,
        diagnostic_collision_filter=dict(disabled_pairs=[[f'rope_geom_{i}','table'] for i in range(len(rope))],
            all_other_mask_pairs_verified_unchanged=True,permanent_task_configuration=False))
    path.with_suffix('.json').write_text(json.dumps(manifest,indent=2)+'\n')
    return path


def preparation_residual(source, output, joint, offset, rise=(1.3,1.9), fall=(4.35,5.15)):
    """Change one preparatory joint direction, returning before the main cast."""
    if joint not in range(1,8) or not np.isfinite(offset):
        raise ValueError('Need a joint 1..7 and finite offset')
    if not 0 <= rise[0] < rise[1] <= fall[0] < fall[1] < 5.2:
        raise ValueError('Residual must end before the unchanged first cast')
    manifest=read_scene_manifest(source)
    if manifest.get('diagnostic_only'):
        raise ValueError('A physical repair must start from a full-collision scene')
    model=mujoco.MjModel.from_xml_path(str(Path(source).resolve()))
    data=mujoco.MjData(model);mujoco.mj_resetDataKeyframe(model,data,model.key('initial').id)
    controller=RobotController(model)
    arm=manifest['scene']['whip'].get('holding_arm','right')
    ids=[controller.joints.index(model.joint(f'{arm}_joint{i}').id) for i in range(1,8)]
    times=np.array(manifest['scene']['whip']['demonstration_times_s'])
    old=np.array(manifest['waypoints']['demonstration']);path=old.copy()
    def ease(t,a,b):
        u=np.clip((t-a)/(b-a),0,1)
        return u**3*(10-15*u+6*u*u)
    weight=ease(times,*rise)*(1-ease(times,*fall))
    path[:,ids[joint-1]]+=offset*weight
    slopes=reference_slopes(path,times)
    after=times>=5.2
    if not np.array_equal(path[after],old[after]) or not np.array_equal(slopes[after],np.array(manifest['waypoints']['demonstration_slopes'])[after]):
        raise ValueError('Repair changed the main cast reference')
    validate_path(model,data,controller.qids[ids],path[:,ids],times,
                  manifest['scene']['maximum_arm_speed_rad_s'],arm,'pchip')
    before_acc=peak_reference_acceleration(old[:,controller.arm_indices],times)
    after_acc=peak_reference_acceleration(path[:,controller.arm_indices],times)
    if after_acc>before_acc+1e-6:
        raise ValueError('Repair exceeds the original acceleration envelope')
    if Path(output).resolve().with_suffix('.scene.xml')==Path(source).resolve():
        raise ValueError('Choose a new output snapshot')
    scene,result=snapshot_scene(source,output)
    result['waypoints']['demonstration']=path.tolist()
    result['waypoints']['demonstration_slopes']=slopes.tolist()
    result['table_edge_repair']=dict(parent_scene=str(Path(source).resolve()),
        joint=joint,offset_rad=offset,rise_s=list(rise),fall_s=list(fall),
        full_collision_restored=True,first_cast_reference_unchanged_after_s=5.2,
        initial_pose_unchanged=bool(np.array_equal(path[0],old[0])),
        reference_acceleration_before_rad_s2=before_acc,reference_acceleration_after_rad_s2=after_acc,
        physical_parameters_changed=False,trained=False)
    scene.with_suffix('.json').write_text(json.dumps(result,indent=2)+'\n')
    return scene


def repair_trial(job):
    source,directory,joint,offset=job
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    try:
        scene=preparation_residual(source,directory/'candidate',joint,offset)
        return experiment(scene,directory)
    except (ValueError,RuntimeError) as exc:
        result=dict(completed=False,numerically_valid=False,outcome=str(exc),directory=str(directory))
        (directory/'preflight_failure.json').write_text(json.dumps(result,indent=2)+'\n')
        return result


def experiment(source, directory, diagnostic=False, duration=9.):
    source,directory=Path(source),Path(directory)
    directory.mkdir(parents=True,exist_ok=True)
    if diagnostic:source=diagnostic_without_rope_table(source,directory/'diagnostic.json')
    observer_hash=hashlib.sha256((ROOT/'environment_diagnostics.py').read_bytes()).hexdigest()
    driver_hash=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    report=run_scene(source,directory/'run.json',duration=duration,record_frames=True,
                     whip_goal='forward_hit',observer_factory=EnvironmentRecorder)
    report['observer_source_sha256']=observer_hash
    report['experiment_driver_source_sha256']=driver_hash
    (directory/'run.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    from archive.legacy_whip.analyze_table_edge import summarize
    analysis=summarize(directory/'run.json')
    report['underlying_motion_task_success']=report['task_success']
    report['underlying_motion_outcome']=report['outcome']
    report['task_evaluation_scope']='table_edge_clearance_then_first_forward_distal_hit'
    report['layer_1_success']=analysis['layer_1_success']
    report['layer_2_success']=analysis['layer_2_success']
    report['task_success']=analysis['layer_2_success']
    if not report.get('diagnostic_only'):
        report['outcome']=('edge_clear_and_first_forward_hit' if analysis['layer_2_success'] else
                           'edge_clear_but_no_first_forward_hit' if analysis['layer_1_success'] else
                           'edge_interference_or_incomplete_validation')
    report['table_edge_analysis']=str((directory/'run.analysis.json').resolve())
    (directory/'run.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    return {key:report[key] for key in ['report_path','completed','numerically_valid','task_success','outcome']}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sources=parser.add_mutually_exclusive_group()
    sources.add_argument('--scene',type=Path)
    sources.add_argument('--experiment-config',type=Path)
    parser.add_argument('--experiment',choices=['A','B','C'])
    parser.add_argument('--output-dir',type=Path,required=True)
    parser.add_argument('--disable-rope-table-diagnostic',action='store_true')
    parser.add_argument('--duration',type=float)
    args=parser.parse_args()
    source=args.scene or ORIGINAL
    duration=9. if args.duration is None else args.duration
    diagnostic=args.disable_rope_table_diagnostic
    if args.experiment_config is not None:
        config=json.loads(args.experiment_config.read_text())
        if config.get('schema_version')!=1 or args.experiment is None or diagnostic:
            parser.error('Use --experiment A/B/C with this config, without collision overrides')
        source=ROOT/config['source_scene']
        if hashlib.sha256(source.read_bytes()).hexdigest()!=config['source_scene_sha256']:
            parser.error('Frozen experiment source changed')
        duration=config['duration_s'] if args.duration is None else args.duration
        diagnostic=args.experiment=='B'
        if args.experiment=='C':
            repair=config['preparation_repair']
            source=preparation_residual(source,args.output_dir/'candidate',repair['joint'],
                repair['offset_rad'],tuple(repair['rise_s']),tuple(repair['fall_s']))
    elif args.experiment is not None:
        parser.error('--experiment requires --experiment-config')
    print(json.dumps(experiment(source,args.output_dir,diagnostic,duration),indent=2))

if __name__=='__main__':main()
