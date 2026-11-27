"""Optional initial rope-layout probes; never reset rope state during simulation."""
from pathlib import Path
import hashlib
import json
import math
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from build_scene import snapshot_scene,read_scene_manifest
from control import contact_pairs
from rope_model import rotation_x
from archive.legacy_whip.table_edge_experiment import experiment


def initial_layout(source,output,angle_degrees):
    if not math.isfinite(angle_degrees) or not 0<=angle_degrees<=90:
        raise ValueError('Initial horizontal layout angle must be 0..90 degrees from +Y')
    manifest=read_scene_manifest(source)
    if manifest.get('diagnostic_only'):
        raise ValueError('Initial-layout experiment requires full physical collisions')
    model=mujoco.MjModel.from_xml_path(str(Path(source).resolve()));data=mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model,data,model.key('initial').id);mujoco.mj_forward(model,data)
    q=data.qpos.copy();grasp=data.site('right_grasp').xpos.copy()
    table=model.geom('table').id;top=data.geom_xpos[table,2]+model.geom_size[table,2]
    material=manifest['material'];length=material['length_m']
    dz=(top+material['diameter_m']/2+.001-grasp[2])/length
    if abs(dz)>=1:raise ValueError('Initial pose cannot support this nonpenetrating layout')
    angle=math.radians(angle_degrees);horizontal=math.sqrt(1-dz*dz)
    direction=np.array([horizontal*math.sin(angle),horizontal*math.cos(angle),dz])
    free=model.jnt_qposadr[model.joint('rope_free').id]
    q[free:free+3]=grasp;q[free+3:free+7]=rotation_x(direction)
    count=manifest['rope']['segments']
    for i in range(1,count):
        reference=model.body_quat[model.body(f'rope_{i}').id].copy();reference[1:]*=-1
        bend=model.jnt_qposadr[model.joint(f'rope_bend_{i}').id]
        q[bend:bend+4]=reference
        q[model.jnt_qposadr[model.joint(f'rope_stretch_{i}').id]]=0.
    data.qpos[:]=q;mujoco.mj_forward(model,data)
    if np.linalg.norm(data.site('rope_start').xpos-grasp)>1e-10:
        raise ValueError('Initial rope start no longer matches the unchanged grasp')
    if np.linalg.norm(data.site('rope_end').xpos-grasp-length*direction)>1e-9:
        raise ValueError('Initial rope layout changed axial spacing or length')
    collisions=contact_pairs(model,data)
    if collisions:raise ValueError(f'Initial layout penetrates another collision object: {collisions[0]}')
    scene,result=snapshot_scene(source,output)
    tree=ET.parse(scene);tree.getroot().find("keyframe/key[@name='initial']").set('qpos',' '.join(format(float(x),'.17g') for x in q));tree.write(scene,encoding='utf-8',xml_declaration=True)
    result.update(xml_sha256=hashlib.sha256(scene.read_bytes()).hexdigest())
    result['initial_rope_layout']=dict(angle_degrees_from_world_y=angle_degrees,direction_world=direction.tolist(),
        initial_state_only=True,mid_simulation_state_reset=False,robot_initial_angles_unchanged=True,
        material_and_length_unchanged=True,initial_tip_clearance_over_table_m=.001,
        point_grasp_unchanged=True,zero_initial_axial_strain=True,
        source_module_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    scene.with_suffix('.json').write_text(json.dumps(result,indent=2)+'\n')
    return scene


def layout_trial(job):
    source,directory,angle=job;directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    try:
        scene=initial_layout(source,directory/'candidate',angle)
        return experiment(scene,directory)
    except (ValueError,RuntimeError) as exc:
        result=dict(directory=str(directory),completed=False,numerically_valid=False,outcome=str(exc))
        (directory/'preflight_failure.json').write_text(json.dumps(result,indent=2)+'\n')
        return result
