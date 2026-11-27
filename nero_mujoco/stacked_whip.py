"""Build and run a five-block rope strike using an existing validated gesture."""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from build_scene import snapshot_scene
from control import RobotController
from demonstrations import reference_slopes, validate_reference
from optimize_nero_demonstration import ease
from run_task import run_scene
from tasks.stacked_whip import StackHitMonitor

ROOT = Path(__file__).resolve().parent
DEFAULT_SOURCE = ROOT / 'build/cube_5cm_current_pose_01/run.scene.xml'


def build_stacked_scene(source, output, target_index=3, lift_deg=0., rope_mass_factor=1.):
    """Preserve the source robot/rope state and add four independent blocks."""
    if target_index not in range(1, 6):
        raise ValueError('Target index must be 1 through 5, numbered from the bottom')
    if not np.isfinite(lift_deg) or not 0. <= lift_deg <= 15.:
        raise ValueError('Forward lift must be between 0 and 15 degrees')
    if not np.isfinite(rope_mass_factor) or rope_mass_factor <= 0.:
        raise ValueError('Rope mass factor must be finite and positive')
    scene, manifest = snapshot_scene(source, output)
    old = mujoco.MjModel.from_xml_path(str(scene))
    initial_id = old.key('initial').id
    tree = ET.parse(scene)
    root = tree.getroot()
    world = root.find('worldbody')
    selected = world.find("body[@name='cube']")
    if selected is None:
        raise ValueError('Source must contain one world-level cube body')
    size = float(manifest['scene']['cube_size_m'])
    if not np.isclose(size, .05):
        raise ValueError('This stack task requires five-centimetre source blocks')
    data = mujoco.MjData(old)
    mujoco.mj_resetDataKeyframe(old, data, initial_id)
    mujoco.mj_forward(old, data)
    pedestal = old.geom('target_pedestal').id
    base_z = float(data.geom_xpos[pedestal, 2] + old.geom_size[pedestal, 2])
    xy = data.geom_xpos[old.geom('cube_geom').id, :2].copy()
    template = copy.deepcopy(selected)
    colors = ['.25 .65 .85 1', '.3 .75 .45 1', '.95 .15 .1 1',
              '.95 .7 .15 1', '.65 .4 .85 1']
    blocks = []
    for layer in range(1, 6):
        # Retain the selected target's legacy names for the shared runner.
        # Layer identities are explicit in the manifest for every block.
        body = selected if layer == target_index else copy.deepcopy(template)
        body_name = 'cube' if layer == target_index else f'stack_block_{layer}'
        joint_name = 'cube_free' if layer == target_index else f'stack_block_{layer}_free'
        geom_name = 'cube_geom' if layer == target_index else f'stack_block_{layer}_geom'
        center = [float(xy[0]), float(xy[1]), base_z + (layer-.5)*size]
        body.set('name', body_name)
        body.set('pos', ' '.join(format(v, '.17g') for v in center))
        body.find('freejoint').set('name', joint_name)
        geom = body.find('geom')
        geom.set('name', geom_name)
        geom.set('rgba', '.95 .15 .1 1' if layer == target_index else colors[layer-1])
        for index, site in enumerate(body.findall('site')):
            site.set('name', f'stack_layer_{layer}_site_{index}')
        if layer != target_index:
            world.append(body)
        blocks.append(dict(layer=layer, body=body_name, joint=joint_name, geom=geom_name,
                           initial_center_m=center))
    if rope_mass_factor != 1.:
        for geom in root.findall('.//geom'):
            if geom.get('name', '').startswith('rope_geom_'):
                geom.set('mass', format(float(geom.attrib['mass'])*rope_mass_factor, '.17g'))
        for body in root.findall('.//body'):
            if not body.get('name', '').startswith('rope_'):
                continue
            inertial = body.find('inertial')
            if inertial is not None:
                inertial.set('mass', format(float(inertial.attrib['mass'])*rope_mass_factor, '.17g'))
                for field in ('diaginertia', 'fullinertia'):
                    if field in inertial.attrib:
                        values = np.fromstring(inertial.attrib[field], sep=' ')*rope_mass_factor
                        inertial.set(field, ' '.join(format(float(v), '.17g') for v in values))
        for joint in root.findall('.//joint'):
            if joint.get('name', '').startswith('rope_bend_') and 'armature' in joint.attrib:
                joint.set('armature', format(float(joint.attrib['armature'])*rope_mass_factor, '.17g'))
        material = manifest['material']
        material['mass_scaling_reference'] = dict(factor=float(rope_mass_factor),
            baseline_linear_density_kg_m=material['linear_density_kg_m'],
            assumption='Uniform added mass with the original geometry, stiffness and damping')
        material['linear_density_kg_m'] *= rope_mass_factor
        material['name'] = material.get('name', 'rope')+'_weighted_simulation'
        material['calibration_status'] = 'Uniform added-mass simulation, pending material calibration'
        for reference in material.get('sources', []):
            reference['fields'] = [f for f in reference.get('fields', []) if f != 'linear_density_kg_m']
        manifest['rope']['mass_kg'] *= rope_mass_factor
    keyframe = root.find('keyframe')
    key_attributes = dict(keyframe.find("key[@name='initial']").attrib)
    root.remove(keyframe)
    tree.write(scene, encoding='utf-8', xml_declaration=True)
    expanded = mujoco.MjModel.from_xml_path(str(scene))
    qpos, qvel = expanded.qpos0.copy(), np.zeros(expanded.nv)
    widths = {int(mujoco.mjtJoint.mjJNT_FREE): (7, 6),
              int(mujoco.mjtJoint.mjJNT_BALL): (4, 3),
              int(mujoco.mjtJoint.mjJNT_SLIDE): (1, 1),
              int(mujoco.mjtJoint.mjJNT_HINGE): (1, 1)}
    for joint in range(old.njnt):
        other = expanded.joint(old.joint(joint).name).id
        nq, nv = widths[int(old.jnt_type[joint])]
        qa, qb = old.jnt_qposadr[joint], expanded.jnt_qposadr[other]
        va, vb = old.jnt_dofadr[joint], expanded.jnt_dofadr[other]
        qpos[qb:qb+nq] = old.key_qpos[initial_id, qa:qa+nq]
        qvel[vb:vb+nv] = old.key_qvel[initial_id, va:va+nv]
    for block in blocks:
        address = expanded.jnt_qposadr[expanded.joint(block['joint']).id]
        qpos[address:address+3] = block['initial_center_m']
        qpos[address+3:address+7] = [1., 0., 0., 0.]
    key_attributes.update(qpos=' '.join(format(float(v), '.17g') for v in qpos),
                          qvel=' '.join(format(float(v), '.17g') for v in qvel))
    ET.SubElement(ET.SubElement(root, 'keyframe'), 'key', **key_attributes)
    tree.write(scene, encoding='utf-8', xml_declaration=True)
    model = mujoco.MjModel.from_xml_path(str(scene))
    times = np.asarray(manifest['scene']['whip']['demonstration_times_s'])
    if lift_deg:
        controller = RobotController(model)
        path = np.asarray(manifest['waypoints']['demonstration'])
        column = controller.joints.index(model.joint('right_joint1').id)
        start = manifest['scene']['whip']['first_forward_window_s'][0]
        if not start < 5.20 or times[-1] < 6.20 or manifest['scene']['whip'].get('speed_factor', 1.) != 1.:
            raise ValueError('Height correction requires the accepted physical-time gesture')
        envelope = ease((times-start)/(5.20-start)) * (1-ease((times-5.70)/.50))
        path[:, column] += np.deg2rad(lift_deg)*envelope
        validate_reference(path, times, model.jnt_range[controller.joints], 5., 'pchip')
        manifest['waypoints']['demonstration'] = path.tolist()
        manifest['waypoints']['demonstration_slopes'] = reference_slopes(path, times).tolist()
    manifest['scene']['cube_position_m'] = blocks[target_index-1]['initial_center_m']
    manifest['stacked_whip'] = dict(blocks=blocks, target_index=target_index,
        block_size_m=size, block_mass_kg=float(old.body_mass[old.body('cube').id]),
        forward_lift_deg=float(lift_deg), action_start_s=float(manifest['scene']['whip']['strike_start_s']),
        rope_mass_factor=float(rope_mass_factor),
        minimum_hit_impulse_ns=1e-4, target_position_tolerance_m=.025,
        remaining_stack_stability_required=False,
        criterion='Rope force contact on the selected block while it is still near its original stack position')
    manifest['xml_sha256'] = hashlib.sha256(scene.read_bytes()).hexdigest()
    scene.with_suffix('.json').write_text(json.dumps(manifest, indent=2)+'\n')
    return scene, manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=DEFAULT_SOURCE)
    parser.add_argument('--output', type=Path, default=ROOT/'build/stacked_middle_01/manual/run.json')
    parser.add_argument('--target-index', type=int, default=3)
    parser.add_argument('--lift-deg', type=float, default=6.)
    parser.add_argument('--rope-mass-factor', type=float, default=1.)
    parser.add_argument('--build-only', action='store_true')
    args = parser.parse_args()
    scene, _ = build_stacked_scene(args.source, args.output.with_name('candidate.json'),
                                   args.target_index, args.lift_deg, args.rope_mass_factor)
    if args.build_only:
        print(scene)
        return
    report = run_scene(scene, args.output, headless=True, record_frames=True,
                       seed=20261109, observer_factory=StackHitMonitor)
    print(json.dumps(dict(valid=report['numerically_valid'], completed=report['completed'],
                          target_hit=report['stacked_target_hit_success'], outcome=report['outcome'])))


if __name__ == '__main__':
    main()
