#!/usr/bin/env python3
"""Derive a constant-density whip target variant while retaining a frozen action."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from build_scene import read_scene_manifest, snapshot_scene


def resize_whip_target(source, output, size=.06):
    source, output = Path(source).resolve(), Path(output).resolve()
    original = read_scene_manifest(source)
    if original['task'] != 'whip':
        raise ValueError('Target resizing is limited to whip; retrieve must remain unchanged')
    if not math.isfinite(size) or size <= 0:
        raise ValueError('Cube size must be positive and finite')
    if output.with_suffix('.scene.xml') == source:
        raise ValueError('Choose a new output; input snapshots must be preserved')
    model = mujoco.MjModel.from_xml_path(str(source))
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.key('initial').id)
    mujoco.mj_forward(model, data)
    gid, bid = model.geom('cube_geom').id, model.body('cube').id
    old_size = float(model.geom_size[gid, 0] * 2)
    if model.geom_type[gid] != mujoco.mjtGeom.mjGEOM_BOX or not np.allclose(model.geom_size[gid], old_size / 2):
        raise ValueError('Expected a cubic box target')
    if model.body_parentid[bid] != 0:
        raise ValueError('Expected a world-parented cube')
    mass = float(model.body_mass[bid]) * (size / old_size)**3
    center = data.xpos[bid].copy()
    center[2] += (size - old_size) / 2  # Keep its bottom on the same pedestal.
    tree = ET.parse(source)
    body = tree.getroot().find(".//body[@name='cube']")
    if body.find('inertial') is not None:
        raise ValueError('Expected geometry-derived cube inertia')
    scene, manifest = snapshot_scene(source, output)
    tree = ET.parse(scene)
    body = tree.getroot().find(".//body[@name='cube']")
    body.set('pos', ' '.join(map(str, center)))
    geom = body.find("geom[@name='cube_geom']")
    geom.set('size', ' '.join([str(size / 2)] * 3))
    geom.set('mass', str(mass))
    cube_q = model.jnt_qposadr[model.joint('cube_free').id]
    data.qpos[cube_q:cube_q + 3] = center
    tree.getroot().find("keyframe/key[@name='initial']").set('qpos', ' '.join(map(str, data.qpos)))
    tree.write(scene, encoding='utf-8', xml_declaration=True)
    config = manifest['scene']
    config.update(cube_size_m=size, cube_mass_kg=mass, cube_position_m=center.tolist())
    config['whip'].update(cube_size_m=size, cube_mass_kg=mass)
    manifest['target_resize'] = {'source_scene': str(source), 'source_scene_sha256': original['xml_sha256'],
                                 'previous_size_m': old_size, 'previous_mass_kg': float(model.body_mass[bid]),
                                 'size_m': size, 'mass_kg': mass, 'density_kg_m3': mass / size**3,
                                 'bottom_height_preserved': True, 'trajectory_and_limits_changed': False}
    manifest['status'] = 'resized target; requires new physics validation'
    manifest['xml_sha256'] = hashlib.sha256(scene.read_bytes()).hexdigest()
    scene.with_suffix('.json').write_text(json.dumps(manifest, indent=2) + '\n')
    # Compile the exact artifact, including the new geometry-derived inertia.
    mujoco.MjModel.from_xml_path(str(scene))
    return scene


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scene', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--size', type=float, default=.06)
    args = parser.parse_args()
    print(resize_whip_target(args.scene, args.output, args.size))


if __name__ == '__main__':
    main()
