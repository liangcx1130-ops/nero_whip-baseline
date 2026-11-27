#!/usr/bin/env python3
"""Short-rope load/unload consistency checks, not real-material calibration."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from control import ROOT, step_checked
from rope_model import RopePhysics, add_rope, load_material


def tensile_probe(name, segment_length=.02, timestep=.0002):
    material = load_material(name)
    material['length_m'] = .4
    root = ET.Element('mujoco')
    ET.SubElement(root, 'option', gravity='0 0 0', timestep=str(timestep), integrator='implicitfast', solver='CG')
    world = ET.SubElement(root, 'worldbody')
    ET.SubElement(world, 'site', name='left_grasp', pos='0 0 1')
    count = int(np.ceil(material['length_m'] / segment_length))
    points = np.column_stack((np.linspace(0, .4, count + 1), np.zeros(count + 1), np.ones(count + 1)))
    add_rope(root, material, points[0], points[-1], 'whip', segment_length, points=points)
    model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding='unicode'))
    data = mujoco.MjData(model)
    physics = RopePhysics(model, material)
    mujoco.mj_forward(model, data)
    samples = []
    for force in (.1, .5, 0.):
        data.xfrc_applied[:] = 0
        data.xfrc_applied[physics.body_ids[-1], 0] = force
        for _ in range(round(.5 / timestep)):
            physics.apply(data)
            step_checked(model, data)
        extension = physics.metrics(data)['extension_m']
        expected = force * (len(physics.body_ids) - 1) * physics.length / material['axial_rigidity_n']
        samples.append({'force_n': force, 'extension_m': extension, 'linear_spring_prediction_m': expected,
                        'consistent': bool(abs(extension - expected) <= max(1e-5, .1 * abs(expected)))})
    return {'material': name, 'segment_length_m': segment_length, 'timestep_s': timestep,
            'passed': all(s['consistent'] for s in samples), 'samples': samples,
            'scope': 'short articulated-model axial load/unload consistency only; bending/friction calibration pending'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT / 'build/verification/physics.json')
    args = parser.parse_args()
    reports = [tensile_probe(name) for name in ('cotton', 'nylon', 'cloth')]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(reports, indent=2), encoding='utf-8')
    print(json.dumps(reports, indent=2))
    if not all(r['passed'] for r in reports):
        raise SystemExit(1)


if __name__ == '__main__':
    main()
