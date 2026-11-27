"""Replay the same fixed trajectory with two wood-to-wood friction settings."""
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
import argparse
import hashlib
import json
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

PROJECT = Path('/home/email/Workspace/rope/nero_mujoco')
OUTPUT = Path(__file__).resolve().parent
SOURCE = PROJECT / 'build/stacked_impulse_01/selected/candidate.scene.xml'
WOOD = ('stack_block_1_geom', 'stack_block_2_geom', 'cube_geom',
        'stack_block_4_geom', 'stack_block_5_geom')
sys.path.insert(0, str(PROJECT))

from build_scene import snapshot_scene
from build.stacked_impulse_01.search import ImpactAudit
from run_task import run_scene


class FrictionAudit(ImpactAudit):
    def __init__(self, model, data, manifest, controller, physics, output):
        super().__init__(model, data, manifest, controller, physics, output)
        self.wood = {model.geom(name).id for name in WOOD}
        self.pedestal = model.geom('target_pedestal').id
        self.values = {'wood_wood': set(), 'wood_pedestal': set(), 'wood_rope': set()}
        self.expected = manifest['wood_comparison_friction']
        self.check_contacts(data)

    def check_contacts(self, data):
        for contact in data.contact:
            pair = set(map(int, contact.geom))
            if pair <= self.wood:
                group, expected = 'wood_wood', self.expected
            elif pair & self.wood and self.pedestal in pair:
                group, expected = 'wood_pedestal', .5
            elif pair & self.wood and pair & self.rope:
                group, expected = 'wood_rope', .5
            else:
                continue
            friction = tuple(map(float, contact.friction[:2]))
            if not np.allclose(friction, expected, rtol=0., atol=1e-12):
                raise ValueError(f'{group} friction {friction} differs from {expected}')
            self.values[group].add(friction)

    def update(self, data, pre_qpos, pre_qvel, target, step):
        super().update(data, pre_qpos, pre_qvel, target, step)
        self.check_contacts(data)

    def finish(self, data, report):
        super().finish(data, report)
        report['effective_contact_friction'] = {
            group: sorted(values) for group, values in self.values.items()
        }


def run_case(job):
    output, name, friction, timestep, explicit_pairs = job
    folder = output / name
    folder.mkdir()
    source, manifest = snapshot_scene(SOURCE, folder / 'input.json')
    tree = ET.parse(source)
    root = tree.getroot()
    root.find('option').set('timestep', str(timestep))
    if explicit_pairs:
        # Explicit wood pairs preserve the original geom friction for wood/rope
        # and wood/pedestal contacts.
        for first, second in combinations(WOOD, 2):
            ET.SubElement(root.find('contact'), 'pair', geom1=first, geom2=second,
                          condim='3', friction=f'{friction} {friction} .005 .0001 .0001',
                          solref='.001 1', solimp='.98 .995 .0001 .5 2',
                          margin='0', gap='0')
    tree.write(source, encoding='utf-8', xml_declaration=True)
    manifest['xml_sha256'] = hashlib.sha256(source.read_bytes()).hexdigest()
    manifest['wood_comparison_friction'] = friction
    source.with_suffix('.json').write_text(json.dumps(manifest, indent=2) + '\n')
    result = run_scene(source, folder / 'run.json', headless=True, seed=20261109,
                       record_frames=True, observer_factory=FrictionAudit)
    print(name, result['numerically_valid'], result['completed'],
          result['stacked_target_hit_success'], result['stacked_target_ejected_success'], flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--half-step', action='store_true')
    mode.add_argument('--paired-control', action='store_true')
    parser.add_argument('--output-dir', type=Path, default=OUTPUT)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    assert mujoco.__version__ == '4.0.0'
    if args.half_step:
        jobs = [('mu020_100us', .2, .0001, True)]
    elif args.paired_control:
        jobs = [('mu050_pairs_200us', .5, .0002, True)]
    else:
        jobs = [('mu050_200us', .5, .0002, False), ('mu020_200us', .2, .0002, True)]
    with ProcessPoolExecutor(max_workers=len(jobs)) as pool:
        list(pool.map(run_case, [(args.output_dir, *job) for job in jobs]))
