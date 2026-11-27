"""Compare the same offline run with and without rope contacts on layers 4 and 5."""
import csv
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from compare import FrictionAudit, OUTPUT, snapshot_scene, run_scene
from tasks.common import force_on_geom

BASELINE = OUTPUT / 'mu020_200us'
DESTINATION = OUTPUT / 'upper_contact'
SAMPLE = .001


class UpperContactAudit(FrictionAudit):
    def __init__(self, model, data, manifest, controller, physics, output):
        super().__init__(model, data, manifest, controller, physics, output)
        self.upper = [model.geom(block['geom']).id for block in self.blocks if block['layer'] in (4, 5)]
        self.geom_ids = [model.geom(block['geom']).id for block in self.blocks]
        self.keep = [0, 1, 3, 4]
        self.dof = np.array([model.jnt_dofadr[model.joint(block['joint']).id] for block in self.blocks])
        self.origins = np.array([block['initial_center_m'] for block in self.blocks])
        self.expected_z = self.origins[self.keep, 2].copy()
        self.expected_z[2:] -= self.settings['block_size_m']
        self.support = [frozenset(pair) for pair in zip(
            [self.pedestal, self.geom_ids[0], self.geom_ids[1], self.geom_ids[3]],
            [self.geom_ids[i] for i in self.keep])]
        self.upper_impulse = np.zeros((2, 3))
        self.upper_angular_impulse = np.zeros((2, 3))
        self.native = np.zeros(6)
        self.samples = []
        self.stride = round(SAMPLE / model.opt.timestep)
        self.disable = manifest['disable_upper_rope_contacts']

    def update(self, data, pre_qpos, pre_qvel, target, step):
        super().update(data, pre_qpos, pre_qvel, target, step)
        timestamp = float(data.time) - self.model.opt.timestep
        if timestamp < 5.25:
            return
        sample = step % self.stride == 0
        supporting = set()
        target_touches_stack = False
        for index, contact in enumerate(data.contact):
            a, b = map(int, contact.geom)
            geom = a if a in self.upper else b if b in self.upper else None
            if geom is not None and (b if geom == a else a) in self.rope:
                assert not self.disable, 'A disabled upper-layer contact was generated'
                mujoco.mj_contactForce(self.model, data, index, self.native)
                world = force_on_geom(contact, self.native, geom)
                i = self.upper.index(geom)
                dt = self.model.opt.timestep
                center = data.xipos[self.model.geom_bodyid[geom]]
                torque_sign = 1. if geom == b else -1.
                torque = torque_sign * (contact.frame.reshape(3, 3).T @ self.native[3:])
                self.upper_impulse[i] += dt * world
                self.upper_angular_impulse[i] += dt * (np.cross(contact.pos - center, world) + torque)
            if sample:
                pair = frozenset((a, b))
                if self.target_geom in pair and pair <= self.wood:
                    target_touches_stack = True
                if pair in self.support and abs(contact.frame[2]) > .7:
                    mujoco.mj_contactForce(self.model, data, index, self.native)
                    if self.native[0] > .001:
                        supporting.add(pair)
        if not sample:
            return

        centers = data.geom_xpos[self.geom_ids]
        matrices = data.geom_xmat[self.geom_ids].reshape(-1, 3, 3)
        half_extent = (abs(matrices) @ self.model.geom_size[self.geom_ids, :, None])[:, :, 0]
        lower, upper = centers[:, :2] - half_extent[:, :2], centers[:, :2] + half_extent[:, :2]
        gap = max(max(lower[2] - upper[self.keep].max(axis=0)),
                  max(lower[self.keep].min(axis=0) - upper[2]))
        separated = bool(gap > 0. and not target_touches_stack)
        tilt = np.rad2deg(np.arccos(np.clip(matrices[:, 2, 2], -1., 1.)))
        velocities = pre_qvel[self.dof[:, None] + np.arange(6)]
        linear = np.linalg.norm(velocities[self.keep, :3], axis=1)
        angular = np.linalg.norm(velocities[self.keep, 3:], axis=1)
        drift = np.linalg.norm(centers[self.keep, :2] - self.origins[self.keep, :2], axis=1)
        alignment = np.linalg.norm(np.diff(centers[self.keep, :2], axis=0), axis=1)
        base_height = centers[0, 2] - half_extent[0, 2]
        pedestal_top = self.model.geom_pos[self.pedestal, 2] + self.model.geom_size[self.pedestal, 2]
        stable = bool(separated and all(pair in supporting for pair in self.support[1:])
                      and abs(base_height - pedestal_top) <= .0001
                      and np.max(abs(centers[self.keep, 2] - self.expected_z)) <= .002
                      and np.max(tilt[self.keep]) <= 5. and max(linear) < .02 and max(angular) < .1)
        self.samples.append(dict(time_s=timestamp, separated=separated, stable=stable,
                                 pedestal_support=self.support[0] in supporting,
                                 aligned=bool(stable and max(drift) <= .005 and max(alignment) <= .005),
                                 max_remaining_drift_mm=float(max(drift) * 1000),
                                 layer4_tilt_deg=float(tilt[3]), layer5_tilt_deg=float(tilt[4]),
                                 layer4_z_m=float(centers[3, 2]), layer5_z_m=float(centers[4, 2])))

    def finish(self, data, report):
        super().finish(data, report)
        final = self.samples[-round(.5 / SAMPLE):]
        final_200ms = final[-round(.2 / SAMPLE):]
        support_fraction = sum(row['pedestal_support'] for row in final) / len(final)
        restacked = (len(final) == round(.5 / SAMPLE) and support_fraction >= .75
                     and all(row['stable'] for row in final))
        first_separation = next((row['time_s'] for row in self.samples if row['separated']), None)
        report['upper_contact_audit'] = dict(
            enabled=not self.disable, rope_impulse_world_ns=self.upper_impulse.tolist(),
            rope_angular_impulse_world_nms=self.upper_angular_impulse.tolist(),
            first_geometric_separation_s=first_separation,
            separated_last_200ms=all(row['separated'] for row in final_200ms),
            restacked_last_500ms=restacked, pedestal_support_fraction=support_fraction,
            aligned_5mm=restacked and all(row['aligned'] for row in final),
            final_sample=final[-1])
        with self.output.with_name('upper_trace.csv').open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=self.samples[0])
            writer.writeheader()
            writer.writerows(self.samples)


def run(disabled):
    name = 'excluded' if disabled else 'original'
    folder = DESTINATION / name
    folder.mkdir()
    source, manifest = snapshot_scene(BASELINE / 'input.scene.xml', folder / 'input.json')
    original_hash = manifest['xml_sha256']
    if disabled:
        tree = ET.parse(source)
        root = tree.getroot()
        exclude = root.find('contact')
        links = [body.get('name') for body in root.findall('.//body')
                 if (body.get('name') or '').removeprefix('rope_').isdigit()
                 and body.get('name').startswith('rope_')]
        assert len(links) == 43
        for link in links:
            for block in ('stack_block_4', 'stack_block_5'):
                ET.SubElement(exclude, 'exclude', body1=link, body2=block)
        tree.write(source, encoding='utf-8', xml_declaration=True)
    manifest['xml_sha256'] = hashlib.sha256(source.read_bytes()).hexdigest()
    if not disabled:
        assert manifest['xml_sha256'] == original_hash
    manifest['disable_upper_rope_contacts'] = disabled
    source.with_suffix('.json').write_text(json.dumps(manifest, indent=2) + '\n')
    report = run_scene(source, folder / 'run.json', headless=True, seed=20261109,
                       record_frames=True, observer_factory=UpperContactAudit)
    assert report['numerically_valid'] and report['completed'], report['outcome']
    print(name, json.dumps(report['upper_contact_audit']), flush=True)


if __name__ == '__main__':
    assert mujoco.__version__ == '4.0.0'
    DESTINATION.mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=2) as pool:
        list(pool.map(run, (False, True)))
