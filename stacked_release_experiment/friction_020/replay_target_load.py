"""Replay the recorded wrench on layer 3 in the 3D, five-block-only scene."""
import csv
from copy import deepcopy
import json
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from capture_target_load import BASE, OUT

KEEP = [0, 1, 3, 4]
SAMPLE_S = .001


def footprints_disjoint(target, other, centers, horizontal_half_edges):
    """Test the projected box footprints using their edge normals."""
    target_edges = horizontal_half_edges[target]
    other_edges = horizontal_half_edges[other]
    edges = np.concatenate((target_edges, other_edges), axis=0)
    normals = np.column_stack((-edges[:, 1], edges[:, 0]))
    center_distance = abs(normals @ (centers[target, :2] - centers[other, :2]))
    radii = abs(normals @ target_edges.T).sum(axis=1) + abs(normals @ other_edges.T).sum(axis=1)
    return bool(np.any(center_distance - radii > 1e-12))


def make_stack_scene():
    source = ET.parse(BASE / 'input.scene.xml').getroot()
    manifest = json.loads((BASE / 'input.scene.json').read_text())
    blocks = manifest['stacked_whip']['blocks']
    scene = ET.Element('mujoco', model='wrench_replay_five_blocks')
    for tag in ('compiler', 'option', 'visual'):
        scene.append(deepcopy(source.find(tag)))
    body_names = {'ground', 'table', 'target_pedestal', *(block['body'] for block in blocks)}
    world = ET.SubElement(scene, 'worldbody')
    for node in source.find('worldbody'):
        if node.tag == 'light' or node.get('name') in body_names:
            world.append(deepcopy(node))
    geoms = {block['geom'] for block in blocks}
    contacts = ET.SubElement(scene, 'contact')
    for pair in source.findall('contact/pair'):
        if {pair.get('geom1'), pair.get('geom2')} <= geoms:
            contacts.append(deepcopy(pair))
    assert len(contacts) == 10
    tree = ET.ElementTree(scene)
    ET.indent(tree)
    filename = OUT / 'stack.scene.xml'
    tree.write(filename, encoding='utf-8', xml_declaration=True)
    return mujoco.MjModel.from_xml_path(str(filename)), blocks


class StackOutcome:
    def __init__(self, model, blocks, initial):
        self.model = model
        self.geoms = [model.geom(block['geom']).id for block in blocks]
        self.initial = initial
        self.rest_z = initial[KEEP, 2].copy()
        self.rest_z[2:] -= 2 * model.geom_size[self.geoms[2], 2]
        pedestal = model.geom('target_pedestal').id
        self.pedestal_top = model.geom_pos[pedestal, 2] + model.geom_size[pedestal, 2]
        self.support_pairs = [frozenset(pair) for pair in zip(
            [pedestal, self.geoms[0], self.geoms[1], self.geoms[3]],
            [self.geoms[i] for i in KEEP])]
        self.force = np.zeros(6)

    def sample(self, timestamp, data, velocities):
        geom_set = set(self.geoms)
        target = self.geoms[2]
        support = set()
        target_touches = False
        for i, contact in enumerate(data.contact):
            pair = frozenset(map(int, contact.geom))
            target_touches |= target in pair and pair <= geom_set
            if pair in self.support_pairs and abs(contact.frame[2]) > .7:
                mujoco.mj_contactForce(self.model, data, i, self.force)
                if self.force[0] > .001:
                    support.add(pair)
        centers = data.geom_xpos[self.geoms]
        rotation = data.geom_xmat[self.geoms].reshape(-1, 3, 3)
        half_edges = rotation * self.model.geom_size[self.geoms, None, :]
        half_extent = abs(half_edges).sum(axis=2)
        horizontal_half_edges = half_edges[:, :2, :].transpose(0, 2, 1)
        separated = not target_touches and all(
            footprints_disjoint(2, other, centers, horizontal_half_edges) for other in KEEP)
        tilt = np.rad2deg(np.arccos(np.clip(rotation[:, 2, 2], -1., 1.)))
        linear = np.linalg.norm(velocities[:, :3], axis=1)
        angular = np.linalg.norm(velocities[:, 3:], axis=1)
        drift = np.linalg.norm(centers[:, :2] - self.initial[:, :2], axis=1)
        base_bottom = centers[0, 2] - half_extent[0, 2]
        stable = bool(separated and set(self.support_pairs[1:]) <= support
                      and abs(base_bottom - self.pedestal_top) <= .0001
                      and np.max(abs(centers[KEEP, 2] - self.rest_z)) <= .002
                      and max(tilt[KEEP]) <= 5 and max(linear[KEEP]) < .02 and max(angular[KEEP]) < .1)
        row = dict(time_s=timestamp, extracted_geometry=separated, restack=stable,
                   pedestal_support=self.support_pairs[0] in support,
                   layer4_on_2=self.support_pairs[2] in support,
                   layer5_on_4=self.support_pairs[3] in support)
        for i, layer in enumerate((3, 4, 5), start=2):
            row.update({f'layer{layer}_x_m': float(centers[i, 0]),
                        f'layer{layer}_y_m': float(centers[i, 1]),
                        f'layer{layer}_z_m': float(centers[i, 2]),
                        f'layer{layer}_drift_mm': float(drift[i] * 1000),
                        f'layer{layer}_tilt_deg': float(tilt[i]),
                        f'layer{layer}_speed_m_s': float(linear[i]),
                        f'layer{layer}_angular_speed_rad_s': float(angular[i])})
        return row


def main():
    with np.load(OUT / 'target_load.npz', allow_pickle=False) as archive:
        data_in = dict(archive)
    model, blocks = make_stack_scene()
    timestep = float(data_in['timestep_s'])
    assert abs(model.opt.timestep - timestep) < 1e-12
    data = mujoco.MjData(model)
    joints = [model.joint(block['joint']).id for block in blocks]
    qpos = model.jnt_qposadr[joints, None] + np.arange(7)
    qvel = model.jnt_dofadr[joints, None] + np.arange(6)
    data.qpos[qpos] = data_in['qpos']
    data.qvel[qvel] = data_in['qvel']
    mujoco.mj_forward(model, data)
    initial = data.geom_xpos[[model.geom(block['geom']).id for block in blocks]].copy()
    np.testing.assert_allclose(initial, data_in['qpos'][:, :3], rtol=0., atol=1e-10)
    outcome = StackOutcome(model, blocks, initial)
    target_body = model.body(blocks[2]['body']).id
    rows, poses, pose_times = [], [], []
    stride = round(SAMPLE_S / timestep)
    for step, (timestamp, wrench) in enumerate(zip(data_in['time_s'], data_in['wrench_world'])):
        take_sample = step % stride == 0
        if take_sample:
            velocities = data.qvel[qvel].copy()
            if step % (20 * stride) == 0:
                poses.append(data.qpos.copy())
                pose_times.append(timestamp)
        data.xfrc_applied[target_body] = wrench
        mujoco.mj_step(model, data)
        if take_sample:
            rows.append(outcome.sample(timestamp, data, velocities))
    assert np.all(data.warning.number == 0) and np.isfinite(data.qpos).all()
    assert np.all(data.xfrc_applied[np.arange(model.nbody) != target_body] == 0)
    final_window = rows[-round(.5 / SAMPLE_S):]
    gap_window = rows[-round(.2 / SAMPLE_S):]
    support_fraction = sum(row['pedestal_support'] for row in final_window) / len(final_window)
    restacked = all(row['restack'] for row in final_window) and support_fraction >= .75
    last_fail = next((i for i in range(len(rows)-1, -1, -1) if not rows[i]['extracted_geometry']), -1)
    first_hit = float(data_in['time_s'][np.flatnonzero(data_in['normal_n'] >= .001)[0]])
    first_separation = next((row['time_s'] for row in rows if row['extracted_geometry']), None)
    sustained_start = (rows[last_fail + 1]['time_s'] if last_fail + 1 < len(rows) else None)
    layers = {}
    for i in (4, 5):
        earliest_tilt = next((row['time_s'] for row in rows if row[f'layer{i}_tilt_deg'] > 5), None)
        earliest_drift = next((row['time_s'] for row in rows if row[f'layer{i}_drift_mm'] > 5), None)
        layers[str(i)] = dict(first_tilt_over_5deg_s=earliest_tilt, first_drift_over_5mm_s=earliest_drift,
                              peak_tilt_deg=max(row[f'layer{i}_tilt_deg'] for row in rows),
                              peak_drift_mm=max(row[f'layer{i}_drift_mm'] for row in rows))
    result = dict(timestep_s=timestep, start_time_s=float(data_in['time_s'][0]), first_hit_time_s=first_hit,
                  measured_rope_wrench_steps=len(data_in['time_s']),
                  first_horizontal_separation_s=first_separation,
                  first_horizontal_separation_sample=next((row for row in rows if row['extracted_geometry']), None),
                  sustained_separation_start_s=sustained_start,
                  separated_last_200ms=all(row['extracted_geometry'] for row in gap_window),
                  restacked_last_500ms=restacked, pedestal_support_fraction=support_fraction,
                  upper_layers=layers, final_sample=rows[-1])
    (OUT / 'replay_summary.json').write_text(json.dumps(result, indent=2) + '\n')
    with (OUT / 'replay_trace.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    np.savez_compressed(OUT / 'replay_poses.npz', qpos=poses, times_s=pose_times)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
