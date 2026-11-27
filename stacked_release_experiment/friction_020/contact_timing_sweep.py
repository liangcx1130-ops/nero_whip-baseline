"""Measure early rope contact under small rigid offsets of the five-block stack."""
from concurrent.futures import ProcessPoolExecutor
import csv
import hashlib
import json
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from capture_target_load import TargetLoadAudit
from compare import OUTPUT, snapshot_scene, run_scene
from upper_contact import BASELINE, UpperContactAudit

DEST = OUTPUT / 'contact_timing'


class TimingAudit(UpperContactAudit):
    def __init__(self, model, data, manifest, controller, physics, output):
        super().__init__(model, data, manifest, controller, physics, output)
        self.load = TargetLoadAudit(model, data, manifest, controller, physics, output)
        self.motion = []

    def update(self, data, pre_qpos, pre_qvel, target, step):
        super().update(data, pre_qpos, pre_qvel, target, step)
        self.load.update(data, pre_qpos, pre_qvel, target, step)
        if step % self.stride or float(data.time) < 5.25:
            return
        centers = data.geom_xpos[self.geom_ids[2:]]
        matrices = data.geom_xmat[self.geom_ids[2:]].reshape(3, 3, 3)
        tilt = np.rad2deg(np.arccos(np.clip(matrices[:, 2, 2], -1., 1.)))
        self.motion.append([float(data.time) - self.model.opt.timestep, *centers.ravel(), *tilt])

    def finish(self, data, report):
        super().finish(data, report)
        wrench = np.asarray(self.load.rows)
        with self.output.with_name('native_load.csv').open('w', newline='') as stream:
            writer = csv.writer(stream)
            writer.writerow(['time_s','normal_n','fx_n','fy_n','fz_n','tx_nm','ty_nm','tz_nm'])
            writer.writerows(wrench)
        motion = np.asarray(self.motion)
        with self.output.with_name('motion.csv').open('w', newline='') as stream:
            writer = csv.writer(stream)
            writer.writerow(['time_s', *(f'layer{layer}_{axis}_m' for layer in (3,4,5)
                                         for axis in 'xyz'), 'layer3_tilt_deg',
                             'layer4_tilt_deg', 'layer5_tilt_deg'])
            writer.writerows(motion)
        contacts = report['stack_hit_audit']['blocks']
        record = contacts[3]['first_contact']
        if record is None:
            report['timing_study'] = dict(hit=False)
            return
        hit = record['time_s']
        dt = self.model.opt.timestep
        active = np.flatnonzero(wrench[:, 1] >= .001)
        assert abs(wrench[active[0], 0] - hit) < 1e-10, (wrench[active[0], 0], hit)
        elapsed = motion[:, 0] - hit
        centers = motion[:, 1:10].reshape(-1, 3, 3)
        initial = np.array([np.interp(hit, motion[:, 0], centers[:, layer, i])
                            for layer in range(3) for i in range(3)]).reshape(3, 3)
        drift = np.linalg.norm(centers[:, :, :2] - initial[:, :2], axis=2)
        progress_x = initial[0, 0] - centers[:, 0, 0]
        starts = {}
        for metric, values, threshold in [
            ('target_5mm_along_minus_x', progress_x, .005),
            ('layer4_5mm_horizontal', drift[:, 1], .005),
            ('layer5_5mm_horizontal', drift[:, 2], .005),
            ('layer4_5deg', motion[:, 11], 5.),
            ('layer5_5deg', motion[:, 12], 5.),
        ]:
            passed = np.flatnonzero((elapsed >= 0.) & (values >= threshold))
            starts[metric] = float(elapsed[passed[0]] * 1000) if passed.size else None
        end_first = next((index for index in range(active[0]+1, len(wrench))
                          if wrench[index, 1] < .001), len(wrench))
        windows = {}
        for ms in (10, 25, 50, 200):
            start = active[0]
            interval = wrench[start:start+round(ms / (1000 * dt))]
            displacement = np.array([np.interp(hit + ms/1000, motion[:, 0], centers[:, 0, i])
                                     for i in range(3)]) - initial[0]
            windows[str(ms)] = dict(
                target_impulse_xyz_ns=(interval[:, 2:5].sum(axis=0) * dt).tolist(),
                target_angular_impulse_xyz_nms=(interval[:, 5:].sum(axis=0) * dt).tolist(),
                target_displacement_xyz_mm=(displacement * 1000).tolist(),
                target_tilt_deg=float(np.interp(hit + ms/1000, motion[:, 0], motion[:, 10])))
        report['timing_study'] = dict(
            hit=True, first_hit_s=hit,
            first_effective_contact_duration_ms=(end_first-active[0])*dt*1000,
            target_contact_span_ms=(wrench[active[-1], 0]-hit)*1000,
            hit_position_relative_to_target_center_mm=(
                1000 * (np.asarray(record['point_m']) - record['block_center_m'])).tolist(),
            contact_times_relative_ms={layer: ((item['first_contact']['time_s']-hit)*1000
                if item['first_contact'] else None) for layer,item in contacts.items()},
            starts_ms=starts, windows=windows)


def run_case(offset_mm):
    folder = DEST / f'x{offset_mm:+g}mm'
    folder.mkdir(exist_ok=True)
    if (folder / 'run.json').exists():
        raise FileExistsError(folder / 'run.json')
    source, manifest = snapshot_scene(BASELINE / 'input.scene.xml', folder / 'input.json')
    if offset_mm:
        model = mujoco.MjModel.from_xml_path(str(source))
        tree = ET.parse(source)
        key = tree.find("keyframe/key[@name='initial']")
        qpos = np.fromstring(key.get('qpos'), sep=' ')
        expected = qpos.copy()
        joints = [model.joint(block['joint']).id for block in manifest['stacked_whip']['blocks']]
        starts = model.jnt_qposadr[joints]
        qpos[starts] += offset_mm / 1000
        np.testing.assert_allclose(qpos[starts]-expected[starts], offset_mm/1000)
        key.set('qpos', ' '.join(format(v, '.17g') for v in qpos))
        tree.write(source, encoding='utf-8', xml_declaration=True)
    manifest['disable_upper_rope_contacts'] = False
    manifest['initial_stack_offset_x_mm'] = offset_mm
    manifest['xml_sha256'] = hashlib.sha256(source.read_bytes()).hexdigest()
    source.with_suffix('.json').write_text(json.dumps(manifest, indent=2) + '\n')
    report = run_scene(source, folder / 'run.json', headless=True, seed=20261109,
                       record_frames=True, observer_factory=TimingAudit)
    assert report['numerically_valid'] and report['completed'], report['outcome']
    print(offset_mm, json.dumps(report['timing_study']), flush=True)


if __name__ == '__main__':
    DEST.mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=3) as pool:
        list(pool.map(run_case, (-2., 0., 2.)))
