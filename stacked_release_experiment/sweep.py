"""Measure stable restacking after a one-time velocity change to layer three."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent
SOURCE = Path('/home/email/Workspace/rope/nero_mujoco/build/stacked_impulse_01/selected/run.scene.xml')
LAYERS = ('stack_block_1', 'stack_block_2', 'cube', 'stack_block_4', 'stack_block_5')
REMAINING = [0, 1, 3, 4]
DURATION = 3.0
SETTLE = 5.0
SAMPLE = .001
STABLE_WINDOW = .5
SEPARATION_WINDOW = .2


def make_scene(source):
    original = ET.parse(source).getroot()
    root = ET.Element('mujoco', model='five_block_release')
    for tag in ('compiler', 'option', 'visual'):
        node = original.find(tag)
        if node is not None:
            root.append(node)
    world = ET.SubElement(root, 'worldbody')
    for node in original.find('worldbody'):
        if node.tag == 'light' or node.get('name') in (*LAYERS, 'ground', 'table', 'target_pedestal'):
            world.append(node)
    ET.indent(root)
    path = HERE / 'scene.xml'
    xml = ET.tostring(root, encoding='utf-8', xml_declaration=True)
    if not path.exists() or path.read_bytes() != xml:
        path.write_bytes(xml)
    return path


class Experiment:
    def __init__(self, scene, timestep):
        self.model = mujoco.MjModel.from_xml_path(str(scene))
        self.data = mujoco.MjData(self.model)
        self.substeps = round(SAMPLE / timestep)
        self.bodies = [self.model.body(name).id for name in LAYERS]
        self.dofs = self.model.jnt_dofadr[self.model.body_jntadr[self.bodies]]
        self.velocities = self.dofs[:, None] + np.arange(6)
        self.geoms = self.model.body_geomadr[self.bodies]
        self.pedestal = self.model.geom('target_pedestal').id
        self.pedestal_top = self.model.geom_pos[self.pedestal, 2] + self.model.geom_size[self.pedestal, 2]
        self.target = int(self.geoms[2])
        self.support = [tuple(sorted(pair)) for pair in zip(
            [self.pedestal, *self.geoms[REMAINING][:-1]], self.geoms[REMAINING])]
        self.original_centers = self.model.body_pos[self.bodies].copy()
        self.rest_centers = self.original_centers[REMAINING].copy()
        self.edge = float(2 * self.model.geom_size[self.target, 0])
        self.rest_centers[2:, 2] -= self.edge
        self.force = np.zeros(6)
        settle_step = self.model.opt.timestep
        mujoco.mj_step(self.model, self.data, nstep=round(SETTLE/settle_step))
        mujoco.mj_forward(self.model, self.data)
        self.initial_drift_m = float(np.linalg.norm(
            self.data.xpos[self.bodies] - self.original_centers, axis=1).max())
        if self.initial_drift_m > .002:
            raise RuntimeError(f'Pre-release settling failed: {self.initial_drift_m} m')
        self.initial = self.data.qpos.copy()
        self.model.opt.timestep = timestep

    def run(self, speed, trace=False, pulse_forces=None):
        m, d = self.model, self.data
        mujoco.mj_resetData(m, d)
        d.qpos[:] = self.initial
        d.qvel[self.dofs[2]:self.dofs[2]+6] = [0, speed, 0, 0, 0, 0]
        mujoco.mj_forward(m, d)
        stable_run = aligned_run = clear_run = 0
        first_clear = first_stable = first_landing = None
        first_clear_momentum = None
        early_peak_y_speed = float(speed)
        pulse_step = 0
        rows = []
        if trace:
            rows.append([0., d.xpos[self.bodies].round(6).tolist(),
                         d.xmat[self.bodies].reshape(-1, 3, 3).round(6).tolist()])
        peak_tilt = peak_drift = 0.
        final_window_support_counts = dict.fromkeys(self.support, 0)
        final_window_peak_speed = np.zeros(2)
        expected_pairs = set(self.support)
        block_support = set(self.support[1:])
        remaining_geoms = set(self.geoms[REMAINING])
        valid = True
        positions = d.xpos[self.bodies]
        drift = np.linalg.norm(positions[REMAINING, :2] - self.rest_centers[:, :2], axis=1)
        tilt = np.zeros(len(REMAINING))
        for sample in range(1, round(DURATION / SAMPLE) + 1):
            pulse_steps = 0
            if pulse_forces is not None and pulse_step < len(pulse_forces):
                for force in pulse_forces[pulse_step:pulse_step + self.substeps]:
                    d.xfrc_applied[self.bodies[2], 1] = force
                    mujoco.mj_step(m, d)
                    pulse_steps += 1
                pulse_step += pulse_steps
                if pulse_step == len(pulse_forces):
                    d.xfrc_applied[self.bodies[2], 1] = 0.
            if pulse_steps < self.substeps:
                mujoco.mj_step(m, d, nstep=self.substeps - pulse_steps)
            # Refresh contact forces and kinematics at the integrated sample state.
            mujoco.mj_forward(m, d)
            if np.any(d.warning.number) or not np.isfinite(d.qpos).all() or not np.isfinite(d.qvel).all():
                valid = False
                break
            positions = d.xpos[self.bodies]
            rotations = d.xmat[self.bodies].reshape(-1, 3, 3)
            keep = positions[REMAINING]
            tilt = np.degrees(np.arccos(np.clip(rotations[REMAINING, 2, 2], -1, 1)))
            drift = np.linalg.norm(keep[:, :2] - self.rest_centers[:, :2], axis=1)
            peak_drift = max(peak_drift, float(drift.max()))
            peak_tilt = max(peak_tilt, float(tilt.max()))
            target_bounds = positions[2, 1] - self.edge / 2 * abs(rotations[2, 1]).sum()
            stack_bounds = max(keep[:, 1] + self.edge / 2 * abs(rotations[REMAINING, 1]).sum(axis=1))
            support = set()
            target_contact = False
            for index, contact in enumerate(d.contact):
                pair = tuple(sorted((int(contact.geom1), int(contact.geom2))))
                if self.target in pair and remaining_geoms.intersection(pair):
                    target_contact = True
                if pair in expected_pairs and abs(contact.frame[2]) > .7:
                    mujoco.mj_contactForce(m, d, index, self.force)
                    if self.force[0] > .001:
                        support.add(pair)
            clear = target_bounds > stack_bounds and not target_contact
            y_speed = float(d.qvel[self.dofs[2] + 1])
            if sample <= round(.2 / SAMPLE):
                early_peak_y_speed = max(early_peak_y_speed, y_speed)
            if clear and first_clear is None:
                first_clear = sample * SAMPLE
                first_clear_momentum = float(self.model.body_mass[self.bodies[2]] * y_speed)
            clear_run = clear_run + 1 if clear else 0
            if self.support[2] in support and first_landing is None:
                first_landing = sample * SAMPLE
            velocities = d.qvel[self.velocities[REMAINING]]
            linear_speed = np.linalg.norm(velocities[:, :3], axis=1).max()
            angular_speed = np.linalg.norm(velocities[:, 3:], axis=1).max()
            if sample > round((DURATION - STABLE_WINDOW) / SAMPLE):
                for pair in support:
                    final_window_support_counts[pair] += 1
                final_window_peak_speed = np.maximum(final_window_peak_speed, [linear_speed, angular_speed])
            relative_offset = np.linalg.norm(np.diff(keep[:, :2], axis=0), axis=1)
            base_bottom = positions[0, 2] - self.edge / 2 * abs(rotations[0, 2]).sum()
            stable = (
                clear and block_support.issubset(support)
                and abs(base_bottom - self.pedestal_top) <= .0001
                and abs(keep[:, 2] - self.rest_centers[:, 2]).max() <= .002
                and tilt.max() <= 5
                and linear_speed < .02 and angular_speed < .1
            )
            stable_run = stable_run + 1 if stable else 0
            aligned = stable and drift.max() <= .005 and relative_offset.max() <= .005
            aligned_run = aligned_run + 1 if aligned else 0
            if stable_run >= round(STABLE_WINDOW / SAMPLE) and first_stable is None:
                first_stable = (sample - stable_run + 1) * SAMPLE
            if trace and sample % 5 == 0:
                rows.append([sample * SAMPLE, positions.round(6).tolist(), rotations.round(6).tolist()])
        pedestal_fraction = final_window_support_counts[self.support[0]] * SAMPLE / STABLE_WINDOW
        success = (valid and stable_run >= round(STABLE_WINDOW / SAMPLE)
                   and clear_run >= round(SEPARATION_WINDOW / SAMPLE) and pedestal_fraction >= .75)
        return dict(speed_m_s=speed, timestep_s=m.opt.timestep, valid=valid, success=bool(success),
                    separated_at_end=bool(valid and clear_run >= round(SEPARATION_WINDOW / SAMPLE)),
                    aligned_5mm=bool(success and aligned_run >= round(STABLE_WINDOW / SAMPLE)),
                    first_clear_s=first_clear, first_layer4_on_2_contact_s=first_landing,
                    early_peak_y_speed_m_s=early_peak_y_speed,
                    first_clear_y_momentum_ns=first_clear_momentum,
                    stable_from_s=(sample - stable_run + 1) * SAMPLE if success else None,
                    earliest_stable_window_start_s=first_stable, final_stable_duration_s=stable_run * SAMPLE,
                    final_separated_duration_s=clear_run * SAMPLE,
                    final_max_drift_mm=float(drift.max()) * 1000,
                    final_max_tilt_deg=float(tilt.max()),
                    peak_max_drift_mm=peak_drift * 1000, peak_max_tilt_deg=peak_tilt,
                    final_window_support_fraction=[count * SAMPLE / STABLE_WINDOW
                                                   for count in final_window_support_counts.values()],
                    final_window_peak_speed=final_window_peak_speed.tolist(),
                    final_centers_m=positions.tolist()), rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=SOURCE)
    parser.add_argument('--label', default='coarse', choices=('coarse', 'fine', 'check'))
    parser.add_argument('--timestep', type=float, default=.0002, choices=(.0002, .0001, .00005))
    parser.add_argument('speeds', type=float, nargs='+')
    args = parser.parse_args()
    if not all(np.isfinite(speed) and speed >= 0 for speed in args.speeds):
        parser.error('speeds must be finite and nonnegative')
    experiment = Experiment(make_scene(args.source), args.timestep)
    results, traces = [], {}
    for speed in args.speeds:
        result, rows = experiment.run(speed, trace=args.label == 'check')
        results.append(result)
        if rows:
            traces[str(speed)] = rows
        print(f"{speed:6.3f}: {'PASS' if result['success'] else 'FAIL'}"
              f"  drift {result['final_max_drift_mm']:6.2f} mm"
              f"  stable {result['final_stable_duration_s']:.3f} s", flush=True)
    tag = f'{args.label}_{round(args.timestep * 1e6)}us'
    metadata = dict(source=str(args.source), source_sha256=hashlib.sha256(args.source.read_bytes()).hexdigest(),
                    mujoco_version=mujoco.__version__,
                    launch_direction_world=[0, 1, 0], settle_s=SETTLE, observe_s=DURATION,
                    settle_uses_scene_timestep=True, rest_velocity_zeroed=True,
                    sample_s=SAMPLE, initial_max_drift_mm=experiment.initial_drift_m * 1000)
    (HERE / f'{tag}.json').write_text(json.dumps(dict(metadata=metadata, results=results), indent=2) + '\n')
    if traces:
        (HERE / f'{tag}_traces.json').write_text(json.dumps(traces, separators=(',', ':')) + '\n')
    with (HERE / f'{tag}.csv').open('w', newline='') as output:
        writer = csv.DictWriter(output, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)


if __name__ == '__main__':
    main()
