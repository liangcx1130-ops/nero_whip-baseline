"""Capture the measured rope wrench on block 3 at every native simulation step."""
import argparse
import json
from pathlib import Path

import mujoco
import numpy as np

from compare import OUTPUT, run_scene
from tasks.common import force_on_geom

BASE = OUTPUT / 'mu020_200us'
OUT = OUTPUT / 'target_only'
START = 5.64


class TargetLoadAudit:
    def __init__(self, model, data, manifest, controller, physics, output):
        self.model = model
        self.timestep = float(model.opt.timestep)
        self.blocks = manifest['stacked_whip']['blocks']
        joints = [model.joint(block['joint']).id for block in self.blocks]
        self.qpos = model.jnt_qposadr[joints, None] + np.arange(7)
        self.qvel = model.jnt_dofadr[joints, None] + np.arange(6)
        self.target = model.geom(self.blocks[2]['geom']).id
        self.target_body = model.geom_bodyid[self.target]
        self.rope = set(map(int, physics.geoms))
        self.force = np.zeros(6)
        self.initial = None
        self.rows = []

    def update(self, data, pre_qpos, pre_qvel, target, step):
        timestamp = float(data.time) - self.timestep
        if step < round(START / self.timestep):
            return
        if self.initial is None:
            self.initial = dict(qpos=pre_qpos[self.qpos], qvel=pre_qvel[self.qvel])
        wrench = np.zeros(6)
        normal = 0.
        for index, contact in enumerate(data.contact):
            a, b = map(int, contact.geom)
            other = b if a == self.target else a if b == self.target else None
            if other not in self.rope:
                continue
            mujoco.mj_contactForce(self.model, data, index, self.force)
            force = force_on_geom(contact, self.force, self.target)
            signed_torque = (1. if b == self.target else -1.) * (
                contact.frame.reshape(3, 3).T @ self.force[3:])
            wrench[:3] += force
            wrench[3:] += np.cross(contact.pos - data.xipos[self.target_body], force) + signed_torque
            if self.force[0] >= .001:
                normal += float(self.force[0])
        self.rows.append([timestamp, normal, *wrench])

    def finish(self, data, report):
        report['capture_steps'] = len(self.rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=OUT)
    destination = parser.parse_args().output_dir
    destination.mkdir(parents=True, exist_ok=True)
    if (destination / 'target_load.npz').exists():
        raise FileExistsError('Use a fresh output directory for another capture')
    baseline = json.loads((BASE / 'run.json').read_text())
    observers = []
    def make_observer(*args):
        observers.append(TargetLoadAudit(*args))
        return observers[-1]

    report = run_scene(BASE / 'input.scene.xml', destination / 'capture.json',
                       seed=baseline['seed'], headless=True, observer_factory=make_observer)
    assert report['numerically_valid'] and report['completed']
    audit = observers[0]
    rows = np.asarray(audit.rows)
    dt = audit.timestep
    assert np.isfinite(rows).all()
    np.testing.assert_allclose(np.diff(rows[:, 0]), dt, rtol=0., atol=1e-12)
    first = np.flatnonzero(rows[:, 1] >= .001)[0]
    first_time = rows[first, 0]
    expected_time = baseline['stack_hit_audit']['blocks']['3']['first_contact']['time_s']
    np.testing.assert_allclose(first_time, expected_time, atol=1e-10, rtol=0.)
    for window, expected in baseline['short_impact_audit']['windows_s'].items():
        measured = rows[(rows[:, 0] >= first_time) & (rows[:, 0] - first_time < float(window)), 2:5]
        np.testing.assert_allclose(measured.sum(axis=0) * dt, expected['rope_impulse'], atol=1e-10, rtol=0.)
    assert np.max(abs(rows[-round(.5 / dt):, 2:])) < 1e-10
    np.savez_compressed(destination / 'target_load.npz', time_s=rows[:, 0], normal_n=rows[:, 1],
                        wrench_world=rows[:, 2:], timestep_s=dt, **audit.initial)
    expected_normal = baseline['stack_hit_audit']['blocks']['3']['normal_impulse_ns']
    np.testing.assert_allclose(rows[:, 1].sum() * dt, expected_normal, atol=1e-10, rtol=0.)
    last = np.flatnonzero(rows[:, 1] >= .001)[-1]
    print(f'Captured {len(rows)} steps. Loaded contact from {first_time:.4f} to {rows[last, 0]:.4f} s.')


if __name__ == '__main__':
    main()
