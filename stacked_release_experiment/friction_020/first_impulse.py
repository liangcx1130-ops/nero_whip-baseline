"""Measure the first loaded rope-to-target contact at the native simulation step."""
import json

import mujoco
import numpy as np

from compare import OUTPUT
from run_task import run_scene
from tasks.common import force_on_geom

CASE = OUTPUT / 'mu020_200us'
START = 5.64
STOP = 5.76
MIN_NORMAL_N = .001


class FirstContactAudit:
    def __init__(self, model, data, manifest, controller, physics, output):
        self.model = model
        self.dt = float(model.opt.timestep)
        self.rope = set(map(int, physics.geoms))
        self.target = model.geom('cube_geom').id
        self.local_force = np.zeros(6)
        self.samples = []

    def update(self, data, pre_qpos, pre_qvel, target, step):
        time = float(data.time) - self.dt
        if time < START:
            return
        force = np.zeros(3)
        normal = 0.
        segments = []
        for index, contact in enumerate(data.contact):
            first, second = map(int, contact.geom)
            if self.target not in (first, second):
                continue
            other = second if first == self.target else first
            if other not in self.rope:
                continue
            mujoco.mj_contactForce(self.model, data, index, self.local_force)
            force += force_on_geom(contact, self.local_force, self.target)
            normal += max(0., float(self.local_force[0]))
            if self.local_force[0] >= MIN_NORMAL_N:
                segments.append(self.model.geom(other).name)
        self.samples.append(dict(time_s=time, force_world_n=force.tolist(),
                                 normal_force_n=normal, active_segments=segments))

    def finish(self, data, report):
        first = next(i for i, row in enumerate(self.samples) if row['active_segments'])
        end = next(i for i in range(first + 1, len(self.samples))
                   if not self.samples[i]['active_segments'])
        contact = self.samples[first:end]
        first_time = contact[0]['time_s']
        report['native_first_contact'] = dict(
            timestep_s=self.dt, first_step=contact[0], contiguous_steps=len(contact),
            active_threshold_n=MIN_NORMAL_N,
            first_step_impulse_world_ns=(self.dt * np.asarray(contact[0]['force_world_n'])).tolist(),
            first_step_normal_impulse_ns=self.dt * contact[0]['normal_force_n'],
            first_episode_impulse_world_ns=(
                self.dt * np.sum([row['force_world_n'] for row in contact], axis=0)).tolist(),
            impulse_first_50ms_world_ns=(
                self.dt * np.sum([row['force_world_n'] for row in self.samples[first:]
                                  if row['time_s'] - first_time < .05], axis=0)).tolist(),
            first_episode_samples=contact,
        )


def main():
    original = json.loads((CASE / 'run.json').read_text())
    folder = OUTPUT / 'first_contact'
    folder.mkdir(exist_ok=False)
    run = run_scene(CASE / 'input.scene.xml', folder / 'run.json', duration=STOP,
                    headless=True, seed=original['seed'], observer_factory=FirstContactAudit)
    assert run['numerically_valid'] and run['completed'], run['outcome']
    result = run['native_first_contact']
    old_contact = original['stack_hit_audit']['blocks']['3']['first_contact']
    assert abs(result['first_step']['time_s'] - old_contact['time_s']) < 1e-10
    assert old_contact['rope_geom'] in result['first_step']['active_segments']
    expected = original['short_impact_audit']['windows_s']['0.05']['rope_impulse']
    np.testing.assert_allclose(result['impulse_first_50ms_world_ns'], expected, atol=1e-10, rtol=0.)
    (folder / 'summary.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({k: v for k, v in result.items() if k != 'first_episode_samples'}, indent=2))


if __name__ == '__main__':
    main()
