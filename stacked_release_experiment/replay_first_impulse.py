"""Apply the measured first-step rope impulse to the stack-only side-view scene."""
import json

import mujoco
import numpy as np

from sweep import DURATION, HERE, STABLE_WINDOW, Experiment


OUTPUT = HERE / 'friction_020'
MEASUREMENT = OUTPUT / 'first_contact' / 'summary.json'


def replay(timestep, impulse, duration):
    experiment = Experiment(HERE / 'scene.xml', timestep)
    model, data = experiment.model, experiment.data
    model.geom_friction[experiment.geoms, 0] = .2
    steps = round(duration / timestep)
    np.testing.assert_allclose(steps * timestep, duration, rtol=0., atol=1e-12)
    forces = np.full(steps, impulse / duration)
    np.testing.assert_allclose(forces.sum() * timestep, impulse, rtol=0., atol=1e-12)
    outcome, trace = experiment.run(0., trace=True, pulse_forces=forces)
    assert outcome['valid'] and trace[-1][0] == DURATION

    positions = np.asarray([sample[1] for sample in trace])
    rotations = np.asarray([sample[2] for sample in trace])
    final_window = np.asarray([sample[0] >= DURATION - STABLE_WINDOW for sample in trace])
    upper_blocks = []
    for layer in (4, 5):
        index = layer - 1
        xy_drift = np.linalg.norm(positions[:, index, :2] - positions[0, index, :2], axis=1)
        final_centers = positions[final_window, index]
        tilt = np.degrees(np.arccos(np.clip(rotations[:, index, 2, 2], -1., 1.)))
        actual_velocity = data.qvel[experiment.velocities[index]]
        contact_pair = {experiment.geoms[index - 1], experiment.geoms[index]}
        contact_force = np.zeros(6)
        supports = 0.
        for contact_index, contact in enumerate(data.contact):
            if set(contact.geom) == contact_pair and abs(contact.frame[2]) > .7:
                mujoco.mj_contactForce(model, data, contact_index, contact_force)
                supports += max(0., float(contact_force[0]))
        upper_blocks.append(dict(
            layer=layer,
            original_support_force_at_end_n=supports,
            peak_horizontal_shift_sampled_mm=1000 * float(xy_drift.max()),
            peak_tilt_sampled_deg=float(tilt.max()),
            movement_range_last_half_second_mm=1000 * float(np.linalg.norm(np.ptp(final_centers, axis=0))),
            final_linear_speed_m_s=float(np.linalg.norm(actual_velocity[:3])),
            final_angular_speed_rad_s=float(np.linalg.norm(actual_velocity[3:])),
        ))
    return dict(
        timestep_s=timestep, applied_y_impulse_ns=impulse,
        max_target_y_shift_sampled_mm=1000 * float(abs(positions[:, 2, 1] - positions[0, 2, 1]).max()),
        upper_blocks=upper_blocks, extraction=outcome,
    )


def main():
    measured = json.loads(MEASUREMENT.read_text())
    vector = measured['first_step_impulse_world_ns']
    duration = measured['timestep_s']
    cases = {'measured_y_component': vector[1], 'full_magnitude_as_y': float(np.linalg.norm(vector))}
    results = {case: [replay(dt, impulse, duration) for dt in (.0001, .00005)]
               for case, impulse in cases.items()}
    result = dict(mujoco_version=mujoco.__version__, wood_sliding_friction=.2,
                  applied_direction='world +Y at layer 3 center of mass', pulse_duration_s=duration,
                  trace_sample_s=.005, results=results)
    (OUTPUT / 'stack_only_first_impulse.json').write_text(json.dumps(result, indent=2) + '\n')
    for case, runs in results.items():
        for run in runs:
            print(case, run['timestep_s'], run['extraction']['separated_at_end'],
                  run['max_target_y_shift_sampled_mm'], run['upper_blocks'])


if __name__ == '__main__':
    main()
