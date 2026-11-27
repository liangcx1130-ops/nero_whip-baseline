"""Trace loads and angular impulse on the remaining blocks during extraction."""
import csv
import json

import mujoco
import numpy as np

from pulse_sweep import half_sine_force
from sweep import HERE, SAMPLE, Experiment

OUTPUT = HERE / 'contact_audit'
AUDIT_DURATION = .150
CASES = {'release': (3.525, 0.), 'pulse': (0., .25)}


def write_csv(path, rows):
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def xyz(row, prefix, vector):
    row.update({f'{prefix}_{axis}': float(value) for axis, value in zip('xyz', vector)})


def trace_contacts(experiment, speed, pulse):
    model, data = experiment.model, experiment.data
    dt, gravity = model.opt.timestep, model.opt.gravity
    dofs = experiment.dofs
    body4 = experiment.bodies[3]
    qpos = model.jnt_qposadr[model.body_jntadr[experiment.bodies]]
    layer_by_geom = {geom: i for i, geom in enumerate(experiment.geoms, 1)}
    forces = np.empty(6)
    rotation = np.empty(9)
    contacts, states = [], []
    cumulative_force = np.zeros(3)
    cumulative_torque = np.zeros(3)
    cumulative = {tag: np.zeros(3) for tag in (
        'upper_normal', 'upper_friction', 'upper_normal_torque', 'upper_friction_torque',
        'upper_couple', 'above_torque', 'below_normal', 'below_friction')}
    mass = model.body_mass[body4]
    mujoco.mj_resetData(model, data)
    data.qpos[:] = experiment.initial
    data.qvel[dofs[2] + 1] = speed
    mujoco.mj_forward(model, data)

    for step in range(round(AUDIT_DURATION / dt)):
        applied_force = pulse[step] if step < len(pulse) else 0.
        data.xfrc_applied[experiment.bodies[2], 1] = applied_force
        mujoco.mj_step(model, data)
        for i, contact in enumerate(data.contact):
            a = layer_by_geom.get(int(contact.geom1))
            b = layer_by_geom.get(int(contact.geom2))
            pair = tuple(sorted((a, b))) if a is not None and b is not None else None
            if pair not in ((2, 3), (3, 4)) and 4 not in (a, b):
                continue
            mujoco.mj_contactForce(model, data, i, forces)
            if forces[0] <= 0:
                continue
            frame = contact.frame.reshape(3, 3).T
            recipient = 4 if 4 in (a, b) else 3
            sign = 1 if b == recipient else -1
            normal = sign * frame[:, 0] * forces[0]
            friction = sign * frame[:, 1:] @ forces[1:3]
            couple = sign * frame @ forces[3:]
            arm = contact.pos - data.xipos[experiment.bodies[recipient-1]]
            normal_moment = np.cross(arm, normal)
            friction_moment = np.cross(arm, friction)
            torque = normal_moment + friction_moment + couple
            row = dict(start_s=step*dt, end_s=(step+1)*dt, geom1=int(contact.geom1),
                       geom2=int(contact.geom2), layer1=a, layer2=b, force_on_layer=recipient,
                       distance_m=float(contact.dist))
            for prefix, vec in (
                ('point', contact.pos), ('arm', arm), ('normal_force', normal),
                ('friction_force', friction), ('normal_torque', normal_moment),
                ('friction_torque', friction_moment), ('couple', couple)
            ):
                xyz(row, prefix, vec)
            contacts.append(row)

            if recipient == 4:
                cumulative_force += (normal + friction) * dt
                cumulative_torque += torque * dt
            if pair == (3, 4):
                cumulative['upper_normal'] += normal * dt
                cumulative['upper_friction'] += friction * dt
                cumulative['upper_normal_torque'] += normal_moment * dt
                cumulative['upper_friction_torque'] += friction_moment * dt
                cumulative['upper_couple'] += couple * dt
            elif pair == (4, 5):
                cumulative['above_torque'] += torque * dt
            elif pair == (2, 3):
                cumulative['below_normal'] += normal * dt
                cumulative['below_friction'] += friction * dt

        row = dict(time_s=(step+1)*dt, applied_force_y_n=float(applied_force))
        for layer in (2, 3, 4, 5):
            q = qpos[layer-1]
            dof = dofs[layer-1]
            mujoco.mju_quat2Mat(rotation, data.qpos[q+3:q+7])
            rot = rotation.reshape(3, 3)
            row[f'tilt{layer}_deg'] = float(np.rad2deg(np.arccos(np.clip(rot[2, 2], -1, 1))))
            xyz(row, f'block{layer}_pos', data.qpos[q:q+3])
            xyz(row, f'block{layer}_v', data.qvel[dof:dof+3])
            xyz(row, f'block{layer}_omega', rot @ data.qvel[dof+3:dof+6])
            if layer == 4:
                angular_momentum = rot @ (model.body_inertia[body4] * data.qvel[dof+3:dof+6])
                xyz(row, 'angular_momentum4', angular_momentum)
                xyz(row, 'angular_residual4', angular_momentum - cumulative_torque)

        xyz(row, 'linear_residual4',
            mass*(data.qvel[dofs[3]:dofs[3]+3] - gravity*row['time_s']) - cumulative_force)
        for tag, value in cumulative.items():
            xyz(row, tag, value)
        states.append(row)

        if (step+1) % round(SAMPLE/dt) == 0:
            # Match the original release/pulse run's observation schedule.
            if step+1 >= len(pulse):
                data.xfrc_applied[experiment.bodies[2], 1] = 0.
            mujoco.mj_forward(model, data)
    return states, contacts


def main():
    OUTPUT.mkdir(exist_ok=True)
    summaries = {}
    for timestep_us in (50, 100):
        experiment = Experiment(HERE / 'scene.xml', timestep_us / 1_000_000)
        for name, (speed, impulse) in CASES.items():
            force = half_sine_force(impulse, .010, experiment.model.opt.timestep)
            states, contacts = trace_contacts(experiment, speed, force)
            tag = f'{name}_{timestep_us}us'
            write_csv(OUTPUT / f'{tag}_states.csv', states)
            write_csv(OUTPUT / f'{tag}_contacts.csv', contacts)
            milestones = {}
            for ms in (5, 10, 15, 20, 25, 100, 110, 125, 150):
                r = states[round(ms * 1000 / timestep_us)-1]
                milestones[str(ms)] = r
            result, trace = experiment.run(speed, trace=True, pulse_forces=force if impulse else None)
            # The contact audit must reproduce the existing trajectory.
            error = max(float(np.max(np.abs(
                np.array(pos)[1:] -
                [[states[round(t / experiment.model.opt.timestep)-1][f'block{i}_pos_{a}']
                  for a in 'xyz'] for i in (2, 3, 4, 5)]
            ))) for t, pos, _ in trace if 0 < t <= AUDIT_DURATION)
            assert error < 6e-7, (tag, error)
            summaries[tag] = dict(result=result, audit_pose_error_m=error, milestones=milestones)
    (OUTPUT / 'audit.json').write_text(json.dumps(summaries, indent=2)+'\n')


if __name__ == '__main__':
    main()
