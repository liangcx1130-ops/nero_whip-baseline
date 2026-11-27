#!/usr/bin/env python3
"""Offline hold/sine demo with native servos and explicit stability checks."""
from __future__ import annotations
import argparse
import contextlib
import csv
import json
import math
from pathlib import Path
import time

import mujoco
import numpy as np

from control import RobotController, contact_pairs, load_robot_model, step_checked
from prepare_urdf import ARM_JOINTS


def run(args) -> dict:
    model = load_robot_model(args.model)
    model.opt.timestep = args.dt
    for aid in range(model.nu):
        joint = int(model.actuator_trnid[aid, 0])
        if mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, joint) in ARM_JOINTS:
            model.actuator_forcerange[aid] = [-args.tau_limit, args.tau_limit]
    data = mujoco.MjData(model)
    controller = RobotController(model)
    q0 = data.qpos[controller.qids].copy()
    data.qpos[controller.qids[controller.arm_indices]] += math.radians(args.perturb_deg)
    data.qvel[controller.dofs[controller.arm_indices]] = args.perturb_velocity
    mujoco.mj_forward(model, data)
    if contact_pairs(model, data):
        raise RuntimeError(f'Initial penetration: {contact_pairs(model, data)}')
    sites = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, f'{s}_grasp') for s in ('left', 'right')]
    args.csv.parent.mkdir(parents=True, exist_ok=True)
    viewer_cm = contextlib.nullcontext(None)
    if not args.headless:
        from mujoco import viewer
        viewer_cm = viewer.launch_passive(model, data)
    peak_error = 0.0
    peak_speed = 0.0
    saturations = 0
    consecutive_saturation = 0
    max_saturation_run = 0
    completed = True
    start = time.monotonic()
    with args.csv.open('w', newline='', encoding='utf-8') as stream, viewer_cm as viewer:
        writer = csv.writer(stream)
        writer.writerow(['t'] + [f'{n}_q' for n in ARM_JOINTS] + [f'{n}_ref' for n in ARM_JOINTS] +
                        [f'{s}_grasp_{axis}' for s in ('left', 'right') for axis in 'xyz'])
        for k in range(math.ceil(args.duration / args.dt)):
            t = data.time
            target = q0.copy()
            velocity = np.zeros_like(target)
            if args.mode == 'sine':
                ramp = min(1.0, t)
                ramp_d = 1.0 if t < 1.0 else 0.0
                omega = 2 * math.pi * args.frequency
                amplitude = math.radians(args.amplitude_deg)
                signal = amplitude * ramp * math.sin(omega * t)
                signal_d = amplitude * (ramp_d * math.sin(omega * t) + ramp * omega * math.cos(omega * t))
                for index, sign in ((0, 1), (7, -1)):
                    i = controller.arm_indices[index]
                    target[i] += sign * signal
                    velocity[i] = sign * signal_d
            controller.apply(data, target, velocity)
            step_checked(model, data)
            error = float(np.max(np.abs(target[controller.arm_indices] - data.qpos[controller.qids[controller.arm_indices]])))
            peak_error = max(peak_error, error)
            peak_speed = max(peak_speed, float(np.max(np.abs(data.qvel[controller.dofs[controller.arm_indices]]))))
            saturated = np.abs(data.actuator_force[controller.aids]) >= model.actuator_forcerange[controller.aids, 1] * .999
            saturations += int(np.count_nonzero(saturated))
            consecutive_saturation = consecutive_saturation + 1 if np.any(saturated) else 0
            max_saturation_run = max(max_saturation_run, consecutive_saturation)
            if error > math.radians(15) or peak_speed > 20 or consecutive_saturation * args.dt > .5:
                raise RuntimeError('Unstable tracking or sustained force saturation')
            if k % args.csv_every == 0:
                mujoco.mj_forward(model, data)
                writer.writerow([data.time] + data.qpos[controller.qids[controller.arm_indices]].tolist() +
                                target[controller.arm_indices].tolist() + data.site_xpos[sites].ravel().tolist())
            if viewer is not None:
                if not viewer.is_running():
                    completed = False
                    break
                if k % 10 == 0:
                    viewer.sync()
                delay = start + data.time - time.monotonic()
                if delay > 0:
                    time.sleep(delay)
    final_error = float(np.max(np.abs(target[controller.arm_indices] - data.qpos[controller.qids[controller.arm_indices]])))
    report = {'mode': args.mode, 'completed': completed, 'sim_time_s': float(data.time),
              'peak_error_deg': math.degrees(peak_error), 'final_error_deg': math.degrees(final_error),
              'peak_speed_rad_s': peak_speed, 'saturation_joint_steps': saturations,
              'max_saturation_duration_s': max_saturation_run * args.dt,
              'passed': bool(completed and final_error < math.radians(1)),
              'hardware_calibrated': False}
    args.csv.with_suffix('.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report, indent=2))
    if completed and not report['passed']:
        raise RuntimeError('Final tracking error exceeds 1 degree')
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, default=Path('build/dual_nero_mujoco.urdf'))
    parser.add_argument('--mode', choices=['hold', 'sine'], default='hold')
    parser.add_argument('--duration', type=float, default=10)
    parser.add_argument('--dt', type=float, default=.001)
    parser.add_argument('--amplitude-deg', type=float, default=2)
    parser.add_argument('--frequency', type=float, default=.15)
    parser.add_argument('--tau-limit', type=float, default=20)
    parser.add_argument('--perturb-deg', type=float, default=0)
    parser.add_argument('--perturb-velocity', type=float, default=0)
    parser.add_argument('--csv', type=Path, default=Path('build/demo.csv'))
    parser.add_argument('--csv-every', type=int, default=10)
    parser.add_argument('--headless', action='store_true')
    args = parser.parse_args()
    if not all(math.isfinite(v) for v in [args.duration, args.dt, args.amplitude_deg, args.frequency,
                                          args.tau_limit, args.perturb_deg, args.perturb_velocity]):
        parser.error('All numerical arguments must be finite')
    if min(args.duration, args.dt, args.csv_every, args.tau_limit) <= 0 or args.frequency < 0:
        parser.error('duration, dt, csv-every, tau-limit must be positive; frequency nonnegative')
    run(args)


if __name__ == '__main__':
    main()
