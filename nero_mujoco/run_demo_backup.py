#!/usr/bin/env python3
"""Offline, no-CAN, 14-axis gravity-compensated PD hold or gentle sine demo."""
from __future__ import annotations
import argparse
import contextlib
import csv
import math
from pathlib import Path
import time
import numpy as np
import mujoco
from prepare_urdf import ARM_JOINTS


def run(args) -> None:
    model = mujoco.MjModel.from_xml_path(str(args.model.resolve()))
    model.opt.timestep = args.dt
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    dofs = []
    qids = []
    for name in ARM_JOINTS:
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        if jid < 0:
            raise RuntimeError(f"Missing joint {name}. Run check_model first.")
        dofs.append(int(model.jnt_dofadr[jid]))
        qids.append(int(model.jnt_qposadr[jid]))
    qids = np.asarray(qids, dtype=int)
    dofs = np.asarray(dofs, dtype=int)
    q0 = data.qpos[qids].copy()
    # Hold ALL non-arm 1-DoF joints at initial positions (fingers/camera stand).
    extra = []
    for j in range(model.njnt):
        da = int(model.jnt_dofadr[j]); qa = int(model.jnt_qposadr[j])
        if int(model.jnt_type[j]) in (int(mujoco.mjtJoint.mjJNT_HINGE), int(mujoco.mjtJoint.mjJNT_SLIDE)) and da not in dofs:
            extra.append((qa, da))
    extra0 = {qa: float(data.qpos[qa]) for qa, da in extra}

    print(f"DOF: {model.nv}; controlled arm joints: {len(dofs)}; extra joints held: {len(extra)}")
    print("Offline-only demo: no NERO SDK, USB-CAN, or real robot commands.")
    args.csv.parent.mkdir(parents=True, exist_ok=True)
    viewer_cm = contextlib.nullcontext(None)
    if not args.headless:
        import mujoco.viewer
        viewer_cm = mujoco.viewer.launch_passive(model, data)
    with args.csv.open("w", newline="", encoding="utf-8") as f, viewer_cm as viewer:
        writer = csv.writer(f)
        writer.writerow(["t"] + [f"{n}_q" for n in ARM_JOINTS] + [f"{n}_ref" for n in ARM_JOINTS] +
                        ["left_tcp_x", "left_tcp_y", "left_tcp_z", "right_tcp_x", "right_tcp_y", "right_tcp_z"])
        left_joint1 = 0
        right_joint1 = 7
        p_left = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "left_link7")
        p_right = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "right_link7")
        if min(p_left, p_right) < 0:
            raise RuntimeError("Cannot find left_link7/right_link7 for FK logging")
        steps = int(math.ceil(args.duration / args.dt))
        saturations = 0
        start = time.monotonic()
        for k in range(steps):
            t = k * args.dt
            target = q0.copy()
            velocity_target = np.zeros_like(q0)
            if args.mode == "sine":
                ramp = min(1.0, t / 1.0)  # 1-second gradual onset
                signal = math.radians(args.amplitude_deg) * ramp * math.sin(2 * math.pi * args.frequency * t)
                signal_d = math.radians(args.amplitude_deg) * ramp * 2 * math.pi * args.frequency * math.cos(2 * math.pi * args.frequency * t)
                target[left_joint1] += signal
                target[right_joint1] -= signal
                velocity_target[left_joint1] = signal_d
                velocity_target[right_joint1] = -signal_d
            # Applied generalized torques (no actuators needed in phase 1).
            data.qfrc_applied[:] = 0.0
            u = 30.0 * (target - data.qpos[qids]) + 3.5 * (velocity_target - data.qvel[dofs]) + data.qfrc_bias[dofs]
            saturations += int(np.count_nonzero(np.abs(u) > args.tau_limit))
            data.qfrc_applied[dofs] = np.clip(u, -args.tau_limit, args.tau_limit)
            for qa, da in extra:
                uextra = 40 * (extra0[qa] - data.qpos[qa]) - 4 * data.qvel[da] + data.qfrc_bias[da]
                data.qfrc_applied[da] = np.clip(uextra, -args.tau_limit, args.tau_limit)
            mujoco.mj_step(model, data)
            if not np.all(np.isfinite(data.qpos)) or not np.all(np.isfinite(data.qvel)):
                raise FloatingPointError(f"Divergence at simulation step {k}")
            if k % args.csv_every == 0:
                writer.writerow([f"{data.time:.6f}"] + data.qpos[qids].tolist() + target.tolist() +
                                data.xpos[p_left].tolist() + data.xpos[p_right].tolist())
            if viewer is not None:
                if not viewer.is_running():
                    break
                if k % 10 == 0:
                    viewer.sync()
                remaining = start + (k + 1) * args.dt - time.monotonic()
                if remaining > 0:
                    time.sleep(remaining)
    print(f"Finished: sim_time={data.time:.2f}s, final max abs arm error={np.max(np.abs(target-data.qpos[qids])):.5f} rad")
    print(f"Torque saturation events (joint-steps): {saturations}. The torque cap is simulation-only, not a verified NERO hardware limit.")
    print("CSV:", args.csv)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, default=Path("build/dual_nero_mujoco.urdf"))
    parser.add_argument("--mode", choices=["hold", "sine"], default="hold")
    parser.add_argument("--duration", type=float, default=5)
    parser.add_argument("--dt", type=float, default=0.002)
    parser.add_argument("--amplitude-deg", type=float, default=2.0)
    parser.add_argument("--frequency", type=float, default=0.15)
    parser.add_argument("--tau-limit", type=float, default=20.0)
    parser.add_argument("--csv", type=Path, default=Path("build/demo.csv"))
    parser.add_argument("--csv-every", type=int, default=10)
    parser.add_argument("--headless", action="store_true")
    args = parser.parse_args()
    if args.duration <= 0 or args.dt <= 0 or args.csv_every <= 0 or args.tau_limit <= 0:
        parser.error("duration, dt, csv-every and tau-limit must all be positive")
    run(args)


if __name__ == "__main__":
    main()
