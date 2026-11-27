#!/usr/bin/env python3
"""Play saved task qpos states in MuJoCo without rerunning the simulation."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from queue import Empty, SimpleQueue
import time

import mujoco
import numpy as np

from build_scene import read_scene_manifest


def load_recording(report_path):
    report_path = Path(report_path).resolve()
    report = json.loads(report_path.read_text())
    scene = Path(report['scene_path'])
    if not scene.is_absolute():
        scene = report_path.parent / scene
    if not scene.exists():
        scene = report_path.with_suffix('.scene.xml')
    manifest = read_scene_manifest(scene)
    with np.load(report_path.with_suffix('.npz'), allow_pickle=False) as recording:
        if str(recording['scene_xml_sha256']) != manifest['xml_sha256']:
            raise ValueError('Recording belongs to a different scene')
        qpos = recording['qpos'].copy()
        times = recording['times_s'].copy()
    model = mujoco.MjModel.from_xml_path(str(scene.resolve()))
    if (qpos.ndim != 2 or qpos.shape[1] != model.nq or len(qpos) < 2
            or times.shape != (len(qpos),) or not np.all(np.isfinite(qpos))
            or not np.all(np.isfinite(times)) or np.any(np.diff(times) <= 0)):
        raise ValueError('Invalid saved states or timestamps')
    return model, qpos, times, report


def playback(model, positions, times, speed=1., loop=False):
    from mujoco import viewer

    if not math.isfinite(speed) or speed <= 0:
        raise ValueError('Playback speed must be positive and finite')
    data = mujoco.MjData(model)
    data.qpos[:] = positions[0]
    mujoco.mj_forward(model, data)
    commands = SimpleQueue()
    elapsed, playing = 0., True
    previous = time.monotonic()
    duration = float(times[-1] - times[0])
    print('Saved-state playback: Space pause/play; R restart; arrows step while paused; close window to exit.', flush=True)
    with viewer.launch_passive(model, data, key_callback=commands.put) as handle:
        with handle.lock():
            handle.cam.lookat[:] = [.45, 0, .85]
            handle.cam.distance = 2.2
            handle.cam.azimuth = -55
            handle.cam.elevation = -25
        while handle.is_running():
            now = time.monotonic()
            if playing:
                elapsed += (now - previous) * speed
            previous = now
            try:
                while True:
                    key = commands.get_nowait()
                    if key == 32:
                        playing = not playing
                    elif key == 82:
                        elapsed, playing = 0., True
                    elif key in (262, 263):
                        index = int(np.searchsorted(times, times[0] + elapsed, side='right') - 1)
                        index = int(np.clip(index + (1 if key == 262 else -1), 0, len(times) - 1))
                        elapsed, playing = float(times[index] - times[0]), False
            except Empty:
                pass
            if elapsed >= duration:
                if loop and playing:
                    elapsed %= duration
                else:
                    elapsed, playing = duration, False
            index = int(np.clip(np.searchsorted(times, times[0] + elapsed, side='right') - 1, 0, len(times) - 1))
            with handle.lock():
                data.qpos[:] = positions[index]
                data.qvel[:] = 0
                data.time = float(times[index])
                mujoco.mj_forward(model, data)
            handle.sync()
            time.sleep(.005)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report', type=Path, required=True, help='Run JSON with matching .npz and frozen scene')
    parser.add_argument('--speed', type=float, default=1.)
    parser.add_argument('--loop', action='store_true')
    parser.add_argument('--check', action='store_true', help='Validate saved states without opening a window')
    args = parser.parse_args()
    if not math.isfinite(args.speed) or args.speed <= 0:
        parser.error('--speed must be positive and finite')
    model, positions, times, report = load_recording(args.report)
    print(f"{report.get('task', 'task')}: {len(times)} saved states, {times[-1] - times[0]:.2f}s; physics is not rerun.")
    if not args.check:
        playback(model, positions, times, args.speed, args.loop)


if __name__ == '__main__':
    main()
