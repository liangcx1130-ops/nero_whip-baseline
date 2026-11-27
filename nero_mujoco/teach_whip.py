#!/usr/bin/env python3
"""Author timed whip keyframes by dragging a TCP target or using joint sliders."""
from __future__ import annotations

import argparse
from datetime import datetime
import json
import math
from pathlib import Path
from queue import Empty, SimpleQueue
import time

import mujoco
import numpy as np

from build_scene import build_scene, read_scene_manifest, snapshot_scene
from control import ROOT
from demonstrations import (pose_editor_model, robot_collisions, sample_reference,
                            validate_reference, write_demonstration)
from tasks.common import ik_position


class TcpDrag:
    """Position-only IK with bounded editor steps and collision rejection."""
    def __init__(self, model, data, qids):
        self.model, self.data, self.qids = model, data, qids
        self.site = model.site('left_grasp').id
        self.mocap = int(model.body_mocapid[model.body('teach_tcp_target').id])
        self.geom = model.geom('teach_tcp_handle').id
        self.probe = mujoco.MjData(model)
        self.enabled = True
        self.blocked = False
        self.align()

    def select(self, perturb):
        """Select the dedicated mocap body without requiring a precise mouse pick."""
        self.enabled = True
        self.align()
        perturb.active = 0
        perturb.select = self.model.body('teach_tcp_target').id
        perturb.flexselect = -1
        perturb.skinselect = -1
        perturb.localpos[:] = 0

    def status(self, perturb):
        selected = int(perturb.select)
        correct = selected == self.model.body('teach_tcp_target').id
        selection = 'TCP handle selected' if correct else 'TCP NOT selected: press G'
        if not self.enabled:
            state = 'TCP following OFF: press T or G'
        elif self.blocked:
            state = 'Target BLOCKED: move closer, or G to reset'
        elif correct and perturb.active & mujoco.mjtPertBit.mjPERT_TRANSLATE:
            state = 'Dragging TCP target'
        else:
            state = 'Hold Ctrl + RIGHT mouse button, then move mouse'
        return selection + '\n' + state

    def align(self):
        self.goal = self.data.site_xpos[self.site].copy()
        self.data.mocap_pos[self.mocap] = self.goal
        self.data.mocap_quat[self.mocap] = [1, 0, 0, 0]
        self.blocked = False
        self.model.geom_rgba[self.geom] = [.1, .9, .3, .8]

    @property
    def ready(self):
        return not self.enabled or (not self.blocked and
            np.linalg.norm(self.goal - self.data.site_xpos[self.site]) < .003)

    def update(self):
        requested = self.data.mocap_pos[self.mocap].copy()
        self.data.mocap_quat[self.mocap] = [1, 0, 0, 0]
        if not self.enabled:
            self.align()
            return None
        if not np.all(np.isfinite(requested)):
            self.align()
            return 'Invalid TCP target'
        if not np.allclose(requested, self.goal, atol=1e-7, rtol=0):
            self.goal, self.blocked = requested, False
        difference = self.goal - self.data.site_xpos[self.site]
        distance = np.linalg.norm(difference)
        if self.blocked or distance < .0005:
            return None
        # Follow a local target to retain the current IK branch during mouse drags.
        target = self.data.site_xpos[self.site] + difference * min(1., .01 / distance)
        self.probe.qpos[:] = self.data.qpos
        original = self.data.qpos[self.qids].copy()
        try:
            solved = ik_position(self.model, self.probe, 'left', target, tolerance=.0005)
            delta = solved - original
            delta *= min(1., .08 / max(np.max(np.abs(delta)), 1e-12))
            for fraction in (.25, .5, .75, 1.):
                self.probe.qpos[self.qids] = original + fraction * delta
                mujoco.mj_kinematics(self.model, self.probe)
                mujoco.mj_collision(self.model, self.probe)
                if robot_collisions(self.model, self.probe):
                    raise ValueError('TCP move collides with robot or environment')
        except ValueError as exc:
            self.blocked = True
            self.model.geom_rgba[self.geom] = [1, .1, .1, .9]
            return str(exc)
        self.data.qpos[self.qids] = original + delta
        mujoco.mj_forward(self.model, self.data)
        self.model.geom_rgba[self.geom] = [.1, .9, .3, .8]
        return None


class Keyframes:
    def __init__(self, initial, limits, maximum_speed, segment_seconds=.5):
        if not math.isfinite(segment_seconds) or segment_seconds <= 0:
            raise ValueError('Segment time must be positive and finite')
        self.positions = [np.array(initial, dtype=float).copy()]
        self.times = [0.]
        self.limits = np.asarray(limits)
        self.maximum_speed = maximum_speed
        self.segment_seconds = segment_seconds

    def capture(self, pose):
        positions = [*self.positions, np.array(pose, dtype=float).copy()]
        times = [*self.times, self.times[-1] + self.segment_seconds]
        validate_reference(positions, times, self.limits, self.maximum_speed)
        self.positions, self.times = positions, times

    def undo(self):
        if len(self.times) > 1:
            self.positions.pop()
            self.times.pop()
        return self.positions[-1].copy()


def record(source, output, segment_seconds=.5):
    from mujoco import viewer

    model, data, qids = pose_editor_model(source, tcp_target=True)
    drag = TcpDrag(model, data, qids)
    manifest = read_scene_manifest(source)
    joints = [model.joint(f'left_joint{i}').id for i in range(1, 8)]
    frames = Keyframes(data.qpos[qids], model.jnt_range[joints],
                       manifest['scene'].get('maximum_arm_speed_rad_s', 5.), segment_seconds)
    # Native Control sliders follow actuator order, which need not equal joint order.
    controls = [int(np.flatnonzero(model.actuator_trnid[:, 0] == joint)[0]) for joint in joints]
    initial = data.qpos.copy()
    commands = SimpleQueue()
    preview_start = None
    editing_pose = frames.positions[0].copy()
    saved = False
    previous_controls = data.ctrl[controls].copy()
    last_warning = -math.inf
    print('TCP TEACHING: TCP handle selected automatically. Hold Ctrl + RIGHT mouse button and move mouse.')
    print('G: select/reset TCP handle. Double-click alone only selects; ordinary left-drag orbits camera.')
    print('Ctrl + Shift + right-drag: horizontal plane. T: toggle TCP following. Position only.')
    print('Alternatively open right panel > Control and adjust left_joint1..7 sliders (radians).')
    print('Space: save pose; +/-: next segment duration; U: undo; P: preview; Enter: validate/save/exit.')
    print('First pose is fixed. No rope dynamics run here. Close window to save valid keyframes.')
    print(f'Next segment: {frames.segment_seconds:.2f}s. Output: {output}', flush=True)
    with viewer.launch_passive(model, data, key_callback=commands.put,
                               show_left_ui=True, show_right_ui=True) as handle:
        with handle.lock():
            handle.cam.lookat[:] = [.45, 0, manifest['scene']['table_top_m'] + .55]
            handle.cam.distance = 2.3
            handle.cam.azimuth = -55
            handle.cam.elevation = -20
            drag.select(handle.perturb)
        while handle.is_running():
            # sync takes its own lock; never call it inside handle.lock().
            handle.sync()
            with handle.lock():
                if preview_start is None:
                    editing_pose = data.ctrl[controls].copy()
                else:
                    elapsed = time.monotonic() - preview_start
                    data.ctrl[controls] = sample_reference(frames.positions, frames.times, elapsed)
                    if elapsed >= frames.times[-1]:
                        preview_start = None
                        data.ctrl[controls] = editing_pose
                data.qpos[:] = initial
                data.qpos[qids] = data.ctrl[controls]
                data.qvel[:] = 0
                mujoco.mj_forward(model, data)
                if preview_start is not None or not np.allclose(data.ctrl[controls], previous_controls, atol=1e-9, rtol=0):
                    drag.align()
                else:
                    warning = drag.update()
                    if warning and time.monotonic() - last_warning > 1.:
                        print(f'TCP target rejected: {warning}. Move handle closer or adjust sliders.', flush=True)
                        last_warning = time.monotonic()
                    data.ctrl[controls] = data.qpos[qids]
                    if preview_start is None:
                        editing_pose = data.qpos[qids].copy()
                previous_controls = data.ctrl[controls].copy()
            try:
                while True:
                    key = commands.get_nowait()
                    try:
                        if key in (61, 334):  # equal/plus or keypad plus
                            frames.segment_seconds = round(frames.segment_seconds + .05, 3)
                            print(f'Next segment: {frames.segment_seconds:.2f}s', flush=True)
                        elif key in (45, 333):
                            frames.segment_seconds = max(.05, round(frames.segment_seconds - .05, 3))
                            print(f'Next segment: {frames.segment_seconds:.2f}s', flush=True)
                        elif key == 32 and preview_start is None:
                            if not drag.ready:
                                raise ValueError('TCP target not reached; move it closer or use T to return to joint editing')
                            frames.capture(editing_pose)
                            print(f'Pose {len(frames.times) - 1}: t={frames.times[-1]:.2f}s', flush=True)
                        elif key == 85 and preview_start is None:
                            editing_pose = frames.undo()
                            with handle.lock():
                                data.ctrl[controls] = editing_pose
                            print(f'Undone; {len(frames.times)} poses remain.', flush=True)
                        elif key == 84 and preview_start is None:
                            with handle.lock():
                                drag.enabled = not drag.enabled
                                drag.align()
                            print(f'TCP following: {"on" if drag.enabled else "off"}', flush=True)
                        elif key == 71 and preview_start is None:
                            with handle.lock():
                                drag.select(handle.perturb)
                            print('TCP handle selected. Hold Ctrl + RIGHT mouse button and move mouse.', flush=True)
                        elif key == 80 and len(frames.times) >= 2:
                            if preview_start is None:
                                preview_start = time.monotonic()
                            else:
                                preview_start = None
                                with handle.lock():
                                    data.ctrl[controls] = editing_pose
                        elif key in (257, 335):  # Enter/keypad Enter
                            write_demonstration(output, source, frames.positions, frames.times)
                            saved = True
                            break
                    except (ValueError, FileExistsError) as exc:
                        print(f'Not saved: {exc}', flush=True)
            except Empty:
                pass
            if saved:
                break
            with handle.lock():
                status = drag.status(handle.perturb)
            if callable(getattr(handle, 'set_texts', None)):
                handle.set_texts((None, mujoco.mjtGridPos.mjGRID_BOTTOMLEFT,
                                  status + f'\nSaved poses: {len(frames.times)} | Next segment: {frames.segment_seconds:.2f}s'
                                  + '\nSpace: save pose | P: preview | Enter: export', None))
            time.sleep(1 / 60)
    if not saved and len(frames.times) >= 2:
        try:
            write_demonstration(output, source, frames.positions, frames.times)
            saved = True
        except (ValueError, FileExistsError) as exc:
            draft = Path(output).with_name('draft.json')
            with draft.open('x') as stream:
                json.dump({'draft': True, 'source_scene': str(Path(source).resolve()),
                           'positions_rad': [q.tolist() for q in frames.positions],
                           'times_s': frames.times, 'validation_error': str(exc)}, stream, indent=2)
            print(f'Validation failed; editable keyframes preserved at {draft}: {exc}', flush=True)
    print(f'Saved reference JSON and CSV: {output}' if saved else 'No trajectory saved: capture at least one additional pose.')
    return saved


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scene', type=Path, help='Existing whip scene; otherwise generate the current measured layout')
    parser.add_argument('--material', choices=['cotton', 'nylon', 'cloth'], default='nylon')
    parser.add_argument('--output-dir', type=Path, help='New recording directory; existing directories are protected')
    parser.add_argument('--segment-seconds', type=float, default=.5)
    args = parser.parse_args()
    if not math.isfinite(args.segment_seconds) or args.segment_seconds <= 0:
        parser.error('--segment-seconds must be positive and finite')
    directory = args.output_dir or ROOT / 'build/demonstrations' / datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    directory.mkdir(parents=True, exist_ok=False)
    source = args.scene or build_scene('whip', args.material, output=directory / 'models/input.xml')
    source, _ = snapshot_scene(source, directory / 'source.json')
    record(source, directory / 'demo.json', args.segment_seconds)


if __name__ == '__main__':
    main()
