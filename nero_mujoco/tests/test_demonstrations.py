import json
from pathlib import Path

import mujoco
import numpy as np
import pytest

from build_scene import read_scene_manifest, snapshot_scene
from control import RobotController
from demonstrations import (LEFT_JOINTS, load_demonstration, pose_editor_model,
                            prepare_demonstration_scene, sample_reference,
                            validate_path, validate_reference, write_demonstration)
from tasks import whip
from teach_whip import Keyframes, TcpDrag


def test_keyframes_keep_timing_and_reject_fast_capture_without_mutation():
    frames = Keyframes([0.], [[-2., 2.]], 1., .5)
    with pytest.raises(ValueError, match='too fast'):
        frames.capture([1.])
    assert frames.times == [0.]
    frames.segment_seconds = 2.
    frames.capture([1.])
    assert frames.times == [0., 2.]
    assert sample_reference(frames.positions, frames.times, 1.) == pytest.approx([.5])
    assert frames.undo() == pytest.approx([0.])
    assert frames.undo() == pytest.approx([0.])
    assert frames.times == [0.]


@pytest.mark.parametrize('positions,times,message', [
    ([[0.]], [0.], 'two poses'),
    ([[0.], [1.]], [0., 0.], 'strictly increase'),
    ([[0.], [1.]], [1., 2.], 'start at zero'),
    ([[0.], [float('nan')]], [0., 1.], 'finite'),
    ([[0.], [3.]], [0., 3.], 'position limits'),
])
def test_invalid_references(positions, times, message):
    with pytest.raises(ValueError, match=message):
        validate_reference(positions, times, np.array([[-2., 2.]]), 5.)


def test_demo_sampler_holds_endpoints_and_uses_full_vectors():
    path = np.array([[1., 2.], [3., 4.]])
    config = {'whip': {'motion_source': 'demonstration', 'demonstration_times_s': [0., 2.]}}
    for t, expected in [(-1., path[0]), (1., [2., 3.]), (3., path[-1])]:
        assert whip.target_at(t, None, None, config, {'demonstration': path}) == pytest.approx(expected)


@pytest.fixture
def recorded_scene(tmp_path):
    source = Path(__file__).resolve().parents[1] / 'build/scenes/whip_nylon.xml'
    if not source.exists():
        pytest.skip('Generate whip scene and robot meshes first')
    scene, _ = snapshot_scene(source, tmp_path / 'source.json')
    return scene


def test_editor_export_and_derived_replay_preserve_physical_scene(recorded_scene, tmp_path):
    model, data, qids = pose_editor_model(recorded_scene)
    assert model.nu == 7
    assert [model.joint(j).name for j in model.actuator_trnid[:, 0]] == LEFT_JOINTS
    assert not any(model.body(i).name.startswith('rope_') for i in range(1, model.nbody))
    assert not np.any(model.jnt_type == mujoco.mjtJoint.mjJNT_FREE)
    start = data.qpos[qids].copy()
    end = start.copy(); end[0] += .001
    before = recorded_scene.read_bytes(), recorded_scene.with_suffix('.json').read_bytes()
    destination = tmp_path / 'demo.json'
    obj = write_demonstration(destination, recorded_scene, [start, end], [0., .1])
    assert obj['validation'] == {'robot_path_checked': True, 'physics_replay_completed': False, 'trained': False}
    assert destination.with_suffix('.csv').read_text().splitlines()[0].startswith('time_s,left_joint1_rad')
    loaded, source, _ = load_demonstration(destination)
    assert source == recorded_scene
    assert loaded['positions_rad'][1] == pytest.approx(end)
    with pytest.raises(FileExistsError):
        write_demonstration(destination, recorded_scene, [start, end], [0., .1])
    with pytest.raises(ValueError, match='overwrite the demonstration'):
        prepare_demonstration_scene(destination, tmp_path / 'unsafe', destination)
    with pytest.raises(ValueError, match='overwrite its source'):
        write_demonstration(recorded_scene.with_suffix('.json'), recorded_scene, [start, end], [0., .1])
    with pytest.raises(ValueError, match='.json suffix'):
        write_demonstration(tmp_path / 'wrong.csv', recorded_scene, [start, end], [0., .1])
    scene = prepare_demonstration_scene(destination, tmp_path / 'derived')
    manifest = read_scene_manifest(scene)
    physical = mujoco.MjModel.from_xml_path(str(scene))
    physical_data = mujoco.MjData(physical)
    mujoco.mj_resetDataKeyframe(physical, physical_data, physical.key('initial').id)
    controller = RobotController(physical)
    assert physical.nu == 18
    assert np.any(physical.jnt_type == mujoco.mjtJoint.mjJNT_FREE)
    assert manifest['scene']['whip']['demonstration_times_s'] == [0., .1]
    assert manifest['scene']['duration_s'] == pytest.approx(1.1)
    path = np.array(manifest['waypoints']['demonstration'])
    for column, joint in enumerate(controller.joints):
        name = physical.joint(joint).name
        if name in LEFT_JOINTS:
            assert path[:, column] == pytest.approx([start[LEFT_JOINTS.index(name)], end[LEFT_JOINTS.index(name)]])
        else:
            assert path[:, column] == pytest.approx([physical_data.qpos[controller.qids[column]]] * 2)
    assert before == (recorded_scene.read_bytes(), recorded_scene.with_suffix('.json').read_bytes())


def test_export_rejects_changed_first_pose_and_path_collisions(recorded_scene, tmp_path, monkeypatch):
    model, data, qids = pose_editor_model(recorded_scene)
    start = data.qpos[qids].copy()
    changed = start.copy(); changed[0] += .001
    with pytest.raises(ValueError, match='initial pregrasped'):
        write_demonstration(tmp_path / 'changed.json', recorded_scene, [changed, changed], [0., .1])
    import demonstrations
    monkeypatch.setattr(demonstrations, 'robot_collisions', lambda *_: [{'body1': 'left_link'}])
    before = data.qpos.copy()
    with pytest.raises(ValueError, match='Path collision'):
        validate_path(model, data, qids, [start, start], [0., .1], 5.)
    assert data.qpos == pytest.approx(before)


def test_import_rejects_wrong_joints_and_changed_source(recorded_scene, tmp_path):
    model, data, qids = pose_editor_model(recorded_scene)
    start = data.qpos[qids].copy()
    destination = tmp_path / 'demo.json'
    obj = write_demonstration(destination, recorded_scene, [start, start], [0., .1])
    obj['joint_names'] = LEFT_JOINTS[::-1]
    destination.write_text(json.dumps(obj))
    with pytest.raises(ValueError, match='schema, joints'):
        load_demonstration(destination)
    obj['joint_names'] = LEFT_JOINTS
    obj['source_scene_sha256'] = 'changed'
    destination.write_text(json.dumps(obj))
    with pytest.raises(ValueError, match='source scene changed'):
        load_demonstration(destination)


@pytest.mark.parametrize('validation_error', [False, True])
@pytest.mark.parametrize('input_mode', ['sliders', 'tcp'])
def test_native_viewer_keyboard_flow_exports_sliders(recorded_scene, tmp_path, monkeypatch, validation_error, input_mode):
    from contextlib import nullcontext
    from types import SimpleNamespace
    from mujoco import viewer
    from teach_whip import record

    class Handle:
        def __init__(self, model, data, callback):
            self.data, self.callback, self.sync_count = data, callback, 0
            self.perturb = mujoco.MjvPerturb()
            self.cam = SimpleNamespace(lookat=np.zeros(3), distance=0., azimuth=0., elevation=0.)

        def __enter__(self):
            return self

        def __exit__(self, *_):
            pass

        def lock(self):
            return nullcontext()

        def is_running(self):
            return self.sync_count < 3

        def sync(self):
            self.sync_count += 1
            if self.sync_count == 1:
                if input_mode == 'sliders':
                    self.data.ctrl[0] += .001
                else:
                    self.data.mocap_pos[0] += [0., .005, 0.]
                self.callback(32)
            elif self.sync_count == 2:
                self.callback(257)

    monkeypatch.setattr(viewer, 'launch_passive', lambda m, d, key_callback, **_: Handle(m, d, key_callback))
    destination = tmp_path / 'keyboard.json'
    if validation_error:
        import teach_whip
        def reject(*_):
            raise ValueError('Path collision in test fixture')
        monkeypatch.setattr(teach_whip, 'write_demonstration', reject)
        assert not record(recorded_scene, destination)
        assert not destination.exists()
        draft = json.loads((tmp_path / 'draft.json').read_text())
        assert draft['draft'] and len(draft['positions_rad']) == 2
        assert 'Path collision' in draft['validation_error']
        return
    assert record(recorded_scene, destination)
    obj, _, _ = load_demonstration(destination)
    assert obj['times_s'] == [0., .5]
    if input_mode == 'sliders':
        assert obj['positions_rad'][1][0] - obj['positions_rad'][0][0] == pytest.approx(.001)
    else:
        model, data, qids = pose_editor_model(recorded_scene)
        initial_tcp = data.site_xpos[model.site('left_grasp').id].copy()
        data.qpos[qids] = obj['positions_rad'][1]
        mujoco.mj_forward(model, data)
        assert data.site_xpos[model.site('left_grasp').id] == pytest.approx(initial_tcp + [0., .005, 0.], abs=.0005)


def test_tcp_drag_follows_native_mocap_perturbation_with_fixed_other_arm(recorded_scene):
    model, data, qids = pose_editor_model(recorded_scene, tcp_target=True)
    drag = TcpDrag(model, data, qids)
    initial = data.qpos.copy()
    target = drag.goal + [0., .005, 0.]
    perturb = mujoco.MjvPerturb()
    perturb.select = model.body('teach_tcp_target').id
    perturb.active = mujoco.mjtPertBit.mjPERT_TRANSLATE
    perturb.refpos[:] = target
    perturb.refquat[:] = [1., 0., 0., 0.]
    mujoco.mjv_applyPerturbPose(model, data, perturb, 0)
    assert data.mocap_pos[drag.mocap] == pytest.approx(target)
    assert drag.update() is None
    assert drag.ready
    assert data.site_xpos[drag.site] == pytest.approx(target, abs=.0005)
    other = np.setdiff1d(np.arange(model.nq), qids)
    assert data.qpos[other] == pytest.approx(initial[other])
    assert np.max(np.abs(data.qpos[qids] - initial[qids])) <= .080001


def test_tcp_collision_rejected_and_can_recover(recorded_scene, monkeypatch):
    import teach_whip
    model, data, qids = pose_editor_model(recorded_scene, tcp_target=True)
    drag = TcpDrag(model, data, qids)
    before = data.qpos.copy()
    data.mocap_pos[drag.mocap] += [0., .005, 0.]
    monkeypatch.setattr(teach_whip, 'robot_collisions', lambda *_: [{'body1': 'left_link'}])
    assert 'collides' in drag.update()
    assert drag.blocked and not drag.ready
    assert data.qpos == pytest.approx(before)
    assert model.geom_rgba[drag.geom, 0] == 1
    monkeypatch.setattr(teach_whip, 'robot_collisions', lambda *_: [])
    data.mocap_pos[drag.mocap] += [0., .001, 0.]
    assert drag.update() is None
    assert drag.ready


def test_tcp_ik_failure_preserves_pose_and_disabled_mode_aligns_target(recorded_scene, monkeypatch):
    import teach_whip
    model, data, qids = pose_editor_model(recorded_scene, tcp_target=True)
    drag = TcpDrag(model, data, qids)
    before = data.qpos.copy()
    data.mocap_pos[drag.mocap] += [0., .005, 0.]
    def fail(*_, **__):
        raise ValueError('Unreachable TCP')
    monkeypatch.setattr(teach_whip, 'ik_position', fail)
    assert drag.update() == 'Unreachable TCP'
    assert data.qpos == pytest.approx(before)
    assert not drag.ready
    drag.enabled = False
    assert drag.update() is None
    assert drag.ready
    assert data.mocap_pos[drag.mocap] == pytest.approx(data.site_xpos[drag.site])


def test_tcp_selection_and_status_explain_mouse_gesture(recorded_scene):
    model, data, qids = pose_editor_model(recorded_scene, tcp_target=True)
    drag = TcpDrag(model, data, qids)
    perturb = mujoco.MjvPerturb()
    assert 'NOT selected' in drag.status(perturb)
    drag.enabled = False
    drag.blocked = True
    before = data.qpos.copy()
    drag.select(perturb)
    assert drag.enabled and not drag.blocked
    assert perturb.select == model.body('teach_tcp_target').id
    assert data.qpos == pytest.approx(before)
    assert 'Ctrl + RIGHT' in drag.status(perturb)
    perturb.active = mujoco.mjtPertBit.mjPERT_TRANSLATE
    assert 'Dragging' in drag.status(perturb)
    drag.blocked = True
    assert 'BLOCKED' in drag.status(perturb)
