import hashlib
import json

import numpy as np
import pytest

from replay_task import load_recording


@pytest.fixture
def saved_run(tmp_path):
    scene = tmp_path / 'run.scene.xml'
    scene.write_text('<mujoco><worldbody><body><joint name="j"/><geom type="sphere" size=".1"/></body></worldbody></mujoco>')
    digest = hashlib.sha256(scene.read_bytes()).hexdigest()
    scene.with_suffix('.json').write_text(json.dumps({'xml_sha256': digest}))
    report = tmp_path / 'run.json'
    report.write_text(json.dumps({'scene_path': str(scene), 'task': 'retrieve'}))
    np.savez(report.with_suffix('.npz'), qpos=[[0.], [.2]], times_s=[0., .02], scene_xml_sha256=digest)
    return report, digest


def test_load_saved_states_and_relocate_snapshot(saved_run):
    report, _ = saved_run
    report.write_text(json.dumps({'scene_path': '/missing/old/run.scene.xml'}))
    model, qpos, times, _ = load_recording(report)
    assert model.nq == 1
    assert qpos[:, 0] == pytest.approx([0., .2])
    assert times == pytest.approx([0., .02])


def test_reject_mismatched_scene(saved_run):
    report, _ = saved_run
    np.savez(report.with_suffix('.npz'), qpos=[[0.], [.2]], times_s=[0., .02], scene_xml_sha256='wrong')
    with pytest.raises(ValueError, match='different scene'):
        load_recording(report)


@pytest.mark.parametrize('qpos,times', [([[0.], [.2]], [0., 0.]), ([[0., 1.], [.2, 1.]], [0., .02]), ([[0.], [float('nan')]], [0., .02])])
def test_reject_invalid_states(saved_run, qpos, times):
    report, digest = saved_run
    np.savez(report.with_suffix('.npz'), qpos=qpos, times_s=times, scene_xml_sha256=digest)
    with pytest.raises(ValueError, match='Invalid saved states'):
        load_recording(report)
