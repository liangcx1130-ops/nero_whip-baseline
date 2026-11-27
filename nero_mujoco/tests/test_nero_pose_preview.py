import csv
from pathlib import Path

import mujoco
import numpy as np
import pytest

from demonstrations import reference_slopes
from replay_nero_pose import preview, reference_state
from replay_task import load_recording


def test_raw_out_of_limit_angles_are_not_projected_in_pose_reference():
    times = np.array([0., .01, .02])
    q = np.zeros((3, 7));q[:, 3] = [-1.04899, -1.04899, -1.04899]
    position, velocity = reference_state(.005, times, q, reference_slopes(q, times))
    assert position[3] == pytest.approx(-1.04899, abs=1e-14)
    assert velocity == pytest.approx(np.zeros(7))


SOURCE = Path(__file__).resolve().parents[1]/'build/parametric_whip/v1_final/run.scene.xml'


@pytest.mark.skipif(not SOURCE.exists(), reason='Independent V1 scene required')
@pytest.mark.parametrize('motion_speed', [1., 1.5])
def test_pose_preview_preserves_scene_initial_state_and_marks_external_drive(tmp_path, motion_speed):
    model = mujoco.MjModel.from_xml_path(str(SOURCE))
    joints = [model.joint(f'right_joint{i}').id for i in range(1, 8)]
    q = model.key_qpos[model.key('initial').id, model.jnt_qposadr[joints]]
    raw = np.tile(q, (3, 1));raw[:, 0] += [0., .002, .004]
    source = tmp_path/'source.csv'
    with source.open('w', newline='') as f:
        writer = csv.writer(f);writer.writerow(['timestamp', *[f'j{i}' for i in range(7)], 'gripper'])
        for t, row in zip([0., 10., 20.], raw):writer.writerow([t, *row, .0345])
    original = SOURCE.read_bytes(), SOURCE.with_suffix('.json').read_bytes(), source.read_bytes()
    report = preview(source, SOURCE, tmp_path/'preview', transition=.02, tail=.02,
                     motion_speed=motion_speed)
    assert report['completed'] and report['numerically_valid']
    assert report['diagnostic_only'] and not report['task_success']
    assert not report['eligible_as_final_result']
    assert all(report['physical_scene_invariants'].values())
    assert all(report['source_preserved'].values())
    assert original == (SOURCE.read_bytes(), SOURCE.with_suffix('.json').read_bytes(), source.read_bytes())
    state = np.load(tmp_path/'preview/run.npz')
    np.testing.assert_array_equal(state['qpos'][-1, model.jnt_qposadr[joints]], raw[-1])
    reference = np.load(tmp_path/'preview/reference.npz')
    np.testing.assert_array_equal(reference['csv_q_rad'], raw)
    np.testing.assert_array_equal(reference['csv_time_s'], [0., .01, .02])
    np.testing.assert_array_equal(reference['motion_time_s'], reference['csv_time_s']/motion_speed)
    assert report['csv_motion_end_s'] == pytest.approx(.02+.02/motion_speed)
    assert report['pose_preview']['final_hold_s'] == .02
    slopes = reference_slopes(raw, reference['motion_time_s'])
    for stamp, position, velocity in zip(state['times_s'], state['qpos'], state['qvel']):
        if .02 <= stamp <= report['csv_motion_end_s']:
            expected_q, expected_v = reference_state(stamp-.02, reference['motion_time_s'], raw, slopes)
            np.testing.assert_allclose(position[model.jnt_qposadr[joints]], expected_q, atol=1e-14)
            np.testing.assert_allclose(velocity[model.jnt_dofadr[joints]], expected_v, atol=1e-14)
    frozen = mujoco.MjModel.from_xml_path(str(tmp_path/'preview/run.scene.xml'))
    np.testing.assert_array_equal(frozen.key_qpos, model.key_qpos)
    cropped_model, cropped_q, _, cropped_report = load_recording(tmp_path/'preview/csv_motion.json')
    assert cropped_model.nq == model.nq and len(cropped_q) >= 2
    assert cropped_report['diagnostic_only'] and not cropped_report['eligible_as_final_result']


@pytest.mark.parametrize('speed', [0., -1., float('nan'), float('inf')])
def test_pose_preview_rejects_invalid_motion_speed_before_creating_output(tmp_path, speed):
    with pytest.raises(ValueError, match='Motion speed'):
        preview(tmp_path/'missing.csv', SOURCE, tmp_path/'output', motion_speed=speed)
    assert not (tmp_path/'output').exists()


def test_retimed_reference_preserves_path_and_increases_velocity_by_half():
    times = np.array([0., .2, .5, 1.])
    q = np.array([[0.]*7, [.1]*7, [.3]*7, [.4]*7])
    faster_times = times/1.5
    for t in np.linspace(0., .99, 50):
        original_q, original_v = reference_state(t, times, q, reference_slopes(q, times))
        faster_q, faster_v = reference_state(t/1.5, faster_times, q, reference_slopes(q, faster_times))
        np.testing.assert_allclose(faster_q, original_q, atol=1e-14)
        np.testing.assert_allclose(faster_v, original_v*1.5, atol=1e-14)
