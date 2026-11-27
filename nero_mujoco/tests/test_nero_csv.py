from pathlib import Path
import json
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
import pytest

from build_scene import read_scene_manifest
from demonstrations import (load_demonstration, prepare_demonstration_scene, reference_peak_speeds,
                            reference_slopes, sample_reference)
from import_nero_csv import import_recording, read_nero_csv
from tasks import whip


def write_csv(path, rows):
    path.write_text('timestamp,j0,j1,j2,j3,j4,j5,j6,gripper\n' + '\n'.join(rows) + '\n')


def test_csv_units_and_timing_are_explicit(tmp_path):
    path = tmp_path / 'test.csv'
    write_csv(path, ['100,0,0,0,90,0,0,0,.03', '110,0,0,0,91,0,0,0,.03'])
    times, q, grip = read_nero_csv(path, 'ms', 'deg')
    assert times == pytest.approx([0., .01])
    assert q[:, 3] == pytest.approx(np.deg2rad([90., 91.]))
    assert grip == pytest.approx([.03, .03])
    with pytest.raises(ValueError, match='units'):
        read_nero_csv(path, 'minutes')


@pytest.mark.parametrize('rows', [
    ['0,0,0,0,1,0,0,0,.03'],
    ['1,0,0,0,1,0,0,0,.03', '1,0,0,0,1,0,0,0,.03'],
    ['0,0,0,0,1,0,0,0,.03', '10,nan,0,0,1,0,0,0,.03'],
])
def test_csv_rejects_incomplete_nonfinite_and_duplicate_time(tmp_path, rows):
    path = tmp_path / 'bad.csv'; write_csv(path, rows)
    with pytest.raises(ValueError):
        read_nero_csv(path)


def test_pchip_preserves_continuous_linear_motion_and_endpoint_hold():
    times = np.array([0., .1, .25, .4])
    path = np.column_stack((2 * times, -times))
    slopes = reference_slopes(path, times)
    assert slopes == pytest.approx(np.tile([2., -1.], (4, 1)))
    assert reference_peak_speeds(path, times, 'pchip') == pytest.approx([2.] * 3)
    for t in [-1., .05, .175, .35, .5]:
        assert sample_reference(path, times, t, 'pchip', slopes) == pytest.approx([2*np.clip(t, 0, .4), -np.clip(t, 0, .4)])


def test_pchip_no_position_overshoot_and_exact_velocity_peak():
    times = np.array([0., .2, .5, .6, 1.])
    path = np.array([[0.], [.3], [.3], [.1], [.2]])
    slopes = reference_slopes(path, times)
    assert slopes[1:4] == pytest.approx(np.zeros((3, 1)))
    peaks = reference_peak_speeds(path, times, 'pchip')
    for i in range(len(times) - 1):
        grid = np.linspace(times[i], times[i+1], 1001)
        values = np.array([sample_reference(path, times, t, 'pchip', slopes)[0] for t in grid])
        assert values.min() >= min(path[i, 0], path[i+1, 0]) - 1e-12
        assert values.max() <= max(path[i, 0], path[i+1, 0]) + 1e-12
        assert np.max(abs(np.diff(values) / np.diff(grid))) == pytest.approx(peaks[i], rel=.003)


@pytest.mark.skipif(not (Path(__file__).resolve().parents[1] / 'build/dual_nero_mujoco.urdf').exists(), reason='Prepare robot meshes')
def test_import_right_arm_physical_attachment_and_metadata(tmp_path):
    path = tmp_path / 'safe.csv'
    write_csv(path, ['0,0,0,0,1.51145,0,0,0,.03451', '100,0,0,0,1.51145,0,0,0,.03451',
                     '200,.001,0,0,1.51145,0,0,0,.03451'])
    before = path.read_bytes()
    result = import_recording(path, tmp_path / 'imported', 'right')
    assert result['status'] == 'imported', result
    obj, scene, manifest = load_demonstration(result['demonstration'])
    assert obj['joint_names'] == [f'right_joint{i}' for i in range(1, 8)]
    assert not obj['import']['trajectory_modified']
    assert manifest['scene']['whip']['holding_arm'] == 'right'
    assert manifest['scene']['acceleration_feedforward'] is False
    constraints = ET.parse(scene).getroot().findall('equality/connect')
    assert len(constraints) == 1 and constraints[0].get('site1') == 'right_grasp'
    assert constraints[0].get('site2') == 'rope_start'
    derived = prepare_demonstration_scene(result['demonstration'], tmp_path / 'derived')
    generated = read_scene_manifest(derived)
    model = mujoco.MjModel.from_xml_path(str(derived))
    for t in [0., .15, .2]:
        waypoints = {key: np.array(value) for key, value in generated['waypoints'].items()}
        target = whip.target_at(t, None, None, generated['scene'], waypoints)
        from control import RobotController
        controller = RobotController(model)
        column = controller.joints.index(model.joint('right_joint1').id)
        expected = sample_reference(obj['positions_rad'], obj['times_s'], t, 'pchip')
        assert target[column] == pytest.approx(expected[0])
    assert path.read_bytes() == before
    with pytest.raises(FileExistsError):
        import_recording(path, tmp_path / 'imported', 'right')


def test_raw_joint_limit_violation_is_rejected_and_preserved(tmp_path):
    source = Path(__file__).resolve().parents[1] / 'build/dual_nero_mujoco.urdf'
    if not source.exists():
        pytest.skip('Prepare robot meshes')
    path = tmp_path / 'outside.csv'
    write_csv(path, ['0,0,0,0,-1.05,0,0,0,.03', '10,0,0,0,-1.05,0,0,0,.03'])
    result = import_recording(path, tmp_path / 'rejected', 'right')
    assert result['status'] == 'rejected_joint_limits'
    assert not result['trajectory_modified']
    assert result['out_of_limit_samples'] == 2
    assert not (tmp_path / 'rejected/demo.json').exists()
    assert (tmp_path / 'rejected/original.csv').read_bytes() == path.read_bytes()


def test_projection_changes_only_out_of_limit_samples_and_preserves_time(tmp_path, monkeypatch):
    import import_nero_csv
    source = Path(__file__).resolve().parents[1] / 'build/dual_nero_mujoco.urdf'
    if not source.exists():
        pytest.skip('Prepare robot meshes')
    path = tmp_path / 'outside.csv'
    write_csv(path, ['20,.1,.2,.3,1.5,.4,0,0,.03', '10020,.1,.2,.3,-1.04899,.4,0,0,.03'])
    captured = {}
    def stop_after_mapping(*_, **kwargs):
        captured.update(kwargs['joint_trajectory'])
        raise ValueError('Stop before generating the test scene')
    monkeypatch.setattr(import_nero_csv, 'build_scene', stop_after_mapping)
    result = import_recording(path, tmp_path / 'projected', 'right', limit_policy='project')
    assert result['trajectory_modified']
    assert result['maximum_adjustment_rad'] == pytest.approx([0., 0., 0., .03899, 0., 0., 0.])
    assert captured['times_s'] == pytest.approx([0., 10.])
    assert captured['positions_rad'][1] == pytest.approx([.1, .2, .3, -1.01, .4, 0., 0.])
    assert result['status'] == 'rejected_scene_or_path'
