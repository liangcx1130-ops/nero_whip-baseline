"""Target-plane planning preserves timing, physical limits and final pose."""
import json

import mujoco
import numpy as np
import pytest

import aligned_swing_whip as aligned
from demonstrations import validate_reference


@pytest.fixture(scope='module')
def source():
    if not (aligned.world.SOURCE_PROFILE/'reference.npz').exists():
        pytest.skip('Reviewed reference required')
    model = mujoco.MjModel.from_xml_path(str(aligned.cem.SOURCE))
    with np.load(aligned.world.SOURCE_PROFILE/'reference.npz') as data:
        times = data['resampled_source_times_s'].copy()
        positions = data['positions_rad'].copy()
    return model, times, positions


@pytest.mark.parametrize('values', [[2.01, 0.], [.5, .151], [float('nan'), 0.], [.5]])
def test_invalid_alignment_before_output(tmp_path, values):
    output = tmp_path/'invalid'
    with pytest.raises(ValueError):
        aligned.generate_candidate(values, output)
    assert not output.exists()


def test_zero_alignment_exactly_preserves_source(source):
    model, times, positions = source
    path, audit = aligned.transform(model, times, positions, [0., 0.])
    np.testing.assert_array_equal(path, positions)
    assert audit['terminal_reference_downward']


@pytest.mark.parametrize('aim', [-.081, .081, float('nan')])
def test_invalid_aim_before_output(tmp_path, aim):
    output = tmp_path/'invalid_aim'
    with pytest.raises(ValueError):
        aligned.generate_candidate([1., .08], output, lateral_aim_m=aim)
    assert not output.exists()


def test_lateral_aim_preserves_physical_reference_and_endpoints(source):
    model, times, positions = source
    path, audit = aligned.transform(model, times, positions, [1.8, .08], lateral_aim_m=.04)
    ids = [model.joint(f'right_joint{i}').id for i in range(1, 8)]
    validate_reference(path, times/1.5, model.jnt_range[ids], 5., 'pchip')
    np.testing.assert_array_equal(path[times <= 4.5], positions[times <= 4.5])
    np.testing.assert_array_equal(path[times >= 9.8], positions[times >= 9.8])
    assert audit['lateral_aim_world_y_m'] == .04
    assert audit['maximum_reviewed_tcp_change_m'] < .4
    assert audit['terminal_reference_downward']


@pytest.mark.parametrize('values', [[.5, 0.], [1., 0.], [1., -.08]])
def test_alignment_has_physical_reference_and_preserves_endpoints(source, values):
    model, times, positions = source
    original = positions.copy()
    path, audit = aligned.transform(model, times, positions, values)
    ids = [model.joint(f'right_joint{i}').id for i in range(1, 8)]
    validate_reference(path, times/1.5, model.jnt_range[ids], 5., 'pchip')
    np.testing.assert_array_equal(path[times <= 4.5], positions[times <= 4.5])
    np.testing.assert_array_equal(path[times >= 9.8], positions[times >= 9.8])
    np.testing.assert_array_equal(positions, original)
    assert audit['plane_anchor_source_s'] == pytest.approx(7.)
    assert audit['maximum_reviewed_tcp_change_m'] < .4
    assert audit['terminal_reference_downward']
    assert np.max(abs(path-positions)) > .01


def test_normal_entry_point_has_consistent_native_window(tmp_path, source):
    scene, audit = aligned.generate_candidate([1., 0.], tmp_path/'candidate')
    manifest = json.loads(scene.with_suffix('.json').read_text())
    assert manifest['scene']['whip']['first_forward_window_s'] == aligned.cem.WINDOW
    assert audit['first_forward_window_s'] == aligned.cem.WINDOW
    times = manifest['scene']['whip']['demonstration_times_s']
    assert manifest['scene']['duration_s'] == pytest.approx(times[-1]+2.)
