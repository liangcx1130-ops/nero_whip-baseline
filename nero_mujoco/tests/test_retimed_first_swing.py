"""Coordinated clocks preserve the source motion and executable endpoints."""
import mujoco
import numpy as np
import pytest

import retimed_first_swing as retimed
from demonstrations import validate_reference


@pytest.mark.parametrize('values', [[-.01, 0.], [.31, 0.], [0., .31],
                                    [float('nan'), 0.], [0.]])
def test_bad_clocks_fail_before_output(tmp_path, values):
    output = tmp_path/'bad_clock'
    with pytest.raises(ValueError):
        retimed.generate_candidate(values, output)
    assert not output.exists()


def test_extreme_supported_clocks_are_monotone():
    times = np.linspace(0., 10.5, 20001)
    for delay in (0., .3):
        for advance in (-.1, .3):
            body, steering = retimed.source_clocks(times, [delay, advance])
            assert np.min(np.diff(body)) > 0.
            assert np.min(np.diff(steering)) > 0.


def test_retiming_preserves_reference_prefix_tail_and_joint_ranges():
    if not (retimed.PROFILE/'reference.npz').exists():
        pytest.skip('Reviewed reference required')
    model = mujoco.MjModel.from_xml_path(str(retimed.cem.SOURCE))
    with np.load(retimed.PROFILE/'reference.npz') as reference:
        times = reference['resampled_source_times_s'].copy()
        original = reference['positions_rad'].copy()
    zero, _ = retimed.transform(model, times, original, [0., 0.])
    np.testing.assert_array_equal(zero, original)
    path, audit = retimed.transform(model, times, original, [.1, .1])
    np.testing.assert_array_equal(path[times <= 4.5], original[times <= 4.5])
    np.testing.assert_array_equal(path[times >= 9.8], original[times >= 9.8])
    ids = [model.joint(f'right_joint{i}').id for i in range(1, 8)]
    validate_reference(path, times/1.5, model.jnt_range[ids], 5., 'pchip')
    assert audit['terminal_reference_downward']
