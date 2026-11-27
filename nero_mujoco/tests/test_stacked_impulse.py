"""Regression checks for bounded short-impact trajectory search and scoring."""
from copy import deepcopy

import numpy as np
import pytest

from build.stacked_impulse_01.search import DEFAULT, adjust_reference, score_report, validate_parameters


def reference():
    times = np.linspace(0., 7., 351)
    path = np.column_stack([np.sin(times*.2+i)*.1 for i in range(18)])
    return path, times, list(range(9, 16))


def test_zero_adjustment_preserves_reference_exactly():
    path, times, columns = reference()
    np.testing.assert_array_equal(adjust_reference(path, times, columns, 0., 0.), path)


def test_local_adjustment_preserves_preparation_finish_and_other_arm():
    path, times, columns = reference()
    original = path.copy()
    result = adjust_reference(path, times, columns, .04, 6.)
    inactive = (times <= 4.85) | (times >= 6.3)
    np.testing.assert_array_equal(result[inactive], path[inactive])
    np.testing.assert_array_equal(result[:, :9], path[:, :9])
    np.testing.assert_array_equal(result[:, 16:], path[:, 16:])
    np.testing.assert_array_equal(path, original)
    assert np.max(abs(result-path)) > .01


@pytest.mark.parametrize('key,value', [('lift_deg', 20.), ('wrist_deg', -1.),
    ('advance_s', float('nan')), ('mass_factor', 2.), ('azimuth_deg', 90.)])
def test_local_parameter_bounds_are_enforced(key, value):
    with pytest.raises(ValueError):
        validate_parameters(dict(DEFAULT, **{key: value}))


def report():
    return dict(numerically_valid=True, completed=True, stacked_target_hit_success=True,
        stack_hit_audit=dict(blocks={'3': dict(first_contact=dict(time_s=5.6))},
            direct_robot_block_impulses_ns={}, robot_table_normal_impulse_ns=0.,
            table_edge_contact=dict(normal_impulse_ns=0.), rope_robot_normal_impulse_ns=.00038),
        short_impact_audit=dict(windows_s={'0.2': dict(maximum_horizontal_displacement=.01,
            peak_horizontal_speed=.2)}, other_layer_rope_impulse_first_200ms_ns=.002,
            target_fast_ejected=False))


def test_early_score_ignores_final_displacement_and_late_speed():
    baseline = report()
    altered = deepcopy(baseline)
    altered['ejection_audit'] = dict(maximum_horizontal_displacement_m=100.,
        maximum_horizontal_speed_m_s=100.)
    assert score_report(baseline) == score_report(altered)
    assert score_report(baseline)['feasible']


@pytest.mark.parametrize('violation', ['wrong_layer', 'edge', 'rope_arm', 'invalid'])
def test_search_score_rejects_collision_and_target_identity_failures(violation):
    value = report()
    audit = value['stack_hit_audit']
    if violation == 'wrong_layer':
        audit['blocks']['4'] = dict(first_contact=dict(time_s=5.5))
    elif violation == 'edge':
        audit['table_edge_contact']['normal_impulse_ns'] = .01
    elif violation == 'rope_arm':
        audit['rope_robot_normal_impulse_ns'] = .01
    else:
        value['numerically_valid'] = False
    assert not score_report(value)['feasible']
    assert score_report(value)['score'] < 0.
