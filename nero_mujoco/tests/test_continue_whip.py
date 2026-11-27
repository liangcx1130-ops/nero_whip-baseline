"""Contracts for independent backswing correction and viewed-path preservation."""
from copy import deepcopy
import json

import mujoco
import numpy as np
import pytest

import cem_demonstration as cem


ZERO = np.array([0., 0., 0., 0., 0., 7.8, 1.2, 0.])


def backswing(**changes):
    value = dict(joint_offsets_deg=[0., 2., -1., 0., 0., 0., 0.],
                 start_s=5.2, rise_s=.7, hold_s=.4, fall_s=.8)
    value.update(changes)
    return value


@pytest.fixture(scope='module')
def frozen():
    if not cem.SOURCE.exists() or not (cem.BASE/'reference.npz').exists():
        pytest.skip('Frozen scene and accepted reference required')
    model = mujoco.MjModel.from_xml_path(str(cem.SOURCE))
    with np.load(cem.BASE/'reference.npz', allow_pickle=False) as archive:
        times = archive['resampled_source_times_s'].copy()
        positions = archive['positions_rad'].copy()
    return model, times, positions


@pytest.mark.parametrize('changes', [
    {'joint_offsets_deg': [0.] * 6},
    {'joint_offsets_deg': [0.] * 8},
    {'joint_offsets_deg': [21.] + [0.] * 6},
    {'joint_offsets_deg': [float('nan')] + [0.] * 6},
    {'joint_offsets_deg': [float('inf')] + [0.] * 6},
    {'start_s': 4.49},
    {'start_s': float('nan')},
    {'rise_s': .49},
    {'hold_s': -.01},
    {'fall_s': .49},
    {'fall_s': float('inf')},
    {'hold_s': 3.},
])
def test_invalid_backswing_fails_before_output_creation(tmp_path, changes):
    value = backswing(**changes)
    with pytest.raises(ValueError):
        cem.validate_backswing_correction(value)
    output = tmp_path/'invalid'
    with pytest.raises(ValueError):
        cem.generate_candidate(ZERO, output, preparation_start=4.5,
                               preparation_rise=1.5, backswing_correction=value)
    assert not output.exists()


def test_backswing_support_accepts_earlier_phase_but_forward_contract_stays_strict():
    value = backswing(start_s=4.5, rise_s=.5, hold_s=0., fall_s=.5)
    cem.validate_backswing_correction(value)
    with pytest.raises(ValueError):
        cem.validate_forward_correction(value)
    cem.validate_backswing_correction(None)


def test_none_backswing_preserves_default_reference_exactly(frozen):
    model, times, positions = frozen
    directory = cem.ROOT/'build/two_stage_whip/cem_01/g00_00'
    if not (directory/'reference.npz').exists():
        pytest.skip('Previously viewed saved candidate required')
    audit = json.loads((directory/'candidate.json').read_text())
    theta = np.array([audit['cem_parameters'][name] for name in cem.NAMES])
    path, result = cem.transform_reference(model, times, positions, theta, 4.5, 1.5,
        forward_correction=audit['independent_forward_correction'],
        backswing_correction=None)
    # Recompute the default on the same numerical backend. Historical IK output
    # depends on MuJoCo, NumPy and BLAS versions, unlike this no-op contract.
    baseline, _ = cem.transform_reference(model, times, positions, theta, 4.5, 1.5,
        forward_correction=audit['independent_forward_correction'])
    np.testing.assert_array_equal(path, baseline)
    assert result['independent_backswing_correction'] is None
    assert result['terminal_reference_downward']


def test_backswing_changes_only_supported_interval_and_preserves_inputs(frozen):
    model, times, positions = frozen
    theta = np.array([.12, 0., 0., -.2, 10., 8.4, 1.2, 0.])
    value = backswing()
    original_times, original_positions = times.copy(), positions.copy()
    original_value = deepcopy(value)
    baseline, _ = cem.transform_reference(model, times, positions, theta, 4.5, 1.5)
    corrected, audit = cem.transform_reference(model, times, positions, theta, 4.5, 1.5,
                                               backswing_correction=value)
    end = sum(value[k] for k in ('start_s', 'rise_s', 'hold_s', 'fall_s'))
    np.testing.assert_array_equal(corrected[times <= value['start_s']], baseline[times <= value['start_s']])
    np.testing.assert_array_equal(corrected[times >= end], baseline[times >= end])
    assert np.max(np.abs(corrected-baseline)) > .02
    np.testing.assert_array_equal(times, original_times)
    np.testing.assert_array_equal(positions, original_positions)
    assert value == original_value
    assert audit['terminal_reference_downward']
    assert audit['independent_backswing_correction'] == value


def test_overlapping_forward_and_backswing_pulses_are_independent(frozen):
    model, times, positions = frozen
    value = backswing()
    forward = dict(joint_offsets_deg=[1., 0., 1., 0., 0., 0., 0.],
                   start_s=6.4, rise_s=.7, hold_s=.4, fall_s=.8)
    baseline, _ = cem.transform_reference(model, times, positions, ZERO, 4.5, 1.5)
    back_only, _ = cem.transform_reference(model, times, positions, ZERO, 4.5, 1.5,
                                          backswing_correction=value)
    forward_only, _ = cem.transform_reference(model, times, positions, ZERO, 4.5, 1.5,
                                             forward_correction=forward)
    both, _ = cem.transform_reference(model, times, positions, ZERO, 4.5, 1.5,
        forward_correction=forward, backswing_correction=value)
    np.testing.assert_allclose(both-baseline, back_only-baseline+forward_only-baseline, atol=1e-15)
    assert np.max(abs(both-back_only)) > .01
    assert np.max(abs(both-forward_only)) > .02


def test_backswing_cannot_bypass_real_joint_limits(frozen):
    model, times, positions = frozen
    value = backswing(joint_offsets_deg=[0., 0., 0., 0., 0., 20., 0.])
    with pytest.raises(ValueError, match='joint position limits'):
        cem.transform_reference(model, times, positions, ZERO, 4.5, 1.5,
                                 backswing_correction=value)


def trial(directory, **changes):
    value = dict(directory=directory, valid=True, hard_constraints_passed=True,
                 feasible=False, first_forward_hit=False, knock_off=False,
                 promoted=False, violation=.1, outgoing_gap_m=.5,
                 departure_progress=0., first_forward_impulse_ns=0., reference_rms_rad=0.,
                 impulses_ns={'rope_table_edge': .1})
    value.update(changes)
    return value


def test_continuation_screen_has_18_unique_bounded_vectors_and_exact_seed_identity():
    import continue_whip as driver
    samples = driver.screen_samples()
    assert len(samples) == 18
    assert len({tuple(sample) for sample in samples}) == len(samples)
    np.testing.assert_array_equal(samples[0], driver.seed(driver.VIEWED))
    np.testing.assert_array_equal(samples[1], driver.seed(driver.REPAIR))
    viewed = json.loads(driver.VIEWED.read_text())
    repair = json.loads(driver.REPAIR.read_text())
    np.testing.assert_array_equal(samples[0][:7], viewed['two_stage_parameters'])
    np.testing.assert_array_equal(samples[1][:7], repair['two_stage_parameters'])
    for sample in samples:
        base, forward, back = driver.parameters(sample)
        assert base[4] == 10.
        assert back['joint_offsets_deg'][0] == 0.
        cem.validate_forward_correction(forward)
        cem.validate_backswing_correction(back)


def test_repair_beam_keeps_zero_edge_body_contact_hypothesis_without_promoting_it():
    import continue_whip as driver
    clean_robot = trial('clean_robot')
    zero_edge = trial('zero_edge', impulses_ns={'rope_robot': .002}, violation=.2)
    original = deepcopy([clean_robot, zero_edge])
    assert driver.beam_order([clean_robot, zero_edge], 'repair')[0] is zero_edge
    assert driver.beam_order([clean_robot, zero_edge], 'clearance') == [clean_robot]
    assert driver.beam_order([clean_robot, zero_edge], 'target') == [clean_robot]
    assert [clean_robot, zero_edge] == original
    clear = trial('fully_clear', feasible=True, impulses_ns={})
    assert cem.rank_result(clear) < cem.rank_result(zero_edge)
    assert not zero_edge['promoted']


def test_repair_beam_excludes_invalid_hard_failures_and_prefers_mild_contact():
    import continue_whip as driver
    mild = trial('mild', impulses_ns={'rope_robot': .002})
    invalid = trial('invalid', valid=False, impulses_ns={})
    hard_failure = trial('hard', hard_constraints_passed=False, impulses_ns={})
    strong = trial('strong', impulses_ns={'rope_robot': .02}, outgoing_gap_m=0.)
    assert driver.beam_order([invalid, hard_failure, strong, mild], 'repair') == [mild]
    for beam in ('clearance', 'target', 'repair'):
        assert driver.beam_order([invalid, hard_failure], beam) == []


@pytest.mark.parametrize('beam', ['clearance', 'target', 'repair'])
def test_profile_elites_and_anchors_never_import_other_fixed_coordinates(beam):
    import continue_whip as driver
    mean = driver.seed(driver.VIEWED)
    local_parameters = mean.copy()
    local_parameters[driver.ACTIVE] += np.array([0., 1., 1., 0., 0., 1., 0., 0.])
    local = trial('local', continuation_parameters=local_parameters.tolist())
    other = trial('other', continuation_parameters=driver.seed(driver.REPAIR).tolist(),
                  feasible=True, impulses_ns={}, violation=0., outgoing_gap_m=0.)
    assert driver.beam_order([local, other], beam)[0] is other
    assert driver.profile_order([local, other], beam, mean) == [local]
    assert driver.profile_order([other], beam, mean) == []


def test_invalid_continuation_parameters_are_rejected():
    import continue_whip as driver
    for values in ([0.] * 11, [float('nan')] * 12):
        with pytest.raises(ValueError, match='twelve bounded'):
            driver.parameters(values)
