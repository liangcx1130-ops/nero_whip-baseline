"""Contracts for independently supported forward-action corrections."""
from copy import deepcopy

import mujoco
import numpy as np
import pytest

from cem_demonstration import (
    BASE, SOURCE, forward_correction_reference, generate_candidate,
    transform_reference, validate_forward_correction,
)


ZERO = np.array([0., 0., 0., 0., 0., 7.8, 1.2, 0.])


def correction(**changes):
    value = dict(joint_offsets_deg=[2., -1., 1., 0., 0., 0., 0.],
                 start_s=6.4, rise_s=.7, hold_s=.5, fall_s=.8)
    value.update(changes)
    return value


@pytest.fixture(scope='module')
def frozen():
    if not SOURCE.exists() or not (BASE/'reference.npz').exists():
        pytest.skip('Frozen scene and accepted reference required')
    model = mujoco.MjModel.from_xml_path(str(SOURCE))
    with np.load(BASE/'reference.npz', allow_pickle=False) as archive:
        times = archive['resampled_source_times_s'].copy()
        positions = archive['positions_rad'].copy()
    return model, times, positions


@pytest.mark.parametrize('changes', [
    {'joint_offsets_deg': [0.] * 6},
    {'joint_offsets_deg': [0.] * 8},
    {'joint_offsets_deg': [21.] + [0.] * 6},
    {'joint_offsets_deg': [-21.] + [0.] * 6},
    {'joint_offsets_deg': [float('nan')] + [0.] * 6},
    {'joint_offsets_deg': [float('inf')] + [0.] * 6},
    {'start_s': 6.19},
    {'start_s': float('nan')},
    {'rise_s': .49},
    {'rise_s': float('inf')},
    {'hold_s': -.01},
    {'hold_s': float('nan')},
    {'fall_s': .49},
    {'fall_s': float('inf')},
    {'hold_s': 2.},
])
def test_invalid_forward_corrections_fail_before_output(tmp_path, changes):
    value = correction(**changes)
    with pytest.raises(ValueError, match='independent forward correction'):
        validate_forward_correction(value)
    output = tmp_path/'rejected'
    with pytest.raises(ValueError, match='independent forward correction'):
        generate_candidate(ZERO, output, forward_correction=value)
    assert not output.exists()


def test_boundary_values_are_accepted():
    validate_forward_correction(correction(joint_offsets_deg=[20., -20., 0., 0., 0., 0., 0.],
                                           start_s=6.2, rise_s=.5, hold_s=0., fall_s=.5))
    validate_forward_correction(correction(start_s=6.5, rise_s=1., hold_s=1., fall_s=1.3))


def test_pulse_has_exact_support_smooth_transitions_and_plateau():
    value = correction(start_s=6.5, rise_s=.75, hold_s=.5, fall_s=.75)
    times = np.array([0., 6.5, 6.5+1e-5, 7.25, 7.5, 7.75, 8.5-1e-5, 8.5, 10.])
    pulse = forward_correction_reference(times, value)
    np.testing.assert_array_equal(pulse[[0, 1, 7, 8]], 0.)
    np.testing.assert_allclose(pulse[3:6], np.tile(np.radians(value['joint_offsets_deg']), (3, 1)), atol=1e-15)
    assert np.max(np.abs(pulse[[2, 6]])) < 1e-12
    assert np.all(pulse[:, 3:] == 0.)


def test_none_and_zero_offsets_preserve_the_legacy_reference(frozen):
    model, times, positions = frozen
    legacy, _ = transform_reference(model, times, positions, ZERO)
    explicit_none, _ = transform_reference(model, times, positions, ZERO, forward_correction=None)
    zero, audit = transform_reference(model, times, positions, ZERO,
        forward_correction=correction(joint_offsets_deg=[0.] * 7))
    np.testing.assert_array_equal(forward_correction_reference(times, None), 0.)
    np.testing.assert_array_equal(legacy, positions)
    np.testing.assert_array_equal(explicit_none, legacy)
    np.testing.assert_array_equal(zero, legacy)
    assert audit['maximum_accepted_tcp_change_m'] == 0.


def test_independent_forward_pulse_preserves_preparation_and_terminal_pose(frozen):
    model, times, positions = frozen
    value = correction()
    original_value = deepcopy(value)
    original_times, original_positions = times.copy(), positions.copy()
    prepared = np.array([.12, 0., 0., 0., 10., 8.4, 1.2, 0.])
    before, _ = transform_reference(model, times, positions, prepared, 4.5, 1.5)
    after, audit = transform_reference(model, times, positions, prepared, 4.5, 1.5,
                                      forward_correction=value)
    end = sum(value[k] for k in ('start_s', 'rise_s', 'hold_s', 'fall_s'))
    np.testing.assert_array_equal(after[times <= value['start_s']], before[times <= value['start_s']])
    np.testing.assert_array_equal(after[times >= end], before[times >= end])
    assert np.max(np.abs(after-before)) > .01
    np.testing.assert_array_equal(times, original_times)
    np.testing.assert_array_equal(positions, original_positions)
    assert value == original_value
    assert audit['terminal_reference_downward']
    assert audit['independent_forward_correction'] == value


@pytest.mark.parametrize('joint_index', [0, 1, 2])
def test_opposite_shoulder_elbow_pulses_move_actual_tcp_in_opposite_directions(frozen, joint_index):
    model, times, positions = frozen
    sample = int(np.argmin(np.abs(times-7.3)))
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.key('initial').id)
    qids = [model.joint(f'right_joint{i}').qposadr[0] for i in range(1, 8)]
    sid = model.site('right_grasp').id
    data.qpos[qids] = positions[sample]
    mujoco.mj_kinematics(model, data)
    baseline_tcp = data.site_xpos[sid].copy()
    displacements = []
    for angle in (-2., 2.):
        angles = [0.] * 7
        angles[joint_index] = angle
        path, audit = transform_reference(model, times, positions, ZERO,
            forward_correction=correction(joint_offsets_deg=angles))
        data.qpos[qids] = path[sample]
        mujoco.mj_kinematics(model, data)
        displacements.append(data.site_xpos[sid].copy()-baseline_tcp)
        assert audit['terminal_reference_downward']
    assert min(np.linalg.norm(v) for v in displacements) > .002
    assert np.dot(*displacements) < 0.


def test_correction_that_exceeds_real_joint_limit_is_rejected(frozen):
    model, times, positions = frozen
    # J6 has insufficient positive travel during the forward stroke.
    with pytest.raises(ValueError, match='joint position limits'):
        transform_reference(model, times, positions, ZERO,
            forward_correction=correction(joint_offsets_deg=[0., 0., 0., 0., 0., 20., 0.]))


def trial(directory, **changes):
    result = dict(directory=directory, valid=True, hard_constraints_passed=True,
                  feasible=False, first_forward_hit=False, knock_off=False,
                  promoted=False, violation=.1, outgoing_gap_m=.8,
                  departure_progress=0., first_forward_impulse_ns=0.,
                  reference_rms_rad=0., impulses_ns={'rope_table_edge': .1})
    result.update(changes)
    return result


def test_target_beam_retains_aiming_without_promoting_a_colliding_trial():
    from two_stage_whip import beam_order
    clearance = trial('clearance', violation=.05, outgoing_gap_m=.8)
    target = trial('target', violation=.2, outgoing_gap_m=.1)
    values = [clearance, target]
    assert beam_order(values)[0] is clearance
    assert beam_order(values, target=True)[0] is target
    assert all(not r['promoted'] for r in values)


def test_both_beams_exclude_invalid_and_hard_failures_and_prefer_robot_clearance():
    from two_stage_whip import beam_order
    clean = trial('clean')
    body_contact = trial('body', outgoing_gap_m=0., impulses_ns={'rope_robot': .001})
    invalid = trial('invalid', valid=False, outgoing_gap_m=0.)
    hard_failure = trial('hard', hard_constraints_passed=False, outgoing_gap_m=0.)
    for target in (False, True):
        assert beam_order([invalid, body_contact, hard_failure, clean], target) == [clean]


def test_both_beams_prefer_native_feasibility_over_dirty_proximity():
    from two_stage_whip import beam_order
    clear = trial('clear', feasible=True, impulses_ns={}, outgoing_gap_m=.8)
    dirty = trial('dirty', first_forward_hit=True, outgoing_gap_m=0.)
    for target in (False, True):
        assert beam_order([dirty, clear], target)[0] is clear


def test_two_stage_sensitivity_samples_are_bounded_unique_and_supported():
    from two_stage_whip import CONTROL, parameters, sensitivity_samples
    samples = sensitivity_samples()
    assert len(samples) == 16
    assert len({tuple(p) for p in samples}) == len(samples)
    np.testing.assert_array_equal(samples[0], CONTROL)
    for sample in samples:
        base, pulse = parameters(sample)
        assert base[4] == 10.
        validate_forward_correction(pulse)
        assert pulse['joint_offsets_deg'][3:] == [0.] * 4


@pytest.mark.parametrize('values', [[0.] * 6, [float('nan')] * 7, [.16, 0., 0., 0., 7.21, .7, 8.4]])
def test_two_stage_parameter_validation(values):
    from two_stage_whip import parameters
    with pytest.raises(ValueError, match='seven bounded'):
        parameters(values)


def test_all_invalid_screen_finishes_without_constructing_an_empty_beam(tmp_path, monkeypatch):
    from concurrent.futures import Future
    import two_stage_whip as driver

    class ImmediatePool:
        def __init__(self, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def submit(self, function, job):
            future = Future()
            future.set_result(function(job))
            return future

    def rejected(job):
        return trial(str(job[1]), valid=False, hard_constraints_passed=False,
                     two_stage_parameters=job[0].tolist(), outcome='preflight rejected')

    monkeypatch.setattr(driver, 'ProcessPoolExecutor', ImmediatePool)
    monkeypatch.setattr(driver, 'evaluate', rejected)
    monkeypatch.setattr(driver, 'sensitivity_samples', lambda: [driver.CONTROL.copy()])
    summary = driver.run(tmp_path/'all_invalid', workers=1, rounds=2, population=6)
    assert summary['status'] == 'complete'
    assert len(summary['results']) == 1
    assert summary['history'] == []
    assert summary['clearance_beam'] == summary['target_beam'] == []
    assert all(summary['source_preserved'].values())


def test_incompatible_warm_start_fails_before_creating_output(tmp_path):
    import json
    from two_stage_whip import run
    source = tmp_path/'incompatible_source'
    source.mkdir()
    (source/'config.json').write_text(json.dumps({'protected_sha256': {}}))
    (source/'summary.json').write_text(json.dumps({'status': 'complete', 'source_preserved': {'input': True}}))
    output = tmp_path/'uncreated'
    with pytest.raises(ValueError, match='incomplete or incompatible'):
        run(output, screen_source=source)
    assert not output.exists()


def test_trajectory_signature_ignores_comments_and_cli_only_changes():
    from pathlib import Path
    import two_stage_whip as driver
    source = Path(driver.__file__).read_text()
    cosmetic = '# Additional explanation of this experiment.\n'+source
    cli_only = source.replace("parser.add_argument('--workers',type=int,default=12)",
                              "parser.add_argument('--workers',type=int,default=2)")
    assert cli_only != source
    assert driver.trajectory_signature(cosmetic) == driver.trajectory_signature(source)
    assert driver.trajectory_signature(cli_only) == driver.trajectory_signature(source)


@pytest.mark.parametrize('old,new', [
    ('start_s=start,rise_s=.7,hold_s=hold,fall_s=.8', 'start_s=start,rise_s=.8,hold_s=hold,fall_s=.8'),
    ('base = [lift,0.,0.,-.2,10.,j4_start,1.2,0.]', 'base = [lift,0.,0.,-.1,10.,j4_start,1.2,0.]'),
    ('BOUNDS = np.array([[.08,.20]', 'BOUNDS = np.array([[.08,.22]'),
    ("4.5,1.5,'x',pulse", "4.5,1.5,'y',pulse"),
])
def test_trajectory_signature_changes_with_parameter_or_execution_semantics(old, new):
    from pathlib import Path
    import two_stage_whip as driver
    source = Path(driver.__file__).read_text()
    changed = source.replace(old, new)
    assert changed != source
    assert driver.trajectory_signature(changed) != driver.trajectory_signature(source)


def test_changed_driver_parameter_semantics_reject_warm_start_before_output(tmp_path):
    import hashlib
    import json
    from pathlib import Path
    import two_stage_whip as driver
    import cem_demonstration as cem
    source = tmp_path/'changed_driver'
    source.mkdir()
    protected = [cem.CSV, cem.SOURCE, cem.SOURCE.with_suffix('.json'),
                 cem.BASE/'reference.npz', cem.BASE/'run.json']
    hashes = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in protected}
    config = dict(protected_sha256=hashes, family=driver.FAMILY,
                  score_version=cem.EVALUATOR_VERSION, layout_deg=45., bend_deg=40.)
    (source/'config.json').write_text(json.dumps(config))
    (source/'summary.json').write_text(json.dumps({'status': 'complete', 'source_preserved': {'input': True}}))
    for name in ('cem_demonstration.py', 'clearance_first_whip.py', 'rear_clearance.py',
                 'optimize_nero_demonstration.py', 'demonstration_rope_layout.py'):
        (source/name).write_bytes((cem.ROOT/name).read_bytes())
    changed = Path(driver.__file__).read_text().replace(
        'start_s=start,rise_s=.7,hold_s=hold,fall_s=.8',
        'start_s=start,rise_s=.8,hold_s=hold,fall_s=.8')
    (source/'two_stage_whip.py').write_text(changed)
    output = tmp_path/'uncreated_for_changed_driver'
    with pytest.raises(ValueError, match='incomplete or incompatible'):
        driver.run(output, screen_source=source)
    assert not output.exists()
