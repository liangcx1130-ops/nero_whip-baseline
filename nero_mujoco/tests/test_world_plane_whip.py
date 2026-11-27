"""Physical-reference and native-gate contracts for world-plane steering."""
from copy import deepcopy
import json

import mujoco
import numpy as np
import pytest

import cem_demonstration as cem
from demonstrations import reference_peak_speeds, validate_reference
import world_plane_whip as world


@pytest.fixture(scope='module')
def profile():
    if not cem.SOURCE.exists() or not (world.SOURCE_PROFILE/'reference.npz').exists():
        pytest.skip('Reviewed full-collision source profile required')
    model = mujoco.MjModel.from_xml_path(str(cem.SOURCE))
    with np.load(world.SOURCE_PROFILE/'reference.npz', allow_pickle=False) as ref:
        times = ref['resampled_source_times_s'].copy()
        positions = ref['positions_rad'].copy()
    return model, times, positions


@pytest.fixture(scope='module')
def rotated(profile):
    model, times, positions = profile
    return {angle: world.transform(model, times, positions, angle) for angle in (0., 10., 20., 30.)}


@pytest.mark.parametrize('values', [[31.], [-31.], [float('nan')], [float('inf')], [], [1., 2.]])
def test_invalid_world_plane_parameters_are_rejected_before_output(tmp_path, values):
    output = tmp_path/'invalid'
    with pytest.raises(ValueError, match='bounded world-plane angle'):
        world.generate_candidate(values, output)
    assert not output.exists()


def test_zero_angle_restores_reviewed_profile_exactly(profile, rotated):
    _, _, positions = profile
    path, audit = rotated[0.]
    np.testing.assert_array_equal(path, positions)
    assert audit['world_plane_angle_deg'] == 0.
    assert audit['maximum_reviewed_tcp_change_m'] == 0.
    assert audit['maximum_world_target_position_error_m'] == 0.
    assert audit['terminal_reference_downward']


@pytest.mark.parametrize('angle', [0., 10., 20.])
def test_position_only_direction_preserves_endpoints_and_speed(profile, angle):
    model, times, positions = profile
    path, audit = world.transform(model, times, positions, angle, position_only=True)
    ids = [model.joint(f'right_joint{i}').id for i in range(1, 8)]
    validate_reference(path, times/1.5, model.jnt_range[ids], 5., 'pchip')
    np.testing.assert_array_equal(path[times <= 4.5], positions[times <= 4.5])
    np.testing.assert_array_equal(path[times >= 9.8], positions[times >= 9.8])
    assert audit['world_plane_ik_mode'] == 'position_only'
    assert audit['terminal_reference_downward']
    if angle:
        assert np.max(abs(path-positions)) > .01
        assert audit['maximum_core_world_target_position_error_m'] < .1


def test_timestamp_mismatch_is_rejected(profile):
    model, times, positions = profile
    changed = times.copy()
    changed[1] += 1e-5
    with pytest.raises(ValueError, match='timestamps differ'):
        world.transform(model, changed, positions, 10.)


def test_transform_preserves_inputs_and_physical_joint_ranges(profile):
    model, times, positions = profile
    old_times, old_positions, old_ranges = times.copy(), positions.copy(), model.jnt_range.copy()
    world.transform(model, times, positions, 10.)
    np.testing.assert_array_equal(times, old_times)
    np.testing.assert_array_equal(positions, old_positions)
    np.testing.assert_array_equal(model.jnt_range, old_ranges)


@pytest.mark.parametrize('angle', [10., 20., 30.])
def test_rotated_profiles_preserve_prefix_tail_original_limits_and_speed(profile, rotated, angle):
    model, times, positions = profile
    path, audit = rotated[angle]
    np.testing.assert_array_equal(path[times <= 4.5], positions[times <= 4.5])
    np.testing.assert_array_equal(path[times >= 9.8], positions[times >= 9.8])
    ids = [model.joint(f'right_joint{i}').id for i in range(1, 8)]
    validate_reference(path, times/cem.SPEED, model.jnt_range[ids], 5., 'pchip')
    assert np.max(reference_peak_speeds(path, times/cem.SPEED, 'pchip')) <= 5.
    assert audit['maximum_reviewed_tcp_change_m'] <= .35
    assert audit['world_plane_reference_tcp_corridor_m'] == .35
    assert audit['world_plane_smoothing_samples'] == 41
    assert audit['terminal_reference_downward']


@pytest.mark.parametrize('angle', [10., 20., 30.])
def test_actual_fk_steers_tcp_in_positive_world_xy_direction(profile, rotated, angle):
    model, times, positions = profile
    path, audit = rotated[angle]
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.key('initial').id)
    mujoco.mj_kinematics(model, data)
    anchor = data.xpos[model.body('right_arm_base').id].copy()
    np.testing.assert_allclose(audit['world_plane_anchor_m'], anchor)
    qids = [model.joint(f'right_joint{i}').qposadr[0] for i in range(1, 8)]
    sid = model.site('right_grasp').id
    for stamp in (6.5, 7., 7.5, 8.):
        index = int(np.argmin(abs(times-stamp)))
        data.qpos[qids] = positions[index]
        mujoco.mj_kinematics(model, data)
        old = data.site_xpos[sid, :2].copy()-anchor[:2]
        data.qpos[qids] = path[index]
        mujoco.mj_kinematics(model, data)
        new = data.site_xpos[sid, :2].copy()-anchor[:2]
        signed_rotation = np.arctan2(old[0]*new[1]-old[1]*new[0], old@new)
        assert signed_rotation > np.deg2rad(2.)
    # Soft IK/smoothing must expose their residual instead of claiming exact rotation.
    assert audit['maximum_core_world_target_position_error_m'] > 0.
    assert audit['maximum_world_target_position_error_m'] >= audit['maximum_core_world_target_position_error_m']


def test_generated_manifest_and_audit_use_common_forward_window_and_observation(tmp_path):
    scene, audit = world.generate_candidate([0.], tmp_path/'world')
    manifest = json.loads(scene.with_suffix('.json').read_text())
    saved_audit = json.loads((scene.parent/'candidate.json').read_text())
    assert manifest['scene']['whip']['first_forward_window_s'] == cem.WINDOW
    assert manifest['demonstration_optimization']['first_forward_window_s'] == cem.WINDOW
    assert audit['first_forward_window_s'] == cem.WINDOW
    assert saved_audit['first_forward_window_s'] == cem.WINDOW
    assert manifest['scene']['duration_s'] == pytest.approx(
        manifest['scene']['whip']['demonstration_times_s'][-1]+2.)
    assert manifest['scene']['maximum_arm_speed_rad_s'] == 5.
    assert manifest['demonstration_optimization']['motion_speed_factor'] == 1.5


@pytest.mark.parametrize('impulses,hit,knockoff,speed,promoted', [
    ({}, True, True, 4., True),
    ({'rope_table_edge': .001}, True, True, 4., False),
    ({'rope_robot': .001}, True, True, 4., False),
    ({}, False, True, 4., False),
    ({}, True, True, 6., False),
])
def test_custom_generator_keeps_native_promotion_gates(tmp_path, monkeypatch, impulses, hit, knockoff, speed, promoted):
    report = dict(completed=True, numerically_valid=True,
        first_forward_hit_success=hit, knock_off_success=knockoff,
        outcome='mock native report', wall_time_s=1.,
        clearance_stage=dict(terminal_downward=True, forbidden_normal_impulses_ns=impulses),
        metrics=dict(robot_cube_contacts=0, robot_nonrope_penetration_checks=0,
            peak_arm_speed_rad_s=speed, first_forward_distal_normal_impulse_ns=.1,
            cube_max_departure_progress=1.),
        search_measurements=dict(maximum_actual_joint_limit_excess_rad=0., minimum_outgoing_distal_gap_m=.01),
        parameter_snapshot=dict(scene=dict(maximum_arm_speed_rad_s=5.)))
    original = deepcopy(report)
    called = []

    def generator(theta, directory, layout, bend):
        called.append((theta, layout, bend))
        directory.mkdir()
        return directory/'candidate.scene.xml', dict(accepted_joint_rms_change_rad=.1)

    def forbidden_default(*args, **kwargs):
        raise AssertionError('Custom generator must be used')

    monkeypatch.setattr(cem, 'generate_candidate', forbidden_default)
    monkeypatch.setattr(cem, 'run_scene', lambda *args, **kwargs: report)
    result = cem.evaluate(([10.], tmp_path/'candidate', 45., 40., 0., 123), candidate_generator=generator)
    assert called == [([10.], 45., 40.)]
    assert result['promoted'] is promoted
    assert report == original
    assert result['knock_off'] is bool(hit and knockoff)
