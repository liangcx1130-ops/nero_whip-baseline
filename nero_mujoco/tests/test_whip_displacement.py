import copy
from pathlib import Path

import mujoco
import numpy as np
import pytest

from control import ROOT, RobotController, load_robot_model
from run_task import configure_whip_run
from tasks import whip


@pytest.mark.parametrize('displacement,impulse,robot_contacts,expected', [
    (0., .1, 0, False), (1e-8, .1, 0, False), (.0049, .1, 0, False),
    (.005, .1, 0, True), (.02, .1, 0, True), (.02, 0., 0, False), (.02, .1, 1, False),
])
def test_displacement_success_requires_motion_and_rope_contact(displacement, impulse, robot_contacts, expected):
    metrics = {'post_action_rope_cube_impulse_ns': impulse, 'robot_cube_contacts': robot_contacts,
               'cube_post_contact_horizontal_displacement_m': displacement,
               'cube_displacement_m': .1}  # Vertical or pre-contact motion does not count.
    config = {'whip': {'minimum_impulse_ns': .0001, 'minimum_displacement_m': .005,
                       'success_criterion': 'final_horizontal_displacement_after_first_action_rope_contact'}}
    assert whip.outcome(metrics, config)[0] is expected


@pytest.mark.parametrize('threshold', [0., -1., float('nan'), float('inf')])
def test_displacement_threshold_must_exclude_numerical_noise(threshold):
    with pytest.raises(ValueError, match='threshold'):
        whip.outcome({}, {'whip': {'minimum_displacement_m': threshold,
                                  'success_criterion': 'final_horizontal_displacement_after_first_action_rope_contact'}})


def test_speed_factor_advances_reference_clock_without_changing_positions():
    path = np.array([[0.], [1.]])
    config = {'whip': {'motion_source': 'demonstration', 'demonstration_times_s': [0., 2.], 'speed_factor': 2.}}
    assert whip.target_at(.5, None, None, config, {'demonstration': path}) == pytest.approx([.5])
    assert whip.target_at(3., None, None, config, {'demonstration': path}) == pytest.approx([1.])


@pytest.mark.skipif(not (ROOT / 'build/dual_nero_mujoco.urdf').exists(), reason='Prepare robot meshes')
def test_run_settings_validate_effective_speed_and_preserve_hold_duration():
    model = load_robot_model(ROOT / 'build/dual_nero_mujoco.urdf')
    controller = RobotController(model)
    path = np.zeros((2, len(controller.joints)))
    path[1, controller.arm_indices[0]] = .5
    waypoints = {'demonstration': path}
    manifest = {'scene': {'duration_s': 1.2, 'maximum_arm_speed_rad_s': 5., 'whip': {
        'motion_source': 'demonstration', 'demonstration_times_s': [0., .2],
        'demonstration_interpolation': 'pchip'}}}
    original = copy.deepcopy(manifest)
    force_limits, joint_limits = model.actuator_forcerange.copy(), model.jnt_range.copy()
    with pytest.raises(ValueError, match='Reference peak speed'):
        configure_whip_run(manifest, waypoints, model, controller, speed_factor=2.1)
    assert manifest == original
    configure_whip_run(manifest, waypoints, model, controller, speed_factor=2.1, maximum_arm_speed=6.)
    assert manifest['scene']['duration_s'] == pytest.approx(.2 / 2.1 + 2.)
    assert manifest['whip_run_settings']['reference_peak_speed_rad_s'] == pytest.approx(5.25)
    assert manifest['whip_run_settings']['simulation_speed_override']
    assert manifest['scene']['whip']['minimum_displacement_m'] == .005
    assert np.array_equal(model.actuator_forcerange, force_limits)
    assert np.array_equal(model.jnt_range, joint_limits)
    # Replaying a frozen speed profile does not apply its duration scaling twice.
    duration = manifest['scene']['duration_s']
    configure_whip_run(manifest, waypoints, model, controller)
    assert manifest['scene']['duration_s'] == pytest.approx(duration)


@pytest.mark.parametrize('value', [0., -1., float('nan'), float('inf')])
def test_invalid_speed_settings_are_rejected(value):
    manifest = {'scene': {'duration_s': 1., 'whip': {}}}
    with pytest.raises(ValueError, match='positive and finite'):
        configure_whip_run(manifest, {}, None, None, speed_factor=value)
