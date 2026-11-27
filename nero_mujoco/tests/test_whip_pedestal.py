import mujoco
import numpy as np
import pytest

from tasks.whip import PedestalMonitor, outcome, search_score


@pytest.fixture
def setup():
    model = mujoco.MjModel.from_xml_string('''<mujoco><worldbody>
      <geom name="target_pedestal" type="box" pos=".9 0 .55" size=".05 .05 .1"/>
      <body pos=".9 0 .69"><freejoint/><geom name="cube_geom" type="box" size=".04 .04 .04" mass=".25"/></body>
      </worldbody></mujoco>''')
    data = mujoco.MjData(model); mujoco.mj_forward(model, data)
    config = {'whip': {'minimum_impulse_ns': .0001, 'off_pedestal_hold_s': .2,
                       'success_criterion': 'knock_off_pedestal'}}
    metrics = {'robot_cube_contacts': 0, 'post_action_rope_cube_impulse_ns': .3,
               'cube_position_at_first_action_contact_m': [.9, 0., .69],
               'minimum_rope_cube_center_distance_m': .04}
    monitor = PedestalMonitor(model, data, config, metrics)
    return model, data, config, metrics, monitor


def move(setup, position, time, quat=None):
    model, data, config, metrics, monitor = setup
    data.qpos[:3] = position
    if quat is not None:
        data.qpos[3:7] = quat
    data.time = time
    mujoco.mj_forward(model, data)
    monitor.update(data, metrics)


def test_contact_or_large_on_platform_motion_does_not_mean_knockoff(setup):
    _, _, config, metrics, _ = setup
    assert metrics['cube_initially_on_pedestal']
    move(setup, [.92, 0, .69], 1.)
    move(setup, [.92, 0, .69], 2.)
    assert outcome(metrics, config) == (False, 'cube_still_on_pedestal')


def test_fallen_cube_must_remain_off_and_can_touch_pedestal_side(setup):
    _, _, config, metrics, _ = setup
    move(setup, [.99, 0, .55], 1.)
    assert not metrics['cube_has_pedestal_top_support']
    assert not outcome(metrics, config)[0]
    move(setup, [.99, 0, .55], 1.21)
    assert outcome(metrics, config) == (True, 'knocked_off_pedestal')


def test_vertical_bounce_and_return_are_not_knockoff(setup):
    _, _, config, metrics, _ = setup
    move(setup, [.9, 0, .85], 1.)
    move(setup, [.9, 0, .85], 1.3)
    assert not metrics['cube_off_pedestal']
    move(setup, [1.05, 0, .69], 2.)
    move(setup, [1.05, 0, .69], 2.1)
    move(setup, [.9, 0, .69], 2.2)
    assert metrics['cube_off_pedestal_duration_s'] == 0
    assert not outcome(metrics, config)[0]


def test_airborne_com_near_edge_but_overlapping_is_not_fully_outside(setup):
    _, _, config, metrics, _ = setup
    move(setup, [.96, 0, .8], 1.)  # COM beyond edge; footprint still overlaps.
    move(setup, [.96, 0, .8], 1.4)
    assert not metrics['cube_off_pedestal']
    assert not outcome(metrics, config)[0]
    move(setup, [1.01, 0, .8], 2.)
    move(setup, [1.01, 0, .8], 2.21)
    assert outcome(metrics, config)[0]


def test_rotated_cube_uses_actual_extent_not_unrotated_size(setup):
    _, _, config, metrics, _ = setup
    quat = [np.cos(np.pi / 8), 0, 0, np.sin(np.pi / 8)]
    move(setup, [1.0, 0, .8], 1., quat)
    move(setup, [1.0, 0, .8], 1.3, quat)
    assert metrics['cube_pedestal_horizontal_clearance_m'] < 0
    assert not outcome(metrics, config)[0]


def test_no_rope_cause_and_robot_hit_are_rejected(setup):
    _, _, config, metrics, _ = setup
    metrics['cube_position_at_first_action_contact_m'] = None
    move(setup, [1.1, 0, .49], 1.)
    move(setup, [1.1, 0, .49], 1.3)
    assert not metrics['cube_off_pedestal']
    metrics['cube_position_at_first_action_contact_m'] = [.9, 0., .69]
    move(setup, [1.1, 0, .49], 2.)
    move(setup, [1.1, 0, .49], 2.3)
    metrics['post_action_rope_cube_impulse_ns'] = 0
    assert outcome(metrics, config) == (False, 'no_rope_contact')
    metrics.update(post_action_rope_cube_impulse_ns=.3, robot_cube_contacts=1)
    assert outcome(metrics, config) == (False, 'robot_hit_cube')


def test_search_reward_prefers_real_cube_progress(setup):
    _, _, _, metrics, _ = setup
    before = search_score(metrics, False)
    move(setup, [.94, 0., .69], 1.)
    assert search_score(metrics, False) < before
    assert search_score(metrics, True) < search_score(metrics, False)


def test_preparation_cannot_push_cube_to_edge_before_the_single_swing(setup):
    _, _, config, metrics, _ = setup
    move(setup, [1.1, 0, .49], 1.)
    move(setup, [1.1, 0, .49], 1.3)
    metrics['pre_action_rope_cube_impulse_ns'] = .01
    assert outcome(metrics, config) == (False, 'preparatory_rope_hit')
    metrics.update(pre_action_rope_cube_impulse_ns=0., cube_on_pedestal_at_action_start=False)
    assert not outcome(metrics, config)[0]


def test_multiple_swings_are_not_eligible_for_knockoff():
    from run_task import configure_whip_run
    manifest = {'scene': {'duration_s': 1., 'whip': {}}, 'demonstration': {'swing_count': 2}}
    with pytest.raises(ValueError, match='one swing'):
        configure_whip_run(manifest, {}, None, None)


def test_initial_exact_face_touch_does_not_require_ccd_contact_generation(setup):
    model, data, config, metrics, _ = setup
    model.geom_size[model.geom('cube_geom').id] = [.03] * 3
    data.qpos[2] = .68
    mujoco.mj_forward(model, data)
    monitor = PedestalMonitor(model, data, config, metrics)
    assert metrics['cube_initially_on_pedestal']
    data.qpos[2] += .0001  # A genuine gap must not pass the placement check.
    mujoco.mj_forward(model, data)
    assert not monitor.has_top_support(data)
    data.qpos[2] = .68
    data.qpos[0] = 1.0  # The cube is completely outside the top footprint.
    mujoco.mj_forward(model, data)
    assert not monitor.has_top_support(data)
