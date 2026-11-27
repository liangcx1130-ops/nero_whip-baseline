import mujoco
import numpy as np
import pytest
from tasks.forward_strike import ForwardStrikeMonitor


def monitor(**settings):
    model = mujoco.MjModel.from_xml_string('<mujoco><worldbody><body><freejoint/><geom name="cube_geom" type="box" size=".03 .03 .03"/></body></worldbody></mujoco>')
    metrics = {}
    config = dict(first_forward_window_s=[1.,2.],strike_direction_world=[0,1,0],distal_fraction=.25)
    config.update(settings)
    return ForwardStrikeMonitor(model,list(range(8)),config,metrics)


def test_distal_forward_requires_phase_and_approach_but_not_positive_world_x():
    m=monitor()
    m.observe(1.4,7,[.9,0,.68],[-1,3,0],.002)
    assert m.finalize()
    assert m.metrics['first_forward_contact']['segment_index']==7
    assert m.metrics['first_forward_contact']['pre_contact_direction_speed_m_s']==3
    assert m.metrics['first_forward_distal_normal_impulse_ns']==.002


def test_later_rebound_cannot_be_first_forward_success():
    m=monitor()
    m.observe(2.3,7,[.9,0,.68],[-1,-3,0],.1)
    m.observe(2.4,7,[.9,0,.68],[2,4,0],.1)
    assert not m.finalize()
    assert m.metrics['only_return_contact']
    assert m.metrics['first_force_contact']['time_s']==2.3


def test_proximal_contact_is_reported_but_does_not_satisfy_distal_hit():
    m=monitor()
    m.observe(1.2,1,[.9,0,.68],[1,3,0],.01)
    assert not m.finalize()
    assert m.metrics['first_forward_any_segment_contact']['segment_index']==1
    assert m.metrics['first_forward_contact'] is None


def test_wrong_direction_inside_window_is_not_forward_hit():
    m=monitor()
    m.observe(1.3,7,[.9,0,.68],[1,-3,0],.01)
    assert not m.finalize()


def test_impulse_threshold_rejects_numerical_touch():
    m=monitor()
    m.observe(1.3,7,[.9,0,.68],[1,3,0],1e-9)
    assert not m.finalize()


def test_missing_phase_is_explicitly_unevaluated():
    m=monitor(first_forward_window_s=None)
    m.observe(1.3,7,[.9,0,.68],[1,3,0],.1)
    assert not m.finalize()
    assert not m.metrics['first_forward_evaluated']
    assert not m.metrics['only_return_contact']


@pytest.mark.parametrize('settings',[dict(first_forward_window_s=[2,1]),dict(strike_direction_world=[0,0,0]),dict(distal_fraction=0)])
def test_invalid_settings(settings):
    with pytest.raises(ValueError):monitor(**settings)


def test_forward_goal_and_knockoff_remain_independent():
    from tasks.whip import outcome
    config={'whip':dict(success_criterion='first_forward_distal_hit',minimum_impulse_ns=.0001)}
    metrics=dict(robot_cube_contacts=0,first_forward_hit=True,pre_action_rope_cube_impulse_ns=0.)
    assert outcome(metrics,config)==(True,'first_forward_distal_hit')
    metrics['first_forward_hit']=False
    metrics['post_action_rope_cube_impulse_ns']=10.
    assert not outcome(metrics,config)[0]


def test_segment_rebound_inside_phase_window_is_latched_as_return():
    m=monitor()
    m.update_progress(np.full(8,.8),.7)
    m.update_progress(np.full(8,1.),.7)
    m.update_progress(np.full(8,.97),.7)
    m.observe(1.5,7,[.9,0,.68],[1,3,0],.01)
    assert not m.finalize()
    assert m.return_latched[7]


def test_submillimetre_rebound_contact_cannot_turn_return_into_forward_hit():
    m=monitor()
    m.observe(1.3,7,[.9,0,.68],[1,-3,0],.01)
    m.observe(1.3002,7,[.9,.0001,.68],[1,3,0],.01)
    assert not m.finalize()
    assert m.metrics['only_return_contact']


def test_full_impulse_of_forward_impact_includes_its_velocity_reversal():
    m=monitor()
    m.observe(1.3,7,[.9,0,.68],[1,3,0],.01)
    m.observe(1.3002,7,[.9,.0001,.68],[1,-1,0],.02)
    assert m.finalize()
    assert m.metrics['first_forward_distal_normal_impulse_ns']==pytest.approx(.03)
    assert m.metrics['first_forward_contact']['pre_contact_direction_speed_m_s']==3
    assert len(m.metrics['contact_events'])==1
