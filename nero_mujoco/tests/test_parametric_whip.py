import copy
import json
import math
from pathlib import Path

import mujoco
import numpy as np
import pytest

from build_scene import read_scene_manifest
from control import RobotController, load_robot_model
from evaluate_parametric_whip import WhipRecorder, evaluate, summarize
from parametric_whip import (ROOT, TrajectoryError, cast_progress, generate,
                             load_config, task_point, wrist_arc, wrist_envelope)
from rope_model import RopePhysics
from run_task import run_scene


def test_acceleration_braking_join_has_continuous_nonzero_speed_and_zero_acceleration():
    forward, brake, h = .9, .65, 1e-4
    f = lambda t: cast_progress(t, forward, brake)
    assert f(0.) == 0. and f(forward+brake) == 1.
    left = (f(forward)-f(forward-h))/h
    right = (f(forward+h)-f(forward))/h
    assert left == pytest.approx(2/(forward+brake), rel=1e-5)
    assert left == pytest.approx(right, rel=1e-5)
    assert abs((f(forward+h)-2*f(forward)+f(forward-h))/h**2) < .001
    assert np.all(np.diff([f(t) for t in np.linspace(0., forward+brake, 1001)]) >= 0)


@pytest.mark.parametrize('theta', [[.2]*5, [float('nan')]*6, [float('inf')]*6,
                                  ['bad']*6, dict(A=.2), [.24, 0., 0., .01, .65, 0.]])
def test_bad_parameters_are_explicit_failures(theta, tmp_path):
    result = evaluate(theta, tmp_path/'invalid')
    assert not result['generation_success'] and not result['success']
    assert result['failure_stage'] == 'parameters'
    assert math.isfinite(result['score'])
    assert result['replay_path'] is None
    assert 'minimum_distal_cube_distance_m' in result
    assert not (tmp_path/'invalid/trajectory').exists()
    json.dumps(result, allow_nan=False)


@pytest.fixture(scope='module')
def generated(tmp_path_factory):
    config = load_config()
    output = tmp_path_factory.mktemp('parametric')/'baseline'
    return generate(config['parameters'], output, config)


def test_independent_generation_and_variations_do_not_read_csv_or_old_scenes(tmp_path, monkeypatch, generated):
    text, binary = Path.read_text, Path.read_bytes
    def check(path):
        assert 'data/demonstrations' not in str(path)
        assert 'build/verification' not in str(path)
    def read_text(path, *a, **kw):
        check(path); return text(path, *a, **kw)
    def read_bytes(path, *a, **kw):
        check(path); return binary(path, *a, **kw)
    monkeypatch.setattr(Path, 'read_text', read_text)
    monkeypatch.setattr(Path, 'read_bytes', read_bytes)
    config = load_config()
    theta = copy.deepcopy(config['parameters']); theta['phi_wrist'] += .05
    scene = generate(theta, tmp_path/'independent', config)
    a, b = [np.load(p.parent/'reference.npz') for p in (generated, scene)]
    np.testing.assert_array_equal(a['initial_qpos'], b['initial_qpos'])
    assert np.max(abs(a['right_q']-b['right_q'])) > .001
    assert np.max(abs(a['desired_tcp_m']-b['desired_tcp_m'])) > .001
    np.testing.assert_array_equal(a['desired_tcp_m'][[0, -1]], b['desired_tcp_m'][[0, -1]])
    assert read_scene_manifest(scene)['parametric_whip']['no_csv_or_C_reference']


def test_scene_keeps_robot_material_target_and_collision_parameters(generated):
    m = mujoco.MjModel.from_xml_path(str(generated))
    robot = load_robot_model(ROOT/'build/dual_nero_mujoco.urdf')
    manifest = read_scene_manifest(generated)
    config = json.loads((ROOT/'configs/scene.json').read_text())
    np.testing.assert_array_equal(m.actuator_forcerange, robot.actuator_forcerange)
    np.testing.assert_array_equal(m.jnt_range[:robot.njnt], robot.jnt_range)
    np.testing.assert_array_equal(m.body_mass[:robot.nbody], robot.body_mass)
    assert m.opt.timestep == config['timestep_s']
    assert manifest['material']['length_m'] == .845
    assert manifest['rope']['segments'] == 43
    assert m.geom_size[m.geom('cube_geom').id] == pytest.approx([.03]*3)
    assert m.body_mass[m.body('cube').id] == pytest.approx(.10546875)
    for name in ('maximum_arm_speed_rad_s', 'maximum_penetration_m', 'maximum_grasp_error_m', 'maximum_segment_strain'):
        assert manifest['scene'][name] == config[name]
    for i in range(43):
        g = m.geom(f'rope_geom_{i}').id
        for name in ('cube_geom', 'table', 'target_pedestal'):
            other = m.geom(name).id
            assert (m.geom_contype[g]&m.geom_conaffinity[other]) or (m.geom_contype[other]&m.geom_conaffinity[g])


def test_all_joints_start_inside_limits_and_gripper_coordinates_have_correct_sign(generated):
    m = mujoco.MjModel.from_xml_path(str(generated));c = RobotController(m)
    q = m.key_qpos[m.key('initial').id]
    for j in c.joints:
        lo, hi = m.jnt_range[j]
        assert lo < q[m.jnt_qposadr[j]] < hi
    for arm in ('right', 'left'):
        assert q[m.jnt_qposadr[m.joint(f'{arm}_gripper_joint1').id]] == .015
        assert q[m.jnt_qposadr[m.joint(f'{arm}_gripper_joint2').id]] == -.015


@pytest.mark.parametrize('name,delta', [('A', .01), ('dy', .01), ('dz', .01),
                                     ('T_forward', .05), ('T_brake', .05)])
def test_each_spatial_or_time_parameter_changes_the_generated_reference(name, delta, generated, tmp_path):
    config = load_config();theta = copy.deepcopy(config['parameters']);theta[name] += delta
    scene = generate(theta, tmp_path/name, config)
    a, b = [np.load(p.parent/'reference.npz') for p in (generated, scene)]
    ma, mb = [read_scene_manifest(p)['parametric_whip'] for p in (generated, scene)]
    np.testing.assert_array_equal(a['initial_qpos'], b['initial_qpos'])
    if name in ('A', 'dy', 'dz'):
        assert np.max(abs(a['right_q']-b['right_q'])) > .001
        axis = 1 if name == 'dy' else 2 if name == 'dz' else None
        if axis is not None:
            assert b['desired_tcp_m'][-1, axis]-a['desired_tcp_m'][-1, axis] == pytest.approx(delta, abs=1e-8)
    else:
        assert b['time_s'][-1]-a['time_s'][-1] == pytest.approx(delta)
        np.testing.assert_allclose(a['desired_tcp_m'][-1], b['desired_tcp_m'][-1])
        key = 'brake' if name == 'T_forward' else 'hold'
        assert mb['phases'][key]-ma['phases'][key] == pytest.approx(delta)


def test_wrist_phase_moves_an_internal_pulse_without_changing_endpoints():
    assert wrist_envelope(0., -.2) == wrist_envelope(1., .2) == 0.
    grid = np.linspace(0, 1, 1001)
    maxima = [grid[np.argmax([wrist_envelope(t, phi) for t in grid])] for phi in (-.1, .1)]
    assert maxima == pytest.approx([.4, .6])


@pytest.mark.parametrize('phase', [-.2, 0., .2])
def test_composed_wrist_motion_never_stops_or_reverses_the_middle_of_the_cast(phase, generated):
    plan = read_scene_manifest(generated)['parametric_whip']
    config, theta = plan['config'], dict(plan['theta'], phi_wrist=phase)
    direction = np.asarray(plan['direction_world'])
    origin = np.asarray(plan['origin_tcp_world_m'])
    neutral = np.asarray(plan['wrist_motion']['neutral_tool_axis'])
    radius = plan['wrist_motion']['tool_radius_m']
    start, end = plan['phases']['forward'], plan['phases']['hold']
    def point(t):
        u = (t-start)/(theta['T_forward']+theta['T_brake'])
        return wrist_arc(task_point(t, origin, direction, theta, config), direction,
                         neutral, radius, u, theta, config)
    h = 1e-5
    velocities = [(point(t+h)-point(t-h))/(2*h) for t in np.linspace(start+.1, end-.1, 301)]
    assert np.min(np.asarray(velocities)@direction) > .0001


def test_reference_records_conservative_limits_and_force_budget(generated):
    p = read_scene_manifest(generated)['parametric_whip']
    assert p['reference_peak_speed_rad_s'] < 5.
    assert p['reference_peak_acceleration_rad_s2'] < 20.
    assert p['maximum_ik_error_m'] < .0005
    assert p['minimum_tcp_cube_clearance_m'] > .12
    assert p['inverse_dynamics_preflight']['maximum_cap_fraction'] < .9
    assert not p['inverse_dynamics_preflight']['includes_contact_loads']


def test_every_native_step_applies_rope_physics_and_measurements_are_passive(generated, tmp_path, monkeypatch):
    original = RopePhysics.apply;calls = []
    def counted(self, data):
        calls.append(float(data.time));return original(self, data)
    monkeypatch.setattr(RopePhysics, 'apply', counted)
    reports = [run_scene(generated, tmp_path/name/'run.json', duration=.04, record_frames=True,
                         observer_factory=factory) for name, factory in [('plain', None), ('observed', WhipRecorder)]]
    assert len(calls) == 400
    a, b = [np.load(tmp_path/name/'run.npz') for name in ('plain', 'observed')]
    np.testing.assert_array_equal(a['qpos'], b['qpos']);np.testing.assert_array_equal(a['qvel'], b['qvel'])
    assert reports[1]['parametric_measurements']['native_steps'] == 200
    assert not summarize(reports[1])['full_motion_observed']
    assert not summarize(reports[1])['v1_motion_validated']


def test_force_budget_rejects_instead_of_raising_caps(tmp_path):
    config = load_config();config['inverse_dynamics_cap_fraction'] = .001
    with pytest.raises(TrajectoryError, match='inverse_dynamics'):
        generate(config['parameters'], tmp_path/'over_budget', config)


def nominal_report():
    return dict(completed=True, numerically_valid=True, sim_time_s=6.35,
        parameter_snapshot=dict(parametric_whip=dict(phases=dict(end=6.35)), scene=dict(whip=dict(off_pedestal_hold_s=.2))),
        metrics=dict(first_forward_hit=True, cube_off_pedestal=True, cube_off_pedestal_duration_s=.3,
                     cube_first_off_pedestal_s=4., contact_events=[dict(time_s=3.5, eligible_first_forward=True)]),
        knock_off_success=True, report_path='/tmp/example/run.json',
        parametric_measurements=dict(native_step_s=.0002, constraint_violations=[], contact_counts={},
            cube_fell_below_pedestal=True, minimum_distal_cube_surface_gap_m=0., closest_approach=None,
            maximum_cube_horizontal_displacement_m=.15, maximum_cube_horizontal_speed_m_s=1., maximum_distal_speed_m_s=2.))


@pytest.mark.parametrize('failure', ['limit', 'arm', 'edge', 'return', 'supported', 'no_fall', 'invalid', 'partial', 'diagnostic'])
def test_raw_fall_or_contact_never_overrides_constraints_or_causality(failure):
    r = nominal_report();assert summarize(r)['success']
    if failure in ('limit', 'arm', 'edge'):r['parametric_measurements']['constraint_violations'] = [failure]
    if failure == 'return':r['metrics']['contact_events'][0]['eligible_first_forward'] = False
    if failure == 'supported':r['metrics']['cube_off_pedestal'] = False
    if failure == 'no_fall':r['parametric_measurements']['cube_fell_below_pedestal'] = False
    if failure == 'invalid':r['numerically_valid'] = False
    if failure == 'partial':r['sim_time_s'] = 3.
    if failure == 'diagnostic':r['diagnostic_only'] = True
    assert not summarize(r)['success']
    if failure in ('limit', 'arm', 'edge', 'invalid', 'partial', 'diagnostic'):
        assert not summarize(r)['motion_constraints_satisfied']
        assert summarize(r)['score'] <= -1000000.
