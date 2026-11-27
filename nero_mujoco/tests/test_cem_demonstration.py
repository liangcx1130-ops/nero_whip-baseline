"""Feasibility and frozen-demonstration contracts for offline CEM search."""
import hashlib
import json
from pathlib import Path

import mujoco
import numpy as np
import pytest

from cem_demonstration import (
    BASE, BOUNDS, CENTER, CSV, INITIAL_STD, SOURCE, WINDOW,
    generate_candidate, rank_result, transform_reference, update_distribution,
)
from clearance_first_whip import downward, posture


ZERO = np.array([0., 0., 0., 0., 0., 7.8, 1.2, 0.])


def result(**changes):
    values = dict(valid=True, feasible=True, violation=0., knock_off=False,
                  first_forward_hit=False, outgoing_gap_m=.3, departure_progress=0.,
                  first_forward_impulse_ns=0., reference_rms_rad=0.)
    values.update(changes)
    return values


def test_collision_and_invalidity_cannot_be_compensated_by_hit_rewards():
    clear_miss = result()
    dirty_hit = result(feasible=False, violation=1e-12, knock_off=True,
                       first_forward_hit=True, outgoing_gap_m=-100.,
                       departure_progress=1e6, first_forward_impulse_ns=1e6)
    invalid_hit = dict(dirty_hit, valid=False, violation=0.)
    assert rank_result(clear_miss) < rank_result(dirty_hit) < rank_result(invalid_hit)


def test_clear_candidates_prioritize_knockoff_then_native_hit_over_proximity():
    miss = result(outgoing_gap_m=-1.)
    hit = result(first_forward_hit=True, outgoing_gap_m=.1)
    knocked_off = result(first_forward_hit=True, knock_off=True, outgoing_gap_m=.2)
    assert rank_result(knocked_off) < rank_result(hit) < rank_result(miss)


def test_distribution_updates_are_deterministic_and_cannot_collapse():
    elites = np.tile(CENTER, (3, 1))
    mean, std = CENTER.copy(), INITIAL_STD.copy()
    for _ in range(100):
        mean, std = update_distribution(mean, std, elites)
    np.testing.assert_allclose(mean, CENTER)
    np.testing.assert_allclose(std, .04 * (BOUNDS[:, 1] - BOUNDS[:, 0]))
    first = update_distribution(CENTER, INITIAL_STD, elites)
    second = update_distribution(CENTER, INITIAL_STD, elites)
    for a, b in zip(first, second):
        np.testing.assert_array_equal(a, b)
    np.testing.assert_array_equal(elites, np.tile(CENTER, (3, 1)))


@pytest.mark.parametrize('theta', [
    [0.] * 7, [0.] * 9, [float('nan')] * 8,
    [float('inf')] * 8,
    [0., 0., 0., 0., 21., 7.8, 1.2, 0.],
    [0., 0., 0., 0., 10., 6.3, 1.2, 0.],
    [0., 0., 0., 0., 0., 7.8, 1.2, -.17],
    [0., 0., 0., .41, 0., 7.8, 1.2, 0.],
])
def test_invalid_parameters_fail_before_creating_output(tmp_path, theta):
    output = tmp_path / 'invalid'
    with pytest.raises(ValueError, match='eight finite'):
        generate_candidate(theta, output)
    assert not output.exists()


@pytest.mark.parametrize('layout,bend', [(-1., 40.), (45., 61.), (float('nan'), 40.)])
def test_invalid_rope_shape_fails_before_creating_output(tmp_path, layout, bend):
    output = tmp_path / 'invalid_shape'
    with pytest.raises(ValueError, match='rope shape'):
        generate_candidate(ZERO, output, layout, bend)
    assert not output.exists()


@pytest.fixture(scope='module')
def frozen():
    if not SOURCE.exists() or not (BASE/'reference.npz').exists():
        pytest.skip('Frozen full-collision scene and accepted reference required')
    model = mujoco.MjModel.from_xml_path(str(SOURCE))
    with np.load(BASE/'reference.npz', allow_pickle=False) as reference:
        times = reference['resampled_source_times_s'].copy()
        positions = reference['positions_rad'].copy()
    return model, times, positions


def test_zero_residual_exactly_restores_accepted_motion(frozen):
    model, times, positions = frozen
    immutable = positions.copy()
    path, audit = transform_reference(model, times, positions, ZERO)
    np.testing.assert_array_equal(path, positions)
    np.testing.assert_array_equal(positions, immutable)
    assert audit['accepted_joint_rms_change_rad'] == 0.
    assert audit['maximum_accepted_tcp_change_m'] == 0.
    assert audit['terminal_reference_downward']


def test_reference_timestamp_mismatch_is_rejected(frozen):
    model, times, positions = frozen
    changed = times.copy()
    changed[1] += 1e-5
    with pytest.raises(ValueError, match='timestamps differ'):
        transform_reference(model, changed, positions, ZERO)


def test_j4_extension_preserves_other_joints_early_motion_and_physics(frozen, tmp_path):
    original_model, source_times, positions = frozen
    protected = [CSV, SOURCE, SOURCE.with_suffix('.json'), BASE/'reference.npz', BASE/'run.json']
    hashes = {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in protected}
    theta = ZERO.copy()
    theta[4] = 10.
    output = tmp_path/'j4_followthrough'
    scene, audit = generate_candidate(theta, output)
    with np.load(output/'reference.npz', allow_pickle=False) as reference:
        generated = reference['positions_rad'].copy()
        np.testing.assert_array_equal(reference['resampled_source_times_s'], source_times)
        np.testing.assert_array_equal(reference['times_s'], source_times/1.5)
    np.testing.assert_array_equal(generated[:, [0, 1, 2, 4, 5, 6]], positions[:, [0, 1, 2, 4, 5, 6]])
    np.testing.assert_array_equal(generated[source_times <= theta[5]], positions[source_times <= theta[5]])
    delta = generated[:, 3]-positions[:, 3]
    assert np.all(np.diff(delta) >= -1e-14)
    np.testing.assert_allclose(delta[source_times >= theta[5]+theta[6]], np.deg2rad(10.), atol=1e-15)
    model = mujoco.MjModel.from_xml_path(str(scene))
    for field in ('body_pos', 'body_quat', 'body_mass', 'body_inertia', 'geom_size',
                  'geom_contype', 'geom_conaffinity', 'geom_friction', 'eq_data',
                  'jnt_range', 'jnt_stiffness', 'dof_damping', 'actuator_forcerange'):
        np.testing.assert_array_equal(getattr(model, field), getattr(original_model, field))
    assert model.opt.timestep == original_model.opt.timestep
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.key('initial').id)
    joints = [model.joint(f'right_joint{i}').id for i in range(1, 8)]
    data.qpos[model.jnt_qposadr[joints]] = generated[-1]
    mujoco.mj_kinematics(model, data)
    assert downward(posture(model, data))
    assert audit['terminal_reference_downward']
    manifest = json.loads(scene.with_suffix('.json').read_text())
    assert manifest['scene']['whip']['first_forward_window_s'] == WINDOW
    assert manifest['scene']['duration_s'] == pytest.approx(source_times[-1]/1.5+2.)
    assert hashes == {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in protected}
    retained = (output/'candidate.json').read_bytes()
    with pytest.raises(FileExistsError):
        generate_candidate(theta, output)
    assert (output/'candidate.json').read_bytes() == retained


@pytest.mark.parametrize('failure_path,value', [
    (None, None),
    (('clearance_stage', 'forbidden_normal_impulses_ns'), {'rope_table_edge': 1e-8}),
    (('clearance_stage', 'terminal_downward'), False),
    (('search_measurements', 'maximum_actual_joint_limit_excess_rad'), .0101),
    (('metrics', 'robot_cube_contacts'), 1),
    (('metrics', 'robot_nonrope_penetration_checks'), 1),
    (('numerically_valid',), False),
    (('completed',), False),
    (('metrics', 'peak_arm_speed_rad_s'), 5.011),
    (('diagnostic_only',), True),
    (('first_forward_hit_success',), False),
    (('knock_off_success',), False),
])
def test_evaluate_promotes_only_complete_clean_downward_native_knockoff(
        tmp_path, monkeypatch, failure_path, value):
    import cem_demonstration as cem

    report = dict(
        completed=True, numerically_valid=True, first_forward_hit_success=True,
        knock_off_success=True, outcome='first_forward_distal_hit', wall_time_s=1.,
        clearance_stage=dict(terminal_downward=True, forbidden_normal_impulses_ns={}),
        search_measurements=dict(maximum_actual_joint_limit_excess_rad=.001,
                                 minimum_outgoing_distal_gap_m=-.001),
        parameter_snapshot=dict(scene=dict(maximum_arm_speed_rad_s=5.)),
        metrics=dict(robot_cube_contacts=0, robot_nonrope_penetration_checks=0,
                     peak_arm_speed_rad_s=3., first_forward_distal_normal_impulse_ns=.01,
                     cube_max_departure_progress=2.),
    )
    if failure_path is not None:
        target = report
        for key in failure_path[:-1]:
            target = target[key]
        target[failure_path[-1]] = value

    def fake_generate(theta, directory, layout, bend):
        directory.mkdir()
        return directory/'scene.xml', {'accepted_joint_rms_change_rad': .01}

    monkeypatch.setattr(cem, 'generate_candidate', fake_generate)
    monkeypatch.setattr(cem, 'run_scene', lambda *args, **kwargs: report)
    output = tmp_path/'evaluated'
    outcome = cem.evaluate((ZERO, output, 45., 40., 0., 42))
    assert outcome['promoted'] is (failure_path is None)
    assert json.loads((output/'result.json').read_text())['promoted'] is (failure_path is None)
    if failure_path is None:
        assert outcome['valid'] and outcome['feasible']
        assert outcome['knock_off'] and outcome['first_forward_hit']


def test_early_j4_extension_preserves_lift_and_still_finishes_downward(frozen):
    model, times, positions = frozen
    theta = ZERO.copy()
    theta[4], theta[5] = 15., 6.4
    generated, audit = transform_reference(model, times, positions, theta)
    np.testing.assert_array_equal(generated[times <= 6.2], positions[times <= 6.2])
    np.testing.assert_array_equal(generated[:, [0, 1, 2, 4, 5, 6]], positions[:, [0, 1, 2, 4, 5, 6]])
    assert generated[-1, 3]-positions[-1, 3] == pytest.approx(np.deg2rad(15.))
    assert audit['terminal_reference_downward']
    assert downward(audit['terminal_reference'])


@pytest.mark.parametrize('other,position,category', [
    (1, [0., 0., 0.], None),
    (1, [1., 0., 0.], 'rope_table_edge'),
    (2, [0., 0., 0.], 'rope_robot'),
    (4, [0., 0., 0.], 'rope_other_environment'),
])
def test_full_episode_audit_allows_late_tabletop_rest_but_rejects_edge_and_robot(
        monkeypatch, other, position, category):
    from types import SimpleNamespace
    import clearance_first_whip as clearance

    monkeypatch.setattr(clearance.SearchObserver, 'update', lambda *args: None)
    monkeypatch.setattr(clearance.mujoco, 'mj_contactForce',
                        lambda model, data, index, force: force.__setitem__(0, 2.))
    observer = object.__new__(clearance.ClearanceRecorder)
    observer.model = SimpleNamespace(
        opt=SimpleNamespace(timestep=.01), geom_bodyid=np.arange(5),
        geom_size=np.array([[.1]*3, [1., 1., .1], [.1]*3, [.1]*3, [.1]*3]),
        body=lambda index: SimpleNamespace(name='right_wrist' if index == 2 else 'environment'),
    )
    observer.rope = {0}
    observer.cube, observer.table = 3, 1
    observer.window = [4.6667, 6.8]
    observer.collision_audit_end = 9.
    observer.hold_start = 100.  # isolate collision classification from terminal FK
    observer.force = np.zeros(6)
    observer.impulses = {}
    data = SimpleNamespace(
        time=7.01,
        contact=[SimpleNamespace(geom1=0, geom2=other, pos=np.asarray(position))],
        geom_xpos=np.zeros((5, 3)),
    )
    observer.update(data, None, None, None, 0)
    if category is None:
        assert observer.impulses == {}
    else:
        assert observer.impulses == {category: pytest.approx(.02)}


@pytest.mark.parametrize('workers', [0, -1])
def test_shape_screen_rejects_invalid_worker_count_before_writing(tmp_path, workers):
    from cem_demonstration import screen_shapes

    output = tmp_path/'invalid_screen'
    with pytest.raises(ValueError, match='Workers must be positive'):
        screen_shapes(output, workers=workers)
    assert not output.exists()


@pytest.mark.parametrize('current_cache', [True, False])
def test_shape_screen_keeps_families_discrete_and_preserves_reused_evidence(tmp_path, monkeypatch, current_cache):
    import cem_demonstration as cem

    source_root = tmp_path/'frozen_inputs'
    reused = []
    vectors = [ZERO.tolist(), [0., 0., 0., 0., 15., 6.4, 1., 0.]]
    for i, vector in enumerate(vectors, start=1):
        directory = source_root/f'build/cem_demonstration/pilot_02/g00_{i:02d}'
        directory.mkdir(parents=True)
        report = result(directory=str(directory), parameters=vector, layout_deg=45., bend_deg=40.,
                        score_version=cem.EVALUATOR_VERSION if current_cache else 'obsolete-evaluator')
        evidence = directory/'result.json'
        evidence.write_text(json.dumps(report))
        reused.append((evidence, evidence.read_bytes()))
    monkeypatch.setattr(cem, 'ROOT', source_root)
    evaluated = []

    def fake_evaluate(job):
        vector, directory, layout, bend, perturbation, seed = job
        assert source_root not in directory.parents
        directory.mkdir()
        evaluated.append(job)
        return result(directory=str(directory), parameters=list(vector), layout_deg=layout, bend_deg=bend)

    class InlinePool:
        def __init__(self, max_workers):
            assert max_workers == 2

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def map(self, function, jobs):
            return map(function, jobs)

    monkeypatch.setattr(cem, 'evaluate', fake_evaluate)
    monkeypatch.setattr(cem, 'ProcessPoolExecutor', InlinePool)
    output = tmp_path/'screen'
    cem.screen_shapes(output, workers=2)
    saved = json.loads((output/'summary.json').read_text())['results']
    families = {(r['layout_deg'], r['bend_deg']) for r in saved}
    assert families == {(layout, bend) for layout in (15., 45., 75.) for bend in (-40., 40.)}
    for family in families:
        candidates = [r for r in saved if (r['layout_deg'], r['bend_deg']) == family]
        assert {tuple(r['parameters']) for r in candidates} == {tuple(v) for v in vectors}
    assert len(evaluated) == (10 if current_cache else 12)
    config = json.loads((output/'config.json').read_text())
    assert len(config['reused_results']) == (2 if current_cache else 0)
    assert len({job[1] for job in evaluated}) == len(evaluated)
    assert all(path.read_bytes() == before for path, before in reused)
    with pytest.raises(FileExistsError):
        cem.screen_shapes(output, workers=2)
    assert all(path.read_bytes() == before for path, before in reused)


@pytest.mark.parametrize('advance', [-.16, .10])
def test_pure_joint2_timing_preserves_other_joints_phases_and_duration(frozen, advance):
    model, times, positions = frozen
    original_times = times.copy()
    theta = ZERO.copy()
    theta[-1] = advance
    generated, audit = transform_reference(model, times, positions, theta)
    np.testing.assert_array_equal(generated[:, [0, 2, 3, 4, 5, 6]], positions[:, [0, 2, 3, 4, 5, 6]])
    assert np.max(abs(generated[:, 1]-positions[:, 1])) > .01
    preserved = (times <= 6.2) | (times >= 9.7)
    np.testing.assert_array_equal(generated[preserved], positions[preserved])
    np.testing.assert_array_equal(times, original_times)
    assert audit['terminal_reference_downward']
    assert downward(audit['terminal_reference'])
    np.testing.assert_array_equal(generated[-1], positions[-1])


@pytest.mark.parametrize('advance', [-.16, .25])
def test_joint2_warped_clock_is_monotone_and_duration_preserving_at_bounds(frozen, advance):
    from optimize_nero_demonstration import ease

    _, times, _ = frozen
    dense_times = np.linspace(0., times[-1], 20001)
    phase = ease((dense_times-6.2)/1.2)*(1-ease((dense_times-8.5)/1.2))
    warped = dense_times+advance*phase
    assert np.all(np.diff(warped) > 0.)
    assert warped[0] == dense_times[0]
    assert warped[-1] == dense_times[-1]
    np.testing.assert_array_equal(warped[dense_times <= 6.2], dense_times[dense_times <= 6.2])
    np.testing.assert_array_equal(warped[dense_times >= 9.7], dense_times[dense_times >= 9.7])


def test_proposed_timing_bound_still_must_pass_tcp_corridor_guard(frozen):
    model, times, positions = frozen
    theta = ZERO.copy()
    theta[-1] = .25
    with pytest.raises(ValueError, match='TCP corridor'):
        transform_reference(model, times, positions, theta)


def test_early_preparation_changes_lift_end_and_restores_downward_tail(frozen):
    model, times, positions = frozen
    theta = ZERO.copy()
    theta[0], theta[1], theta[4] = .02, .02, 10.
    generated, audit = transform_reference(
        model, times, positions, theta, preparation_start=4.5, preparation_rise=1.5)
    np.testing.assert_array_equal(generated[times <= 4.5], positions[times <= 4.5])
    early_change = generated[(times > 4.5) & (times <= 6.2)]-positions[(times > 4.5) & (times <= 6.2)]
    assert np.max(abs(early_change)) > .001
    tail = times >= 9.8
    non_j4 = [0, 1, 2, 4, 5, 6]
    np.testing.assert_array_equal(generated[tail][:, non_j4], positions[tail][:, non_j4])
    assert generated[-1, 3]-positions[-1, 3] == pytest.approx(np.deg2rad(10.))
    assert audit['preparation_bitwise_preserved_before_source_s'] == 4.5
    assert audit['preparation_ik_orientation'] == 'position/axis IK then full tool-roll IK'
    assert np.isfinite(audit['maximum_smoothed_tool_rotation_error_deg'])
    assert downward(audit['terminal_reference'])


@pytest.mark.parametrize('start,rise', [
    (float('nan'), 1.5), (-.1, 1.5), (6.3, 1.5), (4.5, .49), (4.5, float('nan')),
])
def test_invalid_preparation_envelope_is_rejected_before_files(tmp_path, start, rise):
    output = tmp_path/'invalid_preparation'
    with pytest.raises(ValueError, match='preparation phase'):
        generate_candidate(ZERO, output, preparation_start=start, preparation_rise=rise)
    assert not output.exists()


def test_rear_clearance_guidance_never_unlocks_a_dirty_knockoff(tmp_path, monkeypatch):
    import cem_demonstration as cem

    report = dict(
        completed=True, numerically_valid=True, first_forward_hit_success=True,
        knock_off_success=True, outcome='first_forward_distal_hit', wall_time_s=1.,
        clearance_stage=dict(terminal_downward=True, forbidden_normal_impulses_ns={'rope_table_edge': .001}),
        search_measurements=dict(maximum_actual_joint_limit_excess_rad=.001,
                                 minimum_outgoing_distal_gap_m=-.001),
        parameter_snapshot=dict(scene=dict(maximum_arm_speed_rad_s=5.)),
        metrics=dict(robot_cube_contacts=0, robot_nonrope_penetration_checks=0,
                     peak_arm_speed_rad_s=3., first_forward_distal_normal_impulse_ns=.01,
                     cube_max_departure_progress=2.),
    )

    def fake_generate(theta, directory, layout, bend, *preparation):
        directory.mkdir()
        return directory/'scene.xml', {'accepted_joint_rms_change_rad': .01}

    monkeypatch.setattr(cem, 'generate_candidate', fake_generate)
    monkeypatch.setattr(cem, 'run_scene', lambda *args, **kwargs: report)
    outcomes = []
    for index, rear in enumerate([
        dict(minimum_all_rope_surface_clearance_m=1., below_margin_material_fraction_time_s=0.),
        dict(minimum_all_rope_surface_clearance_m=-.01, below_margin_material_fraction_time_s=.5),
    ]):
        report['rear_clearance_state'] = rear
        outcomes.append(cem.evaluate((ZERO, tmp_path/f'dirty_{index}', 45., 40., 0., 42, 4.5, 1.5)))
    assert all(not r['promoted'] and not r['feasible'] for r in outcomes)
    assert outcomes[0]['violation'] < outcomes[1]['violation']


@pytest.mark.parametrize('valid_runs', [True, False])
def test_cem_active_parameter_subset_keeps_inactive_coordinates_fixed_across_generations(
        tmp_path, monkeypatch, valid_runs):
    import cem_demonstration as cem

    initial = np.array([.03, .04, .23, -.05, 13., 7.3, 1.1, -.07])
    active_names = [cem.NAMES[0], cem.NAMES[1]]
    inactive = np.array([name not in active_names for name in cem.NAMES])
    evaluated = []

    def fake_evaluate(job):
        theta, directory, layout, bend, *rest = job
        evaluated.append(np.asarray(theta).copy())
        return result(directory=str(directory), parameters=list(theta), valid=valid_runs,
                      feasible=False, violation=float(abs(theta[0])+abs(theta[1])))

    class InlinePool:
        def __init__(self, max_workers):
            assert max_workers == 2

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def map(self, function, jobs):
            return map(function, jobs)

    monkeypatch.setattr(cem, 'evaluate', fake_evaluate)
    monkeypatch.setattr(cem, 'ProcessPoolExecutor', InlinePool)
    output = tmp_path/'active_subset'
    cem.search(output, population=5, rounds=2, workers=2, seed=42,
               initial_mean=initial, active_names=active_names)
    assert len(evaluated) == 10
    candidates = np.asarray(evaluated)
    # Includes injected anchors, elite reuse, and later Gaussian samples.
    np.testing.assert_array_equal(candidates[:, inactive], np.tile(initial[inactive], (10, 1)))
    assert len(np.unique(candidates[:, 0])) > 1
    config = json.loads((output/'config.json').read_text())
    assert config['active_names'] == active_names
    summary = json.loads((output/'summary.json').read_text())
    for generation in summary['history']:
        np.testing.assert_array_equal(np.asarray(generation['mean'])[inactive], initial[inactive])
        np.testing.assert_array_equal(np.asarray(generation['std'])[inactive], np.zeros(sum(inactive)))
    assert all(summary['source_preserved'].values())


def test_pure_preparation_tool_roll_preserves_tcp_axis_and_restores_downward_tail(frozen):
    model, times, positions = frozen
    theta = ZERO.copy()
    theta[3] = .3
    generated, audit = transform_reference(
        model, times, positions, theta, preparation_start=4.5, preparation_rise=1.5)
    np.testing.assert_array_equal(generated[times <= 4.5], positions[times <= 4.5])
    np.testing.assert_array_equal(generated[times >= 9.8], positions[times >= 9.8])
    assert np.max(abs(generated[:, :6]-positions[:, :6])) > .05  # coupled IK, not a direct J7 offset
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.key('initial').id)
    joints = [model.joint(f'right_joint{i}').id for i in range(1, 8)]
    qids = model.jnt_qposadr[joints]
    sid = model.site('right_grasp').id
    position_errors, axis_errors, core_rolls = [], [], []
    for time, original, changed in zip(times, positions, generated):
        data.qpos[qids] = original
        mujoco.mj_kinematics(model, data)
        position = data.site_xpos[sid].copy()
        rotation = data.site_xmat[sid].reshape(3, 3).copy()
        data.qpos[qids] = changed
        mujoco.mj_kinematics(model, data)
        actual = data.site_xmat[sid].reshape(3, 3)
        position_errors.append(np.linalg.norm(data.site_xpos[sid]-position))
        axis_errors.append(np.arccos(np.clip(rotation[:, 2]@actual[:, 2], -1., 1.)))
        if 6.3 < time < 7.4:
            relative = rotation.T@actual
            core_rolls.append(np.arctan2(relative[1, 0], relative[0, 0]))
    # Smoothing joint paths introduces small Cartesian/axis errors; report-based
    # dynamics gating remains authoritative for collisions.
    assert max(position_errors) < .015
    assert max(axis_errors) < .035
    np.testing.assert_allclose(core_rolls, .3, atol=.03)
    assert audit['preparation_bitwise_preserved_before_source_s'] == 4.5
    assert audit['preparation_ik_orientation'] == 'position/axis IK then full tool-roll IK'
    assert np.isfinite(audit['maximum_smoothed_tool_rotation_error_deg'])
    assert downward(audit['terminal_reference'])


def test_full_orientation_ik_resolves_roll_that_axis_only_objective_leaves_free(frozen):
    from clearance_first_whip import solve_soft_pose

    model, _, positions = frozen
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.key('initial').id)
    joints = [model.joint(f'right_joint{i}').id for i in range(1, 8)]
    qids, dofs = model.jnt_qposadr[joints], model.jnt_dofadr[joints]
    sid = model.site('right_grasp').id
    preferred = positions[-1].copy()  # terminal pose has joint-limit margin
    data.qpos[qids] = preferred
    mujoco.mj_kinematics(model, data)
    position = data.site_xpos[sid].copy()
    original_rotation = data.site_xmat[sid].reshape(3, 3).copy()
    angle = .2
    local_roll = np.array([[np.cos(angle), -np.sin(angle), 0.],
                           [np.sin(angle), np.cos(angle), 0.], [0., 0., 1.]])
    goal_rotation = original_rotation@local_roll
    np.testing.assert_array_equal(goal_rotation[:, 2], original_rotation[:, 2])
    axis_only = solve_soft_pose(model, data, qids, dofs, sid, position,
                               goal_rotation[:, 2], preferred)
    np.testing.assert_array_equal(axis_only, preferred)
    data.qpos[qids] = preferred
    full = solve_soft_pose(model, data, qids, dofs, sid, position,
                           goal_rotation[:, 2], preferred, orientation_goal=goal_rotation)
    actual_rotation = data.site_xmat[sid].reshape(3, 3)
    rotation_error = np.arccos(np.clip((np.trace(goal_rotation@actual_rotation.T)-1)/2, -1., 1.))
    assert np.linalg.norm(full-preferred) > .05
    assert np.linalg.norm(data.site_xpos[sid]-position) < .001
    assert rotation_error < .03


@pytest.mark.parametrize('eventual_feasible', [False, True])
def test_cem_clearance_checkpoint_ignores_dirty_hits_and_uses_only_feasible_elites(
        tmp_path, monkeypatch, eventual_feasible):
    import cem_demonstration as cem

    evaluated = []
    feasible_vector = None

    def fake_evaluate(job):
        nonlocal feasible_vector
        theta, directory, layout, bend, *rest = job
        evaluated.append(directory.name)
        feasible = eventual_feasible and directory.name == 'g01_04'
        if feasible:
            feasible_vector = np.asarray(theta).copy()
        # Dirty trajectories may hit and knock off, while the clean checkpoint
        # need not hit yet: neither reward may bypass the collision gate.
        return result(directory=str(directory), parameters=list(theta), feasible=feasible,
                      violation=0. if feasible else .01, first_forward_hit=not feasible,
                      knock_off=not feasible)

    class InlinePool:
        def __init__(self, max_workers):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def map(self, function, jobs):
            return map(function, jobs)

    monkeypatch.setattr(cem, 'evaluate', fake_evaluate)
    monkeypatch.setattr(cem, 'ProcessPoolExecutor', InlinePool)
    output = tmp_path/'clearance_checkpoint'
    best = cem.search(output, population=5, rounds=3, workers=2, seed=42, stop_on_feasible=True)
    summary = json.loads((output/'summary.json').read_text())
    assert len(evaluated) == (10 if eventual_feasible else 15)
    assert len(summary['history']) == (2 if eventual_feasible else 3)
    assert summary['history'][0]['feasible'] == 0
    assert all(summary['source_preserved'].values())
    if eventual_feasible:
        assert best['feasible'] and not best['first_forward_hit']
        assert summary['history'][1]['feasible'] == 1
        # With only one feasible member, do not fill the elite set with dirty
        # trajectories just to reach the nominal elite population.
        previous_mean = np.asarray(summary['history'][0]['mean'])
        expected_mean = .35*previous_mean+.65*feasible_vector
        np.testing.assert_allclose(summary['history'][1]['mean'], expected_mean)
    else:
        assert not best['feasible'] and best['knock_off']


def test_robot_clean_perimeter_violation_beats_robot_assisted_hit_despite_merit():
    clean_robot = result(feasible=False, hard_constraints_passed=True, violation=10.,
                         impulses_ns={'rope_table_edge': .7})
    robot_assisted_hit = result(feasible=False, hard_constraints_passed=True, violation=.0001,
                               impulses_ns={'rope_robot': .0001}, first_forward_hit=True,
                               knock_off=True, outgoing_gap_m=-1., departure_progress=100.)
    hard_invalid = result(feasible=False, hard_constraints_passed=False, violation=0., impulses_ns={})
    assert rank_result(clean_robot) < rank_result(robot_assisted_hit) < rank_result(hard_invalid)
    edge_free = result(feasible=False, hard_constraints_passed=True, violation=100.,
                       impulses_ns={'rope_other_environment': 1.})
    assert rank_result(edge_free) < rank_result(clean_robot)
    assert rank_result(result()) < rank_result(edge_free)


@pytest.mark.parametrize('axis', ['z', 'X', None])
def test_invalid_preparation_horizontal_axis_rejected_before_files(tmp_path, axis):
    output = tmp_path/'invalid_axis'
    with pytest.raises(ValueError, match='preparation phase'):
        generate_candidate(ZERO, output, preparation_start=4.5, preparation_rise=1.5,
                           horizontal_axis=axis)
    assert not output.exists()


def test_y_preparation_moves_tcp_mainly_laterally_and_restores_downward_tail(frozen):
    model, times, positions = frozen
    theta = ZERO.copy()
    theta[1] = .02
    generated, audit = transform_reference(
        model, times, positions, theta, preparation_start=4.5, preparation_rise=1.5,
        horizontal_axis='y')
    np.testing.assert_array_equal(generated[times <= 4.5], positions[times <= 4.5])
    np.testing.assert_array_equal(generated[times >= 9.8], positions[times >= 9.8])
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.key('initial').id)
    joints = [model.joint(f'right_joint{i}').id for i in range(1, 8)]
    qids = model.jnt_qposadr[joints]
    sid = model.site('right_grasp').id
    changes = []
    for time, original, changed in zip(times, positions, generated):
        if not 6.3 < time < 7.4:
            continue
        data.qpos[qids] = original
        mujoco.mj_kinematics(model, data)
        position = data.site_xpos[sid].copy()
        data.qpos[qids] = changed
        mujoco.mj_kinematics(model, data)
        changes.append(data.site_xpos[sid]-position)
    mean_change = np.mean(changes, axis=0)
    assert mean_change[1] > .015
    assert mean_change[1] > 4*max(abs(mean_change[0]), abs(mean_change[2]))
    assert audit['preparation_horizontal_axis'] == 'y'
    assert downward(audit['terminal_reference'])
