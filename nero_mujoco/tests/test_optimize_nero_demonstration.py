import numpy as np
import pytest
import hashlib

import mujoco

from optimize_nero_demonstration import CSV, SOURCE, evaluate, generate, promotion_status, ranking_key, residual_reference
from build_scene import read_scene_manifest


def test_residual_preserves_preparation_and_projects_only_documented_violation():
    times = np.array([0., 1., 5., 6., 7., 8.2, 10.])
    raw = np.zeros((len(times), 7)); raw[:, 3] = -1.04899
    limits = np.tile([-2., 2.], (7, 1)); limits[3, 0] = -1.01
    theta = [.5, -.08, .1, -.1, .03, .1, 45.]
    q, accelerated_times, audit = residual_reference(raw, times, limits, theta)
    np.testing.assert_array_equal(accelerated_times, times/1.5)
    np.testing.assert_array_equal(q[times <= 6., :3], raw[times <= 6., :3])
    np.testing.assert_array_equal(q[:, 3], -1.)
    np.testing.assert_allclose(q[-1, [0, 1, 2, 4, 5]], theta[:5])
    assert audit['preparation_bitwise_equal']
    assert audit['maximum_limit_correction_rad'][3] == pytest.approx(.04899)
    assert np.all(raw[:, 3] == -1.04899)


def test_zero_residual_preserves_in_limit_demonstration():
    rng = np.random.default_rng(1)
    raw = rng.uniform(-.2, .2, (10, 7))
    times = np.linspace(0., 10., len(raw))
    limits = np.tile([-2., 2.], (7, 1))
    q, _, audit = residual_reference(raw, times, limits, [0., 0., 0., 0., 0., 0., 15.])
    np.testing.assert_array_equal(q, raw)
    assert audit['maximum_residual_rad'] == 0.


@pytest.mark.parametrize('theta', [[0.]*6, [np.nan]*7, [0., 0., 0., 0., 0., 0., 91.],
                                  [.66, 0., 0., 0., 0., 0., 45.]])
def test_rejects_invalid_search_parameters(theta):
    with pytest.raises(ValueError, match='parameters'):
        residual_reference(np.zeros((3, 7)), np.array([0., 7., 10.]), np.tile([-2., 2.], (7, 1)), theta)


def test_residual_joint_limit_violation_is_rejected_not_clipped():
    raw = np.zeros((3, 7)); raw[:, 0] = 1.8
    with pytest.raises(ValueError, match='original joint limits'):
        residual_reference(raw, np.array([0., 7., 10.]), np.tile([-2., 2.], (7, 1)),
                           [.5, 0., 0., 0., 0., 0., 45.])


@pytest.mark.skipif(not SOURCE.exists(), reason='Frozen full-collision V1 scene required')
def test_generated_layout_preserves_physics_and_zero_strain_without_overwriting_source(tmp_path):
    protected = [CSV, SOURCE, SOURCE.with_suffix('.json')]
    hashes = [hashlib.sha256(p.read_bytes()).hexdigest() for p in protected]
    scene, audit = generate([0., 0., 0., 0., 0., 0., 45.], tmp_path/'candidate')
    old = mujoco.MjModel.from_xml_path(str(SOURCE))
    new = mujoco.MjModel.from_xml_path(str(scene))
    for field in ('body_pos', 'body_quat', 'body_mass', 'body_inertia', 'geom_size',
                  'geom_friction', 'geom_contype', 'geom_conaffinity', 'eq_data',
                  'jnt_range', 'dof_damping', 'actuator_forcerange', 'actuator_gainprm'):
        np.testing.assert_array_equal(getattr(new, field), getattr(old, field))
    assert new.opt.timestep == old.opt.timestep == .0002
    data = mujoco.MjData(new)
    mujoco.mj_resetDataKeyframe(new, data, new.key('initial').id)
    mujoco.mj_forward(new, data)
    np.testing.assert_allclose(data.site('rope_start').xpos, data.site('right_grasp').xpos, atol=1e-10)
    length = read_scene_manifest(scene)['material']['length_m']
    assert np.linalg.norm(data.site('rope_end').xpos-data.site('rope_start').xpos) == pytest.approx(length)
    np.testing.assert_array_equal(data.qvel, 0.)
    assert audit['maximum_resampling_error_rad'] < np.deg2rad(.5)
    assert hashes == [hashlib.sha256(p.read_bytes()).hexdigest() for p in protected]
    with pytest.raises(FileExistsError):
        generate([0., 0., 0., 0., 0., 0., 45.], tmp_path/'candidate')


@pytest.mark.parametrize('completed,numerical,clean,excess,native,expected', [
    (True, True, True, .002, True, True),
    (False, True, True, .002, True, False),
    (True, False, True, .002, True, False),
    (True, True, False, .002, True, False),
    (True, True, True, .011, True, False),
    (True, True, True, .002, False, False),
])
def test_hit_promotion_requires_complete_valid_unobstructed_native_contact(completed, numerical, clean, excess, native, expected):
    report = dict(completed=completed, numerically_valid=numerical, first_forward_hit_success=native,
        search_measurements=dict(clean_before_first_hit=clean, maximum_actual_joint_limit_excess_rad=excess))
    assert promotion_status(report)[-1] is expected


def test_equal_scores_have_deterministic_order_independent_of_worker_completion():
    results = [dict(score=.1, directory='candidate_002'), dict(score=.1, directory='candidate_001')]
    assert sorted(results, key=ranking_key) == sorted(results[::-1], key=ranking_key)


def test_evaluate_never_overwrites_existing_result_directory(tmp_path):
    existing = tmp_path/'result.json'
    existing.write_text('retained')
    with pytest.raises(FileExistsError, match='preserved'):
        evaluate(([0., 0., 0., 0., 0., 0., 45.], tmp_path, 0., 1))
    assert existing.read_text() == 'retained'
