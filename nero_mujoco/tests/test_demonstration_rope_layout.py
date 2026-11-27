from pathlib import Path

import mujoco
import numpy as np
import pytest

from build_scene import read_scene_manifest
from demonstration_rope_layout import apply_layout
from import_nero_csv import read_nero_csv


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT/'build/parametric_whip/v1_final/run.scene.xml'


@pytest.fixture
def initial_scene():
    if not SOURCE.exists():
        pytest.skip('Frozen full-collision V1 scene required')
    model = mujoco.MjModel.from_xml_path(str(SOURCE))
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.key('initial').id)
    _, raw, _ = read_nero_csv(ROOT/'data/demonstrations/nero_right_rope.csv')
    joints = [model.joint(f'right_joint{i}').id for i in range(1, 8)]
    data.qpos[model.jnt_qposadr[joints]] = raw[0]
    mujoco.mj_forward(model, data)
    return model, data, read_scene_manifest(SOURCE)


@pytest.mark.parametrize('bend', [0., -30., 30.])
def test_layout_preserves_physics_arm_state_and_axial_spacing(initial_scene, bend):
    model, data, manifest = initial_scene
    fields = ('body_pos', 'body_quat', 'body_mass', 'body_inertia', 'geom_size',
              'geom_contype', 'geom_conaffinity', 'jnt_range', 'jnt_stiffness', 'eq_data')
    physical = {field:getattr(model, field).copy() for field in fields}
    initial_q = data.qpos.copy()
    initial_v = data.qvel.copy()
    rope_qpos = []
    for joint in range(model.njnt):
        if not (model.joint(joint).name or '').startswith('rope_'):
            continue
        start = model.jnt_qposadr[joint]
        stop = model.jnt_qposadr[joint+1] if joint+1 < model.njnt else model.nq
        rope_qpos.extend(range(start, stop))
    nonrope = np.setdiff1d(np.arange(model.nq), rope_qpos)
    result = apply_layout(model, data, manifest, 45., bend)
    for field, expected in physical.items():
        np.testing.assert_array_equal(getattr(model, field), expected)
    np.testing.assert_array_equal(data.qpos[nonrope], initial_q[nonrope])
    np.testing.assert_array_equal(data.qvel, initial_v)
    points = np.asarray(result['vertices_world_m'])
    spacings = np.linalg.norm(np.diff(points, axis=0), axis=1)
    np.testing.assert_allclose(spacings, manifest['material']['length_m']/manifest['rope']['segments'], atol=1e-14)
    assert spacings.sum() == pytest.approx(manifest['material']['length_m'], abs=1e-12)
    assert data.site('rope_end').xpos[2] == pytest.approx(result['tip_center_height_m'], abs=1e-12)
    for i in range(1, manifest['rope']['segments']):
        assert data.qpos[model.jnt_qposadr[model.joint(f'rope_stretch_{i}').id]] == 0.


def test_opposite_bends_mirror_about_straight_layout(initial_scene):
    model, data, manifest = initial_scene
    original = data.qpos.copy()
    positive = np.array(apply_layout(model, data, manifest, 45., 30.)['vertices_world_m'])
    data.qpos[:] = original
    negative = np.array(apply_layout(model, data, manifest, 45., -30.)['vertices_world_m'])
    center = positive[0]
    direction = np.array([1., 1.])/np.sqrt(2)
    perpendicular = np.array([1., -1.])/np.sqrt(2)
    a, b = positive-center, negative-center
    np.testing.assert_allclose(a[:, :2]@direction, b[:, :2]@direction, atol=1e-12)
    np.testing.assert_allclose(a[:, :2]@perpendicular, -b[:, :2]@perpendicular, atol=1e-12)
    np.testing.assert_allclose(a[:, 2], b[:, 2], atol=1e-12)


@pytest.mark.parametrize('azimuth,bend', [(-1., 0.), (91., 0.), (45., 61.), (45., -61.), (float('nan'), 0.)])
def test_invalid_layout_parameters_do_not_change_initial_state(initial_scene, azimuth, bend):
    model, data, manifest = initial_scene
    initial = data.qpos.copy()
    with pytest.raises(ValueError, match='requires azimuth'):
        apply_layout(model, data, manifest, azimuth, bend)
    np.testing.assert_array_equal(data.qpos, initial)


def test_refuses_mid_simulation_or_nonzero_velocity(initial_scene):
    model, data, manifest = initial_scene
    data.time = .1
    with pytest.raises(ValueError, match='t=0'):
        apply_layout(model, data, manifest, 45., 0.)
    data.time = 0.
    data.qvel[0] = .01
    with pytest.raises(ValueError, match='zero velocity'):
        apply_layout(model, data, manifest, 45., 0.)
