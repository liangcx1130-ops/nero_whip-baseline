import numpy as np
import pytest
import mujoco
import xml.etree.ElementTree as ET

from rope_model import initial_curve, add_rope, load_material, RopePhysics


def test_hanging_rope_is_straight_with_exact_length():
    start = np.array([.25, .35, 1.2])
    curve = initial_curve(start, np.zeros(3), 'whip', .75, 30, shape='hanging')
    assert np.allclose(curve[0], start)
    assert np.allclose(curve[-1], [.25, .35, .45])
    assert np.linalg.norm(np.diff(curve, axis=0), axis=1).sum() == pytest.approx(.75)


def test_catenary_fits_grips_without_initial_table_intersection():
    start, end = np.array([.25, .5, 1.2]), np.array([.25, -.5, 1.2])
    curve = initial_curve(start, end, 'retrieve', 1.6, 80, shape='catenary')
    assert np.allclose(curve[0], start)
    assert np.allclose(curve[-1], end)
    assert .53 < curve[:, 2].min() < 1.2
    assert np.linalg.norm(np.diff(curve, axis=0), axis=1).sum() == pytest.approx(1.6, rel=.002)
    assert np.allclose(curve[:, 2], curve[::-1, 2])


def test_catenary_rejects_impossible_grip_span():
    with pytest.raises(ValueError):
        initial_curve(np.array([0, 0, 1]), np.array([0, 2, 1]), 'retrieve', 1.6, 40, shape='catenary')


def test_forward_extent_uses_segment_ends_instead_of_centers():
    root = ET.fromstring('<mujoco><worldbody><site name="left_grasp" pos=".6 0 1"/></worldbody></mujoco>')
    material = load_material('nylon')
    material['length_m'] = .4
    points = np.column_stack((np.linspace(.6, 1., 5), np.zeros(5), np.ones(5)))
    add_rope(root, material, points[0], points[-1], 'whip', .1, points=points)
    model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding='unicode'))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    physics = RopePhysics(model, material)
    assert data.geom_xpos[physics.geoms, 0].max() == pytest.approx(.95)
    assert physics.forward_extent(data) == pytest.approx(1.)


def test_capsule_refinement_removes_local_overlap_and_retains_nonlocal_contact():
    material = load_material('nylon')
    material['length_m'] = .1
    for folded in [False, True]:
        root = ET.fromstring('<mujoco><worldbody><site name="left_grasp" pos="0 0 1"/></worldbody></mujoco>')
        points = np.zeros((21, 3))
        points[:, 2] = 1.
        points[:, 0] = np.arange(21) * .005
        if folded:
            points[11:, 0] = np.arange(10, 0, -1) * .005
            points[11:, 1] = .005
        info = add_rope(root, material, points[0], points[-1], 'whip', .005, points=points)
        model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding='unicode'))
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        assert info['self_contact_local_neighbor_skip'] == 2
        if folded:
            assert any(abs(model.geom_bodyid[c.geom1] - model.geom_bodyid[c.geom2]) > 2 for c in data.contact)
        else:
            assert data.ncon == 0
