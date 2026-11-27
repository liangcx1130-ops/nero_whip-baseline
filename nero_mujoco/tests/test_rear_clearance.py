import numpy as np
import pytest

from rear_clearance import sample_rear_clearance, sample_table_perimeter


def sample(centers, axes, half_lengths=.1, radii=.01, **changes):
    arguments = dict(rear_x=0., top_z=0., side_y=(-1., 1.))
    arguments.update(changes)
    return sample_rear_clearance(centers, axes, half_lengths, radii, **arguments)


def test_middle_low_capsule_is_measured_even_when_tip_is_high():
    centers = [[-.3, 0., .5], [-.3, 0., -.1], [-.3, 0., .8]]
    result = sample(centers, [[0., 1., 0.]] * 3)
    assert result['minimum_outside_clearance_m'] == pytest.approx(-.11)
    assert result['minimum_crossing_clearance_m'] is None
    assert result['below_margin_fraction'] == pytest.approx(1 / 3)


def test_slanted_capsule_clips_outside_portion_and_measures_plane_crossing():
    # Endpoints are (-1, 0, -.2) and (1, 0, 1.8).
    axis = np.array([1., 0., 1.]) / np.sqrt(2.)
    result = sample([[0., 0., .8]], [axis], half_lengths=np.sqrt(2.), radii=.05)
    assert result['minimum_outside_clearance_m'] == pytest.approx(-.25)
    assert result['minimum_crossing_clearance_m'] == pytest.approx(.75)
    assert result['below_margin_fraction'] == 1.


def test_low_inside_endpoint_does_not_lower_outside_clearance():
    axis = np.array([1., 0., -1.]) / np.sqrt(2.)
    result = sample([[0., 0., .8]], [axis], half_lengths=np.sqrt(2.), radii=.05)
    assert result['minimum_outside_clearance_m'] == pytest.approx(.75)
    assert result['minimum_crossing_clearance_m'] == pytest.approx(.75)
    assert result['below_margin_fraction'] == 0.


def test_capsule_beyond_finite_side_corner_is_ignored():
    result = sample([[-.3, 1.2, -.5]], [[1., 0., 0.]])
    assert result == dict(minimum_outside_clearance_m=None,
                          minimum_crossing_clearance_m=None, below_margin_fraction=0.)


def test_radius_expands_side_interval_and_adjusts_height():
    result = sample([[-.3, 1.005, .02]], [[1., 0., 0.]])
    assert result['minimum_outside_clearance_m'] == pytest.approx(.01)
    assert result['below_margin_fraction'] == 1.


def test_side_clipping_excludes_low_endpoint_outside_table_span():
    # At expanded side boundary y=-1.01 the centerline height is -.01.
    axis = np.array([0., 1., 1.]) / np.sqrt(2.)
    result = sample([[-.3, -1., 0.]], [axis], half_lengths=np.sqrt(2.))
    assert result['minimum_outside_clearance_m'] == pytest.approx(-.02)
    assert result['minimum_crossing_clearance_m'] is None


def test_crossing_beyond_corner_is_ignored_even_with_an_outside_portion():
    # Endpoints (-1, 0, -.1) and (1, 3, .9) cross X=0 at Y=1.5.
    axis = np.array([2., 3., 1.]) / np.sqrt(14.)
    result = sample([[0., 1.5, .4]], [axis], half_lengths=np.sqrt(14.) / 2)
    assert result['minimum_outside_clearance_m'] == pytest.approx(-.11)
    assert result['minimum_crossing_clearance_m'] is None


@pytest.mark.parametrize('x,crossing', [(-.3, None), (0., -.21)])
def test_vertical_and_plane_coincident_capsules_are_robust(x, crossing):
    result = sample([[x, 0., .1]], [[0., 0., 1.]], half_lengths=.3)
    assert result['minimum_outside_clearance_m'] == pytest.approx(-.21)
    if crossing is None:
        assert result['minimum_crossing_clearance_m'] is None
    else:
        assert result['minimum_crossing_clearance_m'] == pytest.approx(crossing)
    assert result['below_margin_fraction'] == 1.


def test_parallel_capsule_on_side_boundary_is_included():
    result = sample([[-.3, 1.01, .2]], [[1., 0., 0.]])
    assert result['minimum_outside_clearance_m'] == pytest.approx(.19)


def test_no_outside_capsules_returns_none_and_zero_fraction():
    result = sample([[.3, 0., -.5]], [[1., 0., 0.]])
    assert result == dict(minimum_outside_clearance_m=None,
                          minimum_crossing_clearance_m=None, below_margin_fraction=0.)


def test_empty_capsules_return_none_and_zero_fraction():
    result = sample(np.empty((0, 3)), np.empty((0, 3)), half_lengths=[], radii=[])
    assert result == dict(minimum_outside_clearance_m=None,
                          minimum_crossing_clearance_m=None, below_margin_fraction=0.)


def test_capsule_touching_plane_at_endpoint_counts_as_crossing():
    result = sample([[.1, 0., .2]], [[1., 0., 0.]])
    assert result['minimum_outside_clearance_m'] == pytest.approx(.19)
    assert result['minimum_crossing_clearance_m'] == pytest.approx(.19)


@pytest.mark.parametrize('changes', [
    dict(radii=-.1), dict(half_lengths=-.1), dict(rear_x=float('nan')),
    dict(side_y=(1., -1.)), dict(margin=-.01),
])
def test_invalid_geometry_is_rejected(changes):
    with pytest.raises(ValueError):
        sample([[-.3, 0., .2]], [[1., 0., 0.]], **changes)


def test_inputs_are_not_mutated():
    centers = np.array([[-.3, 0., .2]])
    axes = np.array([[1., 0., 0.]])
    before = centers.copy(), axes.copy()
    sample(centers, axes)
    np.testing.assert_array_equal(centers, before[0])
    np.testing.assert_array_equal(axes, before[1])


def test_perimeter_detects_low_y_side_while_rear_x_is_clear():
    result = sample_table_perimeter(
        [[0., -1.2, .4]], [[1., 0., 0.]], .1, .01,
        table_center=[0., 0., 0.], table_half=[1., 1., .5])
    faces = result['faces']
    assert set(faces) == {'x_min', 'x_max', 'y_min', 'y_max'}
    assert faces['y_min']['minimum_outside_clearance_m'] == pytest.approx(-.11)
    assert faces['y_min']['below_margin_fraction'] == 1.
    for face in ('x_min', 'x_max', 'y_max'):
        assert faces[face]['minimum_outside_clearance_m'] is None
        assert faces[face]['below_margin_fraction'] == 0.


def test_perimeter_is_symmetric_under_ninety_degree_xy_rotation():
    table_center = np.array([.2, -.4, .3])
    table_half = np.array([1.2, .8, .5])
    centers = table_center + np.array([
        [-1.25, .1, .2], [.1, .85, -.1], [1.3, -.3, .6], [.4, -.9, -.2],
    ])
    axes = np.array([[1., .2, .3], [-.2, 1., .5], [.3, .1, 1.], [-1., .4, .2]])
    axes /= np.linalg.norm(axes, axis=1)[:, None]
    lengths = [.1, .2, .15, .25]
    radii = [.01, .02, .015, .01]
    rotation = np.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])
    original = sample_table_perimeter(centers, axes, lengths, radii, table_center, table_half)['faces']
    rotated = sample_table_perimeter(
        centers @ rotation.T, axes @ rotation.T, lengths, radii,
        rotation @ table_center, table_half[[1, 0, 2]])['faces']
    mapping = dict(x_min='y_min', x_max='y_max', y_min='x_max', y_max='x_min')
    for before, after in mapping.items():
        for field, value in original[before].items():
            if value is None:
                assert rotated[after][field] is None
            else:
                assert rotated[after][field] == pytest.approx(value)


def test_perimeter_translation_preserves_clearances_and_does_not_mutate_inputs():
    centers = np.array([[-1., .1, .4]])
    axes = np.array([[1., 0., 0.]])
    table_center = np.array([0., 0., 0.])
    table_half = np.array([1., 1., .5])
    originals = [value.copy() for value in (centers, axes, table_center, table_half)]
    baseline = sample_table_perimeter(centers, axes, .2, .01, table_center, table_half)
    shift = np.array([.4, -.7, .3])
    translated = sample_table_perimeter(centers + shift, axes, .2, .01, table_center + shift, table_half)
    for face, metrics in baseline['faces'].items():
        for key, value in metrics.items():
            if value is None:
                assert translated['faces'][face][key] is None
            else:
                assert translated['faces'][face][key] == pytest.approx(value)
    for value, original in zip((centers, axes, table_center, table_half), originals):
        np.testing.assert_array_equal(value, original)


@pytest.mark.parametrize('center,half', [
    ([0., 0.], [1., 1., .5]),
    ([0., 0., 0.], [1., 0., .5]),
    ([0., float('nan'), 0.], [1., 1., .5]),
    ([0., 0., 0.], [1., 1., float('inf')]),
])
def test_perimeter_rejects_invalid_table_geometry(center, half):
    with pytest.raises(ValueError, match='Table center'):
        sample_table_perimeter([[0., 0., .8]], [[1., 0., 0.]], .1, .01, center, half)


def test_perimeter_passes_margin_to_each_face():
    arguments = ([[0., -1.2, .53]], [[1., 0., 0.]], .1, .01, [0., 0., 0.], [1., 1., .5])
    narrow = sample_table_perimeter(*arguments, margin=.015)
    wider = sample_table_perimeter(*arguments, margin=.03)
    assert narrow['faces']['y_min']['below_margin_fraction'] == 0.
    assert wider['faces']['y_min']['below_margin_fraction'] == 1.
