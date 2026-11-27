"""Capsule centerline guidance near a finite rear table edge.

These sampled geometric measurements do not replace native collision checks.
"""
from __future__ import annotations

import numpy as np


def _clip_bound(start, delta, low, high, bound, keep_above):
    """Clip a parameter interval against one coordinate half-space."""
    first = start + low * delta
    last = start + high * delta
    first_inside = first >= bound if keep_above else first <= bound
    last_inside = last >= bound if keep_above else last <= bound
    if first_inside and last_inside:
        return low, high
    if not first_inside and not last_inside:
        return None
    crossing = low + (high - low) * ((bound - first) / (last - first))
    return (low, crossing) if first_inside else (crossing, high)


def sample_rear_clearance(
    centers, axes, half_lengths, radii, rear_x, top_z, side_y, margin=.015,
):
    """Measure all supplied capsules against the rear edge of an upright table.

    ``centers`` and unit ``axes`` have shape ``(N, 3)``. Half-lengths and
    radii have shape ``(N,)`` or are scalars. ``side_y`` is ``(y_min, y_max)``.
    Centerlines run from ``center - axis * half_length`` to the opposite end.
    Their outside portions satisfy ``X <= rear_x`` and the finite Y interval
    expanded by each radius. Clearances subtract radius and tabletop height.

    The fraction counts capsules whose clipped outside portion lies below
    ``margin``, divided by *all* supplied capsules. Plane-coincident segments
    contribute their lowest clipped point to crossing clearance. Empty outside
    or crossing sets produce ``None`` for the respective minimum. This is
    conservative centerline guidance, not exact capsule/box collision distance.
    """
    centers = np.asarray(centers, dtype=float)
    axes = np.asarray(axes, dtype=float)
    if centers.ndim != 2 or centers.shape[1] != 3 or axes.shape != centers.shape:
        raise ValueError('Centers and axes must have matching (N, 3) shapes')
    count = len(centers)
    try:
        half_lengths = np.broadcast_to(np.asarray(half_lengths, dtype=float), (count,))
        radii = np.broadcast_to(np.asarray(radii, dtype=float), (count,))
    except ValueError as exc:
        raise ValueError('Half-lengths and radii must be scalars or have shape (N,)') from exc
    side_y = np.asarray(side_y, dtype=float)
    if side_y.shape != (2,) or not np.all(np.isfinite(side_y)) or side_y[0] > side_y[1]:
        raise ValueError('side_y must be finite ordered (y_min, y_max) bounds')
    if not np.all(np.isfinite([rear_x, top_z, margin])) or margin < 0:
        raise ValueError('Rear plane, tabletop and nonnegative margin must be finite')
    if (not np.all(np.isfinite(centers)) or not np.all(np.isfinite(axes))
            or not np.all(np.isfinite(half_lengths)) or not np.all(np.isfinite(radii))
            or np.any(half_lengths < 0) or np.any(radii < 0)):
        raise ValueError('Capsule geometry must be finite with nonnegative sizes')
    if count and not np.allclose(np.linalg.norm(axes, axis=1), 1., atol=1e-8, rtol=1e-8):
        raise ValueError('Capsule axes must be unit vectors')

    outside_minimum = None
    crossing_minimum = None
    below_count = 0
    starts = centers - axes * half_lengths[:, None]
    ends = centers + axes * half_lengths[:, None]
    for start, end, radius in zip(starts, ends, radii):
        delta = end - start
        y_min, y_max = side_y + [-radius, radius]
        interval = (0., 1.)
        for coordinate, bound, above in ((0, rear_x, False), (1, y_min, True), (1, y_max, False)):
            interval = _clip_bound(start[coordinate], delta[coordinate], *interval, bound, above)
            if interval is None:
                break
        if interval is None:
            continue
        low, high = interval
        clearance = float(min(start[2] + low * delta[2], start[2] + high * delta[2]) - radius - top_z)
        outside_minimum = clearance if outside_minimum is None else min(outside_minimum, clearance)
        below_count += clearance < margin

        if delta[0] == 0.:
            crossing = clearance if start[0] == rear_x else None
        elif min(start[0], end[0]) <= rear_x <= max(start[0], end[0]):
            parameter = (rear_x - start[0]) / delta[0]
            point = start + parameter * delta
            crossing = float(point[2] - radius - top_z) if y_min <= point[1] <= y_max else None
        else:
            crossing = None
        if crossing is not None:
            crossing_minimum = crossing if crossing_minimum is None else min(crossing_minimum, crossing)

    return dict(
        minimum_outside_clearance_m=outside_minimum,
        minimum_crossing_clearance_m=crossing_minimum,
        below_margin_fraction=float(below_count / count) if count else 0.,
    )


def sample_table_perimeter(
    centers, axes, half_lengths, radii, table_center, table_half, margin=.015,
):
    """Return independent guidance for four finite faces of an axis-aligned table.

    ``table_center`` and positive ``table_half`` are XYZ vectors. Each face
    uses all supplied capsules and the same clipping/radius rules as
    :func:`sample_rear_clearance`. No aggregate cost or collision decision is
    made; a capsule near a corner may contribute to more than one face.
    """
    table_center = np.asarray(table_center, dtype=float)
    table_half = np.asarray(table_half, dtype=float)
    if (table_center.shape != (3,) or table_half.shape != (3,)
            or not np.all(np.isfinite(table_center)) or not np.all(np.isfinite(table_half))
            or np.any(table_half <= 0)):
        raise ValueError('Table center and positive half-sizes must be finite XYZ vectors')
    centers = np.asarray(centers, dtype=float)
    axes = np.asarray(axes, dtype=float)
    lower, upper = table_center - table_half, table_center + table_half
    top = upper[2]
    # Start with the untransformed face so the base helper validates capsule
    # shapes before the coordinate transforms below index them.
    faces = dict(x_min=sample_rear_clearance(
        centers, axes, half_lengths, radii, lower[0], top, (lower[1], upper[1]), margin))
    x_reflection = np.array([-1., 1., 1.])
    swapped_centers, swapped_axes = centers[:, [1, 0, 2]], axes[:, [1, 0, 2]]
    faces['x_max'] = sample_rear_clearance(
        centers * x_reflection, axes * x_reflection, half_lengths, radii,
        -upper[0], top, (lower[1], upper[1]), margin)
    faces['y_min'] = sample_rear_clearance(
        swapped_centers, swapped_axes, half_lengths, radii,
        lower[1], top, (lower[0], upper[0]), margin)
    faces['y_max'] = sample_rear_clearance(
        swapped_centers * x_reflection, swapped_axes * x_reflection, half_lengths, radii,
        -upper[1], top, (lower[0], upper[0]), margin)
    return dict(faces=faces)
