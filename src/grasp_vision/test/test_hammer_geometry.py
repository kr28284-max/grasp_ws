"""Hardware-independent Hammer geometry tests."""

import numpy as np

from grasp_vision.pose_estimation_node import estimate_hammer_handle_center


def _synthetic_hammer_points():
    points = []
    # Narrow handle from x=-120 mm to +85 mm.
    for x in np.linspace(-0.120, 0.085, 36):
        for y in np.linspace(-0.010, 0.010, 5):
            points.append((x, y, 0.0))
    # Wide head at the positive end.
    for x in np.linspace(0.085, 0.115, 8):
        for y in np.linspace(-0.040, 0.040, 11):
            points.append((x, y, 0.0))
    return np.asarray(points, dtype=np.float64)


def test_hammer_grasp_uses_measured_handle_midpoint():
    points = _synthetic_hammer_points()
    centroid = np.mean(points, axis=0)

    center, diagnostics = estimate_hammer_handle_center(
        points,
        centroid,
        np.array([1.0, 0.0, 0.0]),
        np.array([0.0, 1.0, 0.0]),
    )

    assert center is not None
    assert diagnostics['reason'] == 'measured_head_transition'
    # The handle midpoint is near (-120 + 85) / 2 = -17.5 mm.
    np.testing.assert_allclose(center[0], -0.0175, atol=0.025)
    assert abs(center[1]) < 1e-9


def test_hammer_grasp_rejects_insufficient_points():
    center, diagnostics = estimate_hammer_handle_center(
        np.zeros((10, 3)),
        np.zeros(3),
        np.array([1.0, 0.0, 0.0]),
        np.array([0.0, 1.0, 0.0]),
    )

    assert center is None
    assert diagnostics['reason'] == 'insufficient_points'
