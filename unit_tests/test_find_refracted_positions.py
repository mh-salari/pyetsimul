"""Unit tests for find_refracted_positions: where a point inside an eye appears on its cornea from a viewpoint."""

import numpy as np

from pyetsimul.core.eye import Eye
from pyetsimul.optics.pupil_imaging import find_refracted_positions
from pyetsimul.types.geometry import Position3D


def refracted_position(eye: Eye, viewpoint: Position3D, point: Position3D) -> Position3D | None:
    """Where one point appears on the cornea, or None if it is not seen through the visible cornea."""
    on_cornea, seen = find_refracted_positions(eye, viewpoint, np.array([[point.x, point.y, point.z]], dtype=float))
    return Position3D(*on_cornea[0]) if seen[0] else None


def test_basic_refraction() -> None:
    """Test basic refraction scenario with MATLAB reference values."""
    e = Eye(model="et_simul")

    # Camera position (50mm in front, slightly offset)
    center_point = Position3D(1000.0, 500.0, 50000.0)

    # Object position inside eye (slightly off-center)
    origin_point = Position3D(500.0, 200.0, -4000.0)

    intersection_point = refracted_position(e, center_point, origin_point)

    # MATLAB reference values
    expected_i = np.array([
        3.6221057296969,
        1.4867621985687,
        -11.3034371535094,
        1.0,
    ])

    assert intersection_point is not None
    np.testing.assert_allclose(intersection_point, expected_i, rtol=1e-10, atol=1e-12)


def test_close_camera() -> None:
    """Test refraction with camera close to eye and MATLAB reference values."""
    e = Eye(model="et_simul")

    # Camera very close (15mm instead of 50mm)
    center_point = Position3D(1000.0, 500.0, 15000.0)

    # Object position inside eye
    origin_point = Position3D(500.0, 200.0, -4000.0)

    intersection_point = refracted_position(e, center_point, origin_point)

    # MATLAB reference values
    expected_i = np.array([
        4.2042117071795,
        1.7993479882829,
        -10.8896751248267,
        1.0,
    ])

    assert intersection_point is not None
    np.testing.assert_allclose(intersection_point, expected_i, rtol=1e-10, atol=1e-12)


def test_refraction_impossible_geometry() -> None:
    """Test case where refraction is impossible - should return None."""
    e = Eye(model="et_simul")

    # Put object outside the eye sphere entirely (beyond cornea radius)
    # This causes the underlying find_refraction to succeed but point_within_cornea to fail
    center_point = Position3D(1000.0, 500.0, 50000.0)  # Normal camera position
    origin_point = Position3D(0.0, 0.0, 5000.0)  # Object in front of eye (outside)

    intersection_point = refracted_position(e, center_point, origin_point)

    # Should return None when refraction is impossible
    assert intersection_point is None


def test_output_properties() -> None:
    """Test that output has correct properties when valid."""
    e = Eye(model="et_simul")
    center_point = Position3D(1000.0, 500.0, 50000.0)
    origin_point = Position3D(500.0, 200.0, -4000.0)

    intersection_point = refracted_position(e, center_point, origin_point)
    assert isinstance(intersection_point, Position3D), "intersection_point should not be None for these inputs"
