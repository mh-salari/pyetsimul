"""Unit tests for the pupil boundary of an eye in world coordinates."""

import numpy as np

from pyetsimul.core.cornea import SphericalCornea
from pyetsimul.core.eye import Eye
from pyetsimul.core.eye_model import EyeModel
from pyetsimul.core.off_axis_pupil import OffAxisPupilConfig


def test_default_n() -> None:
    """Test pupil_boundary_in_world with N=20 and MATLAB reference values."""
    e = Eye(model="et_simul")
    e.pupil.n = 20  # the MATLAB reference samples the pupil boundary at 20 points
    pupil_boundary_points = e.pupil_boundary_in_world

    # MATLAB reference values for first 5 points
    expected_first_5 = np.array([
        [
            3.0,
            0.0,
            -8.79,
            1.0,
        ],
        [
            2.8531695488855,
            0.9270509831248,
            -8.79,
            1.0,
        ],
        [
            2.4270509831248,
            1.7633557568774,
            -8.79,
            1.0,
        ],
        [
            1.7633557568774,
            2.4270509831248,
            -8.79,
            1.0,
        ],
        [
            0.9270509831248,
            2.8531695488855,
            -8.79,
            1.0,
        ],
    ]).T

    # Test shape and first 5 points
    assert pupil_boundary_points.shape == (4, 20)
    np.testing.assert_allclose(pupil_boundary_points[:, :5], expected_first_5, rtol=1e-12)

    # Test homogeneous coordinates
    assert np.allclose(pupil_boundary_points[3, :], 1.0, rtol=1e-12)

    # Test circle properties
    pupil_center = np.array(e.pupil_center_in_world)[:3]
    radii = np.linalg.norm(pupil_boundary_points[:3, :] - pupil_center.reshape(-1, 1), axis=0)
    expected_radius = 3.0
    assert np.allclose(radii, expected_radius, rtol=1e-12)


def test_custom_n_8() -> None:
    """Test pupil_boundary_in_world with N=8 and MATLAB reference values."""
    e = Eye(model="et_simul")
    e.pupil.n = 8  # Set pupil resolution to 8
    pupil_boundary_points = e.pupil_boundary_in_world

    # MATLAB reference values for all 8 points
    expected_points = np.array([
        [
            3.0,
            0.0,
            -8.79,
            1.0,
        ],
        [
            2.1213203435596,
            2.1213203435596,
            -8.79,
            1.0,
        ],
        [
            0.0,
            3.0,
            -8.79,
            1.0,
        ],
        [
            -2.1213203435596,
            2.1213203435596,
            -8.79,
            1.0,
        ],
        [
            -3.0,
            0.0,
            -8.79,
            1.0,
        ],
        [
            -2.1213203435596,
            -2.1213203435596,
            -8.79,
            1.0,
        ],
        [
            -0.0,
            -3.0,
            -8.79,
            1.0,
        ],
        [
            2.1213203435596,
            -2.1213203435596,
            -8.79,
            1.0,
        ],
    ]).T

    assert pupil_boundary_points.shape == (4, 8)
    np.testing.assert_allclose(pupil_boundary_points, expected_points, rtol=1e-12, atol=1e-15)

    # Test homogeneous coordinates
    assert np.allclose(pupil_boundary_points[3, :], 1.0, rtol=1e-12)


def test_custom_corneal_radius() -> None:
    """Test pupil_boundary_in_world with custom corneal radius and MATLAB reference values."""
    r_cornea_custom = 10  # 10mm corneal radius
    e = Eye(
        model=EyeModel(
            cornea=SphericalCornea(
                anterior_radius=r_cornea_custom, placement_convention="center", scale_with_radius=True
            ),
            off_axis_pupil=OffAxisPupilConfig(enabled=False),  # the MATLAB reference has the pupil on the axis
        )
    )
    e.pupil.n = 12  # Set pupil resolution to 12
    pupil_boundary_points = e.pupil_boundary_in_world

    # MATLAB reference values for scaled eye
    expected_points = np.array([
        [
            3.7593984962406,
            0.0,
            -11.0150375939850,
            1.0,
        ],
        [
            3.2557346006934,
            1.8796992481203,
            -11.0150375939850,
            1.0,
        ],
        [
            1.8796992481203,
            3.2557346006934,
            -11.0150375939850,
            1.0,
        ],
        [
            0.0,
            3.7593984962406,
            -11.0150375939850,
            1.0,
        ],
        [
            -1.8796992481203,
            3.2557346006934,
            -11.0150375939850,
            1.0,
        ],
        [
            -3.2557346006934,
            1.8796992481203,
            -11.0150375939850,
            1.0,
        ],
        [
            -3.7593984962406,
            0.0,
            -11.0150375939850,
            1.0,
        ],
        [
            -3.2557346006934,
            -1.8796992481203,
            -11.0150375939850,
            1.0,
        ],
        [
            -1.8796992481203,
            -3.2557346006934,
            -11.0150375939850,
            1.0,
        ],
        [
            -0.0,
            -3.7593984962406,
            -11.0150375939850,
            1.0,
        ],
        [
            1.8796992481203,
            -3.2557346006934,
            -11.0150375939850,
            1.0,
        ],
        [
            3.2557346006934,
            -1.8796992481203,
            -11.0150375939850,
            1.0,
        ],
    ]).T

    assert pupil_boundary_points.shape == (4, 12)
    np.testing.assert_allclose(pupil_boundary_points, expected_points, rtol=1e-12, atol=1e-15)


def test_custom_rest_position() -> None:
    """Test pupil_boundary_in_world with custom rest position and MATLAB reference values."""
    # Create eye with 45-degree rotation around Y-axis
    theta = 45 / 180 * np.pi
    custom_rest = np.array([
        [np.cos(theta), 0, np.sin(theta)],
        [0, 1, 0],
        [-np.sin(theta), 0, np.cos(theta)],
    ])
    e = Eye(
        model=EyeModel(
            cornea=SphericalCornea(anterior_radius=7.98, placement_convention="center", scale_with_radius=True),
            off_axis_pupil=OffAxisPupilConfig(enabled=False),  # the MATLAB reference has the pupil on the axis
        )
    )
    e.set_rest_orientation(custom_rest)
    e.pupil.n = 6  # Set pupil resolution to 6
    pupil_boundary_points = e.pupil_boundary_in_world

    # MATLAB reference values for rotated eye
    expected_points = np.array([
        [
            -4.0941482630701,
            0.0,
            -8.3367889501894,
            1.0,
        ],
        [
            -5.1548084348499,
            2.5980762113533,
            -7.2761287784096,
            1.0,
        ],
        [
            -7.2761287784096,
            2.5980762113533,
            -5.1548084348499,
            1.0,
        ],
        [
            -8.3367889501894,
            0.0,
            -4.0941482630701,
            1.0,
        ],
        [
            -7.2761287784096,
            -2.5980762113533,
            -5.1548084348499,
            1.0,
        ],
        [
            -5.1548084348499,
            -2.5980762113533,
            -7.2761287784096,
            1.0,
        ],
    ]).T

    assert pupil_boundary_points.shape == (4, 6)
    np.testing.assert_allclose(pupil_boundary_points, expected_points, rtol=1e-12, atol=1e-15)


def test_output_properties() -> None:
    """Test that output has correct properties."""
    e = Eye(model="et_simul")
    e.pupil.n = 16  # Set pupil resolution to 16
    pupil_boundary_points = e.pupil_boundary_in_world

    # Check types and shapes
    assert isinstance(pupil_boundary_points, np.ndarray)
    assert pupil_boundary_points.shape == (4, 16)
    assert pupil_boundary_points.dtype == np.float64

    # Test homogeneous coordinates
    assert np.allclose(pupil_boundary_points[3, :], 1.0, rtol=1e-12)

    # Test that points are finite
    assert np.all(np.isfinite(pupil_boundary_points))

    # Test circle properties
    pupil_center = np.array(e.pupil_center_in_world)[:3]
    radii = np.linalg.norm(pupil_boundary_points[:3, :] - pupil_center.reshape(-1, 1), axis=0)
    expected_radius = np.linalg.norm(np.array(e.pupil.x_pupil)[:3])
    assert np.allclose(radii, expected_radius, rtol=1e-12)


def test_tilted_pupil_lies_in_the_plane_perpendicular_to_its_normal() -> None:
    """The boundary of a tilted pupil lies in the plane through its center that is perpendicular to pupil_normal."""
    eye = Eye(model=EyeModel(pupil_tilt_x_deg=12.0, pupil_tilt_y_deg=-7.0))
    center = eye.pupil.pos_pupil
    from_center = eye.pupil_boundary_in_eye[:3].T - np.array([center.x, center.y, center.z])
    assert np.allclose(from_center @ eye.pupil_normal, 0.0, atol=1e-12)
    assert np.isclose(np.linalg.norm(eye.pupil_normal), 1.0)
    assert eye.pupil_normal[2] < 0.0


def test_untilted_pupil_faces_along_the_optical_axis() -> None:
    """Without a tilt, the normal of the pupil points out of the front of the eye along the optical axis."""
    assert np.allclose(Eye().pupil_normal, [0.0, 0.0, -1.0])
