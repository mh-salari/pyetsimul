"""Unit tests for the pupil size as a camera sees it, the decentration solved from it, and pupil contours."""

import numpy as np
import numpy.testing as npt
import pytest

from pyetsimul.core import Camera, Eye
from pyetsimul.core.eye_model import get_eye_model
from pyetsimul.core.pupil import ContourPupil, EllipticalPupil
from pyetsimul.optics.apparent_pupil import (
    corneal_magnification,
    set_apparent_pupil_diameter,
    solve_decentration_from_apparent,
)
from pyetsimul.optics.pupil_imaging import (
    backproject_contour,
    calculate_pupil_center_from_boundary,
    calculate_pupil_diameter_from_boundary,
    get_pupil_image,
    reverse_project_to_pupil_plane,
)
from pyetsimul.types import Point2D, Position3D

DISTANCE = 600.0
STRAIGHT_AHEAD = Position3D(0, 0, 0)
MODELS = ["PyEtSimul", "et_simul"]


def eye_and_camera(model: str = "PyEtSimul", target: Position3D = STRAIGHT_AHEAD) -> tuple[Eye, Camera]:
    """An eye 600 mm from the origin that looks at a target, and a camera at the origin that points at the eye."""
    eye = Eye(model=get_eye_model(model))
    eye.position = Position3D(0, DISTANCE, 0)
    eye.set_rest_orientation_at_target(STRAIGHT_AHEAD, up=Position3D(0, 0, 1))
    eye.look_at(target)
    camera = Camera()
    camera.point_at(eye.position)
    return eye, camera


def span(points: list[Point2D]) -> float:
    """Mean of the width and the height of an outline in the image, in pixels."""
    xs = [p.x for p in points]
    ys = [p.y for p in points]
    return ((max(xs) - min(xs)) + (max(ys) - min(ys))) / 2.0


def centre_and_diameter(eye: Eye, camera: Camera) -> tuple[np.ndarray, float]:
    """Centre and diameter of the pupil in the camera image, in pixels."""
    boundary = get_pupil_image(eye, camera).boundary_points
    centre = calculate_pupil_center_from_boundary(boundary, camera.camera_matrix.resolution, "ellipse")
    return np.array([centre.x, centre.y]), calculate_pupil_diameter_from_boundary(boundary)


def wavy_contour() -> np.ndarray:
    """A closed outline that is neither a circle nor an ellipse, away from the origin, as (N, 2) points in mm."""
    t = np.linspace(0, 2 * np.pi, 60, endpoint=False)
    return np.column_stack([2.0 * np.cos(t) + 0.3 * np.cos(3 * t), 1.5 * np.sin(t)]) + np.array([5.0, -3.0])


def outline_around_its_centre(eye: Eye) -> np.ndarray:
    """The pupil outline of an eye as (N, 2) points in the pupil plane, measured from the pupil centre."""
    boundary = eye.pupil.get_boundary_points()
    return boundary[:2].T - np.array([eye.pupil.pos_pupil.x, eye.pupil.pos_pupil.y])


# ---------------------------------------------------------------------------
# Corneal magnification and the apparent pupil size
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("model", MODELS)
def test_cornea_magnifies_the_pupil(model: str) -> None:
    """Through the cornea the pupil looks between 5% and 20% larger than it is."""
    eye, camera = eye_and_camera(model)
    assert 1.05 < corneal_magnification(eye, camera) < 1.20


@pytest.mark.parametrize("model", MODELS)
@pytest.mark.parametrize("apparent_diameter", [3.0, 6.0])
def test_apparent_size_is_the_physical_size_times_the_magnification(model: str, apparent_diameter: float) -> None:
    """A pupil set to an apparent size is smaller than that size by the corneal magnification at its own size."""
    eye, camera = eye_and_camera(model)
    set_apparent_pupil_diameter(eye, camera, apparent_diameter)
    physical = eye.get_pupil_diameter()
    assert physical < apparent_diameter
    assert physical * corneal_magnification(eye, camera) == pytest.approx(apparent_diameter, abs=1e-9)


@pytest.mark.parametrize("model", MODELS)
def test_pupil_with_an_apparent_size_looks_that_large(model: str) -> None:
    """Through the cornea, a pupil with an apparent size of 4 mm looks as large as a 4 mm pupil without the cornea."""
    eye, camera = eye_and_camera(model)
    set_apparent_pupil_diameter(eye, camera, 4.0)
    through_cornea = span(get_pupil_image(eye, camera).boundary_points)

    other, _ = eye_and_camera(model)
    other.set_pupil_diameter(4.0)
    without_cornea = span(get_pupil_image(other, camera, use_refraction=False).boundary_points)
    assert through_cornea == pytest.approx(without_cornea, rel=1e-6)


def test_resizing_the_pupil_does_not_take_a_registered_shape() -> None:
    """Setting a diameter takes the shape registered for it, and resizing to that diameter does not."""
    eye, _ = eye_and_camera()
    eye.register_pupil_shape(4.0, wavy_contour())
    eye.resize_pupil(4.0)
    assert isinstance(eye.pupil, EllipticalPupil)
    assert eye.get_pupil_diameter() == pytest.approx(4.0)
    eye.set_pupil_diameter(4.0)
    assert isinstance(eye.pupil, ContourPupil)


def test_apparent_size_takes_the_shape_registered_for_it() -> None:
    """A pupil set to an apparent size takes the shape that is registered for that apparent size."""
    eye, camera = eye_and_camera()
    eye.register_pupil_shape(4.0, wavy_contour())
    set_apparent_pupil_diameter(eye, camera, 4.0)
    assert isinstance(eye.pupil, ContourPupil)
    assert eye.get_pupil_diameter() < 4.0


# ---------------------------------------------------------------------------
# Decentration solved from the camera image
# ---------------------------------------------------------------------------


def test_decentration_solver_recovers_the_coefficients() -> None:
    """The solver finds the decentration coefficients that produced a shift of the pupil centre in the image."""
    constricted, dilated = 3.0, 6.0
    coefficients = (0.04, -0.02)

    eye, camera = eye_and_camera()
    decentration = eye.decentration_config
    decentration.enabled = True
    decentration.baseline_diameter = constricted / corneal_magnification(eye, camera)
    decentration.x_coeff, decentration.y_coeff = coefficients
    set_apparent_pupil_diameter(eye, camera, constricted)
    centre_constricted, diameter_constricted = centre_and_diameter(eye, camera)
    set_apparent_pupil_diameter(eye, camera, dilated)
    centre_dilated, diameter_dilated = centre_and_diameter(eye, camera)
    shift = (centre_dilated - centre_constricted) / (diameter_dilated - diameter_constricted)

    other, other_camera = eye_and_camera()
    other.decentration_config.baseline_diameter = constricted / corneal_magnification(other, other_camera)
    solved = solve_decentration_from_apparent(
        other, other_camera, shift[0], shift[1], constricted, dilated, target=STRAIGHT_AHEAD
    )
    npt.assert_allclose(solved, coefficients, atol=1e-9)
    assert other.decentration_config.enabled
    assert (other.decentration_config.x_coeff, other.decentration_config.y_coeff) == pytest.approx(solved)


# ---------------------------------------------------------------------------
# Pupil contours
# ---------------------------------------------------------------------------


def test_back_projection_recovers_the_pupil_outline() -> None:
    """The outline in the camera image, taken back through the cornea, is the outline of the pupil in the eye."""
    eye, camera = eye_and_camera(target=Position3D(80, 0, -40))
    in_image = get_pupil_image(eye, camera).boundary_points
    in_eye = eye.pupil.get_boundary_points()[:2].T
    assert len(in_image) == len(in_eye)
    npt.assert_allclose(backproject_contour(eye, camera, in_image), in_eye, atol=1e-9)


def test_search_and_ray_find_the_same_points_of_the_pupil_plane() -> None:
    """The search through the forward projection and the ray through the cornea give the same points."""
    eye, camera = eye_and_camera(target=Position3D(80, 0, -40))
    in_image = get_pupil_image(eye, camera).boundary_points[::25]
    by_search = reverse_project_to_pupil_plane(eye, camera, in_image)
    npt.assert_allclose(by_search[:, :2], backproject_contour(eye, camera, in_image), atol=1e-8)
    npt.assert_allclose(by_search[:, 2], eye.pupil.pos_pupil.z, atol=1e-8)


def test_outline_beside_the_eye_cannot_be_taken_back() -> None:
    """An image point whose ray passes beside the cornea raises an error."""
    eye, camera = eye_and_camera()
    centre = get_pupil_image(eye, camera).center
    with pytest.raises(ValueError, match="back-projection failed"):
        backproject_contour(eye, camera, [Point2D(centre.x + 400.0, centre.y)])


def test_shape_from_an_outline_in_the_image_is_the_shape_of_the_pupil() -> None:
    """A shape registered from the image outline of a pupil gives that pupil back when its size is set."""
    eye, camera = eye_and_camera()
    eye.set_pupil_from_contour(wavy_contour())
    eye.resize_pupil(4.0)
    outline = outline_around_its_centre(eye)

    other, _ = eye_and_camera()
    other.register_pupil_shape(4.0, backproject_contour(eye, camera, get_pupil_image(eye, camera).boundary_points))
    other.set_pupil_diameter(4.0)
    npt.assert_allclose(outline_around_its_centre(other), outline, atol=1e-8)


def test_pupil_from_a_contour_has_its_shape_at_every_size() -> None:
    """The pupil takes the shape and the mean diameter of a contour, and a new diameter only scales it."""
    eye, _ = eye_and_camera()
    contour = wavy_contour()
    around_centre = contour - contour.mean(axis=0)
    mean_radius = np.hypot(around_centre[:, 0], around_centre[:, 1]).mean()

    eye.set_pupil_from_contour(contour)
    assert isinstance(eye.pupil, ContourPupil)
    assert eye.get_pupil_diameter() == pytest.approx(2.0 * mean_radius)
    npt.assert_allclose(outline_around_its_centre(eye), around_centre, atol=1e-12)

    eye.set_pupil_diameter(5.0)
    assert eye.get_pupil_diameter() == pytest.approx(5.0)
    npt.assert_allclose(outline_around_its_centre(eye), around_centre * 2.5 / mean_radius, atol=1e-12)


def test_registered_shape_is_taken_when_its_size_is_set() -> None:
    """A shape registered for a diameter becomes the pupil when that diameter is set, and stays for other sizes."""
    eye, _ = eye_and_camera()
    contour = wavy_contour()
    around_centre = contour - contour.mean(axis=0)
    mean_radius = np.hypot(around_centre[:, 0], around_centre[:, 1]).mean()

    eye.register_pupil_shape(4.0, contour)
    assert isinstance(eye.pupil, EllipticalPupil)

    eye.set_pupil_diameter(4.0)
    assert isinstance(eye.pupil, ContourPupil)
    npt.assert_allclose(outline_around_its_centre(eye), around_centre * 2.0 / mean_radius, atol=1e-12)

    eye.set_pupil_diameter(5.0)
    assert isinstance(eye.pupil, ContourPupil)
    assert eye.get_pupil_diameter() == pytest.approx(5.0)
