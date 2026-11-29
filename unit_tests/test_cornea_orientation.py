"""Unit tests for how the eye turns its cornea from the model's corneal tilt."""

import numpy as np
import pytest

from pyetsimul.core import Camera, CornealTilt, Eye, Light
from pyetsimul.core.cornea import SphericalCornea
from pyetsimul.core.eye_model import EyeModel, get_eye_model
from pyetsimul.geometry.listings_law import calculate_eye_rotation
from pyetsimul.optics.reflections import find_corneal_reflection
from pyetsimul.types import Position3D, Vector3D

OPTICAL_AXIS = np.array([0.0, 0.0, -1.0])


def cornea_axis(eye: Eye) -> np.ndarray:
    """Outward direction of the cornea's axis in eye-local coordinates."""
    return eye.cornea.trans[:3, :3] @ OPTICAL_AXIS


def tilted(side: float, temporal_deg: float, up_deg: float) -> np.ndarray:
    """Outward axis turned temporally and upward from the optical axis; side is +1 for the right eye, -1 for the left."""
    t, u = np.radians(temporal_deg), np.radians(up_deg)
    return np.array([side * np.sin(t) * np.cos(u), np.sin(u), -np.cos(t) * np.cos(u)])


@pytest.mark.parametrize(
    ("which_eye", "side", "angles"), [("right", 1.0, (2.34, 0.85)), ("left", -1.0, (2.37, -0.15))]
)
def test_default_cornea_follows_navarro_from_the_visual_axis(which_eye: str, side: float, angles: tuple) -> None:
    """Seen from the eye's visual axis, the default cornea is turned by the angles of Navarro et al. (2006)."""
    eye = Eye(which_eye=which_eye)
    to_visual_axis = np.asarray(calculate_eye_rotation(Vector3D(*OPTICAL_AXIS), Vector3D(*eye._visual_axis_local())))
    np.testing.assert_allclose(to_visual_axis.T @ cornea_axis(eye), tilted(side, *angles), atol=1e-12)


def test_no_tilt_from_the_optical_axis_leaves_the_cornea_on_the_eye_axis() -> None:
    """A zero tilt from the optical axis means no rotation at all."""
    eye = Eye(model=EyeModel(cornea_tilt=CornealTilt("optical_axis", 0.0, 0.0, 0.0, 0.0)))
    assert not eye.cornea._tilt_active()


def test_tilt_from_the_optical_axis() -> None:
    """A tilt from the optical axis turns the cornea by those angles in eye-local coordinates."""
    eye = Eye(model=EyeModel(cornea_tilt=CornealTilt("optical_axis", 3.0, -1.0, 2.0, 0.5)), which_eye="left")
    np.testing.assert_allclose(cornea_axis(eye), tilted(-1.0, 2.0, 0.5), atol=1e-12)


def test_cornea_turns_again_when_kappa_changes() -> None:
    """The keratometric axis follows the visual axis, so a new angle kappa turns the cornea again."""
    eye = Eye()
    eye.position = Position3D(0, 250, 100)
    before = cornea_axis(eye).copy()
    eye.set_model(eye.model.copy(fovea_alpha_deg=3.0))
    assert not np.allclose(cornea_axis(eye), before)


def test_saved_eye_keeps_its_cornea_orientation() -> None:
    """A saved and loaded eye has the same cornea rotation."""
    eye = Eye(which_eye="left")
    loaded = Eye.deserialize(eye.serialize())
    np.testing.assert_allclose(cornea_axis(loaded), cornea_axis(eye), atol=1e-15)


def test_cornea_tilt_must_be_a_corneal_tilt() -> None:
    """A cornea_tilt of another type raises TypeError when the model is built."""
    with pytest.raises(TypeError, match="cornea_tilt"):
        EyeModel(cornea_tilt=(2.0, 1.0))


@pytest.mark.parametrize("name", ["et_simul", "gkaModelEye"])
def test_eye_models_from_other_simulators_have_no_corneal_tilt(name: str) -> None:
    """et_simul and gkaModelEye keep the cornea on the optical axis, as their sources do."""
    assert not Eye(model=get_eye_model(name)).cornea._tilt_active()


def test_cornea_trans_is_the_eye_transform_without_a_tilt() -> None:
    """For a cornea on the eye axis, its own frame is the eye's frame."""
    eye = Eye(model="et_simul")
    np.testing.assert_array_equal(eye.cornea.trans, np.eye(4))
    np.testing.assert_array_equal(eye.cornea_trans, eye.trans)


def test_glint_lies_on_the_tilted_cornea() -> None:
    """The glint on a tilted spherical cornea is one anterior radius from the centre that cornea_trans gives."""
    model = get_eye_model("PyEtSimul").copy(
        cornea=SphericalCornea(), cornea_tilt=CornealTilt("optical_axis", 5.0, 3.0, 5.0, 3.0)
    )
    eye = Eye(model=model)
    eye.position = Position3D(0, 600, 0)
    eye.look_at(Position3D(0, 0, 0))
    camera = Camera()
    camera.point_at(eye.position)
    glint = find_corneal_reflection(eye, Light(position=Position3D(100, 0, 0)), camera)
    center = (eye.cornea_trans @ np.array(eye.cornea.center))[:3]
    distance = np.linalg.norm(np.array([glint.x, glint.y, glint.z]) - center)
    assert distance == pytest.approx(eye.cornea.anterior_radius, abs=1e-9)


def test_centre_of_curvature_stays_on_the_eye_axis() -> None:
    """The corneal surfaces turn about the centre of curvature of the anterior surface, which does not move."""
    cornea = Eye().cornea
    assert cornea._tilt_active()
    pivot = cornea._pivot_array()
    np.testing.assert_allclose((cornea.trans @ np.append(pivot, 1.0))[:3], pivot, atol=1e-12)
    np.testing.assert_allclose(pivot[:2], 0.0, atol=1e-12)
    assert pivot[2] - cornea._apex_array()[2] == pytest.approx(cornea.anterior_radius)


def coaxial_image(eye: Eye) -> tuple[np.ndarray, np.ndarray, Camera]:
    """Glint and pupil centre, in pixels, of an eye that fixates a camera with a light at the camera."""
    eye.position = Position3D(0, 600, 0)
    eye.set_rest_orientation_at_target(Position3D(0, 0, 0), up=Position3D(0, 0, 1))
    eye.look_at(Position3D(0, 0, 0))
    camera = Camera()
    camera.camera_matrix.focal_length = 6000
    camera.point_at(eye.position)
    image = camera.take_image(eye, [Light(position=Position3D(0, 0, 0.01))])
    glint = np.array([image.corneal_reflections[0].x, image.corneal_reflections[0].y])
    return glint, np.array([image.pupil_center.x, image.pupil_center.y]), camera


@pytest.mark.parametrize("use_posterior_surface", [True, False])
def test_tilt_does_not_move_the_glint_of_a_spherical_cornea(use_posterior_surface: bool) -> None:
    """The front sphere turns about its own centre, so its glint stays where it is.

    With only the front surface the pupil image stays too. The back surface has another centre, which the tilt
    moves, so with it the pupil image may change.
    """
    base = get_eye_model("PyEtSimul").copy(cornea=SphericalCornea(use_posterior_surface=use_posterior_surface))
    untilted = base.copy(cornea_tilt=CornealTilt("optical_axis", 0.0, 0.0, 0.0, 0.0))
    tilted = base.copy(cornea_tilt=CornealTilt("optical_axis", 5.0, 3.0, 5.0, 3.0))
    glint, pupil, _ = coaxial_image(Eye(model=untilted))
    tilted_glint, tilted_pupil, _ = coaxial_image(Eye(model=tilted))
    np.testing.assert_allclose(tilted_glint, glint, atol=1e-6)
    if not use_posterior_surface:
        np.testing.assert_allclose(tilted_pupil, pupil, atol=1e-6)


@pytest.mark.parametrize(("which_eye", "nasal_x"), [("right", -1.0), ("left", 1.0)])
def test_fixation_glint_is_nasal_of_the_pupil_centre(which_eye: str, nasal_x: float) -> None:
    """With the fixation target, light and camera on one line, the glint lies nasal of the pupil centre.

    Pande & Hillman (1993) measured 0.36 mm (SD 0.21 mm) in 50 eyes.
    """
    eye = Eye(which_eye=which_eye)
    glint, pupil, camera = coaxial_image(eye)

    def pixels(point: np.ndarray) -> np.ndarray:
        projection = camera.project(Position3D(float(point[0]), float(point[1]), float(point[2])))
        return np.array([projection.image_points[0, 0], projection.image_points[1, 0]])

    origin = np.asarray(eye.trans) @ np.array([0.0, 0.0, 0.0, 1.0])
    one_mm_nasal = pixels(origin + np.asarray(eye.trans) @ np.array([nasal_x, 0.0, 0.0, 0.0])) - pixels(origin)
    nasal_mm = (glint - pupil) @ one_mm_nasal / (one_mm_nasal @ one_mm_nasal)
    assert 0.36 - 0.21 < nasal_mm < 0.36 + 0.21
