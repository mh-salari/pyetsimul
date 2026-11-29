"""Unit tests for the tear film of a cornea: its glint is the reflection off the tear surface."""

import numpy as np
import pytest

from pyetsimul.core import Camera, Eye
from pyetsimul.core.cornea import ConicCornea, Cornea, SphericalCornea, ToricCornea
from pyetsimul.core.eye_model import EyeModel
from pyetsimul.optics.pupil_imaging import get_pupil_image
from pyetsimul.types import Position3D

LIGHT = Position3D(100.0, 20.0, -300.0)
CAMERA = Position3D(-10.0, 0.0, -300.0)
CORNEAS = [SphericalCornea, ConicCornea, ToricCornea]


@pytest.mark.parametrize("cornea_class", CORNEAS)
def test_glint_reflects_off_the_tear_surface(cornea_class: type[Cornea]) -> None:
    """With a tear film the glint is where a bare cornea 5 um further forward would reflect the light."""
    with_film = cornea_class(use_tear_film=True)
    with_film.center = Position3D(0.0, 0.0, 7.0)
    moved_forward = cornea_class()
    moved_forward.center = Position3D(0.0, 0.0, 7.0 - with_film.tear_film_thickness)

    glint = with_film.find_reflection(LIGHT, CAMERA, np.eye(4))
    expected = moved_forward.find_reflection(LIGHT, CAMERA, np.eye(4))
    assert (glint.x, glint.y, glint.z) == pytest.approx((expected.x, expected.y, expected.z), abs=1e-12)


@pytest.mark.parametrize("cornea_class", CORNEAS)
def test_glint_without_a_tear_film_is_on_the_anterior_surface(cornea_class: type[Cornea]) -> None:
    """Without a tear film the glint is the reflection off the anterior surface itself."""
    cornea = cornea_class()
    cornea.center = Position3D(0.0, 0.0, 7.0)
    with_film = cornea_class(use_tear_film=True)
    with_film.center = Position3D(0.0, 0.0, 7.0)
    bare = cornea.find_reflection(LIGHT, CAMERA, np.eye(4))
    film = with_film.find_reflection(LIGHT, CAMERA, np.eye(4))
    assert film.z < bare.z  # the tear surface lies in front of the cornea, toward the light and the camera


@pytest.mark.parametrize("cornea_class", CORNEAS)
def test_pupil_is_seen_through_the_tear_film(cornea_class: type[Cornea]) -> None:
    """The pupil outline of an eye with a tear film is complete and lies within a pixel of the one without."""

    def outline(cornea: Cornea) -> np.ndarray:
        eye = Eye(model=EyeModel(cornea=cornea))
        eye.position = Position3D(0, 600, 0)
        eye.set_rest_orientation_at_target(Position3D(0, 0, 0), up=Position3D(0, 0, 1))
        camera = Camera()
        camera.point_at(eye.position)
        return np.array([[p.x, p.y] for p in get_pupil_image(eye, camera).boundary_points])

    bare, film = outline(cornea_class()), outline(cornea_class(use_tear_film=True))
    assert film.shape == bare.shape
    difference = np.abs(film - bare).max()
    assert 0.0 < difference < 1.0


@pytest.mark.parametrize("cornea_class", CORNEAS)
def test_tear_film_needs_the_posterior_surface(cornea_class: type[Cornea]) -> None:
    """A tear film on a cornea without its posterior surface raises an error."""
    with pytest.raises(ValueError, match="posterior surface"):
        cornea_class(use_tear_film=True, use_posterior_surface=False)
