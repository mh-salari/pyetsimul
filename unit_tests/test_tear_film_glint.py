"""Unit tests for the glint of a cornea with a tear film: it is the reflection off the tear surface."""

import numpy as np
import pytest

from pyetsimul.core.cornea import ConicCornea
from pyetsimul.types import Position3D

LIGHT = Position3D(100.0, 20.0, -300.0)
CAMERA = Position3D(-10.0, 0.0, -300.0)


def test_glint_reflects_off_the_tear_surface() -> None:
    """With a tear film the glint is where a bare cornea 5 um further forward would reflect the light."""
    with_film = ConicCornea(use_tear_film=True)
    with_film.center = Position3D(0.0, 0.0, 7.0)
    moved_forward = ConicCornea()
    moved_forward.center = Position3D(0.0, 0.0, 7.0 - with_film.tear_film_thickness)

    glint = with_film.find_reflection(LIGHT, CAMERA, np.eye(4))
    expected = moved_forward.find_reflection(LIGHT, CAMERA, np.eye(4))
    assert (glint.x, glint.y, glint.z) == pytest.approx((expected.x, expected.y, expected.z), abs=1e-12)


def test_glint_without_a_tear_film_is_on_the_anterior_surface() -> None:
    """Without a tear film the glint is the reflection off the anterior surface itself."""
    cornea = ConicCornea()
    cornea.center = Position3D(0.0, 0.0, 7.0)
    with_film = ConicCornea(use_tear_film=True)
    with_film.center = Position3D(0.0, 0.0, 7.0)
    bare = cornea.find_reflection(LIGHT, CAMERA, np.eye(4))
    film = with_film.find_reflection(LIGHT, CAMERA, np.eye(4))
    assert film.z < bare.z  # the tear surface lies in front of the cornea, toward the light and the camera
