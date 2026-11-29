"""Unit tests for find_reflection, the search for the glint of a light on a surface."""

import numpy as np
import pytest

from pyetsimul.optics.reflections import find_reflection
from pyetsimul.optics.surfaces import ConicSurface, SphereSurface, Surface
from pyetsimul.types import Point3D, Position3D

# A light and a camera in front of a cornea that faces -z, at distances of an eye tracker.
LIGHT = Position3D(200, 0, -500)
CAMERA = Position3D(0, 50, -600)
CORNEA_CENTER = np.array([0.0, 0.0, -10.0])
RADIUS = 7.98


def conic_about(center: np.ndarray, k: float, **toric: float) -> ConicSurface:
    """An ellipsoid of the radius of the cornea about a center. Its apex lies R / (1 + k) in front of the center."""
    return ConicSurface(center - np.array([0.0, 0.0, RADIUS / (1.0 + k)]), RADIUS, k, **toric)


SURFACES = {
    "sphere": SphereSurface(CORNEA_CENTER, RADIUS),
    "conic": conic_about(CORNEA_CENTER, -0.18),
    "toric": conic_about(CORNEA_CENTER, -0.18, axx=1.01, ayy=0.99, axy=0.004),
}


def as_array(position: Position3D | Point3D) -> np.ndarray:
    """The three coordinates of a position as an array."""
    return np.array([position.x, position.y, position.z], dtype=float)


def test_glint_on_a_sphere_equals_the_matlab_value() -> None:
    """The glint on a sphere equals the value that et_simul computes for the same light, camera and sphere."""
    light = Position3D(250, 0, 0)
    camera = Position3D(100, -100, 0)
    sphere = SphereSurface(np.array([50.0, 0.0, 1000.0]), 800.0)

    glint = find_reflection(light, camera, sphere)

    # MATLAB reference values
    expected = Point3D(147.2592734935877, -40.8954315633531, 206.9878958069135)
    glint.assert_close(expected, rtol=1e-14, atol=1e-15)


@pytest.mark.parametrize("surface", SURFACES.values(), ids=SURFACES.keys())
def test_glint_obeys_the_law_of_reflection(surface: Surface) -> None:
    """At the glint, the ray from the light and the ray to the camera make the same angle with the normal.

    The two rays and the normal also lie in one plane.
    """
    glint = find_reflection(LIGHT, CAMERA, surface)
    assert isinstance(glint, Point3D)
    point = as_array(glint)
    normal = surface.normal(point[None, :])[0]
    to_light = as_array(LIGHT) - point
    to_light /= np.linalg.norm(to_light)
    to_camera = as_array(CAMERA) - point
    to_camera /= np.linalg.norm(to_camera)

    assert normal @ to_light == pytest.approx(normal @ to_camera, abs=1e-9)
    assert normal @ np.cross(to_light, to_camera) == pytest.approx(0.0, abs=1e-9)
    # The glint is on the side of the surface that faces the light and the camera.
    assert normal @ to_light > 0


def test_conic_with_k_0_gives_the_glint_of_a_sphere() -> None:
    """A conic with a conic constant of 0 has the same glint as a sphere of the same radius."""
    on_sphere = find_reflection(LIGHT, CAMERA, SURFACES["sphere"])
    on_conic = find_reflection(LIGHT, CAMERA, conic_about(CORNEA_CENTER, 0.0))
    on_sphere.assert_close(on_conic, rtol=1e-12, atol=1e-14)


def test_prolate_and_oblate_conics_have_different_glints() -> None:
    """The glint moves when the conic constant changes sign."""
    prolate = find_reflection(LIGHT, CAMERA, conic_about(CORNEA_CENTER, -0.18))
    oblate = find_reflection(LIGHT, CAMERA, conic_about(CORNEA_CENTER, 0.18))
    assert not np.allclose(as_array(prolate), as_array(oblate), rtol=1e-10)


@pytest.mark.parametrize("surface", SURFACES.values(), ids=SURFACES.keys())
def test_light_at_the_camera_reflects_along_the_normal(surface: Surface) -> None:
    """For a light at the position of the camera, the surface faces the camera at the glint."""
    glint = find_reflection(CAMERA, CAMERA, surface)
    point = as_array(glint)
    to_camera = as_array(CAMERA) - point
    to_camera /= np.linalg.norm(to_camera)
    assert surface.normal(point[None, :])[0] @ to_camera == pytest.approx(1.0, abs=1e-12)


@pytest.mark.parametrize("surface", SURFACES.values(), ids=SURFACES.keys())
def test_no_glint_for_a_light_opposite_the_camera(surface: Surface) -> None:
    """A light and a camera on opposite sides of the center of the surface give no glint."""
    opposite = Position3D(*(2 * surface.center - as_array(CAMERA)))
    assert find_reflection(opposite, CAMERA, surface) is None
