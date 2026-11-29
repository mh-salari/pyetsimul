"""Unit tests for trace_path: rays that are refracted and reflected at the surfaces of a path."""

import numpy as np
import numpy.testing as npt
import pytest

from pyetsimul.optics.refraction_batch import Reflection, Refraction, trace_path
from pyetsimul.optics.surfaces import ConicSurface, PlacedSurface, SphereSurface, Surface

N_AIR, N_GLASS = 1.0, 1.5


def trace_one(
    origin: list[float], direction: list[float], path: list[Refraction | Reflection], n_start: float = N_AIR
) -> tuple[np.ndarray, np.ndarray, bool]:
    """Follow a single ray through a path. Returns its last point, its last direction and whether it passed."""
    points, directions, valid = trace_path(
        np.array([origin], dtype=float), np.array([direction], dtype=float), path, n_start
    )
    return points[0], directions[0], bool(valid[0])


# ---------------------------------------------------------------------------
# Refraction
# ---------------------------------------------------------------------------


def test_refraction_along_the_normal_equals_the_matlab_value() -> None:
    """A ray that meets a sphere along its normal goes straight on, as et_simul computes."""
    sphere = SphereSurface(np.array([0.0, 0.0, 5.0]), 2.0)
    point, direction, passed = trace_one([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], [Refraction(sphere, N_GLASS)])

    # MATLAB reference values
    assert passed
    npt.assert_allclose(point, [0.0, 0.0, 3.0], rtol=1e-12, atol=1e-14)
    npt.assert_allclose(direction, [0.0, 0.0, 1.0], rtol=1e-12, atol=1e-14)


def test_oblique_refraction_equals_the_matlab_value() -> None:
    """A ray that meets a sphere at 45 degrees is refracted as et_simul computes."""
    sphere = SphereSurface(np.array([0.0, 0.0, 5.0]), 2.0)
    diagonal = [1.0 / np.sqrt(2), 0.0, 1.0 / np.sqrt(2)]
    point, direction, passed = trace_one([-3.0, 0.0, 0.0], diagonal, [Refraction(sphere, N_GLASS)])

    # MATLAB reference values
    assert passed
    npt.assert_allclose(point, [-1.332268e-15, 0.0, 3.0], rtol=1e-12, atol=1e-14)
    npt.assert_allclose(direction, [0.4714045207910319, 0.0, 0.8819171036881968], rtol=1e-12, atol=1e-14)


def test_refraction_follows_the_law_of_snell() -> None:
    """The sines of the angles on the two sides of the surface are in the ratio of the refractive indices."""
    sphere = SphereSurface(np.array([0.0, 0.0, 5.0]), 2.0)
    incoming = np.array([0.2, -0.1, 1.0])
    incoming /= np.linalg.norm(incoming)
    point, outgoing, passed = trace_one([0.3, 0.2, 0.0], incoming.tolist(), [Refraction(sphere, N_GLASS)])
    assert passed
    normal = sphere.normal(point[None, :])[0]
    sin_in = np.linalg.norm(np.cross(normal, incoming))
    sin_out = np.linalg.norm(np.cross(normal, outgoing))
    assert N_AIR * sin_in == pytest.approx(N_GLASS * sin_out, abs=1e-12)
    assert np.linalg.norm(outgoing) == pytest.approx(1.0, abs=1e-12)


def test_ray_that_cannot_leave_the_denser_medium_does_not_pass() -> None:
    """A ray inside glass that meets the surface at a flat angle is not refracted into the air."""
    sphere = SphereSurface(np.zeros(3), 2.0)
    _point, _direction, passed = trace_one([1.9, 0.0, 0.0], [0.0, 1.0, 0.0], [Refraction(sphere, N_AIR)], N_GLASS)
    assert not passed


# ---------------------------------------------------------------------------
# Reflection
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("x", [0.0, 1.0])
def test_reflection_along_the_normal_equals_the_matlab_value(x: float) -> None:
    """A ray that meets a sphere along its normal returns the way it came, as et_simul computes."""
    sphere = SphereSurface(np.array([x, 0.0, 0.0]), 2.0)
    point, direction, passed = trace_one([x, 0.0, -5.0], [0.0, 0.0, 1.0], [Reflection(sphere)])

    # MATLAB reference values
    assert passed
    npt.assert_allclose(point, [x, 0.0, -2.0], rtol=1e-14, atol=1e-15)
    npt.assert_allclose(direction, [0.0, 0.0, -1.0], rtol=1e-14, atol=1e-15)


def test_ray_from_the_center_of_a_sphere_is_reflected_straight_back() -> None:
    """A ray from the center of a sphere meets it one radius along its direction and returns to the center."""
    sphere = SphereSurface(np.zeros(3), 1.5)
    point, direction, passed = trace_one([0.0, 0.0, 0.0], [1.0, 1.0, 1.0], [Reflection(sphere)])
    assert passed
    npt.assert_allclose(point, np.full(3, 1.5 / np.sqrt(3)), rtol=1e-14, atol=1e-15)
    # MATLAB reference value of the direction
    npt.assert_allclose(direction, np.full(3, -0.5773502691896256), rtol=1e-14, atol=1e-15)


def test_reflection_follows_the_law_of_reflection() -> None:
    """The ray makes the same angle with the normal before and after, and both lie in one plane with it."""
    sphere = SphereSurface(np.zeros(3), 2.0)
    incoming = np.array([0.1, -0.05, 1.0])
    incoming /= np.linalg.norm(incoming)
    point, outgoing, passed = trace_one([0.4, -0.2, -6.0], incoming.tolist(), [Reflection(sphere)])
    assert passed
    normal = sphere.normal(point[None, :])[0]
    assert normal @ outgoing == pytest.approx(-(normal @ incoming), abs=1e-12)
    assert normal @ np.cross(incoming, outgoing) == pytest.approx(0.0, abs=1e-12)
    assert np.linalg.norm(outgoing) == pytest.approx(1.0, abs=1e-12)


# ---------------------------------------------------------------------------
# Any surface, and more than one step
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("step", [Refraction, Reflection])
def test_ray_that_misses_the_surface_does_not_pass(step: type[Refraction | Reflection]) -> None:
    """A ray that does not meet the surface of a step does not pass the path."""
    sphere = SphereSurface(np.array([0.0, 0.0, 5.0]), 1.0)
    path = [Refraction(sphere, N_GLASS)] if step is Refraction else [Reflection(sphere)]
    _point, _direction, passed = trace_one([0.0, 0.0, 0.0], [1.0, 0.0, 0.0], path)
    assert not passed


@pytest.mark.parametrize("step", [Refraction, Reflection])
def test_conic_with_k_0_refracts_and_reflects_as_a_sphere(step: type[Refraction | Reflection]) -> None:
    """A step on a conic with a conic constant of 0 gives the same ray as the step on a sphere."""

    def path_on(surface: Surface) -> list[Refraction | Reflection]:
        return [Refraction(surface, N_GLASS)] if step is Refraction else [Reflection(surface)]

    origin, direction = [-1.0, 0.5, -2.0], [0.2, -0.1, 1.0]
    on_sphere = trace_one(origin, direction, path_on(SphereSurface(np.zeros(3), 1.0)))
    on_conic = trace_one(origin, direction, path_on(ConicSurface(np.array([0.0, 0.0, -1.0]), 1.0, 0.0)))
    assert on_sphere[2]
    assert on_conic[2]
    npt.assert_allclose(on_conic[0], on_sphere[0], rtol=1e-12, atol=1e-14)
    npt.assert_allclose(on_conic[1], on_sphere[1], rtol=1e-12, atol=1e-14)


def test_ray_through_a_ball_and_back_off_a_mirror() -> None:
    """A ray along the axis goes through a glass ball, is reflected by a second sphere and comes back through it."""
    ball = SphereSurface(np.zeros(3), 2.0)
    mirror = SphereSurface(np.array([0.0, 0.0, 10.0]), 3.0)
    path = [Refraction(ball, N_GLASS), Refraction(ball, N_AIR), Reflection(mirror), Refraction(ball, N_GLASS)]
    point, direction, passed = trace_one([0.0, 0.0, -9.0], [0.0, 0.0, 1.0], path)
    assert passed
    npt.assert_allclose(point, [0.0, 0.0, 2.0], atol=1e-12)
    npt.assert_allclose(direction, [0.0, 0.0, -1.0], atol=1e-12)


@pytest.mark.parametrize("step", [Refraction, Reflection], ids=["refraction", "reflection"])
def test_path_through_a_turned_surface_equals_turning_the_rays_by_hand(step: type[Refraction | Reflection]) -> None:
    """Rays followed through a turned and shifted conic are the rays followed in its own frame, turned back."""
    conic = ConicSurface(np.array([0.0, 0.0, 7.8 - 7.8 / 0.75]), 7.8, -0.25)
    angle = np.radians(9.0)
    rotation = np.array([[np.cos(angle), 0.0, np.sin(angle)], [0.0, 1.0, 0.0], [-np.sin(angle), 0.0, np.cos(angle)]])
    translation = np.array([0.3, -0.2, 1.5])
    placed = PlacedSurface(conic, rotation, translation)

    rng = np.random.default_rng(0)
    origins = np.column_stack([rng.uniform(-2, 2, 25), rng.uniform(-2, 2, 25), np.full(25, -30.0)])
    directions = np.column_stack([rng.uniform(-0.05, 0.05, 25), rng.uniform(-0.05, 0.05, 25), np.ones(25)])

    def path(surface: Surface) -> list[Refraction | Reflection]:
        return [Refraction(surface, 1.376)] if step is Refraction else [Reflection(surface)]

    points, out, valid = trace_path(origins, directions, path(placed), 1.0)
    own_points, own_out, own_valid = trace_path(
        (origins - translation) @ rotation, directions @ rotation, path(conic), 1.0
    )
    assert valid.all()
    npt.assert_array_equal(valid, own_valid)
    npt.assert_allclose(points, own_points @ rotation.T + translation, rtol=0, atol=1e-11)
    npt.assert_allclose(out, own_out @ rotation.T, rtol=0, atol=1e-12)
