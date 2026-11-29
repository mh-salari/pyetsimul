"""Unit tests for the surface types: where rays meet a sphere and a conic, and which way the surfaces face."""

import numpy as np
import numpy.testing as npt
import pytest

from pyetsimul.optics.surfaces import ConicSurface, SphereSurface, unit_rows

CENTER = np.array([1.0, -2.0, 3.0])
RADIUS = 7.8
SPHERE = SphereSurface(CENTER, RADIUS)
CONIC = ConicSurface(CENTER, RADIUS, -0.25)
TORIC = ConicSurface(CENTER, RADIUS, -0.25, axx=1.01, ayy=0.99, axy=0.004)


def directions(n: int = 50, seed: int = 0) -> np.ndarray:
    """Random directions of length 1."""
    return unit_rows(np.random.default_rng(seed).normal(size=(n, 3)))


def conic_equation(surface: ConicSurface, points: np.ndarray) -> np.ndarray:
    """The left side of the equation of a conic surface, which is 0 for a point on the surface."""
    k = surface.conic_constant
    x, y = points[:, 0] - surface.center[0], points[:, 1] - surface.center[1]
    z = points[:, 2] - (surface.center[2] - surface.radius / (1.0 + k))
    return (
        surface.axx * x * x + surface.ayy * y * y + 2 * surface.axy * x * y + (1 + k) * z * z - 2 * surface.radius * z
    )


# ---------------------------------------------------------------------------
# Sphere
# ---------------------------------------------------------------------------


def test_ray_from_outside_meets_the_near_side_of_a_sphere() -> None:
    """A ray that points at the centre of a sphere meets it one radius in front of the centre."""
    origin = CENTER + np.array([0.0, 0.0, -50.0])
    points, meets = SPHERE.intersect(origin[None, :], np.array([[0.0, 0.0, 1.0]]))
    assert meets[0]
    npt.assert_allclose(points[0], CENTER + np.array([0.0, 0.0, -RADIUS]), atol=1e-12)


@pytest.mark.parametrize(
    ("origin", "direction", "radius", "expected"),
    [
        ([0.0, 0.0, -2.0], [0.0, 0.0, 1.0], 1.0, [0.0, 0.0, -1.0]),  # the near side, from outside
        ([0.0, 0.0, -0.5], [0.0, 0.0, 1.0], 1.0, [0.0, 0.0, 1.0]),  # the far side, from inside
        ([0.0, 1.0, -2.0], [0.0, 0.0, 1.0], 1.0, [0.0, 1.0, 0.0]),  # a ray that only touches the sphere
        ([0.0, 0.0, 0.0], [1.0, 0.0, 0.0], 2.0, [2.0, 0.0, 0.0]),  # from the centre
        ([0.0, 0.0, -3.0], [0.0, 0.0, 2.0], 1.0, [0.0, 0.0, -1.0]),  # a direction of length 2
    ],
)
def test_crossings_of_a_sphere_equal_the_matlab_values(
    origin: list[float], direction: list[float], radius: float, expected: list[float]
) -> None:
    """A ray meets a sphere at the origin where et_simul computes the crossing."""
    points, meets = SphereSurface(np.zeros(3), radius).intersect(np.array([origin]), np.array([direction]))
    assert meets[0]
    # MATLAB reference values
    npt.assert_allclose(points[0], expected, rtol=1e-14, atol=1e-15)


def test_ray_from_inside_meets_the_sphere_in_front_of_it() -> None:
    """A ray that starts at the centre of a sphere meets it one radius along its direction."""
    d = directions()
    points, meets = SPHERE.intersect(np.broadcast_to(CENTER, d.shape), d)
    assert meets.all()
    npt.assert_allclose(points, CENTER + RADIUS * d, atol=1e-12)


def test_ray_beside_or_past_a_sphere_does_not_meet_it() -> None:
    """A ray that passes beside the sphere, and a ray that points away from it, do not meet it."""
    origins = CENTER + np.array([[RADIUS + 1.0, 0.0, -50.0], [0.0, 0.0, 50.0]])
    _points, meets = SPHERE.intersect(origins, np.array([[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]]))
    assert not meets.any()


def test_direction_of_a_ray_need_not_have_length_1() -> None:
    """A direction of any length gives the same point."""
    origin = CENTER + np.array([1.0, 2.0, -50.0])
    short, _ = SPHERE.intersect(origin[None, :], np.array([[0.0, 0.1, 1.0]]))
    long, _ = SPHERE.intersect(origin[None, :], np.array([[0.0, 30.0, 300.0]]))
    npt.assert_allclose(short, long, atol=1e-12)


def test_sphere_normal_points_away_from_the_centre() -> None:
    """The normal of a sphere at a point is the direction from the centre to that point."""
    d = directions()
    points, _ = SPHERE.point_along(d)
    npt.assert_allclose(np.linalg.norm(points - CENTER, axis=1), RADIUS, atol=1e-12)
    npt.assert_allclose(SPHERE.normal(points), d, atol=1e-12)


# ---------------------------------------------------------------------------
# Conic
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("surface", [CONIC, TORIC], ids=["conic", "toric"])
def test_points_of_a_conic_satisfy_its_equation(surface: ConicSurface) -> None:
    """The points that rays meet, and the points in a direction from the centre, lie on the conic."""
    d = directions()
    along, found = surface.point_along(d)
    assert found.all()
    npt.assert_allclose(conic_equation(surface, along), 0.0, atol=1e-10)

    origins = surface.center + np.array([0.5, -0.3, -50.0])
    met, meets = surface.intersect(
        np.broadcast_to(origins, (5, 3)), unit_rows(np.linspace([-0.05, 0, 1], [0.05, 0, 1], 5))
    )
    assert meets.all()
    npt.assert_allclose(conic_equation(surface, met), 0.0, atol=1e-10)


def test_point_along_lies_in_the_given_direction() -> None:
    """The point of a conic in a direction from its centre lies on that side of the centre."""
    d = directions()
    points, _ = TORIC.point_along(d)
    npt.assert_allclose(unit_rows(points - TORIC.center), d, atol=1e-12)


def test_apex_of_a_conic() -> None:
    """The apex lies R / (1 + k) in front of the centre, and the surface faces straight forward there."""
    apex, found = CONIC.point_along(np.array([[0.0, 0.0, -1.0]]))
    assert found[0]
    npt.assert_allclose(apex[0], CENTER - np.array([0.0, 0.0, RADIUS / (1.0 - 0.25)]), atol=1e-12)
    npt.assert_allclose(CONIC.normal(apex)[0], [0.0, 0.0, -1.0], atol=1e-12)


@pytest.mark.parametrize("surface", [CONIC, TORIC], ids=["conic", "toric"])
def test_conic_normal_is_perpendicular_to_the_surface(surface: ConicSurface) -> None:
    """The normal has length 1, points away from the centre, and is perpendicular to steps along the surface."""
    d = directions()
    points, _ = surface.point_along(d)
    normals = surface.normal(points)
    npt.assert_allclose(np.linalg.norm(normals, axis=1), 1.0, atol=1e-12)
    assert (np.einsum("ij,ij->i", normals, points - surface.center) > 0).all()

    nearby, _ = surface.point_along(d + 1e-6 * directions(seed=1))
    along_surface = unit_rows(nearby - points)
    npt.assert_allclose(np.einsum("ij,ij->i", normals, along_surface), 0.0, atol=1e-5)


def test_conic_with_k_0_is_a_sphere() -> None:
    """A conic with a conic constant of 0 gives the same points and normals as a sphere of the same radius."""
    round_conic = ConicSurface(CENTER, RADIUS, 0.0)
    d = directions()
    points, _ = SPHERE.point_along(d)
    npt.assert_allclose(round_conic.point_along(d)[0], points, atol=1e-12)
    npt.assert_allclose(round_conic.normal(points), SPHERE.normal(points), atol=1e-12)

    origins = np.broadcast_to(CENTER + np.array([0.0, 0.0, -50.0]), d.shape)
    toward = unit_rows(points - origins)
    conic_points, conic_meets = round_conic.intersect(origins, toward)
    sphere_points, sphere_meets = SPHERE.intersect(origins, toward)
    npt.assert_array_equal(conic_meets, sphere_meets)
    npt.assert_allclose(conic_points[sphere_meets], sphere_points[sphere_meets], atol=1e-9)


def test_ray_beside_a_conic_does_not_meet_it() -> None:
    """A ray that passes beside the conic does not meet it."""
    origin = CENTER + np.array([3 * RADIUS, 0.0, -50.0])
    _points, meets = CONIC.intersect(origin[None, :], np.array([[0.0, 0.0, 1.0]]))
    assert not meets[0]


# ---------------------------------------------------------------------------
# One ray in plain numbers
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("surface", [SPHERE, CONIC, TORIC], ids=["sphere", "conic", "toric"])
def test_methods_for_one_ray_equal_the_methods_for_many(surface: SphereSurface | ConicSurface) -> None:
    """The point and the normal for a single direction equal the row that the array methods give for it."""
    d = directions(20)
    points, found = surface.point_along(d)
    normals = surface.normal(points)
    assert found.all()
    for direction, point, normal in zip(d, points, normals, strict=True):
        one_point = surface.point_along_one(tuple(direction.tolist()))
        npt.assert_allclose(one_point, point, rtol=0, atol=1e-13)
        npt.assert_allclose(surface.normal_one(one_point), normal, rtol=0, atol=1e-13)


@pytest.mark.parametrize("surface", [SPHERE, CONIC], ids=["sphere", "conic"])
def test_direction_of_length_0_has_no_point(surface: SphereSurface | ConicSurface) -> None:
    """A direction of length 0 names no point of the surface."""
    assert surface.point_along_one((0.0, 0.0, 0.0)) is None
