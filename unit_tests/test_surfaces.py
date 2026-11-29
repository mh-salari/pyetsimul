"""Unit tests for the surface types: where rays meet a sphere and a conic, and which way the surfaces face."""

import numpy as np
import numpy.testing as npt
import pytest

from pyetsimul.optics.surfaces import ConicSurface, PlacedSurface, SphereSurface, Surface, unit_rows

CENTER = np.array([1.0, -2.0, 3.0])
RADIUS = 7.8
SPHERE = SphereSurface(CENTER, RADIUS)
CONIC = ConicSurface(CENTER, RADIUS, -0.25)
TORIC = ConicSurface(CENTER, RADIUS, -0.25, axx=1.01, ayy=0.99, axy=0.004)


def rotation_about(axis: str, angle_deg: float) -> np.ndarray:
    """Rotation matrix for a turn about the x, y or z axis."""
    c, s = np.cos(np.radians(angle_deg)), np.sin(np.radians(angle_deg))
    return {
        "x": np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]]),
        "y": np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]]),
        "z": np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]),
    }[axis]


# A turn about two axes and a shift, for a surface with its own position and direction.
ROTATION = rotation_about("x", 12.0) @ rotation_about("y", -7.0)
TRANSLATION = np.array([0.4, -0.3, 2.0])
PLACED_CONIC = PlacedSurface(CONIC, ROTATION, TRANSLATION)
PLACED_TORIC = PlacedSurface(TORIC, ROTATION, TRANSLATION)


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
    """A ray that points at the center of a sphere meets it one radius in front of the center."""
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
        ([0.0, 0.0, 0.0], [1.0, 0.0, 0.0], 2.0, [2.0, 0.0, 0.0]),  # from the center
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
    """A ray that starts at the center of a sphere meets it one radius along its direction."""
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


def test_sphere_normal_points_away_from_the_center() -> None:
    """The normal of a sphere at a point is the direction from the center to that point."""
    d = directions()
    points, _ = SPHERE.point_along(d)
    npt.assert_allclose(np.linalg.norm(points - CENTER, axis=1), RADIUS, atol=1e-12)
    npt.assert_allclose(SPHERE.normal(points), d, atol=1e-12)


# ---------------------------------------------------------------------------
# Conic
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("surface", [CONIC, TORIC], ids=["conic", "toric"])
def test_points_of_a_conic_satisfy_its_equation(surface: ConicSurface) -> None:
    """The points that rays meet, and the points in a direction from the center, lie on the conic."""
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
    """The point of a conic in a direction from its center lies on that side of the center."""
    d = directions()
    points, _ = TORIC.point_along(d)
    npt.assert_allclose(unit_rows(points - TORIC.center), d, atol=1e-12)


def test_apex_of_a_conic() -> None:
    """The apex lies R / (1 + k) in front of the center, and the surface faces straight forward there."""
    apex, found = CONIC.point_along(np.array([[0.0, 0.0, -1.0]]))
    assert found[0]
    npt.assert_allclose(apex[0], CENTER - np.array([0.0, 0.0, RADIUS / (1.0 - 0.25)]), atol=1e-12)
    npt.assert_allclose(CONIC.normal(apex)[0], [0.0, 0.0, -1.0], atol=1e-12)


@pytest.mark.parametrize("surface", [CONIC, TORIC], ids=["conic", "toric"])
def test_conic_normal_is_perpendicular_to_the_surface(surface: ConicSurface) -> None:
    """The normal has length 1, points away from the center, and is perpendicular to steps along the surface."""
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


@pytest.mark.parametrize(
    "surface",
    [SPHERE, CONIC, TORIC, PLACED_CONIC, PLACED_TORIC],
    ids=["sphere", "conic", "toric", "placed conic", "placed toric"],
)
def test_methods_for_one_ray_equal_the_methods_for_many(surface: Surface) -> None:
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


# ---------------------------------------------------------------------------
# A surface with its own position and direction
# ---------------------------------------------------------------------------


def test_placed_sphere_is_a_sphere_at_the_moved_center() -> None:
    """A sphere looks the same from every side, so a placed sphere is the sphere at the moved center."""
    placed = PlacedSurface(SPHERE, ROTATION, TRANSLATION)
    moved = SphereSurface(ROTATION @ CENTER + TRANSLATION, RADIUS)
    npt.assert_allclose(placed.center, moved.center, rtol=0, atol=1e-13)

    d = directions(30, seed=1)
    origins = moved.center - 40.0 * d + np.random.default_rng(2).normal(scale=2.0, size=d.shape)
    points, meets = placed.intersect(origins, d)
    expected, expected_meets = moved.intersect(origins, d)
    assert meets.any()
    npt.assert_array_equal(meets, expected_meets)
    npt.assert_allclose(points[meets], expected[meets], rtol=0, atol=1e-11)
    npt.assert_allclose(placed.normal(points[meets]), moved.normal(expected[meets]), rtol=0, atol=1e-12)
    npt.assert_allclose(placed.point_along(d)[0], moved.point_along(d)[0], rtol=0, atol=1e-12)


@pytest.mark.parametrize("surface", [CONIC, TORIC], ids=["conic", "toric"])
def test_surface_placed_without_turn_or_shift_is_the_surface_itself(surface: ConicSurface) -> None:
    """With the identity as rotation and no translation, the placed surface gives what the surface gives."""
    placed = PlacedSurface(surface, np.eye(3), np.zeros(3))
    d = directions(30, seed=3)
    origins = CENTER - 40.0 * d
    points, meets = placed.intersect(origins, d)
    expected, expected_meets = surface.intersect(origins, d)
    npt.assert_array_equal(meets, expected_meets)
    npt.assert_array_equal(points[meets], expected[meets])
    npt.assert_array_equal(placed.normal(points[meets]), surface.normal(expected[meets]))


@pytest.mark.parametrize("placed", [PLACED_CONIC, PLACED_TORIC], ids=["conic", "toric"])
def test_placed_surface_meets_a_ray_on_the_ray_and_on_the_turned_surface(placed: PlacedSurface) -> None:
    """The crossing lies on the ray, in front of its origin, and taken back to the own frame it is on the surface."""
    d = directions(40, seed=4)
    origins = placed.center - 40.0 * d + np.random.default_rng(5).normal(scale=1.5, size=d.shape)
    points, meets = placed.intersect(origins, d)
    assert meets.sum() > 20
    along = np.einsum("ij,ij->i", points[meets] - origins[meets], d[meets])
    assert (along > 0.0).all()
    npt.assert_allclose(points[meets], origins[meets] + along[:, None] * d[meets], rtol=0, atol=1e-10)
    in_own_frame = (points[meets] - TRANSLATION) @ ROTATION
    npt.assert_allclose(conic_equation(placed.surface, in_own_frame), 0.0, atol=1e-9)


def test_conic_turned_half_round_has_its_apex_on_the_other_side() -> None:
    """A conic has its apex on the -z side of its center. Turned 180 degrees about x, the apex is on the +z side."""
    apex_distance = RADIUS / (1.0 - 0.25)
    turned = PlacedSurface(ConicSurface(np.zeros(3), RADIUS, -0.25), rotation_about("x", 180.0), np.zeros(3))
    points, meets = turned.intersect(np.array([[0.0, 0.0, 50.0]]), np.array([[0.0, 0.0, -1.0]]))
    assert meets[0]
    npt.assert_allclose(points[0], [0.0, 0.0, apex_distance], rtol=0, atol=1e-12)
    npt.assert_allclose(turned.normal(points)[0], [0.0, 0.0, 1.0], rtol=0, atol=1e-12)


def test_placed_surface_needs_a_rotation_matrix() -> None:
    """A matrix that stretches or mirrors is not a rotation."""
    with pytest.raises(ValueError, match="rotation"):
        PlacedSurface(CONIC, 2.0 * np.eye(3), np.zeros(3))
    with pytest.raises(ValueError, match="rotation"):
        PlacedSurface(CONIC, np.diag([1.0, 1.0, -1.0]), np.zeros(3))
