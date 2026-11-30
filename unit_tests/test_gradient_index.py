"""Unit tests for a refractive index that changes from point to point, and for a ray that curves in it."""

import numpy as np
import numpy.testing as npt
import pytest

from pyetsimul.optics.gradient_index import PlacedIndex, PolynomialIndex, PowerLawIndex
from pyetsimul.optics.refraction_batch import GRADIENT_METHODS, Refraction, follow_rays_in_gradient, trace_path
from pyetsimul.optics.surfaces import ConicSurface, PlaneSurface

ORIGIN = np.array([0.5, -0.3, 2.0])
INDEX = PolynomialIndex(ORIGIN, (1.37, 0.04, -0.01, 0.001, -0.0002), (-0.002, 0.00002))


def points_in_a_lens(count: int = 40, seed: int = 0) -> np.ndarray:
    """Points up to 3 mm from the axis and up to 3.5 mm behind the origin of the index."""
    rng = np.random.default_rng(seed)
    return ORIGIN + np.column_stack([rng.uniform(-3, 3, count), rng.uniform(-3, 3, count), rng.uniform(0, 3.5, count)])


# ---------------------------------------------------------------------------
# The polynomial index
# ---------------------------------------------------------------------------


def test_index_on_the_axis_is_the_axial_polynomial() -> None:
    """On the axis the index is the polynomial of the depth behind the origin."""
    depths = np.array([0.0, 1.0, 2.5])
    on_axis = ORIGIN + np.column_stack([np.zeros(3), np.zeros(3), depths])
    expected = 1.37 + 0.04 * depths - 0.01 * depths**2 + 0.001 * depths**3 - 0.0002 * depths**4
    npt.assert_allclose(INDEX.index(on_axis), expected, rtol=0, atol=1e-14)


def test_index_changes_with_the_distance_from_the_axis() -> None:
    """Beside the axis the radial terms b1 r^2 + b2 r^4 are added."""
    beside = ORIGIN + np.array([[2.0, 0.0, 1.0], [0.0, -2.0, 1.0]])
    on_axis = ORIGIN + np.array([[0.0, 0.0, 1.0]])
    radial_terms = -0.002 * 4.0 + 0.00002 * 16.0
    npt.assert_allclose(INDEX.index(beside), INDEX.index(on_axis)[0] + radial_terms, rtol=0, atol=1e-14)


def test_gradient_is_the_slope_of_the_index() -> None:
    """The gradient equals the change of the index over a small step along each axis."""
    points = points_in_a_lens()
    step = 1e-6
    numeric = np.column_stack([
        (INDEX.index(points + step * axis) - INDEX.index(points - step * axis)) / (2.0 * step) for axis in np.eye(3)
    ])
    npt.assert_allclose(INDEX.gradient(points), numeric, rtol=0, atol=1e-8)


def test_shifted_index_is_the_index_moved_by_the_offset() -> None:
    """A point moved by the offset has, in the shifted index, the value and the gradient of the first point."""
    offset = np.array([1.0, 2.0, -3.0])
    points = points_in_a_lens()
    shifted = INDEX.shifted(offset)
    npt.assert_allclose(shifted.index(points + offset), INDEX.index(points), rtol=0, atol=1e-14)
    npt.assert_allclose(shifted.gradient(points + offset), INDEX.gradient(points), rtol=0, atol=1e-14)


def test_placed_index_turns_with_its_frame() -> None:
    """A point taken into the frame of the rays has the value of the first point, and the gradient turns with it."""
    angle = np.radians(15.0)
    rotation = np.array([[np.cos(angle), 0.0, np.sin(angle)], [0.0, 1.0, 0.0], [-np.sin(angle), 0.0, np.cos(angle)]])
    translation = np.array([0.2, -0.1, 4.0])
    placed = PlacedIndex(INDEX, rotation, translation)
    points = points_in_a_lens()
    in_ray_frame = points @ rotation.T + translation
    npt.assert_allclose(placed.index(in_ray_frame), INDEX.index(points), rtol=0, atol=1e-13)
    npt.assert_allclose(placed.gradient(in_ray_frame), INDEX.gradient(points) @ rotation.T, rtol=0, atol=1e-13)


def test_polynomial_index_needs_five_axial_and_two_radial_coefficients() -> None:
    """Another number of coefficients describes no index of this form."""
    with pytest.raises(ValueError, match="axial"):
        PolynomialIndex(ORIGIN, (1.37, 0.0), (0.0, 0.0))
    with pytest.raises(ValueError, match="radial"):
        PolynomialIndex(ORIGIN, (1.37, 0.0, 0.0, 0.0, 0.0), (0.0,))


def test_placed_index_needs_a_rotation_matrix() -> None:
    """A matrix that stretches is not a rotation."""
    with pytest.raises(ValueError, match="rotation"):
        PlacedIndex(INDEX, 2.0 * np.eye(3), np.zeros(3))


# ---------------------------------------------------------------------------
# The power-law index
# ---------------------------------------------------------------------------

# The two parts of a lens that is 3.6 mm thick, with the center index 2.2 mm behind the front vertex at ORIGIN. The
# surfaces of equal index are hyperboloids in the front part and ellipsoids in the back part.
THICKNESS, FRONT_PART = 3.6, 2.2
CENTER_INDEX, SURFACE_INDEX, EXPONENT = 1.43, 1.3726, 2.9
FRONT_RADIUS, FRONT_K = 11.0, -3.1
BACK_RADIUS, BACK_K = -5.5, -0.6
BACK_VERTEX = ORIGIN + np.array([0.0, 0.0, THICKNESS])
FRONT_POWER_LAW = PowerLawIndex(ORIGIN, FRONT_RADIUS, FRONT_K, FRONT_PART, CENTER_INDEX, SURFACE_INDEX, EXPONENT)
BACK_POWER_LAW = PowerLawIndex(
    BACK_VERTEX, BACK_RADIUS, BACK_K, FRONT_PART - THICKNESS, CENTER_INDEX, SURFACE_INDEX, EXPONENT
)


def points_in_a_part(part: str, count: int = 40, seed: int = 2) -> np.ndarray:
    """Points up to 1.5 mm from the axis, between 0.3 mm behind a vertex and the point of the center index."""
    rng = np.random.default_rng(seed)
    depth = rng.uniform(0.3, FRONT_PART, count) if part == "front" else rng.uniform(FRONT_PART, THICKNESS - 0.3, count)
    return ORIGIN + np.column_stack([rng.uniform(-1.5, 1.5, count), rng.uniform(-1.0, 1.0, count), depth])


def test_power_law_index_is_the_index_of_navarro_2007() -> None:
    """The index equals Eq. 9 of Navarro et al. (2007a), which is written with the semiaxes a and b.

    In the paper z is the depth behind the front vertex and w the distance from the axis. A conic with the apex
    radius R and the conic constant Q has the semiaxes ``a = |R / (1 + Q)|`` and ``b^2 = R^2 / |1 + Q|``, and e is
    +1 for an ellipse and -1 for a hyperbola.
    """
    delta_n = SURFACE_INDEX - CENTER_INDEX
    back_part = THICKNESS - FRONT_PART

    a, b_squared, e = abs(FRONT_RADIUS / (1.0 + FRONT_K)), FRONT_RADIUS**2 / abs(1.0 + FRONT_K), np.sign(1.0 + FRONT_K)
    shift = e * a
    f = (FRONT_PART**2 - 2.0 * FRONT_PART * shift) / a**2
    x, y, z = (points_in_a_part("front") - ORIGIN).T
    level = 1.0 - ((z * z - 2.0 * shift * z) / a**2 + e * (x * x + y * y) / b_squared) / f
    expected = CENTER_INDEX + delta_n * level**EXPONENT
    npt.assert_allclose(FRONT_POWER_LAW.index(points_in_a_part("front")), expected, rtol=0, atol=1e-14)

    a, b_squared, e = abs(BACK_RADIUS / (1.0 + BACK_K)), BACK_RADIUS**2 / abs(1.0 + BACK_K), np.sign(1.0 + BACK_K)
    shift = THICKNESS - e * a
    f = (back_part**2 - 2.0 * back_part * (shift - FRONT_PART)) / a**2
    x, y, z = (points_in_a_part("back") - ORIGIN).T
    level = ((z * z - FRONT_PART**2 - 2.0 * shift * (z - FRONT_PART)) / a**2 + e * (x * x + y * y) / b_squared) / f
    expected = CENTER_INDEX + delta_n * level**EXPONENT
    npt.assert_allclose(BACK_POWER_LAW.index(points_in_a_part("back")), expected, rtol=0, atol=1e-14)


def test_power_law_index_has_the_surface_index_on_its_outermost_surface_and_the_center_index_at_its_center() -> None:
    """The index is the surface index on the conic through the apex and the center index at the center depth."""
    rng = np.random.default_rng(3)
    origins = ORIGIN + np.column_stack([rng.uniform(-3, 3, 20), rng.uniform(-3, 3, 20), np.full(20, -5.0)])
    along_axis = np.tile([0.0, 0.0, 1.0], (20, 1))
    center = ORIGIN + np.array([[0.0, 0.0, FRONT_PART]])
    for power_law, vertex in ((FRONT_POWER_LAW, ORIGIN), (BACK_POWER_LAW, BACK_VERTEX)):
        outermost = ConicSurface(vertex, power_law.radius, power_law.conic_constant)
        on_surface, meets = outermost.intersect(origins, along_axis)
        assert meets.all()
        npt.assert_allclose(power_law.index(on_surface), SURFACE_INDEX, rtol=0, atol=1e-13)
        assert power_law.index(center)[0] == pytest.approx(CENTER_INDEX, abs=1e-15)


@pytest.mark.parametrize(("power_law", "part"), [(FRONT_POWER_LAW, "front"), (BACK_POWER_LAW, "back")])
def test_gradient_of_a_power_law_index_is_the_slope_of_the_index(power_law: PowerLawIndex, part: str) -> None:
    """The gradient equals the change of the index over a small step along each axis."""
    points = points_in_a_part(part)
    step = 1e-6
    numeric = np.column_stack([
        (power_law.index(points + step * axis) - power_law.index(points - step * axis)) / (2.0 * step)
        for axis in np.eye(3)
    ])
    npt.assert_allclose(power_law.gradient(points), numeric, rtol=0, atol=1e-8)


def test_power_law_index_behind_its_center_is_the_center_index() -> None:
    """Behind the point of the center index the level is below 0, and the index stays the center index."""
    behind = ORIGIN + np.array([[0.0, 0.0, FRONT_PART + 0.2], [0.3, 0.0, FRONT_PART + 0.4]])
    npt.assert_allclose(FRONT_POWER_LAW.index(behind), CENTER_INDEX, rtol=0, atol=1e-15)
    npt.assert_allclose(FRONT_POWER_LAW.gradient(behind), 0.0, atol=1e-15)


def test_shifted_power_law_index_is_the_index_moved_by_the_offset() -> None:
    """A point moved by the offset has, in the shifted index, the value and the gradient of the first point."""
    offset = np.array([1.0, 2.0, -3.0])
    points = points_in_a_part("front")
    shifted = FRONT_POWER_LAW.shifted(offset)
    npt.assert_allclose(shifted.index(points + offset), FRONT_POWER_LAW.index(points), rtol=0, atol=1e-14)
    npt.assert_allclose(shifted.gradient(points + offset), FRONT_POWER_LAW.gradient(points), rtol=0, atol=1e-14)


@pytest.mark.parametrize(
    ("values", "name"),
    [
        ((0.0, -3.1, 2.2, 1.43, 1.3726, 2.9), "radius"),
        ((11.0, -3.1, 0.0, 1.43, 1.3726, 2.9), "center_depth"),
        ((11.0, -3.1, 2.2, 1.43, 1.3726, 0.5), "exponent"),
    ],
    ids=["radius of 0", "center on the outermost surface", "exponent below 1"],
)
def test_power_law_index_rejects_values_that_describe_no_index(values: tuple[float, ...], name: str) -> None:
    """The surfaces of equal index have a radius, the center lies inside them, and the exponent is at least 1."""
    with pytest.raises(ValueError, match=name):
        PowerLawIndex(ORIGIN, *values)


# ---------------------------------------------------------------------------
# A ray in a gradient index
# ---------------------------------------------------------------------------

FRONT = ConicSurface(np.zeros(3), 10.2, -3.1316, diameter=9.1)
BACK = ConicSurface(np.array([0.0, 0.0, 4.0]), -6.0, -1.0, diameter=9.1)


def rays_toward_a_lens(count: int = 25, seed: int = 1) -> tuple[np.ndarray, np.ndarray]:
    """Rays that start 3 mm in front of a lens at the origin, within 2 mm of its axis and nearly along it."""
    rng = np.random.default_rng(seed)
    origins = np.column_stack([rng.uniform(-2, 2, count), rng.uniform(-2, 2, count), np.full(count, -3.0)])
    directions = np.column_stack([rng.uniform(-0.1, 0.1, count), rng.uniform(-0.1, 0.1, count), np.ones(count)])
    return origins, directions


@pytest.mark.parametrize("method", GRADIENT_METHODS)
def test_ray_in_an_index_that_does_not_change_is_straight(method: str) -> None:
    """A gradient index whose terms are all 0 except the constant gives the path of that constant index."""
    constant = PolynomialIndex(np.zeros(3), (1.42, 0.0, 0.0, 0.0, 0.0), (0.0, 0.0))
    origins, directions = rays_toward_a_lens()
    path = [Refraction(FRONT, constant), Refraction(BACK, 1.336)]
    curved = trace_path(origins, directions, path, 1.3374, gradient_method=method)
    straight = trace_path(origins, directions, [Refraction(FRONT, 1.42), Refraction(BACK, 1.336)], 1.3374)
    assert curved[2].all()
    npt.assert_array_equal(curved[2], straight[2])
    npt.assert_allclose(curved[0], straight[0], rtol=0, atol=1e-10)
    npt.assert_allclose(curved[1], straight[1], rtol=0, atol=1e-11)


@pytest.mark.parametrize("method", GRADIENT_METHODS)
def test_index_that_changes_along_the_axis_keeps_the_sideways_part_of_the_ray_vector(method: str) -> None:
    """Where the index depends on the depth only, the index times the sideways direction of a ray stays the same."""
    layered = PolynomialIndex(np.zeros(3), (1.37, 0.04, -0.01, 0.001, -0.0002), (0.0, 0.0))
    origins = np.array([[0.5, -0.2, 0.0], [-1.0, 0.4, 0.0]])
    directions = np.array([[0.3, 0.1, 1.0], [-0.2, 0.25, 1.0]])
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    plane_behind = PlaneSurface(np.array([0.0, 0.0, 3.5]), np.array([0.0, 0.0, -1.0]))
    points, out, reaches = follow_rays_in_gradient(origins, directions, layered, plane_behind, gradient_method=method)
    assert reaches.all()
    npt.assert_allclose(points[:, 2], 3.5, rtol=0, atol=1e-12)
    start_index, end_index = layered.index(origins), layered.index(points)
    npt.assert_allclose(end_index[:, None] * out[:, :2], start_index[:, None] * directions[:, :2], rtol=0, atol=1e-8)


@pytest.mark.parametrize("method", GRADIENT_METHODS)
def test_index_that_changes_across_the_axis_keeps_the_axial_part_of_the_ray_vector(method: str) -> None:
    """Where the index depends on the distance from the axis only, the index times the axial direction stays the same."""
    radial = PolynomialIndex(np.zeros(3), (1.41, 0.0, 0.0, 0.0, 0.0), (-0.002, 0.00002))
    origins = np.array([[1.0, 0.5, 0.0], [-2.0, 1.0, 0.0]])
    directions = np.array([[0.1, -0.05, 1.0], [0.15, 0.1, 1.0]])
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    plane_behind = PlaneSurface(np.array([0.0, 0.0, 3.5]), np.array([0.0, 0.0, -1.0]))
    points, out, reaches = follow_rays_in_gradient(origins, directions, radial, plane_behind, gradient_method=method)
    assert reaches.all()
    npt.assert_allclose(radial.index(points) * out[:, 2], radial.index(origins) * directions[:, 2], rtol=0, atol=1e-8)
    # The index is highest on the axis, so the rays bend toward it.
    assert (np.linalg.norm(out[:, :2], axis=1) != np.linalg.norm(directions[:, :2], axis=1)).all()


def test_ray_that_travels_away_from_the_surface_does_not_reach_it() -> None:
    """A ray on the axis of a gradient index that points away from the next surface never arrives there."""
    index = PolynomialIndex(np.zeros(3), (1.41, 0.0, 0.0, 0.0, 0.0), (-0.002, 0.0))
    _, _, reaches = follow_rays_in_gradient(np.array([[0.0, 0.0, 2.0]]), np.array([[0.0, 0.0, -1.0]]), index, BACK)
    assert not reaches[0]


def test_both_methods_give_the_same_path_through_a_lens() -> None:
    """The Runge-Kutta-Nyström and the classical Runge-Kutta method are both of fourth order and agree closely."""
    origins, directions = rays_toward_a_lens()
    path = [Refraction(FRONT, INDEX.shifted(-ORIGIN)), Refraction(BACK, 1.336)]
    nystrom = trace_path(origins, directions, path, 1.3374, gradient_method="runge_kutta_nystrom")
    classical = trace_path(origins, directions, path, 1.3374, gradient_method="classical_runge_kutta")
    assert nystrom[2].all()
    npt.assert_array_equal(nystrom[2], classical[2])
    npt.assert_allclose(nystrom[0], classical[0], rtol=0, atol=1e-9)
    npt.assert_allclose(nystrom[1], classical[1], rtol=0, atol=1e-9)


def test_unknown_gradient_method_is_rejected() -> None:
    """A method name that is not one of GRADIENT_METHODS raises an error before any ray is traced."""
    origins, directions = rays_toward_a_lens()
    with pytest.raises(ValueError, match="gradient_method"):
        trace_path(origins, directions, [Refraction(FRONT, 1.42)], 1.3374, gradient_method="euler")
    with pytest.raises(ValueError, match="gradient_method"):
        follow_rays_in_gradient(origins, directions, INDEX, BACK, gradient_method="euler")
