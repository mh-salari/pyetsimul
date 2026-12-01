"""The vectorized refraction (refraction_batch) must obey the physics it solves.

Single-surface refraction points must lie on the corneal surface and satisfy Snell's law; the
dual-surface solver must invert a known forward ray-trace (a launch traced through both surfaces,
with the camera placed on the resulting exit ray, is recovered by the solver).
"""

from itertools import starmap

import numpy as np
import numpy.testing as npt
import pytest

from pyetsimul.core.cornea import ConicCornea, SphericalCornea
from pyetsimul.core.default_configs import EyeAnatomyDefaults
from pyetsimul.optics import refraction_batch as rb
from pyetsimul.optics.surfaces import ConicSurface, PlaneSurface, SphereSurface, unit_rows
from pyetsimul.types import Position3D

N_AIR, N_CORNEA, N_AQ = 1.0, 1.376, 1.336
CAMERA = np.array([5.0, 10.0, -500.0])  # well in front of the cornea, off-axis


def _xyz(p: Position3D) -> np.ndarray:
    return np.array([p.x, p.y, p.z], dtype=float)


def _objects(n: int = 40, seed: int = 0) -> np.ndarray:
    """Random pupil-like points behind the cornea (z = -8.79 mm, radius <= 3 mm)."""
    rng = np.random.default_rng(seed)
    r = 3.0 * np.sqrt(rng.random(n))
    th = 2 * np.pi * rng.random(n)
    return np.column_stack([r * np.cos(th), r * np.sin(th), np.full(n, -8.79)])


def _snell(
    points: np.ndarray, objects: np.ndarray, camera: np.ndarray, normal: np.ndarray, n_inside: float, n_outside: float
) -> tuple[np.ndarray, np.ndarray]:
    """(n_outside * sin θ_camera, n_inside * sin θ_object) at the refraction points -- equal under Snell."""
    d_cam = unit_rows(camera[None, :] - points)
    d_obj = unit_rows(points - objects)
    cos_cam = np.einsum("ij,ij->i", normal, d_cam)
    cos_obj = -np.einsum("ij,ij->i", normal, d_obj)
    sin_cam = np.sqrt(np.maximum(0.0, 1.0 - cos_cam**2))
    sin_obj = np.sqrt(np.maximum(0.0, 1.0 - cos_obj**2))
    return n_outside * sin_cam, n_inside * sin_obj


def test_single_conic_on_surface_and_snell() -> None:
    """Single conic refraction points lie on the conic surface and satisfy Snell's law."""
    c = ConicCornea()
    c.place_in_eye(24.75)
    center, radius, k = _xyz(c.center), c.anterior_radius, c.anterior_k
    surface = ConicSurface(_xyz(c.apex_position), radius, k)
    objs = _objects()
    pts, valid = rb.find_refraction_surface_batch(CAMERA, objs, surface, N_AIR, N_CORNEA)
    assert valid.sum() >= 35
    p, o = pts[valid], objs[valid]
    cz = center[2] - radius / (1 + k)
    x, y, z = p[:, 0] - center[0], p[:, 1] - center[1], p[:, 2] - cz
    npt.assert_allclose(x * x + y * y + (1 + k) * z * z - 2 * radius * z, 0.0, atol=1e-6)  # on the conic
    lhs, rhs = _snell(p, o, CAMERA, surface.normal(p), N_CORNEA, N_AIR)
    npt.assert_allclose(lhs, rhs, atol=1e-6)


def test_single_sphere_on_surface_and_snell() -> None:
    """Single sphere refraction points lie on the sphere surface and satisfy Snell's law."""
    c = SphericalCornea()
    c.place_in_eye(24.75)
    center, radius = _xyz(c.center), c.anterior_radius
    surface = SphereSurface(center, radius)
    objs = _objects()
    pts, valid = rb.find_refraction_surface_batch(CAMERA, objs, surface, N_AIR, N_CORNEA)
    assert valid.sum() >= 35
    p, o = pts[valid], objs[valid]
    npt.assert_allclose(np.linalg.norm(p - center, axis=1), radius, atol=1e-6)  # on the sphere
    lhs, rhs = _snell(p, o, CAMERA, surface.normal(p), N_CORNEA, N_AIR)
    npt.assert_allclose(lhs, rhs, atol=1e-6)


def _dual_forward_inverse(conic: bool) -> None:
    if conic:
        c = ConicCornea()
        c.place_in_eye(24.75)
        apex = _xyz(c.apex_position)
        ant = ConicSurface(apex, c.anterior_radius, c.anterior_k)
        post = ConicSurface(apex + np.array([0.0, 0.0, c.thickness]), c.posterior_radius, c.posterior_k)
    else:
        c = SphericalCornea()
        c.place_in_eye(24.75)
        ant = SphereSurface(_xyz(c.center), c.anterior_radius)
        post = SphereSurface(_xyz(c.posterior_center), c.posterior_radius)

    pupil_z = c.apex_position.z + EyeAnatomyDefaults.ANTERIOR_CHAMBER_DEPTH  # the pupil plane, in the aqueous
    stack = [(post, N_CORNEA), (ant, N_AIR)]  # object side out: aqueous -> posterior -> cornea -> anterior -> air
    rng = np.random.default_rng(1)
    checked = 0
    for _ in range(60):
        radius = 3.0 * np.sqrt(rng.random())  # pupil-sized object, like the real boundary
        theta = 2 * np.pi * rng.random()
        obj = np.array([[radius * np.cos(theta), radius * np.sin(theta), pupil_z]])
        front = np.array([[3.0 * (rng.random() - 0.5), 3.0 * (rng.random() - 0.5), -200.0]])  # small-angle
        outward = list(starmap(rb.Refraction, stack))
        exit_pt, exit_dir, valid = rb.trace_path(obj, front - obj, outward, N_AQ)
        if not valid[0]:
            continue
        camera = exit_pt[0] + 400.0 * exit_dir[0]  # camera on the traced exit ray
        pts, launch, found = rb.find_ray_to_camera(obj, camera[None, :] - obj, outward, N_AQ, camera)
        assert found[0], "dual solver failed to invert a valid forward trace"
        npt.assert_allclose(pts[0], exit_pt[0], atol=1e-5)
        npt.assert_allclose(launch[0], unit_rows(front - obj)[0], atol=1e-6)
        checked += 1
    assert checked >= 20, f"only {checked} forward-inverse cases succeeded"


def test_dual_conic_forward_inverse() -> None:
    """The stack solver inverts a known forward ray-trace through both conic corneal surfaces."""
    _dual_forward_inverse(conic=True)


def test_dual_sphere_forward_inverse() -> None:
    """The stack solver inverts a known forward ray-trace through both spherical corneal surfaces."""
    _dual_forward_inverse(conic=False)


def test_sphere_and_conic_with_k_0_refract_at_the_same_points() -> None:
    """The search that a sphere takes and the search that every other surface takes agree on a sphere."""
    c = SphericalCornea()
    c.place_in_eye(24.75)
    center, radius = _xyz(c.center), c.anterior_radius
    objs = _objects()
    on_sphere, found_sphere = rb.find_refraction_surface_batch(
        CAMERA, objs, SphereSurface(center, radius), N_AIR, N_CORNEA
    )
    on_conic, found_conic = rb.find_refraction_surface_batch(
        CAMERA, objs, ConicSurface(_xyz(c.apex_position), radius, 0.0), N_AIR, N_CORNEA
    )
    npt.assert_array_equal(found_sphere, found_conic)
    npt.assert_allclose(on_conic[found_conic], on_sphere[found_sphere], atol=1e-10)


# ---------------------------------------------------------------------------
# Apertures
# ---------------------------------------------------------------------------

# An L-shaped opening in the plane z = 0, in mm. The square from (1, 1) to (2, 2) is cut out of its corner.
L_SHAPE = np.array([
    [0.0, 0.0, 0.0],
    [2.0, 0.0, 0.0],
    [2.0, 1.0, 0.0],
    [1.0, 1.0, 0.0],
    [1.0, 2.0, 0.0],
    [0.0, 2.0, 0.0],
])
Z_PLANE = PlaneSurface(np.zeros(3), np.array([0.0, 0.0, -1.0]))


def test_aperture_lets_through_the_rays_inside_its_outline_without_bending_them() -> None:
    """Rays that meet the plane inside the L pass unbent; rays outside it, also in the cut-out corner, stop."""
    aperture = rb.Aperture(Z_PLANE, L_SHAPE)
    origins = np.array([[0.5, 0.5, -1.0], [1.5, 0.5, -1.0], [0.5, 1.5, -1.0], [1.5, 1.5, -1.0], [3.0, 0.5, -1.0]])
    directions = np.tile([0.1, 0.0, 1.0], (len(origins), 1))
    points, out, passes = rb.trace_path(origins, directions, [aperture], N_AIR)
    npt.assert_array_equal(passes, [True, True, True, False, False])
    npt.assert_allclose(points, origins + directions, atol=1e-12)
    npt.assert_allclose(out, unit_rows(directions), atol=1e-12)


def test_aperture_in_a_tilted_plane_uses_the_outline_on_that_plane() -> None:
    """The same opening turned out of the plane z = 0 lets through the rays that meet it inside the outline."""
    tilt = np.radians(30.0)
    turn = np.array([[1.0, 0.0, 0.0], [0.0, np.cos(tilt), -np.sin(tilt)], [0.0, np.sin(tilt), np.cos(tilt)]])
    plane = PlaneSurface(np.zeros(3), turn @ Z_PLANE.facing)
    aperture = rb.Aperture(plane, L_SHAPE @ turn.T)
    inside, corner = turn @ np.array([0.5, 1.5, 0.0]), turn @ np.array([1.5, 1.5, 0.0])
    origins = np.array([inside, corner]) - np.array([0.0, 0.0, 1.0])
    _, _, passes = rb.trace_path(origins, np.tile([0.0, 0.0, 1.0], (2, 1)), [aperture], N_AIR)
    npt.assert_array_equal(passes, [True, False])


def test_aperture_with_an_outline_off_its_plane_or_with_too_few_points_is_an_error() -> None:
    """An outline must have at least 3 points, all on the plane."""
    with pytest.raises(ValueError, match="lie on the plane"):
        rb.Aperture(Z_PLANE, L_SHAPE + np.array([0.0, 0.0, 0.1]))
    with pytest.raises(ValueError, match="at least 3 points"):
        rb.Aperture(Z_PLANE, L_SHAPE[:2])


def test_search_for_a_ray_to_the_camera_does_not_take_an_aperture() -> None:
    """A path with an aperture is refused, because the search needs every ray to get through."""
    path = [rb.Aperture(Z_PLANE, L_SHAPE), rb.Refraction(SphereSurface(np.array([0.0, 0.0, 10.0]), 7.8), N_CORNEA)]
    with pytest.raises(ValueError, match="without apertures"):
        rb.find_ray_to_camera(np.zeros((1, 3)), np.array([[0.0, 0.0, 1.0]]), path, N_AIR, np.array([0.0, 0.0, 50.0]))
