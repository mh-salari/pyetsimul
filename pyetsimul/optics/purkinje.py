"""The Purkinje images: the reflections of a light off the surfaces of the cornea and of the crystalline lens.

P1 is the reflection off the front of the cornea, which is the glint. P2 is the reflection off the back of the
cornea, P3 off the front of the lens and P4 off the back of the lens.
"""

from typing import TYPE_CHECKING

import numpy as np

from ..types.geometry import Position3D
from .gradient_index import RefractiveIndex
from .pupil_imaging import N_AIR
from .refraction_batch import (
    DEFAULT_GRADIENT_METHOD,
    Aperture,
    PathStep,
    Reflection,
    Refraction,
    find_ray_to_camera,
    trace_path,
)
from .surfaces import PlaneSurface, Surface, unit_rows

if TYPE_CHECKING:
    from ..core.eye import Eye

PURKINJE_IMAGES = (1, 2, 3, 4)
_LENS_IMAGES = frozenset({3, 4})  # the Purkinje images that a lens reflects
# The eye axis is followed from this distance in front of the eye-local origin, in mm, which lies in front of
# every eye.
_AXIS_START = -100.0


def _surfaces_and_indices(eye: "Eye", with_lens: bool) -> tuple[list[Surface], list[RefractiveIndex]]:
    """The surfaces of the cornea, and of the lens when asked, from the outside inward in eye-local coordinates.

    The second list holds the refractive index behind each surface, except behind the back of the lens. Behind
    the posterior surface of the cornea lies the aqueous humor. A cornea without a posterior surface has its
    own index up to the lens.
    """
    cornea = eye.cornea
    surfaces = list(cornea.surfaces_in_eye)
    behind = [cornea.tear_refractive_index] if cornea.use_tear_film else []
    behind.append(cornea.refractive_index)
    if cornea.use_posterior_surface:
        behind.append(eye.model.n_aqueous_humor)
    if with_lens:
        surfaces += eye.lens_surfaces
        behind += eye.lens_refractive_indices
    return surfaces, behind


def _transform(matrix: np.ndarray, points: np.ndarray) -> np.ndarray:
    """``(N, 3)`` points carried by a 4x4 homogeneous transformation."""
    return (np.column_stack([points, np.ones(len(points))]) @ matrix.T)[:, :3]


def _pupil_aperture(eye: "Eye") -> Aperture:
    """The pupil as an opening in the iris, in eye-local coordinates."""
    center = eye.pupil.pos_pupil
    plane = PlaneSurface(np.array([center.x, center.y, center.z]), eye.pupil_normal)
    return Aperture(plane, eye.pupil_boundary_in_eye[:3].T)


def purkinje_path(eye: "Eye", image: int, *, use_iris: bool = True) -> list[PathStep]:
    """The path of Purkinje image 1, 2, 3 or 4 as steps for ``trace_path``.

    The path is in eye-local coordinates. P1 is a single reflection off the front of the cornea. For P2, P3 and P4,
    the ray refracts at each surface on its way into the eye, reflects off the back of the cornea, the front of the
    lens or the back of the lens, and refracts at the same surfaces on its way out.

    The ray of P3 or P4 passes the pupil between the cornea and the lens, once on its way in and once on its way
    out. With ``use_iris`` the path has the pupil as an ``Aperture`` step at both places, so a ray that meets the
    iris is stopped.

    Raises:
        ValueError: If ``image`` is not 1, 2, 3 or 4, P2 is asked of a cornea without a posterior surface, or P3
            or P4 of an eye without a lens.

    """
    if image not in PURKINJE_IMAGES:
        raise ValueError(f"image must be one of {PURKINJE_IMAGES}, got {image!r}.")
    if image == 2 and not eye.cornea.use_posterior_surface:
        raise ValueError("The cornea has no posterior surface, so the eye has no P2. Set use_posterior_surface.")
    if image in _LENS_IMAGES and eye.lens is None:
        raise ValueError(f"The eye has no lens, so it has no P{image}. Give its model one.")
    surfaces, behind = _surfaces_and_indices(eye, with_lens=image in _LENS_IMAGES)
    corneal_count = len(eye.cornea.surfaces_in_eye)
    reflecting = {1: 0, 2: corneal_count - 1, 3: corneal_count, 4: len(surfaces) - 1}[image]
    inward: list[PathStep] = [Refraction(surfaces[step], behind[step]) for step in range(reflecting)]
    in_front = [N_AIR, *behind]
    outward: list[PathStep] = [Refraction(surfaces[step], in_front[step]) for step in reversed(range(reflecting))]
    if use_iris and image in _LENS_IMAGES:
        pupil = _pupil_aperture(eye)
        inward.insert(corneal_count, pupil)
        outward.insert(len(outward) - corneal_count, pupil)
    return [*inward, Reflection(surfaces[reflecting]), *outward]


def _first_directions(reflecting: Surface, lights: np.ndarray, camera: np.ndarray) -> np.ndarray:
    """The first guess of the direction in which each ray leaves its light, in eye-local coordinates.

    It aims at the point of the reflecting surface that lies, from the center of curvature of the surface, in the
    direction that bisects the directions to the light and to the camera. A mirror without refraction reflects the
    light to the camera near that point. A surface whose center lies behind it, seen from the front of the eye,
    turns its convex side to the light, so the point lies toward the light from the center. A surface whose center
    lies in front of it turns its concave side to the light, so the point lies away from the light. Where that
    point does not exist, the guess aims at the point where the eye axis meets the surface.

    Raises:
        ValueError: If the eye axis does not meet the reflecting surface.

    """
    on_axis, meets = reflecting.intersect(np.array([[0.0, 0.0, _AXIS_START]]), np.array([[0.0, 0.0, 1.0]]))
    if not meets[0]:
        raise ValueError("The eye axis does not meet the reflecting surface.")
    bisector = unit_rows(unit_rows(lights - reflecting.center) + unit_rows(camera - reflecting.center))
    convex_toward_light = reflecting.center[2] > on_axis[0, 2]
    points, found = reflecting.point_along(bisector if convex_toward_light else -bisector)
    aims = np.where(found[:, None], points, on_axis)
    return aims - lights


def find_purkinje_images(
    eye: "Eye",
    light_positions: np.ndarray,
    camera_position: np.ndarray,
    image: int,
    *,
    use_iris: bool = True,
    gradient_method: str = DEFAULT_GRADIENT_METHOD,
) -> tuple[np.ndarray, np.ndarray]:
    """Where a camera sees Purkinje image 1, 2, 3 or 4 of each of ``(N, 3)`` lights, in world coordinates.

    The returned point lies on the ray that reaches the camera, where that ray leaves the outermost surface of the
    eye, so it projects to the pixel where the camera sees the image. For P1 it is the point of reflection. P2, P3
    and P4 are found with a search for the direction in which the ray leaves the light, into the eye and out
    again to the camera. The first guess of each direction aims at the point where a mirror without refraction
    would reflect the light to the camera.
    ``gradient_method`` names the method for a gradient-index lens.

    An image is found only if its ray enters and leaves the cornea in front of the limbus and where the eyelid does
    not cover it. For P1 the ray enters and leaves at the same point. With ``use_iris``, an image of P3 or P4 whose
    ray meets the iris on its way in or out is not found. Without it the iris is ignored. The images that the iris
    hides are those found without ``use_iris`` and not with it.

    Returns the points as an ``(N, 3)`` array, and an array that is True where an image was found. The other
    rows hold NaN.

    Raises:
        ValueError: If ``image`` is not 1, 2, 3 or 4, P2 is asked of a cornea without a posterior surface, or P3
            or P4 of an eye without a lens.

    """
    path = purkinje_path(eye, image, use_iris=False)
    lights = np.atleast_2d(np.asarray(light_positions, dtype=float))
    camera = np.asarray(camera_position, dtype=float)
    if image == 1:
        found_points = [
            eye.cornea.find_reflection(Position3D(*light), Position3D(*camera), eye.trans) for light in lights
        ]
        points = np.array([
            [point.x, point.y, point.z] if point is not None else [np.nan] * 3 for point in found_points
        ])
        found = eye.points_on_visible_cornea(points)
        return np.where(found[:, None], points, np.nan), found

    reflecting = path[len(path) // 2].surface
    to_world = np.asarray(eye.trans)
    lights_local = _transform(np.linalg.inv(to_world), lights)
    camera_local = _transform(np.linalg.inv(to_world), camera[None, :])[0]
    first_directions = _first_directions(reflecting, lights_local, camera_local[None, :])
    points_local, directions, found = find_ray_to_camera(
        lights_local, first_directions, path, N_AIR, camera_local, gradient_method=gradient_method
    )
    if found.any():
        entries, _, _ = trace_path(lights_local[found], directions[found], path[:1], N_AIR)
        enters = eye.points_on_visible_cornea(_transform(to_world, entries))
        leaves = eye.points_on_visible_cornea(_transform(to_world, points_local[found]))
        found[found] = enters & leaves
    if use_iris and image in _LENS_IMAGES and found.any():
        _, _, passes = trace_path(
            lights_local[found],
            directions[found],
            purkinje_path(eye, image),
            N_AIR,
            gradient_method=gradient_method,
        )
        found[found] = passes
    return np.where(found[:, None], _transform(to_world, points_local), np.nan), found
