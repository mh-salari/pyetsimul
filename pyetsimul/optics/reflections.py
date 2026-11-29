"""Light reflection calculation utilities for eye tracking simulation.

Implements geometric and optimization-based methods for finding glint positions on spherical and conic surfaces.
"""

import math
from typing import TYPE_CHECKING

import numpy as np
from scipy.optimize import fsolve

from ..log import debug
from ..types import Point3D, Position3D
from .surfaces import SphereSurface, Surface, Triple

if TYPE_CHECKING:
    from ..core.camera import Camera
    from ..core.eye import Eye
    from ..core.light import Light


# ---------------------------------------------------------------------------
# The glint of a light on a surface
# ---------------------------------------------------------------------------

_REFLECTION_SOLVER_XTOL = 1e-13  # relative step at which the root finder stops
# Largest accepted length of the difference between the unit direction of the reflected ray and the unit
# direction from the glint to the camera.
_REFLECTION_TOL = 1e-10
_NO_SURFACE_RESIDUAL = 1e10  # residual of a search direction that does not meet the surface
_OPPOSITE_DIRECTIONS_TOL = 1e-12  # length of the bisector below which the light and the camera are opposite


def _unit(x: float, y: float, z: float) -> Triple:
    """The direction ``(x, y, z)`` scaled to length 1."""
    length = math.sqrt(x * x + y * y + z * z)
    return x / length, y / length, z / length


def _reflection_mismatch(
    params: np.ndarray,
    bisector: Triple,
    across: tuple[Triple, Triple],
    light: Triple,
    camera: Triple,
    surface: Surface,
) -> tuple[Triple, Triple] | None:
    """Reflection-law mismatch at the surface point that the search parameters name, and that point.

    The point lies in the direction ``bisector + a * across[0] + b * across[1]`` from the centre of the surface.
    The mismatch is the unit direction of the ray reflected there minus the unit direction from the point to the
    camera. It is the zero vector at the glint. None if the direction does not meet the surface.
    """
    a, b = float(params[0]), float(params[1])
    first, second = across
    glint = surface.point_along_one((
        bisector[0] + a * first[0] + b * second[0],
        bisector[1] + a * first[1] + b * second[1],
        bisector[2] + a * first[2] + b * second[2],
    ))
    if glint is None:
        return None
    nx, ny, nz = surface.normal_one(glint)
    # The ray arrives from the light and leaves toward the camera.
    ix, iy, iz = _unit(glint[0] - light[0], glint[1] - light[1], glint[2] - light[2])
    ox, oy, oz = _unit(camera[0] - glint[0], camera[1] - glint[1], camera[2] - glint[2])
    twice_along_normal = 2.0 * (nx * ix + ny * iy + nz * iz)
    mismatch = (
        ix - twice_along_normal * nx - ox,
        iy - twice_along_normal * ny - oy,
        iz - twice_along_normal * nz - oz,
    )
    return mismatch, glint


def _reflection_residuals(
    params: np.ndarray,
    bisector: Triple,
    across: tuple[Triple, Triple],
    light: Triple,
    camera: Triple,
    surface: Surface,
) -> list[float]:
    """The two components of the reflection-law mismatch along the two search directions.

    Both are zero where the ray from the light reflects to the camera, also for a light at the camera position,
    where the ray returns along the surface normal.
    """
    found = _reflection_mismatch(params, bisector, across, light, camera, surface)
    if found is None:
        return [_NO_SURFACE_RESIDUAL, _NO_SURFACE_RESIDUAL]
    (mx, my, mz), _ = found
    first, second = across
    return [mx * first[0] + my * first[1] + mz * first[2], mx * second[0] + my * second[1] + mz * second[2]]


def find_reflection(light_pos: Position3D, camera_pos: Position3D, surface: Surface) -> Point3D | None:
    """Find the glint of a light on a surface, the point where a ray from the light reflects to the camera.

    The search starts in the direction that bisects the directions from the centre of the surface to the light
    and to the camera, and moves along two directions perpendicular to it. Two are needed because on a surface
    that is not a sphere the glint does not have to lie in the plane of the light, the centre and the camera.

    Args:
        light_pos: Position of the light.
        camera_pos: Position of the camera.
        surface: The reflecting surface, in the same coordinates as the two positions.

    Returns:
        Position of the glint on the surface, or None if no glint is found.

    """
    to_camera = np.array([camera_pos.x, camera_pos.y, camera_pos.z], dtype=float) - surface.center
    to_light = np.array([light_pos.x, light_pos.y, light_pos.z], dtype=float) - surface.center
    camera_distance, light_distance = np.linalg.norm(to_camera), np.linalg.norm(to_light)
    if not (camera_distance > 0.0 and light_distance > 0.0):
        debug(
            f"No glint found: the light at {light_pos} or the camera at {camera_pos} is at the centre of the surface"
        )
        return None

    bisector = to_camera / camera_distance + to_light / light_distance
    bisector_norm = np.linalg.norm(bisector)
    if bisector_norm < _OPPOSITE_DIRECTIONS_TOL:
        debug(
            f"No glint found: the light at {light_pos} and the camera at {camera_pos} are on opposite sides "
            "of the surface"
        )
        return None
    bisector /= bisector_norm

    # Two unit directions perpendicular to the bisector and to each other, built from the coordinate
    # axis that is least aligned with it.
    axis = np.eye(3)[np.argmin(np.abs(bisector))]
    first = axis - (axis @ bisector) * bisector
    first /= np.linalg.norm(first)
    second = np.cross(bisector, first)

    search = (
        tuple(bisector.tolist()),
        (tuple(first.tolist()), tuple(second.tolist())),
        (float(light_pos.x), float(light_pos.y), float(light_pos.z)),
        (float(camera_pos.x), float(camera_pos.y), float(camera_pos.z)),
        surface,
    )
    # With full_output the root finder reports how it stopped as a value and not as a warning. The solution is
    # judged by its mismatch. At this step tolerance the finder also stops where rounding leaves it no further
    # progress, which is a solution, and on directions that miss the surface, which is not.
    solution, *_ = fsolve(
        _reflection_residuals, x0=np.zeros(2), args=search, xtol=_REFLECTION_SOLVER_XTOL, full_output=True
    )
    found = _reflection_mismatch(solution, *search)
    if found is None or math.sqrt(sum(component * component for component in found[0])) > _REFLECTION_TOL:
        debug(f"No glint found: the reflection solver did not converge. Light={light_pos}, Camera={camera_pos}")
        return None
    return Point3D(*found[1])


def find_corneal_reflection(eye: "Eye", light: "Light", camera: "Camera") -> Position3D | None:
    """Finds the position of a corneal reflex.

    Determines the point on corneal surface where light ray reflects to camera.
    Uses exact reflection calculation with corneal surface geometry.

    Args:
        eye: Eye object
        light: Light source object
        camera: Camera object

    Returns:
        Position3D of corneal reflex, or None if not within cornea

    """
    # Find reflection point on corneal surface
    camera_position = Position3D.from_array(camera.trans[:, 3])
    cr_point3d = eye.cornea.find_reflection(light.position, camera_position, eye.trans)

    cr = None
    if cr_point3d is not None:
        cr = Position3D.from_point3d(cr_point3d)
        # Check if point is on visible cornea (within boundaries and not occluded by eyelid)
        if not eye.point_on_visible_cornea(cr):
            debug(f"No glint found: the reflection of the light at {light.position} is off the visible cornea")
            cr = None

    return cr


def find_corneal_reflection_simple(eye: "Eye", light: "Light", camera: "Camera") -> Position3D | None:
    """Finds the position of a corneal reflex (simplified).

    Uses the paraxial approximation of Morimoto, Amir and Flickner, as et_simul's eye_find_cr_simple.m does. The
    corneal reflex is the mirror image of the light in the anterior corneal sphere, about half a corneal radius
    behind the corneal surface, and the camera images it where it images the glint on the surface.

    Args:
        eye: Eye object
        light: Light source object
        camera: Camera object

    Returns:
        Position3D of the mirror image, or None if the camera does not see it through the visible cornea

    """
    # Get corneal center in world coordinates
    cc_homogeneous = eye.cornea_trans @ np.array(eye.cornea.center)
    cc = Position3D.from_array(cc_homogeneous)

    # Vector from corneal center to camera
    camera_pos = Position3D.from_array(camera.trans[:, 3])
    to_cam = (camera_pos - cc).to_direction3d().normalize()

    # Paraxial approximation calculation
    light_to_cornea = (light.position - cc).to_direction3d()
    denominator = 2 * light_to_cornea.dot(to_cam)

    if abs(denominator) < 1e-10:  # Avoid division by zero
        return None

    w = eye.cornea.anterior_radius / denominator

    # Calculate corneal reflex position
    cr = cc + (light_to_cornea.to_vector3d() * w)

    # The mirror image lies inside the eye, so its visibility is checked where the camera's line of sight to it
    # crosses the sphere the approximation assumes: there the glint must be on the cornea and not behind the eyelid.
    camera_point = np.array([[camera_pos.x, camera_pos.y, camera_pos.z]], dtype=float)
    toward_image = np.array([[cr.x - camera_pos.x, cr.y - camera_pos.y, cr.z - camera_pos.z]], dtype=float)
    sphere = SphereSurface(np.array([cc.x, cc.y, cc.z]), eye.cornea.anterior_radius)
    surface_hits, meets = sphere.intersect(camera_point, toward_image)
    if not meets[0]:
        debug(
            f"No simplified glint: the camera's line of sight to the image of the light at {light.position} "
            "misses the cornea"
        )
        return None
    if not eye.point_on_visible_cornea(Position3D(*surface_hits[0])):
        debug(f"No simplified glint: the image of the light at {light.position} is seen off the visible cornea")
        return None

    return cr
