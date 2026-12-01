"""Corneal refraction: where intraocular points appear to a camera through the cornea.

Given a camera, object points behind the cornea, and the corneal surface geometry, each function finds the
point on the cornea where an object's ray bends toward the camera under Snell's law. There is no closed
form, so the refraction direction (single surface) or launch direction (two surfaces) is found numerically.
All N object points are solved together as numpy arrays -- a bisection for the in-plane Snell root and a
Newton step for the out-of-plane (aspheric) and two-surface corrections -- so the whole pupil boundary
refracts in one pass.

``find_refraction_surface_batch`` refracts once, at a single surface. ``find_ray_to_camera`` finds the ray from a start
point through a path of surfaces to a camera, such as the path from the pupil through the posterior and anterior
surfaces of a cornea, or the path of a Purkinje image into the eye and out again. ``trace_path`` follows rays
through a path of surfaces, where each step refracts or reflects them, or lets them through an aperture.

The inputs are numpy arrays. ``camera`` is ``(3,)`` and ``objects`` is ``(N, 3)``. A surface is a ``Surface`` object.
Each public function returns ``(N, 3)`` points and an ``(N,)`` array that is True where a ray was found; rows with no
real refraction path hold NaN.
"""

from dataclasses import dataclass
from itertools import starmap

import numpy as np

from .gradient_index import GradientIndex, RefractiveIndex
from .surfaces import PlaneSurface, SphereSurface, Surface, unit_rows

# The refracting surfaces from the object side outward, each with the refractive index of the medium in front
# of it.
_SurfaceStack = list[tuple[Surface, float]]

_FD = 1e-7  # finite-difference step for the Newton Jacobians
_LAUNCH_ITERATIONS = 40  # most Newton steps in the search for the direction in which a ray leaves an object
_LAUNCH_CONVERGED_MISS = 1e-9  # the search stops for a ray that passes the camera closer than this, in mm
_LAUNCH_ACCEPTED_MISS = 1e-6  # a ray that passes the camera farther than this, in mm, is not a solution
_GRADIENT_STEP = 0.1  # length in mm of one step of a ray through a gradient index
_GRADIENT_MAX_PATH = 30.0  # a ray that has not reached the next surface after this length in mm does not reach it
_LANDING_CORRECTIONS = (
    6  # corrections of the length of the last step that place the end of a curved ray on the surface
)
_ON_PLANE_TOLERANCE = 1e-9  # largest distance in mm of a point of an aperture outline from its plane
_MIN_OUTLINE_POINTS = 3  # the fewest points that enclose an opening


def _cross(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Row-wise 3-vector cross product (manual, avoids np.cross axis overhead)."""
    return np.stack(
        [
            a[..., 1] * b[..., 2] - a[..., 2] * b[..., 1],
            a[..., 2] * b[..., 0] - a[..., 0] * b[..., 2],
            a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0],
        ],
        axis=-1,
    )


def _refract_direction(
    incident: np.ndarray, normal: np.ndarray, n_from: float | np.ndarray, n_to: float | np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Snell's law in vector form for ``(N, 3)`` rays. Returns (refracted unit dirs, valid).

    ``n_from`` and ``n_to`` are each one refractive index, or an array with one index for each ray.

    With ``eta = n_from / n_to`` the transmitted direction is
    ``eta i + (eta cos_i - cos_t) n``, where ``cos_t = sqrt(1 - eta^2 (1 - cos_i^2))``. The normal is first
    oriented to face the incident medium so the formula holds whether the ray enters or leaves the surface;
    a negative ``cos_t^2`` is total internal reflection and marks the row invalid.
    """
    n = normal.copy()
    cos_i = -np.einsum("ij,ij->i", incident, n)
    flip = cos_i < 0.0  # orient the normal to face the incident medium
    n[flip] = -n[flip]
    cos_i = np.abs(cos_i)
    eta = np.broadcast_to(np.asarray(n_from / n_to, dtype=float), cos_i.shape)
    cos_t_sq = 1.0 - eta * eta * (1.0 - cos_i * cos_i)
    valid = cos_t_sq >= 0.0  # else total internal reflection
    refracted = eta[:, None] * incident + (eta * cos_i - np.sqrt(np.where(valid, cos_t_sq, 0.0)))[:, None] * n
    return unit_rows(refracted), valid


# ---------------------------------------------------------------------------
# Rays through a path of surfaces
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Refraction:
    """A step of a path at which a ray crosses a surface into another medium.

    Attributes:
        surface: The surface that the ray crosses.
        n_after: The refractive index behind the surface, on the side the ray leaves it. It is one number, or a
            ``GradientIndex`` for an index that changes from point to point.

    """

    surface: Surface
    n_after: RefractiveIndex


@dataclass(frozen=True)
class Reflection:
    """A step of a path at which a surface reflects a ray. The ray stays in the medium it came through.

    Attributes:
        surface: The surface that reflects the ray.

    """

    surface: Surface


@dataclass(frozen=True)
class Aperture:
    """A step of a path at which a ray passes through an opening in a plane, such as the pupil in the iris.

    A ray that meets the plane inside the outline of the opening goes on without bending. A ray that meets it
    outside the outline is stopped.

    Attributes:
        surface: The plane of the opening.
        outline: The outline of the opening, as ``(N, 3)`` points on the plane in their order around it.

    Raises:
        ValueError: If the outline is not an ``(N, 3)`` array of at least 3 points, or a point of it lies off the
            plane.

    """

    surface: PlaneSurface
    outline: np.ndarray

    def __post_init__(self) -> None:
        """Check that the outline lies on the plane, and store it as an array."""
        outline = np.asarray(self.outline, dtype=float)
        if outline.ndim != 2 or outline.shape[1] != 3 or outline.shape[0] < _MIN_OUTLINE_POINTS:
            raise ValueError(
                f"outline must be an (N, 3) array of at least {_MIN_OUTLINE_POINTS} points, got shape {outline.shape}."
            )
        off_plane = np.abs((outline - self.surface.point) @ self.surface.facing)
        if off_plane.max() > _ON_PLANE_TOLERANCE:
            raise ValueError(f"The outline must lie on the plane, but a point lies {off_plane.max():.3g} mm off it.")
        object.__setattr__(self, "outline", outline)

    def contains(self, points: np.ndarray) -> np.ndarray:
        """True for each of ``(M, 3)`` points on the plane that lies inside the outline.

        The points and the outline are written in two directions along the plane. A point lies inside when a line
        from it in one direction crosses the outline an odd number of times.
        """
        facing = self.surface.facing
        helper = np.eye(3)[int(np.argmin(np.abs(facing)))]
        along_a = unit_rows(_cross(facing[None, :], helper[None, :]))[0]
        along_b = _cross(facing[None, :], along_a[None, :])[0]
        axes = np.stack([along_a, along_b], axis=1)
        flat_points = (points - self.surface.point) @ axes
        corners = (self.outline - self.surface.point) @ axes
        x, y = flat_points[:, 0:1], flat_points[:, 1:2]
        x0, y0 = corners[:, 0], corners[:, 1]
        x1, y1 = np.roll(x0, -1), np.roll(y0, -1)
        straddles = (y0 > y) != (y1 > y)
        rise = np.where(y1 != y0, y1 - y0, 1.0)
        crosses = straddles & (x < x0 + (y - y0) * (x1 - x0) / rise)
        return crosses.sum(axis=1) % 2 == 1


PathStep = Refraction | Reflection | Aperture


def _reflect_direction(incident: np.ndarray, normal: np.ndarray) -> np.ndarray:
    """The law of reflection for ``(N, 3)`` rays. Returns the unit directions of the reflected rays.

    The reflected direction is ``i - 2 (n . i) n``. It is the same for a normal that points to either side of
    the surface.
    """
    return unit_rows(incident - 2.0 * np.einsum("ij,ij->i", normal, incident)[:, None] * normal)


def _index_at(refractive_index: RefractiveIndex, points: np.ndarray) -> float | np.ndarray:
    """The value of a refractive index at ``(N, 3)`` points: one number, or one value for each point."""
    if isinstance(refractive_index, GradientIndex):
        return refractive_index.index(points)
    return refractive_index


def _change_of_ray_vector(gradient_index: GradientIndex, points: np.ndarray) -> np.ndarray:
    """The right side ``n grad(n)`` of the ray equation ``dT/dt = n grad(n)``, at ``(N, 3)`` points."""
    return gradient_index.index(points)[:, None] * gradient_index.gradient(points)


def _runge_kutta_nystrom_step(
    gradient_index: GradientIndex, points: np.ndarray, ray_vectors: np.ndarray, step: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Advance rays in a gradient index by one step of the fourth-order Runge-Kutta-Nyström method.

    A ray is described by its point r and its ray vector T, which is its unit direction times the refractive index.
    With a parameter t that grows by ``ds / n`` along the path, the ray equation ``d/ds (n dr/ds) = grad(n)`` becomes
    ``d^2 r / dt^2 = n grad(n)`` with ``T = dr/dt`` (Sharma et al., 1982, Eqs. 1 to 4). Its right side does not
    depend on T, so a step of fourth order needs the gradient at three points. The step follows Eqs. 11 to 13 of
    Sharma et al. (1982). ``step`` is the increase of t for each ray.
    """
    h = step[:, None]
    a = h * _change_of_ray_vector(gradient_index, points)
    b = h * _change_of_ray_vector(gradient_index, points + 0.5 * h * ray_vectors + 0.125 * h * a)
    c = h * _change_of_ray_vector(gradient_index, points + h * ray_vectors + 0.5 * h * b)
    return points + h * (ray_vectors + (a + 2.0 * b) / 6.0), ray_vectors + (a + 4.0 * b + c) / 6.0


def _classical_runge_kutta_step(
    gradient_index: GradientIndex, points: np.ndarray, ray_vectors: np.ndarray, step: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Advance rays in a gradient index by one step of the classical fourth-order Runge-Kutta method.

    The ray equation is written as the two first-order equations ``dr/dt = T`` and ``dT/dt = n grad(n)``, with r, T
    and t as in ``_runge_kutta_nystrom_step``. Each step advances both equations together and needs the gradient at
    four points. ``step`` is the increase of t for each ray.
    """
    h = step[:, None]
    k1_r, k1_t = ray_vectors, _change_of_ray_vector(gradient_index, points)
    k2_r, k2_t = ray_vectors + 0.5 * h * k1_t, _change_of_ray_vector(gradient_index, points + 0.5 * h * k1_r)
    k3_r, k3_t = ray_vectors + 0.5 * h * k2_t, _change_of_ray_vector(gradient_index, points + 0.5 * h * k2_r)
    k4_r, k4_t = ray_vectors + h * k3_t, _change_of_ray_vector(gradient_index, points + h * k3_r)
    return (
        points + h / 6.0 * (k1_r + 2.0 * k2_r + 2.0 * k3_r + k4_r),
        ray_vectors + h / 6.0 * (k1_t + 2.0 * k2_t + 2.0 * k3_t + k4_t),
    )


# The methods that advance a ray through a gradient index by one step, under the names that select them.
_GRADIENT_STEPS = {
    "runge_kutta_nystrom": _runge_kutta_nystrom_step,
    "classical_runge_kutta": _classical_runge_kutta_step,
}
GRADIENT_METHODS = tuple(_GRADIENT_STEPS)
DEFAULT_GRADIENT_METHOD = "runge_kutta_nystrom"


def _check_gradient_method(method: str) -> None:
    """Raise a ValueError if ``method`` names no method for a step through a gradient index."""
    if method not in _GRADIENT_STEPS:
        raise ValueError(f"gradient_method must be one of {GRADIENT_METHODS}, got {method!r}.")


def _crossing_between(surface: Surface, starts: np.ndarray, ends: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Where the straight line from each start to its end crosses a surface, and whether it crosses it."""
    chords = ends - starts
    points, meets = surface.intersect(starts, chords)
    within = np.linalg.norm(points - starts, axis=1) <= np.linalg.norm(chords, axis=1)
    return points, meets & within


def follow_rays_in_gradient(
    origins: np.ndarray,
    directions: np.ndarray,
    gradient_index: GradientIndex,
    surface: Surface,
    *,
    gradient_method: str = DEFAULT_GRADIENT_METHOD,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Follow ``(N, 3)`` rays through a gradient index until they reach a surface.

    A ray curves where the refractive index changes. It is advanced in steps of ``_GRADIENT_STEP`` until a step crosses the
    surface. The length of that last step is then corrected until it ends on the surface. Returns the points on
    the surface, the unit directions of the rays there, and an array that is True for the rays that reach the
    surface within ``_GRADIENT_MAX_PATH``. ``gradient_method`` names the method of each step, one of
    ``GRADIENT_METHODS``.

    Raises:
        ValueError: If ``gradient_method`` is not one of ``GRADIENT_METHODS``.

    """
    _check_gradient_method(gradient_method)
    advance = _GRADIENT_STEPS[gradient_method]
    count = origins.shape[0]
    points = np.array(origins, dtype=float)
    ray_vectors = gradient_index.index(points)[:, None] * unit_rows(directions)
    last_points, last_vectors, last_step = points.copy(), ray_vectors.copy(), np.zeros(count)
    travelling = np.ones(count, dtype=bool)
    reaches = np.zeros(count, dtype=bool)
    for _ in range(round(_GRADIENT_MAX_PATH / _GRADIENT_STEP)):
        if not travelling.any():
            break
        step = _GRADIENT_STEP / gradient_index.index(points)
        new_points, new_vectors = advance(gradient_index, points, ray_vectors, step)
        _, crosses = _crossing_between(surface, points, new_points)
        arrives = travelling & crosses
        last_points[arrives], last_vectors[arrives], last_step[arrives] = (
            points[arrives],
            ray_vectors[arrives],
            step[arrives],
        )
        reaches |= arrives
        travelling &= ~crosses
        points = np.where(travelling[:, None], new_points, points)
        ray_vectors = np.where(travelling[:, None], new_vectors, ray_vectors)

    # The last step ends behind the surface. Its length is corrected until it ends on the surface: the straight
    # line from the start of the step through its end meets the surface at some distance, and the step is scaled
    # by that distance over its own length. A step is nearly straight, so a few corrections are enough.
    fraction = np.ones(count)
    for _ in range(_LANDING_CORRECTIONS):
        end_points, _ = advance(gradient_index, last_points, last_vectors, fraction * last_step)
        chords = end_points - last_points
        on_surface, meets = surface.intersect(last_points, chords)
        chord_length = np.linalg.norm(chords, axis=1)
        to_surface = np.linalg.norm(on_surface - last_points, axis=1)
        correctable = meets & (chord_length > 0.0)
        fraction = np.where(correctable, fraction * to_surface / np.where(correctable, chord_length, 1.0), fraction)
    end_points, end_vectors = advance(gradient_index, last_points, last_vectors, fraction * last_step)
    on_surface, meets = surface.intersect(last_points, end_points - last_points)
    return on_surface, unit_rows(end_vectors), reaches & meets


def trace_path(
    origins: np.ndarray,
    directions: np.ndarray,
    path: list[PathStep],
    n_start: RefractiveIndex,
    *,
    gradient_method: str = DEFAULT_GRADIENT_METHOD,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Follow ``(N, 3)`` rays through the steps of a path.

    At each step a ray meets the surface of that step, at or in front of the point where it is, and is refracted
    or reflected there, or passes an aperture. ``n_start`` is the refractive index where the rays start. A
    refractive index is one number, or a ``GradientIndex``, in which a ray curves on its way to the next surface.
    Returns the points on the last surface, the directions of the rays after it, and an array that is True for the
    rays that passed every step.

    Two steps in a row must be on different surfaces, because a ray that starts on a surface meets that surface
    where it starts. ``gradient_method`` names the method by which a ray is advanced through a gradient index, one
    of ``GRADIENT_METHODS``.

    Raises:
        ValueError: If ``gradient_method`` is not one of ``GRADIENT_METHODS``.

    """
    _check_gradient_method(gradient_method)
    direction = unit_rows(directions)
    point = origins
    n_current = n_start
    valid = np.ones(origins.shape[0], dtype=bool)
    for step in path:
        if isinstance(n_current, GradientIndex):
            hit, direction, meets = follow_rays_in_gradient(
                point, direction, n_current, step.surface, gradient_method=gradient_method
            )
        else:
            hit, meets = step.surface.intersect(point, direction)
        if isinstance(step, Aperture):
            valid = valid & meets & step.contains(hit)
        elif isinstance(step, Reflection):
            direction = _reflect_direction(direction, step.surface.normal(hit))
            valid &= meets
        else:
            direction, refracts = _refract_direction(
                direction, step.surface.normal(hit), _index_at(n_current, hit), _index_at(step.n_after, hit)
            )
            valid = valid & meets & refracts
            n_current = step.n_after
        point = hit
    return point, direction, valid


# ---------------------------------------------------------------------------
# Refraction through a stack of surfaces: the launch direction that reaches the camera
# ---------------------------------------------------------------------------


def find_ray_to_camera(
    starts: np.ndarray,
    first_directions: np.ndarray,
    path: list[Refraction | Reflection],
    n_start: RefractiveIndex,
    camera: np.ndarray,
    *,
    gradient_method: str = DEFAULT_GRADIENT_METHOD,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The rays that leave ``(N, 3)`` start points, follow a path of surfaces and reach a camera.

    A path of more than one surface has no formula for the direction in which a ray must leave its start point,
    so that direction is searched. It is given by a 2D offset in the plane perpendicular to the first guess in
    ``first_directions``. A Newton search with a finite-difference Jacobian moves the offset until the ray that
    leaves the last surface of the path passes through the camera. ``n_start`` is the refractive index where the
    rays start, and ``gradient_method`` names the method for a gradient index on the path.

    The path has no aperture, because a stopped ray gives the search no direction to move in. A ray that the
    search finds can be traced through apertures afterward with ``trace_path``.

    Returns the points on the last surface, the unit directions in which the rays leave their start points, and
    an array that is True where the search found a ray. The other rows hold NaN.

    Raises:
        ValueError: If the path has an aperture.

    """
    if any(isinstance(step, Aperture) for step in path):
        raise ValueError("find_ray_to_camera takes a path without apertures. Trace the found rays through them.")
    n = starts.shape[0]
    base = unit_rows(first_directions)
    up = np.broadcast_to(np.array([0.0, 0.0, 1.0]), base.shape)
    perp_a = _cross(base, up)
    deg = np.linalg.norm(perp_a, axis=-1) < 1e-9  # base parallel to +z: pick another reference axis
    if deg.any():
        perp_a[deg] = _cross(base[deg], np.array([0.0, 1.0, 0.0]))
    perp_a = unit_rows(perp_a)
    perp_b = _cross(base, perp_a)

    def launch(offset: np.ndarray) -> np.ndarray:
        return base + offset[:, 0:1] * perp_a + offset[:, 1:2] * perp_b

    def trace(offset: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        return trace_path(starts, launch(offset), path, n_start, gradient_method=gradient_method)

    def residual(offset: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        # Two components of the exit ray's closest-approach miss to the camera, in a frame fixed to the ray.
        ep, edir, ok = trace(offset)
        rel = camera[None, :] - ep
        miss = rel - np.einsum("ij,ij->i", rel, edir)[:, None] * edir
        across = unit_rows(_cross(edir, perp_a))
        r = np.stack([np.einsum("ij,ij->i", miss, across), np.einsum("ij,ij->i", miss, _cross(edir, across))], -1)
        r = np.where(ok[:, None], r, 1e3)  # a ray that fails to get through is pushed far from the root
        return r, ok

    offset = np.zeros((n, 2))
    active = np.ones(n, dtype=bool)
    for _ in range(_LAUNCH_ITERATIONS):
        r, _ok = residual(offset)
        done = np.linalg.norm(r, axis=-1) < _LAUNCH_CONVERGED_MISS
        active &= ~done
        if not active.any():
            break
        # Finite-difference Jacobian J[:, :, j] = d residual / d offset_j, then a 2x2 solve per object.
        jac = np.empty((n, 2, 2))
        for j in range(2):
            step = np.zeros((n, 2))
            step[:, j] = _FD
            jac[:, :, j] = (residual(offset + step)[0] - r) / _FD
        det = jac[:, 0, 0] * jac[:, 1, 1] - jac[:, 0, 1] * jac[:, 1, 0]
        solvable = active & (np.abs(det) > 1e-30)
        safe_det = np.where(solvable, det, 1.0)  # avoid 0/0 on singular rows; their step stays zero
        delta = np.zeros((n, 2))
        inv00, inv11 = jac[:, 1, 1], jac[:, 0, 0]
        inv01, inv10 = -jac[:, 0, 1], -jac[:, 1, 0]
        d0 = (inv00 * r[:, 0] + inv01 * r[:, 1]) / safe_det
        d1 = (inv10 * r[:, 0] + inv11 * r[:, 1]) / safe_det
        delta[solvable, 0] = -d0[solvable]
        delta[solvable, 1] = -d1[solvable]
        offset += delta

    ep, _edir, ok = trace(offset)
    r, _ = residual(offset)
    valid = ok & (np.linalg.norm(r, axis=-1) < _LAUNCH_ACCEPTED_MISS)
    return np.where(valid[:, None], ep, np.nan), np.where(valid[:, None], unit_rows(launch(offset)), np.nan), valid


def refract_rays_inward(
    origins: np.ndarray, directions: np.ndarray, stack: _SurfaceStack, n_start: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Trace ``(N, 3)`` rays that arrive from outside inward through a stack of refracting surfaces.

    The inverse of the outward path from a pupil point, with the same ``stack`` and ``n_start``: the rays cross
    the surfaces in the opposite order, from the medium in front of the outermost surface into the medium the
    objects lie in. Returns (points on the innermost surface, directions behind it, valid).
    """
    surfaces = [surface for surface, _n_in_front in stack]
    # The medium behind each surface is the one in front of the next surface inward, and n_start for the innermost.
    n_behind = [n_start, *(n_in_front for _surface, n_in_front in stack[:-1])]
    inward = list(starmap(Refraction, zip(reversed(surfaces), reversed(n_behind), strict=True)))
    return trace_path(origins, directions, inward, stack[-1][1])


# ---------------------------------------------------------------------------
# Single-surface refraction
# ---------------------------------------------------------------------------


def _snell_residual(
    direction: np.ndarray,
    camera: np.ndarray,
    objects: np.ndarray,
    surface: Surface,
    n_out: float,
    n_inside: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Snell residual ``n_out sin θ_cam - n_inside sin θ_obj`` for candidate refraction directions.

    Each direction points from the center of the surface to a trial surface point. The residual is zero when
    the incidence and transmission angles at that point satisfy Snell's law for the path from the object to the
    camera. Also returns the surface point, normal, and the two ray directions for the caller's Newton step.
    """
    point, ok = surface.point_along(direction)
    normal = surface.normal(point)
    d_obj = unit_rows(point - objects)
    d_cam = unit_rows(camera[None, :] - point)
    cos_cam = np.einsum("ij,ij->i", normal, d_cam)
    cos_obj = -np.einsum("ij,ij->i", normal, d_obj)
    sin_cam = np.sqrt(np.maximum(0.0, 1.0 - cos_cam * cos_cam))
    sin_obj = np.sqrt(np.maximum(0.0, 1.0 - cos_obj * cos_obj))
    return n_out * sin_cam - n_inside * sin_obj, point, normal, d_obj, d_cam, ok


def find_refraction_surface_batch(
    camera: np.ndarray,
    objects: np.ndarray,
    surface: Surface,
    n_outside: float,
    n_inside: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Refraction points on a single surface for ``(N, 3)`` object points.

    The search has two stages. Stage 1 finds the solution in the plane of the camera, the center of the surface
    and the object. The direction from the center to the refraction point is interpolated between the direction
    to the object and the direction to the camera by ``alpha in [0, 1]``. The Snell residual changes sign once
    over this range, so a bisection finds its root on the surface itself. Stage 2 is for a surface that is not
    a sphere, where the refraction point leaves that plane slightly. A 2D Newton search in ``(alpha, beta)``
    adds an offset ``beta`` out of the plane along ``perp``, and brings both the Snell residual and the
    coplanarity residual ``normal . (d_obj x d_cam)`` to zero.

    On a sphere the refraction point stays in the plane, so a sphere takes stage 1 only.
    """
    if isinstance(surface, SphereSurface):
        return _find_refraction_sphere_batch(camera, objects, surface, n_outside, n_inside)
    center = surface.center
    to_cam = unit_rows((camera - center)[None, :].repeat(objects.shape[0], 0))
    to_obj = unit_rows(objects - center)

    def direction(alpha: np.ndarray, beta: np.ndarray, perp: np.ndarray | float) -> np.ndarray:
        return to_cam * alpha[:, None] + to_obj * (1.0 - alpha)[:, None] + perp * beta[:, None]

    def snell(alpha: np.ndarray) -> np.ndarray:
        return _snell_residual(
            direction(alpha, np.zeros_like(alpha), 0.0), camera, objects, surface, n_outside, n_inside
        )[0]

    # Stage 1: in-plane Snell root in alpha in [0, 1] by vectorized bisection.
    lo = np.zeros(objects.shape[0])
    hi = np.ones(objects.shape[0])
    f_lo = snell(lo)
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        f_mid = snell(mid)
        left = np.sign(f_mid) == np.sign(f_lo)
        lo = np.where(left, mid, lo)
        f_lo = np.where(left, f_mid, f_lo)
        hi = np.where(left, hi, mid)
    alpha = 0.5 * (lo + hi)

    # Stage 2: 2D Newton in (alpha, beta) for the out-of-plane correction. perp spans the direction normal
    # to the camera-center-object plane (an arbitrary perpendicular when the two directions are collinear).
    perp = _cross(to_cam, to_obj)
    pn = np.linalg.norm(perp, axis=-1)
    bad = pn < 1e-15
    if bad.any():
        arb = np.where((np.abs(to_cam[:, 0]) < 0.9)[:, None], np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0]))
        perp[bad] = _cross(to_cam[bad], arb[bad])
    perp = unit_rows(perp)
    beta = np.zeros(objects.shape[0])

    def residual2(alpha: np.ndarray, beta: np.ndarray) -> np.ndarray:
        snell_r, _p, normal, d_obj, d_cam, _ok = _snell_residual(
            direction(alpha, beta, perp), camera, objects, surface, n_outside, n_inside
        )
        coplanar = np.einsum("ij,ij->i", normal, _cross(d_obj, d_cam))
        return np.stack([snell_r, coplanar], -1)

    for _ in range(20):
        r = residual2(alpha, beta)
        if np.max(np.abs(r)) < 1e-12:
            break
        r_a = (residual2(alpha + _FD, beta) - r) / _FD
        r_b = (residual2(alpha, beta + _FD) - r) / _FD
        det = r_a[:, 0] * r_b[:, 1] - r_b[:, 0] * r_a[:, 1]
        ok = np.abs(det) > 1e-30
        d_alpha = np.where(ok, -(r_b[:, 1] * r[:, 0] - r_b[:, 0] * r[:, 1]) / det, 0.0)
        d_beta = np.where(ok, -(-r_a[:, 1] * r[:, 0] + r_a[:, 0] * r[:, 1]) / det, 0.0)
        alpha += d_alpha
        beta += d_beta

    point, ok = surface.point_along(direction(alpha, beta, perp))
    valid = ok & (np.max(np.abs(residual2(alpha, beta)), axis=-1) < 1e-6)
    return np.where(valid[:, None], point, np.nan), valid


def _find_refraction_sphere_batch(
    camera: np.ndarray, objects: np.ndarray, sphere: SphereSurface, n_outside: float, n_sphere: float
) -> tuple[np.ndarray, np.ndarray]:
    """Refraction points on a single sphere surface for ``(N, 3)`` object points.

    On a sphere the refraction point stays in the camera-center-object plane, so a single 1D solve
    suffices: ``alpha in [0, 1]`` interpolates the surface normal between the to-object and to-camera
    directions, and the Snell residual is monotonic and sign-changing in alpha, so a bracketed bisection
    finds the unique root.
    """
    center, radius = sphere.center, sphere.radius
    to_cam = unit_rows((camera - center)[None, :].repeat(objects.shape[0], 0))
    to_obj = unit_rows(objects - center)

    def snell(a: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        normal = unit_rows(to_cam * a[:, None] + to_obj * (1.0 - a)[:, None])
        surface = center + radius * normal
        c2s = unit_rows(camera[None, :] - surface)
        s2o = unit_rows(surface - objects)
        cos_c = np.einsum("ij,ij->i", normal, c2s)
        cos_o = np.einsum("ij,ij->i", normal, s2o)
        sin_c = np.sqrt(np.maximum(0.0, 1.0 - cos_c * cos_c))
        sin_o = np.sqrt(np.maximum(0.0, 1.0 - cos_o * cos_o))
        return n_outside * sin_c - n_sphere * sin_o, surface

    lo = np.zeros(objects.shape[0])
    hi = np.ones(objects.shape[0])
    f_lo = snell(lo)[0]
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        f_mid = snell(mid)[0]
        left = np.sign(f_mid) == np.sign(f_lo)
        lo = np.where(left, mid, lo)
        f_lo = np.where(left, f_mid, f_lo)
        hi = np.where(left, hi, mid)
    a = 0.5 * (lo + hi)
    f, surface = snell(a)
    valid = np.abs(f) < 1e-6
    return np.where(valid[:, None], surface, np.nan), valid
