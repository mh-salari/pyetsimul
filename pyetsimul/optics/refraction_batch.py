"""Corneal refraction: where intraocular points appear to a camera through the cornea.

Given a camera, object points behind the cornea, and the corneal surface geometry, each function finds the
point on the cornea where an object's ray bends toward the camera under Snell's law. There is no closed
form, so the refraction direction (single surface) or launch direction (two surfaces) is found numerically.
All N object points are solved together as numpy arrays -- a bisection for the in-plane Snell root and a
Newton step for the out-of-plane (aspheric) and two-surface corrections -- so the whole pupil boundary
refracts in one pass.

``find_refraction_surface_batch`` refracts once, at a single surface. ``find_refraction_stack_batch`` refracts through a stack
of surfaces, such as the posterior and anterior surfaces of a cornea and a tear film. ``trace_path`` follows rays
through a path of surfaces, where each step refracts or reflects them.

The inputs are numpy arrays. ``camera`` is ``(3,)`` and ``objects`` is ``(N, 3)``. A surface is a ``Surface`` object.
Each public function returns ``(points (N, 3), valid (N,))``; rows with no real refraction path hold NaN.
"""

from dataclasses import dataclass
from itertools import starmap

import numpy as np

from .surfaces import SphereSurface, Surface, unit_rows

# The refracting surfaces from the object side outward, each with the refractive index of the medium in front
# of it.
_SurfaceStack = list[tuple[Surface, float]]

_FD = 1e-7  # finite-difference step for the Newton Jacobians
_LAUNCH_ITERATIONS = 40  # most Newton steps in the search for the direction in which a ray leaves an object
_LAUNCH_CONVERGED_MISS = 1e-9  # the search stops for a ray that passes the camera closer than this, in mm
_LAUNCH_ACCEPTED_MISS = 1e-6  # a ray that passes the camera farther than this, in mm, is not a solution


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
    incident: np.ndarray, normal: np.ndarray, n_from: float, n_to: float
) -> tuple[np.ndarray, np.ndarray]:
    """Snell's law in vector form for ``(N, 3)`` rays. Returns (refracted unit dirs, valid).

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
    eta = n_from / n_to
    cos_t_sq = 1.0 - eta * eta * (1.0 - cos_i * cos_i)
    valid = cos_t_sq >= 0.0  # else total internal reflection
    refracted = eta * incident + (eta * cos_i - np.sqrt(np.where(valid, cos_t_sq, 0.0)))[:, None] * n
    return unit_rows(refracted), valid


# ---------------------------------------------------------------------------
# Rays through a path of surfaces
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Refraction:
    """A step of a path at which a ray crosses a surface into another medium.

    Attributes:
        surface: The surface that the ray crosses.
        n_after: Refractive index of the medium behind the surface, on the side the ray leaves it.

    """

    surface: Surface
    n_after: float


@dataclass(frozen=True)
class Reflection:
    """A step of a path at which a surface reflects a ray. The ray stays in the medium it came through.

    Attributes:
        surface: The surface that reflects the ray.

    """

    surface: Surface


def _reflect_direction(incident: np.ndarray, normal: np.ndarray) -> np.ndarray:
    """The law of reflection for ``(N, 3)`` rays. Returns the unit directions of the reflected rays.

    The reflected direction is ``i - 2 (n . i) n``. It is the same for a normal that points to either side of
    the surface.
    """
    return unit_rows(incident - 2.0 * np.einsum("ij,ij->i", normal, incident)[:, None] * normal)


def trace_path(
    origins: np.ndarray, directions: np.ndarray, path: list[Refraction | Reflection], n_start: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Follow ``(N, 3)`` rays through the steps of a path.

    At each step a ray meets the surface of that step, at or in front of the point where it is, and is refracted
    or reflected there. ``n_start`` is the refractive index of the medium that the rays start in. Returns the
    points on the last surface, the directions of the rays after it, and an array that is True for the rays that
    passed every step.

    Two steps in a row must be on different surfaces, because a ray that starts on a surface meets that surface
    where it starts.
    """
    direction = unit_rows(directions)
    point = origins
    n_from = n_start
    valid = np.ones(origins.shape[0], dtype=bool)
    for step in path:
        hit, meets = step.surface.intersect(point, direction)
        normal = step.surface.normal(hit)
        if isinstance(step, Reflection):
            direction = _reflect_direction(direction, normal)
            valid &= meets
        else:
            direction, refracts = _refract_direction(direction, normal, n_from, step.n_after)
            valid = valid & meets & refracts
            n_from = step.n_after
        point = hit
    return point, direction, valid


# ---------------------------------------------------------------------------
# Refraction through a stack of surfaces: the launch direction that reaches the camera
# ---------------------------------------------------------------------------


def find_refraction_stack_batch(
    camera: np.ndarray, objects: np.ndarray, stack: _SurfaceStack, n_start: float
) -> tuple[np.ndarray, np.ndarray]:
    """Exit points on the outermost surface of a stack of refracting surfaces, for ``(N, 3)`` object points.

    ``stack`` lists the surfaces from the object side outward, each with the refractive index of the medium in
    front of it. ``n_start`` is the index of the medium the objects lie in.

    Refraction at more than one surface has no formula for the exit point, so the direction in which a ray
    leaves each object is searched. It is given by a 2D offset in the plane around the straight line from the
    object to the camera. A Newton search with a finite-difference Jacobian moves the offset until the ray
    that leaves the last surface passes through the camera. Returns the exit points, and an array that is True
    where the search found one. The other rows hold NaN.
    """
    n = objects.shape[0]
    path = list(starmap(Refraction, stack))
    base = unit_rows(camera[None, :] - objects)
    up = np.broadcast_to(np.array([0.0, 0.0, 1.0]), base.shape)
    perp_a = _cross(base, up)
    deg = np.linalg.norm(perp_a, axis=-1) < 1e-9  # base parallel to +z: pick another reference axis
    if deg.any():
        perp_a[deg] = _cross(base[deg], np.array([0.0, 1.0, 0.0]))
    perp_a = unit_rows(perp_a)
    perp_b = _cross(base, perp_a)

    def trace(offset: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        launch = base + offset[:, 0:1] * perp_a + offset[:, 1:2] * perp_b
        return trace_path(objects, launch, path, n_start)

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
    ep = np.where(valid[:, None], ep, np.nan)
    return ep, valid


def refract_rays_inward(
    origins: np.ndarray, directions: np.ndarray, stack: _SurfaceStack, n_start: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Trace ``(N, 3)`` rays that arrive from outside inward through a stack of refracting surfaces.

    The inverse of the search in ``find_refraction_stack_batch``, with the same ``stack`` and ``n_start``: the
    rays cross the surfaces in the opposite order, from the medium in front of the outermost surface into the
    medium the objects lie in. Returns (points on the innermost surface, directions behind it, valid).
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

    Each direction points from the centre of the surface to a trial surface point. The residual is zero when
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

    The search has two stages. Stage 1 finds the solution in the plane of the camera, the centre of the surface
    and the object. The direction from the centre to the refraction point is interpolated between the direction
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

    # Stage 1: in-plane Snell root in alpha in [0, 1] by vectorised bisection.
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
    # to the camera-centre-object plane (an arbitrary perpendicular when the two directions are collinear).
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

    On a sphere the refraction point stays in the camera-centre-object plane, so a single 1D solve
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
