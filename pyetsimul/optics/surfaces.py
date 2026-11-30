"""Surfaces of the eye that light rays cross."""

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass, field, replace

import numpy as np

# The three coordinates of one point or of one direction, in plain numbers.
Triple = tuple[float, float, float]

_MIN_RAY_PARAMETER = 1e-12  # a crossing nearer to the start of a ray than this distance is the start itself
# A ray that starts on a surface meets that surface at its origin. Rounding can place that crossing a little
# behind the origin, so a crossing less than this distance in mm behind the origin counts as at the origin.
_ORIGIN_TOLERANCE = 1e-9
_MIN_GRADIENT_LENGTH = 1e-15  # a gradient shorter than this is zero and gives no normal
_MIN_QUADRATIC_COEFFICIENT = 1e-14  # below this size the t^2 term of a ray's equation is 0 and the equation is linear
_ROTATION_TOLERANCE = 1e-9  # a matrix is a rotation when it times its transpose is this close to the identity


def unit_rows(vectors: np.ndarray) -> np.ndarray:
    """Scale each row of an ``(N, 3)`` array to length 1. A row of zeros stays as it is."""
    lengths = np.linalg.norm(vectors, axis=-1, keepdims=True)
    return vectors / np.where(lengths > 0.0, lengths, 1.0)


# ---------------------------------------------------------------------------
# The surface type
# ---------------------------------------------------------------------------


class Surface(ABC):
    """A surface of the eye that light rays cross.

    A surface answers three questions for many rays at once: where a ray meets it, which way it faces at a
    point, and which of its points lies in a given direction from its center. Points and directions are
    ``(N, 3)`` arrays in mm, with one row for each ray.

    The two methods that end in ``_one`` answer the last two questions for a single ray, in plain numbers. A search
    that follows one ray at a time is faster with them.

    Attributes:
        center: The center of the surface, as an array of 3 numbers in mm.

    """

    center: np.ndarray

    @abstractmethod
    def intersect(self, origins: np.ndarray, directions: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Find where each ray first meets the surface, at or in front of its origin.

        Returns the points, and an array that is True for the rays that meet the surface.
        """

    @abstractmethod
    def normal(self, points: np.ndarray) -> np.ndarray:
        """Unit normals of the surface at the given points, pointing away from its center."""

    @abstractmethod
    def point_along(self, directions: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Find the point of the surface that lies in each direction from its center.

        Returns the points, and an array that is True where the direction meets the surface.
        """

    @abstractmethod
    def normal_one(self, point: Triple) -> Triple:
        """Unit normal of the surface at one point, pointing away from its center."""

    @abstractmethod
    def point_along_one(self, direction: Triple) -> Triple | None:
        """Find the point of the surface that lies in one direction from its center.

        Returns None where the direction does not meet the surface.
        """

    @abstractmethod
    def shifted(self, offset: np.ndarray) -> "Surface":
        """The same surface, moved by an offset of 3 numbers in mm."""


# ---------------------------------------------------------------------------
# Sphere
# ---------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class SphereSurface(Surface):
    """A sphere.

    Attributes:
        center: The center of the sphere, as an array of 3 numbers in mm.
        radius: The radius of the sphere in mm.

    """

    center: np.ndarray
    radius: float
    _center_xyz: Triple = field(init=False, repr=False)

    def __post_init__(self) -> None:
        """Store the center as an array of floats, and as plain numbers for the methods for a single ray."""
        object.__setattr__(self, "center", np.asarray(self.center, dtype=float))
        object.__setattr__(self, "_center_xyz", tuple(float(value) for value in self.center))

    def intersect(self, origins: np.ndarray, directions: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Find where each ray first meets the sphere, at or in front of its origin.

        Returns the points, and an array that is True for the rays that meet the sphere.
        """
        d = unit_rows(directions)
        from_center = origins - self.center
        b = 2.0 * np.einsum("ij,ij->i", from_center, d)
        c = np.einsum("ij,ij->i", from_center, from_center) - self.radius * self.radius
        discriminant = b * b - 4.0 * c  # the coefficient of t^2 is 1 for a direction of length 1
        meets = discriminant >= 0.0
        root = np.sqrt(np.where(meets, discriminant, 0.0))
        t1 = (-b - root) / 2.0
        t2 = (-b + root) / 2.0
        nearer, farther = np.minimum(t1, t2), np.maximum(t1, t2)
        t = np.where(nearer >= -_ORIGIN_TOLERANCE, nearer, farther)
        return origins + t[:, None] * d, meets & (farther >= -_ORIGIN_TOLERANCE)

    def normal(self, points: np.ndarray) -> np.ndarray:
        """Unit normals of the sphere at the given points, pointing away from its center."""
        return unit_rows(points - self.center)

    def point_along(self, directions: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Find the point of the sphere that lies in each direction from its center.

        Returns the points, and an array that is True for every direction, because each one meets the sphere.
        """
        d = unit_rows(directions)
        return self.center + self.radius * d, np.ones(d.shape[0], dtype=bool)

    def normal_one(self, point: Triple) -> Triple:
        """Unit normal of the sphere at one point, pointing away from its center."""
        cx, cy, cz = self._center_xyz
        nx, ny, nz = point[0] - cx, point[1] - cy, point[2] - cz
        length = math.sqrt(nx * nx + ny * ny + nz * nz)
        return nx / length, ny / length, nz / length

    def point_along_one(self, direction: Triple) -> Triple | None:
        """Find the point of the sphere that lies in one direction from its center.

        Returns None for a direction of length 0.
        """
        dx, dy, dz = direction
        length = math.sqrt(dx * dx + dy * dy + dz * dz)
        if not length > 0.0:
            return None
        cx, cy, cz = self._center_xyz
        return (
            cx + self.radius * (dx / length),
            cy + self.radius * (dy / length),
            cz + self.radius * (dz / length),
        )

    def shifted(self, offset: np.ndarray) -> "SphereSurface":
        """The same sphere, moved by an offset of 3 numbers in mm."""
        return replace(self, center=self.center + np.asarray(offset, dtype=float))


# ---------------------------------------------------------------------------
# Conic
# ---------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class ConicSurface(Surface):
    """A conic surface about an axis along z.

    With x, y and z measured from the apex, the surface is
    ``axx x^2 + ayy y^2 + 2 axy x y + (1 + k) z^2 - 2 R z = 0``. With a positive R the surface curves from its
    apex toward +z, and with a negative R toward -z. With ``axx = ayy = 1`` and ``axy = 0`` the surface is the
    same all round its axis. Other values make it toric. Its two principal meridians then have the apex radii
    ``R / axx`` and ``R / ayy``, and ``axy`` turns them about the axis.

    For k above -1 the surface is an ellipsoid, for k of -1 a paraboloid and for k below -1 a hyperboloid. The
    equation of a hyperboloid has a second branch on the other side of the apex. Only the branch through the apex
    is the surface. An ellipsoid is closed, so a ray that comes from behind meets its far half first.

    Attributes:
        apex: The apex of the conic, as an array of 3 numbers in mm.
        radius: The radius of curvature R at the apex, in mm.
        conic_constant: The conic constant k. It is 0 for a sphere, negative for a surface that flattens away
            from the apex, and positive for one that steepens.
        axx: Coefficient of x^2.
        ayy: Coefficient of y^2.
        axy: Coefficient of x y.
        diameter: Diameter of the surface in mm, measured across its axis, or None for a surface without a
            boundary. A ray that reaches the surface outside this diameter does not intersect it. An ellipsoid
            with a diameter is also limited to the cap between its apex and its widest point.
        center: The point that ``point_along`` takes its directions from. For k above -1 it is the center of the
            ellipsoid, ``R / (1 + k)`` from the apex. A paraboloid and a hyperboloid have no such center, and for
            them it is the center of curvature at the apex, R from the apex.

    Raises:
        ValueError: If the radius is 0 or not finite, or the diameter is not above 0.

    """

    apex: np.ndarray
    radius: float
    conic_constant: float
    axx: float = 1.0
    ayy: float = 1.0
    axy: float = 0.0
    diameter: float | None = None
    center: np.ndarray = field(init=False)
    _apex_xyz: Triple = field(init=False, repr=False)
    # Distance from the apex to ``center`` along z, with the sign of the radius.
    _center_depth: float = field(init=False, repr=False)

    def __post_init__(self) -> None:
        """Check the radius, and store the apex as an array and as plain numbers, and the center."""
        if not (math.isfinite(self.radius) and abs(self.radius) > 0.0):
            raise ValueError(f"radius must be a finite number other than 0, got {self.radius}.")
        if self.diameter is not None and not self.diameter > 0.0:
            raise ValueError(f"diameter must be above 0 mm, got {self.diameter}.")
        apex = np.asarray(self.apex, dtype=float)
        one_plus_k = 1.0 + self.conic_constant
        center_depth = self.radius / one_plus_k if one_plus_k > 0.0 else self.radius
        object.__setattr__(self, "apex", apex)
        object.__setattr__(self, "_apex_xyz", tuple(float(value) for value in apex))
        object.__setattr__(self, "_center_depth", center_depth)
        object.__setattr__(self, "center", apex + np.array([0.0, 0.0, center_depth]))

    def _coefficients(self, ox, oy, oz, dx, dy, dz):  # noqa: ANN001, ANN202
        """Coefficients a, b and c of ``a t^2 + b t + c = 0`` for a ray.

        A point ``origin + t direction`` lies on the surface where t solves this equation. ``(ox, oy, oz)`` is
        the origin of the ray measured from the apex, and ``(dx, dy, dz)`` is its direction. Each argument is a
        number, or an array with one value for each ray.
        """
        k = self.conic_constant
        a = self.axx * dx * dx + self.ayy * dy * dy + 2.0 * self.axy * dx * dy + (1.0 + k) * dz * dz
        b = 2.0 * (
            self.axx * ox * dx
            + self.ayy * oy * dy
            + self.axy * (ox * dy + oy * dx)
            + (1.0 + k) * oz * dz
            - self.radius * dz
        )
        c = (
            self.axx * ox * ox
            + self.ayy * oy * oy
            + 2.0 * self.axy * ox * oy
            + (1.0 + k) * oz * oz
            - 2.0 * self.radius * oz
        )
        return a, b, c

    def _gradient(self, ox, oy, oz):  # noqa: ANN001, ANN202
        """The three components of the gradient of the left side of the surface equation at a point.

        ``(ox, oy, oz)`` is the point measured from the apex. Each argument is a number, or an array with one
        value for each point.
        """
        return (
            2.0 * (self.axx * ox + self.axy * oy),
            2.0 * (self.ayy * oy + self.axy * ox),
            2.0 * (1.0 + self.conic_constant) * oz - 2.0 * self.radius,
        )

    def _is_on_surface(self, x, y, z):  # noqa: ANN001, ANN202
        """Whether a point that solves the equation belongs to the surface. ``(x, y, z)`` is measured from the apex.

        A hyperboloid has two branches, on either side of the plane ``z = R / (1 + k)``, and only the branch
        through the apex is the surface. A surface with a diameter is limited to the points within half the
        diameter of its axis, and an ellipsoid with a diameter is also limited to the cap between its apex and
        its widest point, which lies in the plane ``z = R / (1 + k)``. Each argument is an array with one value
        for each point.
        """
        one_plus_k = 1.0 + self.conic_constant
        belongs = np.ones(np.shape(z), dtype=bool)
        if one_plus_k < 0.0:
            belongs &= (z - self.radius / one_plus_k) * self.radius > 0.0
        if self.diameter is not None:
            if one_plus_k > 0.0:
                belongs &= (z - self.radius / one_plus_k) * self.radius <= 0.0
            belongs &= x * x + y * y <= 0.25 * self.diameter * self.diameter
        return belongs

    def _is_on_surface_one(self, x: float, y: float, z: float) -> bool:
        """Whether one point that solves the equation belongs to the surface, in plain numbers."""
        one_plus_k = 1.0 + self.conic_constant
        if one_plus_k < 0.0 and not (z - self.radius / one_plus_k) * self.radius > 0.0:
            return False
        if self.diameter is None:
            return True
        if one_plus_k > 0.0 and not (z - self.radius / one_plus_k) * self.radius <= 0.0:
            return False
        return x * x + y * y <= 0.25 * self.diameter * self.diameter

    @staticmethod
    def _ray_parameters(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """The nearer and the farther solution of ``a t^2 + b t + c = 0`` for each ray, and whether it has one.

        Where ``a`` is 0 the equation has the one solution ``-c / b``, which is then both the nearer and the
        farther one. A ray along the axis of a paraboloid is such a ray.
        """
        discriminant = b * b - 4.0 * a * c
        is_linear = np.abs(a) < _MIN_QUADRATIC_COEFFICIENT
        has_solution = np.where(is_linear, np.abs(b) > 0.0, discriminant >= 0.0)
        root = np.sqrt(np.where(discriminant >= 0.0, discriminant, 0.0))
        two_a = np.where(is_linear, 1.0, 2.0 * a)
        linear = -c / np.where(np.abs(b) > 0.0, b, 1.0)
        t1 = np.where(is_linear, linear, (-b - root) / two_a)
        t2 = np.where(is_linear, linear, (-b + root) / two_a)
        return np.minimum(t1, t2), np.maximum(t1, t2), has_solution

    def _first_crossing(self, origin: tuple, direction: tuple, min_t: float) -> tuple[np.ndarray, np.ndarray]:
        """The parameter t of the first crossing of each ray with the surface.

        ``origin`` holds the three coordinates of the ray origins measured from the apex, and ``direction`` the
        three components of the ray directions, each as an array with one value for each ray. A crossing counts
        when its t is at least ``min_t``. Returns t, and an array that is True for the rays that have such a
        crossing.
        """
        ox, oy, oz = origin
        dx, dy, dz = direction
        nearer, farther, has_solution = self._ray_parameters(*self._coefficients(ox, oy, oz, dx, dy, dz))
        nearer_counts = (
            has_solution
            & (nearer >= min_t)
            & self._is_on_surface(ox + nearer * dx, oy + nearer * dy, oz + nearer * dz)
        )
        farther_counts = (
            has_solution
            & (farther >= min_t)
            & self._is_on_surface(ox + farther * dx, oy + farther * dy, oz + farther * dz)
        )
        return np.where(nearer_counts, nearer, farther), nearer_counts | farther_counts

    def intersect(self, origins: np.ndarray, directions: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Find where each ray first meets the conic, at or in front of its origin.

        Returns the points, and an array that is True for the rays that meet the conic.
        """
        d = unit_rows(directions)
        from_apex = origins - self.apex
        t, meets = self._first_crossing(
            (from_apex[:, 0], from_apex[:, 1], from_apex[:, 2]), (d[:, 0], d[:, 1], d[:, 2]), -_ORIGIN_TOLERANCE
        )
        return origins + t[:, None] * d, meets

    def normal(self, points: np.ndarray) -> np.ndarray:
        """Unit normals of the conic at the given points, pointing away from its center.

        The normal is the gradient of the left side of the surface equation.
        """
        gradient = np.stack(
            self._gradient(points[:, 0] - self.apex[0], points[:, 1] - self.apex[1], points[:, 2] - self.apex[2]),
            axis=-1,
        )
        length = np.linalg.norm(gradient, axis=-1, keepdims=True)
        normal = gradient / np.where(length > 0.0, length, 1.0)
        # The gradient is zero only at the center of an ellipsoid, which is not on the surface. A point there
        # gets the direction of the axis.
        normal[length[:, 0] < _MIN_GRADIENT_LENGTH] = np.array([0.0, 0.0, 1.0])
        return normal

    def point_along(self, directions: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Find the point of the conic that lies in each direction from its center.

        Returns the points, and an array that is True where the direction meets the conic.
        """
        d = unit_rows(directions)
        zeros = np.zeros(d.shape[0])
        t, meets = self._first_crossing(
            (zeros, zeros, zeros + self._center_depth), (d[:, 0], d[:, 1], d[:, 2]), _MIN_RAY_PARAMETER
        )
        return self.center + t[:, None] * d, meets

    def normal_one(self, point: Triple) -> Triple:
        """Unit normal of the conic at one point, pointing away from its center."""
        ax, ay, az = self._apex_xyz
        nx, ny, nz = self._gradient(point[0] - ax, point[1] - ay, point[2] - az)
        length = math.sqrt(nx * nx + ny * ny + nz * nz)
        if length < _MIN_GRADIENT_LENGTH:
            return 0.0, 0.0, 1.0
        return nx / length, ny / length, nz / length

    def point_along_one(self, direction: Triple) -> Triple | None:
        """Find the point of the conic that lies in one direction from its center.

        Returns None where the direction does not meet the conic.
        """
        dx, dy, dz = direction
        length = math.sqrt(dx * dx + dy * dy + dz * dz)
        if not length > 0.0:
            return None
        dx, dy, dz = dx / length, dy / length, dz / length
        oz = self._center_depth
        a, b, c = self._coefficients(0.0, 0.0, oz, dx, dy, dz)
        if abs(a) < _MIN_QUADRATIC_COEFFICIENT:
            if not abs(b) > 0.0:
                return None
            solutions = (-c / b,)
        else:
            discriminant = b * b - 4.0 * a * c
            if discriminant < 0.0:
                return None
            root = math.sqrt(discriminant)
            solutions = tuple(sorted(((-b - root) / (2.0 * a), (-b + root) / (2.0 * a))))
        ax, ay, az = self._apex_xyz
        for t in solutions:
            if t >= _MIN_RAY_PARAMETER and self._is_on_surface_one(t * dx, t * dy, oz + t * dz):
                return ax + t * dx, ay + t * dy, az + oz + t * dz
        return None

    def shifted(self, offset: np.ndarray) -> "ConicSurface":
        """The same conic, moved by an offset of 3 numbers in mm."""
        return replace(self, apex=self.apex + np.asarray(offset, dtype=float))


# ---------------------------------------------------------------------------
# Plane
# ---------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class PlaneSurface(Surface):
    """A plane.

    Attributes:
        point: A point of the plane, as an array of 3 numbers in mm.
        facing: The direction that the plane faces, as an array of 3 numbers. It is scaled to length 1.
        center: The point that ``point_along`` takes its directions from. A plane has no center, so it is the
            point 1 mm behind ``point``, on the side that the plane does not face.

    Raises:
        ValueError: If ``facing`` has length 0.

    """

    point: np.ndarray
    facing: np.ndarray
    center: np.ndarray = field(init=False)
    _point_xyz: Triple = field(init=False, repr=False)
    _facing_xyz: Triple = field(init=False, repr=False)

    def __post_init__(self) -> None:
        """Check the facing direction, and store the point and the direction as arrays and as plain numbers."""
        point = np.asarray(self.point, dtype=float)
        facing = np.asarray(self.facing, dtype=float)
        length = float(np.linalg.norm(facing))
        if not length > 0.0:
            raise ValueError(f"facing must have a length above 0, got {facing.tolist()}.")
        facing /= length
        object.__setattr__(self, "point", point)
        object.__setattr__(self, "facing", facing)
        object.__setattr__(self, "center", point - facing)
        object.__setattr__(self, "_point_xyz", tuple(float(value) for value in point))
        object.__setattr__(self, "_facing_xyz", tuple(float(value) for value in facing))

    def intersect(self, origins: np.ndarray, directions: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Find where each ray meets the plane, at or in front of its origin.

        Returns the points, and an array that is True for the rays that meet the plane.
        """
        d = unit_rows(directions)
        toward_plane = d @ self.facing
        not_parallel = np.abs(toward_plane) > _MIN_RAY_PARAMETER
        t = ((self.point - origins) @ self.facing) / np.where(not_parallel, toward_plane, 1.0)
        return origins + t[:, None] * d, not_parallel & (t >= -_ORIGIN_TOLERANCE)

    def normal(self, points: np.ndarray) -> np.ndarray:
        """Unit normals of the plane at the given points, which all point in the direction that the plane faces."""
        return np.broadcast_to(self.facing, points.shape).copy()

    def point_along(self, directions: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Find the point of the plane that lies in each direction from its center.

        Returns the points, and an array that is True where the direction meets the plane.
        """
        return self.intersect(np.broadcast_to(self.center, np.shape(directions)), directions)

    def normal_one(self, point: Triple) -> Triple:  # noqa: ARG002
        """Unit normal of the plane, which is the same at every point."""
        return self._facing_xyz

    def point_along_one(self, direction: Triple) -> Triple | None:
        """Find the point of the plane that lies in one direction from its center.

        Returns None where the direction does not meet the plane.
        """
        dx, dy, dz = direction
        length = math.sqrt(dx * dx + dy * dy + dz * dz)
        if not length > 0.0:
            return None
        fx, fy, fz = self._facing_xyz
        toward_plane = (dx * fx + dy * fy + dz * fz) / length
        if not toward_plane > _MIN_RAY_PARAMETER:
            return None
        # The center lies 1 mm behind the plane, so the plane is 1 / toward_plane away along the direction.
        t = 1.0 / toward_plane / length
        px, py, pz = self._point_xyz
        return px - fx + t * dx, py - fy + t * dy, pz - fz + t * dz

    def shifted(self, offset: np.ndarray) -> "PlaneSurface":
        """The same plane, moved by an offset of 3 numbers in mm."""
        return replace(self, point=self.point + np.asarray(offset, dtype=float))


# ---------------------------------------------------------------------------
# A surface with its own position and direction
# ---------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class PlacedSurface(Surface):
    """A surface with its own position and direction.

    ``surface`` is given in its own frame. A point of that frame lies at ``rotation @ point + translation`` in the
    frame of the rays. The rays, points and directions that the methods take and return are in the frame of the
    rays.

    Attributes:
        surface: The surface, in its own frame.
        rotation: 3x3 rotation matrix from the own frame of the surface to the frame of the rays.
        translation: Where the origin of the own frame lies in the frame of the rays, as an array of 3 numbers in mm.
        center: The center of the surface in the frame of the rays.

    Raises:
        ValueError: If ``rotation`` is not a rotation matrix.

    """

    surface: Surface
    rotation: np.ndarray
    translation: np.ndarray
    center: np.ndarray = field(init=False)
    _rotation_rows: tuple[Triple, Triple, Triple] = field(init=False, repr=False)
    _translation_xyz: Triple = field(init=False, repr=False)

    def __post_init__(self) -> None:
        """Check the rotation, and store it and the translation as arrays and as plain numbers."""
        rotation = np.asarray(self.rotation, dtype=float)
        translation = np.asarray(self.translation, dtype=float)
        is_orthonormal = rotation.shape == (3, 3) and np.allclose(
            rotation @ rotation.T, np.eye(3), rtol=0.0, atol=_ROTATION_TOLERANCE
        )
        if not (is_orthonormal and np.linalg.det(rotation) > 0.0):
            raise ValueError(f"rotation must be a 3x3 rotation matrix, got {rotation.tolist()}.")
        object.__setattr__(self, "rotation", rotation)
        object.__setattr__(self, "translation", translation)
        object.__setattr__(self, "center", rotation @ self.surface.center + translation)
        object.__setattr__(self, "_rotation_rows", tuple(tuple(float(value) for value in row) for row in rotation))
        object.__setattr__(self, "_translation_xyz", tuple(float(value) for value in translation))

    def _to_own_frame(self, points: np.ndarray) -> np.ndarray:
        """``(N, 3)`` points of the frame of the rays, in the own frame of the surface."""
        return (points - self.translation) @ self.rotation

    def _from_own_frame(self, points: np.ndarray) -> np.ndarray:
        """``(N, 3)`` points of the own frame of the surface, in the frame of the rays."""
        return points @ self.rotation.T + self.translation

    def intersect(self, origins: np.ndarray, directions: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Find where each ray first meets the surface, at or in front of its origin.

        Returns the points, and an array that is True for the rays that meet the surface.
        """
        points, meets = self.surface.intersect(self._to_own_frame(origins), directions @ self.rotation)
        return self._from_own_frame(points), meets

    def normal(self, points: np.ndarray) -> np.ndarray:
        """Unit normals of the surface at the given points, pointing away from its center."""
        return self.surface.normal(self._to_own_frame(points)) @ self.rotation.T

    def point_along(self, directions: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Find the point of the surface that lies in each direction from its center.

        Returns the points, and an array that is True where the direction meets the surface.
        """
        points, meets = self.surface.point_along(directions @ self.rotation)
        return self._from_own_frame(points), meets

    def _turn_into_own_frame(self, vector: Triple) -> Triple:
        """One direction of the frame of the rays, in the own frame of the surface."""
        (r00, r01, r02), (r10, r11, r12), (r20, r21, r22) = self._rotation_rows
        x, y, z = vector
        return r00 * x + r10 * y + r20 * z, r01 * x + r11 * y + r21 * z, r02 * x + r12 * y + r22 * z

    def _turn_out_of_own_frame(self, vector: Triple) -> Triple:
        """One direction of the own frame of the surface, in the frame of the rays."""
        (r00, r01, r02), (r10, r11, r12), (r20, r21, r22) = self._rotation_rows
        x, y, z = vector
        return r00 * x + r01 * y + r02 * z, r10 * x + r11 * y + r12 * z, r20 * x + r21 * y + r22 * z

    def normal_one(self, point: Triple) -> Triple:
        """Unit normal of the surface at one point, pointing away from its center."""
        tx, ty, tz = self._translation_xyz
        own_point = self._turn_into_own_frame((point[0] - tx, point[1] - ty, point[2] - tz))
        return self._turn_out_of_own_frame(self.surface.normal_one(own_point))

    def point_along_one(self, direction: Triple) -> Triple | None:
        """Find the point of the surface that lies in one direction from its center.

        Returns None where the direction does not meet the surface.
        """
        own_point = self.surface.point_along_one(self._turn_into_own_frame(direction))
        if own_point is None:
            return None
        x, y, z = self._turn_out_of_own_frame(own_point)
        tx, ty, tz = self._translation_xyz
        return x + tx, y + ty, z + tz

    def shifted(self, offset: np.ndarray) -> "PlacedSurface":
        """The same placed surface, moved by an offset of 3 numbers in mm in the frame of the rays."""
        return replace(self, translation=self.translation + np.asarray(offset, dtype=float))
