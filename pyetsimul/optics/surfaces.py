"""Surfaces of the eye that light rays cross."""

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass, field

import numpy as np

# The three coordinates of one point or of one direction, in plain numbers.
Triple = tuple[float, float, float]

_MIN_RAY_PARAMETER = 1e-12  # a crossing nearer to the start of a ray than this distance is the start itself
_MIN_GRADIENT_LENGTH = 1e-15  # a gradient shorter than this is zero and gives no normal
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
        t = np.where(nearer >= 0.0, nearer, farther)
        return origins + t[:, None] * d, meets & (farther >= 0.0)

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


# ---------------------------------------------------------------------------
# Conic
# ---------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class ConicSurface(Surface):
    """A conic surface about an axis along z, with its apex on the -z side of its center.

    With x, y and z measured from the apex, the surface is
    ``axx x^2 + ayy y^2 + 2 axy x y + (1 + k) z^2 - 2 R z = 0``. The apex lies ``R / (1 + k)`` in front of the
    center. With ``axx = ayy = 1`` and ``axy = 0`` the surface is the same all round its axis. Other values make
    it toric. Its two principal meridians then have the apex radii ``R / axx`` and ``R / ayy``, and ``axy`` turns
    them about the axis.

    Attributes:
        center: The center of the conic, as an array of 3 numbers in mm.
        radius: The radius of curvature R at the apex, in mm.
        conic_constant: The conic constant k. It is 0 for a sphere, negative for a surface that flattens away
            from the apex, and positive for one that steepens.
        axx: Coefficient of x^2.
        ayy: Coefficient of y^2.
        axy: Coefficient of x y.

    """

    center: np.ndarray
    radius: float
    conic_constant: float
    axx: float = 1.0
    ayy: float = 1.0
    axy: float = 0.0
    _center_xyz: Triple = field(init=False, repr=False)

    def __post_init__(self) -> None:
        """Store the center as an array of floats, and as plain numbers for the methods for a single ray."""
        object.__setattr__(self, "center", np.asarray(self.center, dtype=float))
        object.__setattr__(self, "_center_xyz", tuple(float(value) for value in self.center))

    def _apex_z(self) -> float:
        """The z coordinate of the apex."""
        return self.center[2] - self.radius / (1.0 + self.conic_constant)

    def _quadratic(self, origins: np.ndarray, directions: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Coefficients a and b and the discriminant of ``a t^2 + b t + c = 0`` for each ray.

        A point ``origin + t direction`` lies on the surface where t solves this equation. The discriminant is
        negative for a ray that misses the surface.
        """
        return self._coefficients(
            origins[:, 0] - self.center[0],
            origins[:, 1] - self.center[1],
            origins[:, 2] - self._apex_z(),
            directions[:, 0],
            directions[:, 1],
            directions[:, 2],
        )

    def _coefficients(self, ox, oy, oz, dx, dy, dz):  # noqa: ANN001, ANN202
        """Coefficients a and b and the discriminant of ``a t^2 + b t + c = 0`` for a ray.

        ``(ox, oy, oz)`` is the origin of the ray measured from the apex, and ``(dx, dy, dz)`` is its direction.
        Each argument is a number, or an array with one value for each ray.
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
        return a, b, b * b - 4.0 * a * c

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

    def intersect(self, origins: np.ndarray, directions: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Find where each ray first meets the conic, at or in front of its origin.

        Returns the points, and an array that is True for the rays that meet the conic.
        """
        d = unit_rows(directions)
        a, b, discriminant = self._quadratic(origins, d)
        meets = discriminant >= 0.0
        root = np.sqrt(np.where(meets, discriminant, 0.0))
        t1 = (-b - root) / (2.0 * a)
        t2 = (-b + root) / (2.0 * a)
        nearer, farther = np.minimum(t1, t2), np.maximum(t1, t2)
        t = np.where(nearer >= 0.0, nearer, farther)
        return origins + t[:, None] * d, meets & (farther >= 0.0)

    def normal(self, points: np.ndarray) -> np.ndarray:
        """Unit normals of the conic at the given points, pointing away from its center.

        The normal is the gradient of the left side of the surface equation.
        """
        gradient = np.stack(
            self._gradient(
                points[:, 0] - self.center[0], points[:, 1] - self.center[1], points[:, 2] - self._apex_z()
            ),
            axis=-1,
        )
        length = np.linalg.norm(gradient, axis=-1, keepdims=True)
        normal = gradient / np.where(length > 0.0, length, 1.0)
        # The gradient is zero only at the center of the conic, which is not on the surface. A point there gets
        # the direction of the axis.
        normal[length[:, 0] < _MIN_GRADIENT_LENGTH] = np.array([0.0, 0.0, 1.0])
        return normal

    def point_along(self, directions: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Find the point of the conic that lies in each direction from its center.

        Returns the points, and an array that is True where the direction meets the conic.
        """
        d = unit_rows(directions)
        origins = np.broadcast_to(self.center, d.shape)
        a, b, discriminant = self._quadratic(origins, d)
        meets = discriminant >= 0.0
        root = np.sqrt(np.where(meets, discriminant, 0.0))
        t1 = (-b + root) / (2.0 * a)
        t2 = (-b - root) / (2.0 * a)
        # A line through the center crosses the surface on both sides. The crossing in the given direction has
        # the larger t.
        larger, smaller = np.maximum(t1, t2), np.minimum(t1, t2)
        use_larger = np.abs(larger) > _MIN_RAY_PARAMETER
        t = np.where(use_larger, larger, smaller)
        return self.center + t[:, None] * d, meets & (use_larger | (np.abs(smaller) > _MIN_RAY_PARAMETER))

    def normal_one(self, point: Triple) -> Triple:
        """Unit normal of the conic at one point, pointing away from its center."""
        cx, cy, cz = self._center_xyz
        apex_z = cz - self.radius / (1.0 + self.conic_constant)
        nx, ny, nz = self._gradient(point[0] - cx, point[1] - cy, point[2] - apex_z)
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
        cx, cy, cz = self._center_xyz
        a, b, discriminant = self._coefficients(0.0, 0.0, self.radius / (1.0 + self.conic_constant), dx, dy, dz)
        if discriminant < 0.0:
            return None
        root = math.sqrt(discriminant)
        t1 = (-b + root) / (2.0 * a)
        t2 = (-b - root) / (2.0 * a)
        larger, smaller = max(t1, t2), min(t1, t2)
        if abs(larger) > _MIN_RAY_PARAMETER:
            t = larger
        elif abs(smaller) > _MIN_RAY_PARAMETER:
            t = smaller
        else:
            return None
        return cx + t * dx, cy + t * dy, cz + t * dz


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
