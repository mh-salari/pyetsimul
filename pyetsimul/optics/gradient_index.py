"""Refractive indices that change from point to point, as in the crystalline lens."""

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass, replace

import numpy as np

_ROTATION_TOLERANCE = 1e-9  # a matrix is a rotation when it times its transpose is this close to the identity
_AXIAL_TERMS = 5  # an axial polynomial has the terms z^0 to z^4
_RADIAL_TERMS = 2  # the radial terms are r^2 and r^4
_MIN_POWER_LAW_EXPONENT = 1.0  # with a lower exponent the gradient of a power-law index is not finite at its center


class GradientIndex(ABC):
    """A refractive index that changes from point to point.

    Points are ``(N, 3)`` arrays in mm, with one row for each point.
    """

    @abstractmethod
    def index(self, points: np.ndarray) -> np.ndarray:
        """The refractive index at each point, as an ``(N,)`` array."""

    @abstractmethod
    def gradient(self, points: np.ndarray) -> np.ndarray:
        """The gradient of the refractive index at each point, as an ``(N, 3)`` array in 1/mm."""

    @abstractmethod
    def shifted(self, offset: np.ndarray) -> "GradientIndex":
        """The same gradient index, moved by an offset of 3 numbers in mm."""


# A refractive index is one number, or a gradient index, which changes from point to point.
RefractiveIndex = float | GradientIndex


@dataclass(frozen=True, eq=False)
class PolynomialIndex(GradientIndex):
    """A refractive index that is a polynomial of the depth along an axis and of the distance from that axis.

    The axis runs along +z through ``origin``. With z the depth behind the origin and r the distance from the
    axis, the index is ``a0 + a1 z + a2 z^2 + a3 z^3 + a4 z^4 + b1 r^2 + b2 r^4``.

    Attributes:
        origin: The point on the axis at which z is 0, as an array of 3 numbers in mm.
        axial: The coefficients a0 to a4.
        radial: The coefficients b1 and b2.

    Raises:
        ValueError: If ``axial`` does not have 5 coefficients or ``radial`` does not have 2.

    """

    origin: np.ndarray
    axial: tuple[float, ...]
    radial: tuple[float, float]

    def __post_init__(self) -> None:
        """Check the number of coefficients, and store the origin as an array."""
        if len(self.axial) != _AXIAL_TERMS:
            raise ValueError(f"axial must have {_AXIAL_TERMS} coefficients, got {len(self.axial)}.")
        if len(self.radial) != _RADIAL_TERMS:
            raise ValueError(f"radial must have {_RADIAL_TERMS} coefficients, got {len(self.radial)}.")
        object.__setattr__(self, "origin", np.asarray(self.origin, dtype=float))

    def index(self, points: np.ndarray) -> np.ndarray:
        """The refractive index at each point, as an ``(N,)`` array."""
        from_origin = points - self.origin
        r_squared = from_origin[:, 0] ** 2 + from_origin[:, 1] ** 2
        z = from_origin[:, 2]
        a0, a1, a2, a3, a4 = self.axial
        axial = a0 + z * (a1 + z * (a2 + z * (a3 + z * a4)))
        return axial + r_squared * (self.radial[0] + self.radial[1] * r_squared)

    def gradient(self, points: np.ndarray) -> np.ndarray:
        """The gradient of the refractive index at each point, as an ``(N, 3)`` array in 1/mm."""
        from_origin = points - self.origin
        r_squared = from_origin[:, 0] ** 2 + from_origin[:, 1] ** 2
        z = from_origin[:, 2]
        _, a1, a2, a3, a4 = self.axial
        along_axis = a1 + z * (2.0 * a2 + z * (3.0 * a3 + z * 4.0 * a4))
        across_axis = 2.0 * self.radial[0] + 4.0 * self.radial[1] * r_squared
        return np.column_stack([across_axis * from_origin[:, 0], across_axis * from_origin[:, 1], along_axis])

    def shifted(self, offset: np.ndarray) -> "PolynomialIndex":
        """The same gradient index, moved by an offset of 3 numbers in mm."""
        return replace(self, origin=self.origin + np.asarray(offset, dtype=float))


@dataclass(frozen=True, eq=False)
class PowerLawIndex(GradientIndex):
    """A refractive index that follows a power law between a point on an axis and a conic surface.

    The axis runs along +z through ``apex``. With x, y and z measured from ``apex``, R the radius and k the conic
    constant, let ``c(x, y, z) = x^2 + y^2 + (1 + k) z^2 - 2 R z``. The surfaces of equal index are the surfaces
    on which c has one value. The outermost of them is the conic surface with its apex at ``apex``, on which c
    is 0. A point has the level ``1 - c(x, y, z) / c(0, 0, center_depth)``, which is 1 on the outermost surface
    and 0 at the point on the axis that lies ``center_depth`` behind the apex. The index is
    ``center_index + (surface_index - center_index) * level^exponent``.

    This is the index of one part of the lens of Navarro et al. (2007a), their Eq. 9, written with the
    apex radius and the conic constant in place of the semiaxes.

    Outside the outermost surface the level is above 1, and the index follows the same law there. A level below
    0 counts as 0.

    Attributes:
        apex: The apex of the outermost surface of equal index, as an array of 3 numbers in mm.
        radius: Apex radius of the surfaces of equal index in mm. It is positive for surfaces that curve from
            their apex toward +z and negative for surfaces that curve toward -z.
        conic_constant: Conic constant of the surfaces of equal index.
        center_depth: Depth in mm behind the apex of the point on the axis that has the center index. It is
            negative where that point lies in front of the apex.
        center_index: Refractive index at that point.
        surface_index: Refractive index on the outermost surface.
        exponent: Exponent of the power law.

    Raises:
        ValueError: If the radius is 0 or not finite, the point with the center index lies on the outermost
            surface, or the exponent is below 1.

    """

    apex: np.ndarray
    radius: float
    conic_constant: float
    center_depth: float
    center_index: float
    surface_index: float
    exponent: float

    def __post_init__(self) -> None:
        """Check the values, and store the apex as an array."""
        if not (math.isfinite(self.radius) and abs(self.radius) > 0.0):
            raise ValueError(f"radius must be a finite number other than 0, got {self.radius}.")
        if not abs(self._conic_on_axis(self.center_depth)) > 0.0:
            raise ValueError(
                f"center_depth must name a point that is not on the outermost surface, got {self.center_depth}."
            )
        if not self.exponent >= _MIN_POWER_LAW_EXPONENT:
            raise ValueError(f"exponent must be at least {_MIN_POWER_LAW_EXPONENT}, got {self.exponent}.")
        object.__setattr__(self, "apex", np.asarray(self.apex, dtype=float))

    def _conic_on_axis(self, z: float) -> float:
        """The value of c at the point on the axis that lies z behind the apex."""
        return (1.0 + self.conic_constant) * z * z - 2.0 * self.radius * z

    def _level(self, points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The level of each point, and the gradient of the level as an ``(N, 3)`` array in 1/mm."""
        from_apex = points - self.apex
        x, y, z = from_apex[:, 0], from_apex[:, 1], from_apex[:, 2]
        one_plus_k = 1.0 + self.conic_constant
        at_center = self._conic_on_axis(self.center_depth)
        level = 1.0 - (x * x + y * y + one_plus_k * z * z - 2.0 * self.radius * z) / at_center
        slope = np.column_stack([2.0 * x, 2.0 * y, 2.0 * one_plus_k * z - 2.0 * self.radius]) / -at_center
        return np.maximum(level, 0.0), slope

    def index(self, points: np.ndarray) -> np.ndarray:
        """The refractive index at each point, as an ``(N,)`` array."""
        level, _ = self._level(points)
        return self.center_index + (self.surface_index - self.center_index) * level**self.exponent

    def gradient(self, points: np.ndarray) -> np.ndarray:
        """The gradient of the refractive index at each point, as an ``(N, 3)`` array in 1/mm."""
        level, slope = self._level(points)
        rise = (self.surface_index - self.center_index) * self.exponent * level ** (self.exponent - 1.0)
        return rise[:, None] * slope

    def shifted(self, offset: np.ndarray) -> "PowerLawIndex":
        """The same gradient index, moved by an offset of 3 numbers in mm."""
        return replace(self, apex=self.apex + np.asarray(offset, dtype=float))


@dataclass(frozen=True, eq=False)
class PlacedIndex(GradientIndex):
    """A gradient index with its own position and direction.

    ``gradient_index`` is given in its own frame. A point of that frame lies at
    ``rotation @ point + translation`` in the frame of the rays. The points that the methods take, and the
    gradient that they return, are in the frame of the rays.

    Attributes:
        gradient_index: The gradient index, in its own frame.
        rotation: 3x3 rotation matrix from the own frame of the gradient index to the frame of the rays.
        translation: Where the origin of the own frame lies in the frame of the rays, as an array of 3 numbers in mm.

    Raises:
        ValueError: If ``rotation`` is not a rotation matrix.

    """

    gradient_index: GradientIndex
    rotation: np.ndarray
    translation: np.ndarray

    def __post_init__(self) -> None:
        """Check the rotation, and store it and the translation as arrays."""
        rotation = np.asarray(self.rotation, dtype=float)
        is_orthonormal = rotation.shape == (3, 3) and np.allclose(
            rotation @ rotation.T, np.eye(3), rtol=0.0, atol=_ROTATION_TOLERANCE
        )
        if not (is_orthonormal and np.linalg.det(rotation) > 0.0):
            raise ValueError(f"rotation must be a 3x3 rotation matrix, got {rotation.tolist()}.")
        object.__setattr__(self, "rotation", rotation)
        object.__setattr__(self, "translation", np.asarray(self.translation, dtype=float))

    def index(self, points: np.ndarray) -> np.ndarray:
        """The refractive index at each point, as an ``(N,)`` array."""
        return self.gradient_index.index((points - self.translation) @ self.rotation)

    def gradient(self, points: np.ndarray) -> np.ndarray:
        """The gradient of the refractive index at each point, as an ``(N, 3)`` array in 1/mm."""
        return self.gradient_index.gradient((points - self.translation) @ self.rotation) @ self.rotation.T

    def shifted(self, offset: np.ndarray) -> "PlacedIndex":
        """The same placed gradient index, moved by an offset of 3 numbers in mm in the frame of the rays."""
        return replace(self, translation=self.translation + np.asarray(offset, dtype=float))
