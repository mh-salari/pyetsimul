"""Refractive indices that change from point to point, as in the crystalline lens."""

from abc import ABC, abstractmethod
from dataclasses import dataclass, replace

import numpy as np

_ROTATION_TOLERANCE = 1e-9  # a matrix is a rotation when it times its transpose is this close to the identity
_AXIAL_TERMS = 5  # an axial polynomial has the terms z^0 to z^4
_RADIAL_TERMS = 2  # the radial terms are r^2 and r^4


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
