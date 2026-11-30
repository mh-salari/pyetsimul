"""The crystalline lens: a sequence of surfaces behind the pupil with a refractive index between them."""

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass, fields
from typing import ClassVar

import numpy as np

from ..geometry.listings_law import calculate_eye_rotation
from ..optics.gradient_index import GradientIndex, PlacedIndex, PolynomialIndex, PowerLawIndex, RefractiveIndex
from ..optics.surfaces import ConicSurface, PlacedSurface, PlaneSurface, Surface
from ..types import Vector3D
from .default_configs import LensDefaults

VACUUM_REFRACTIVE_INDEX = 1.0  # no medium has a lower refractive index
MAX_TILT_DEG = 90.0  # a tilt of 90 degrees would turn the lens axis across the axis of the eye
EYE_SIDES = ("right", "left")

# The outward direction of an untilted lens axis in eye-local coordinates, toward the cornea.
_OUTWARD_AXIS = np.array([0.0, 0.0, -1.0])


def _flat_surface_at(depth: float) -> PlaneSurface:
    """The flat surface inside a lens, at a depth behind the front vertex, where two gradient indices join.

    The refractive index is the same on both sides of it, so it bends no ray.
    """
    return PlaneSurface(np.array([0.0, 0.0, depth]), _OUTWARD_AXIS)


def _check_own_shape(front_radius: float, back_radius: float, thickness: float) -> None:
    """Check the shape of a lens from the user's own values.

    Raises:
        ValueError: If the front radius is not above 0, the back radius is not below 0, or the thickness is not
            above 0.

    """
    if not front_radius > 0.0:
        raise ValueError(f"front_radius must be above 0 mm, got {front_radius}.")
    if not back_radius < 0.0:
        raise ValueError(f"back_radius must be below 0 mm, got {back_radius}.")
    if not thickness > 0.0:
        raise ValueError(f"thickness must be above 0 mm, got {thickness}.")


def _check_own_index(name: str, value: float) -> None:
    """Check a refractive index from the user's own values.

    Raises:
        ValueError: If the index is below 1.

    """
    if not value >= VACUUM_REFRACTIVE_INDEX:
        raise ValueError(f"{name} must be at least 1, got {value}.")


# ---------------------------------------------------------------------------
# The lens type
# ---------------------------------------------------------------------------


@dataclass(kw_only=True)
class Lens(ABC):
    """A crystalline lens.

    A lens is a sequence of surfaces from front to back with a refractive index between each pair of neighboring
    surfaces. A refractive index is one number, or a ``GradientIndex`` for an index that changes from point to
    point. In the own frame of the lens the front vertex is at the origin and the axis points along +z, into the
    eye.

    Every lens class has a ``thickness``, the distance between its front and its back vertex in mm, as a field
    or as a property.

    Attributes:
        tilt_temporal_deg: Tilt of the lens in degrees that turns the outward end of its axis toward the temple.
        tilt_up_deg: Tilt of the lens in degrees that turns the outward end of its axis upward.
        decentration_nasal_mm: Shift of the lens toward the nose in mm.
        decentration_superior_mm: Shift of the lens upward in mm.
        diameter: Diameter of the lens in mm. A ray that reaches a lens surface outside this diameter does not
            pass the lens.

    Raises:
        ValueError: If a tilt is not finite and below 90 degrees, a decentration is not finite, or the diameter
            is not above 0.

    """

    tilt_temporal_deg: float = 0.0
    tilt_up_deg: float = 0.0
    decentration_nasal_mm: float = 0.0
    decentration_superior_mm: float = 0.0
    diameter: float = LensDefaults.DIAMETER

    def __post_init__(self) -> None:
        """Check the tilt, the decentration and the diameter."""
        for name in ("tilt_temporal_deg", "tilt_up_deg"):
            angle = getattr(self, name)
            if not (math.isfinite(angle) and abs(angle) < MAX_TILT_DEG):
                raise ValueError(f"{name} must be between -{MAX_TILT_DEG} and {MAX_TILT_DEG} degrees, got {angle}.")
        for name in ("decentration_nasal_mm", "decentration_superior_mm"):
            if not math.isfinite(getattr(self, name)):
                raise ValueError(f"{name} must be a finite number, got {getattr(self, name)}.")
        if not self.diameter > 0.0:
            raise ValueError(f"diameter must be above 0 mm, got {self.diameter}.")

    @property
    @abstractmethod
    def lens_type(self) -> str:
        """The name of this kind of lens, under which it is saved and loaded."""

    @abstractmethod
    def own_surfaces(self) -> list[Surface]:
        """The surfaces of the lens from front to back, in the own frame of the lens."""

    @abstractmethod
    def refractive_indices(self) -> list[RefractiveIndex]:
        """The refractive index behind each surface except the last, from front to back, in the own frame of the lens."""

    @property
    def forward_shift(self) -> float:
        """Distance in mm by which accommodation moves the front vertex toward the cornea. It is 0 for a relaxed lens."""
        return 0.0

    def _pose_in_eye(self, front_vertex_z: float, which_eye: str) -> tuple[np.ndarray | None, np.ndarray]:
        """The rotation and the translation that take the own frame of the lens to eye-local coordinates.

        The rotation is None for a lens without tilt. A tilt turns the lens about the midpoint of its axis, by
        the smallest rotation without a roll. Temporal is +x for the right eye and -x for the left eye.

        Raises:
            ValueError: If ``which_eye`` is neither "right" nor "left".

        """
        if which_eye not in EYE_SIDES:
            raise ValueError(f"which_eye must be one of {EYE_SIDES}, got {which_eye!r}.")
        temporal_x = 1.0 if which_eye == "right" else -1.0
        translation = np.array([
            -temporal_x * self.decentration_nasal_mm,
            self.decentration_superior_mm,
            front_vertex_z,
        ])
        if not (abs(self.tilt_temporal_deg) > 0.0 or abs(self.tilt_up_deg) > 0.0):
            return None, translation
        temporal, up = np.radians(self.tilt_temporal_deg), np.radians(self.tilt_up_deg)
        tilted_axis = np.array([
            temporal_x * np.sin(temporal) * np.cos(up),
            np.sin(up),
            -np.cos(temporal) * np.cos(up),
        ])
        rotation = np.asarray(calculate_eye_rotation(Vector3D(*_OUTWARD_AXIS), Vector3D(*tilted_axis)))
        pivot = np.array([0.0, 0.0, self.thickness / 2.0])
        return rotation, pivot - rotation @ pivot + translation

    def surfaces_in_eye(self, front_vertex_z: float, which_eye: str) -> list[Surface]:
        """The surfaces of the lens from front to back, in eye-local coordinates.

        The untilted and centered lens has its axis on the z axis of the eye and its front vertex at
        ``front_vertex_z``.

        Raises:
            ValueError: If ``which_eye`` is neither "right" nor "left".

        """
        rotation, translation = self._pose_in_eye(front_vertex_z, which_eye)
        if rotation is None:
            return [surface.shifted(translation) for surface in self.own_surfaces()]
        return [PlacedSurface(surface, rotation, translation) for surface in self.own_surfaces()]

    def refractive_indices_in_eye(self, front_vertex_z: float, which_eye: str) -> list[RefractiveIndex]:
        """The refractive index behind each surface of the lens except the last, in eye-local coordinates.

        An index that is one number is the same in every frame. A gradient index is placed in the eye like the
        surfaces of the lens.

        Raises:
            ValueError: If ``which_eye`` is neither "right" nor "left".

        """
        rotation, translation = self._pose_in_eye(front_vertex_z, which_eye)

        def placed(refractive_index: RefractiveIndex) -> RefractiveIndex:
            if not isinstance(refractive_index, GradientIndex):
                return refractive_index
            if rotation is None:
                return refractive_index.shifted(translation)
            return PlacedIndex(refractive_index, rotation, translation)

        return [placed(refractive_index) for refractive_index in self.refractive_indices()]

    def serialize(self) -> dict:
        """Serialize to dictionary representation: the lens type and every field."""
        data = {"lens_type": self.lens_type}
        data.update({lens_field.name: getattr(self, lens_field.name) for lens_field in fields(self)})
        return data

    @staticmethod
    def deserialize(data: dict) -> "Lens":
        """Deserialize a lens of the class that ``lens_type`` names from dictionary representation."""
        lens_class = _LENS_CLASSES[data["lens_type"]]
        return lens_class(**{lens_field.name: data[lens_field.name] for lens_field in fields(lens_class)})


# ---------------------------------------------------------------------------
# Lenses with two conic surfaces and one refractive index
# ---------------------------------------------------------------------------


class TwoSurfaceLens(Lens):
    """A lens with a front and a back conic surface and one refractive index.

    A class of this kind has ``front_radius``, ``front_k``, ``back_radius``, ``back_k``, ``thickness`` and
    ``refractive_index``, as fields or as properties. The radii are in mm and have the sign that the optics
    literature gives them: positive for the front surface, whose center of curvature lies behind it, and negative
    for the back surface.
    """

    def own_surfaces(self) -> list[Surface]:
        """The front and the back surface, in the own frame of the lens."""
        return [
            ConicSurface(np.zeros(3), self.front_radius, self.front_k, diameter=self.diameter),
            ConicSurface(np.array([0.0, 0.0, self.thickness]), self.back_radius, self.back_k, diameter=self.diameter),
        ]

    def refractive_indices(self) -> list[float]:
        """The refractive index of the lens."""
        return [self.refractive_index]


@dataclass
class CustomConicLens(TwoSurfaceLens):
    """A lens with two conic surfaces and one refractive index, from the user's own values.

    Attributes:
        front_radius: Radius of curvature of the front surface at its vertex in mm, positive.
        front_k: Conic constant of the front surface.
        back_radius: Radius of curvature of the back surface at its vertex in mm, negative.
        back_k: Conic constant of the back surface.
        thickness: Distance between the front and the back vertex in mm.
        refractive_index: Refractive index of the lens.

    Raises:
        ValueError: If the front radius is not above 0, the back radius is not below 0, the thickness is not
            above 0, or the refractive index is below 1.

    """

    front_radius: float
    front_k: float
    back_radius: float
    back_k: float
    thickness: float
    refractive_index: float

    def __post_init__(self) -> None:
        """Check the values of the lens."""
        super().__post_init__()
        _check_own_shape(self.front_radius, self.back_radius, self.thickness)
        _check_own_index("refractive_index", self.refractive_index)

    @property
    def lens_type(self) -> str:
        """The name of this kind of lens."""
        return "custom_conic"


@dataclass
class Navarro1985Lens(TwoSurfaceLens):
    """The lens of the schematic eye of Navarro, Santamaría & Bescós (1985), which changes with accommodation.

    The values and the equations are those of Table A3.13 of Atchison & Smith (2023), *Optics of the Human Eye*. The
    refractive index is an equivalent index for a lens with one index, at 589.3 nm.

    Attributes:
        accommodation: Accommodation in diopters. 0 is the relaxed lens.

    Raises:
        ValueError: If the accommodation is below 0.

    """

    # Depth of the front vertex of the relaxed lens behind the corneal apex in the paper: cornea 0.55 mm and
    # aqueous 3.05 mm.
    PAPER_CHAMBER_DEPTH: ClassVar[float] = 3.60

    accommodation: float = 0.0

    def __post_init__(self) -> None:
        """Check the accommodation."""
        super().__post_init__()
        if not self.accommodation >= 0.0:
            raise ValueError(f"accommodation must be at least 0 diopters, got {self.accommodation}.")

    @property
    def lens_type(self) -> str:
        """The name of this kind of lens."""
        return "navarro_1985"

    @property
    def _log_term(self) -> float:
        """The term ``ln(A + 1)`` by which the paper changes the lens with the accommodation A."""
        return math.log(self.accommodation + 1.0)

    @property
    def front_radius(self) -> float:
        """Radius of curvature of the front surface in mm."""
        return 10.2 - 1.75 * self._log_term

    @property
    def front_k(self) -> float:
        """Conic constant of the front surface."""
        return -3.1316 - 0.34 * self._log_term

    @property
    def back_radius(self) -> float:
        """Radius of curvature of the back surface in mm."""
        return -6.0 + 0.2294 * self._log_term

    @property
    def back_k(self) -> float:
        """Conic constant of the back surface."""
        return -1.0 - 0.125 * self._log_term

    @property
    def thickness(self) -> float:
        """Distance between the front and the back vertex in mm."""
        return 4.0 + 0.1 * self._log_term

    @property
    def refractive_index(self) -> float:
        """Refractive index of the lens."""
        return 1.42 + 0.00009 * (10.0 * self.accommodation + self.accommodation**2)

    @property
    def forward_shift(self) -> float:
        """Distance in mm by which the front vertex has moved toward the cornea. The aqueous depth is 3.05 mm less this."""
        return 0.05 * self._log_term


@dataclass
class ArizonaLens(TwoSurfaceLens):
    """The lens of the Arizona eye model of Schwiegerling, which changes with accommodation.

    The values and the equations are those of the author's lecture notes "Schematic Eyes, Ametropia" (page 11).

    Attributes:
        accommodation: Accommodation in diopters. 0 is the relaxed lens.

    Raises:
        ValueError: If the accommodation is below 0.

    """

    # Depth of the front vertex of the relaxed lens behind the corneal apex in the model: cornea 0.55 mm and
    # aqueous 2.97 mm.
    PAPER_CHAMBER_DEPTH: ClassVar[float] = 3.52

    accommodation: float = 0.0

    def __post_init__(self) -> None:
        """Check the accommodation."""
        super().__post_init__()
        if not self.accommodation >= 0.0:
            raise ValueError(f"accommodation must be at least 0 diopters, got {self.accommodation}.")

    @property
    def lens_type(self) -> str:
        """The name of this kind of lens."""
        return "arizona"

    @property
    def front_radius(self) -> float:
        """Radius of curvature of the front surface in mm."""
        return 12.0 - 0.4 * self.accommodation

    @property
    def front_k(self) -> float:
        """Conic constant of the front surface."""
        return -7.518749 + 1.285720 * self.accommodation

    @property
    def back_radius(self) -> float:
        """Radius of curvature of the back surface in mm."""
        return -5.224557 + 0.2 * self.accommodation

    @property
    def back_k(self) -> float:
        """Conic constant of the back surface."""
        return -1.353971 - 0.431762 * self.accommodation

    @property
    def thickness(self) -> float:
        """Distance between the front and the back vertex in mm."""
        return 3.767 + 0.04 * self.accommodation

    @property
    def refractive_index(self) -> float:
        """Refractive index of the lens."""
        return 1.42 + 0.00256 * self.accommodation - 0.00022 * self.accommodation**2

    @property
    def forward_shift(self) -> float:
        """Distance in mm by which the front vertex has moved toward the cornea. The aqueous depth is 2.97 mm less this."""
        return 0.04 * self.accommodation


@dataclass
class LeGrandLens(TwoSurfaceLens):
    """The lens of the full theoretical eye of Le Grand, relaxed or accommodated by 7.053 diopters.

    Both surfaces are spheres. The values are those of Tables A3.2 and A3.7 of Atchison & Smith (2023), *Optics of the
    Human Eye*.

    Attributes:
        accommodated: False for the relaxed lens, True for the lens accommodated by 7.053 diopters.

    """

    # Depth of the front vertex of the relaxed lens behind the corneal apex in the paper: cornea 0.55 mm and
    # aqueous 3.05 mm. The aqueous of the accommodated eye is 2.65 mm deep.
    PAPER_CHAMBER_DEPTH: ClassVar[float] = 3.60
    # Front radius, back radius, thickness, refractive index and forward shift of the front vertex.
    _RELAXED: ClassVar[tuple[float, float, float, float, float]] = (10.2, -6.0, 4.0, 1.4200, 0.0)
    _ACCOMMODATED: ClassVar[tuple[float, float, float, float, float]] = (6.0, -5.5, 4.5, 1.4270, 0.40)

    accommodated: bool = False

    @property
    def lens_type(self) -> str:
        """The name of this kind of lens."""
        return "le_grand"

    @property
    def _values(self) -> tuple[float, float, float, float, float]:
        """The values of the state the lens is in."""
        return self._ACCOMMODATED if self.accommodated else self._RELAXED

    @property
    def front_radius(self) -> float:
        """Radius of the front surface in mm."""
        return self._values[0]

    @property
    def front_k(self) -> float:
        """Conic constant of the front surface, 0 for a sphere."""
        return 0.0

    @property
    def back_radius(self) -> float:
        """Radius of the back surface in mm."""
        return self._values[1]

    @property
    def back_k(self) -> float:
        """Conic constant of the back surface, 0 for a sphere."""
        return 0.0

    @property
    def thickness(self) -> float:
        """Distance between the front and the back vertex in mm."""
        return self._values[2]

    @property
    def refractive_index(self) -> float:
        """Refractive index of the lens."""
        return self._values[3]

    @property
    def forward_shift(self) -> float:
        """Distance in mm by which the front vertex has moved toward the cornea."""
        return self._values[4]


# ---------------------------------------------------------------------------
# A lens with a core inside a cortex
# ---------------------------------------------------------------------------


@dataclass
class GullstrandLens(Lens):
    """The lens of the number 1 (exact) eye of Gullstrand, relaxed or accommodated by 10.870 diopters.

    The lens has a core of a higher refractive index inside a cortex of a lower one, so it has four surfaces, all
    of them spheres. The values are those of Tables A3.1 and A3.6 of Atchison & Smith (2023), *Optics of the Human
    Eye*.

    Attributes:
        accommodated: False for the relaxed lens, True for the lens accommodated by 10.870 diopters.

    """

    # Depth of the front vertex of the relaxed lens behind the corneal apex in the paper: cornea 0.5 mm and
    # aqueous 3.1 mm. The aqueous of the accommodated eye is 2.7 mm deep.
    PAPER_CHAMBER_DEPTH: ClassVar[float] = 3.60
    CORTEX_INDEX: ClassVar[float] = 1.386
    CORE_INDEX: ClassVar[float] = 1.406
    # Radii of the front of the cortex, the front of the core, the back of the core and the back of the cortex.
    _RELAXED_RADII: ClassVar[tuple[float, ...]] = (10.000, 7.911, -5.760, -6.000)
    # The table marks the outer radii of the accommodated lens, 5.333, as recurring. The powers that it prints
    # for these surfaces and for the lens follow from 5.333 itself, so that value is used.
    _ACCOMMODATED_RADII: ClassVar[tuple[float, ...]] = (5.333, 2.655, -2.655, -5.333)
    # Thicknesses of the front cortex, the core and the back cortex.
    _RELAXED_THICKNESSES: ClassVar[tuple[float, ...]] = (0.546, 2.419, 0.635)
    _ACCOMMODATED_THICKNESSES: ClassVar[tuple[float, ...]] = (0.6725, 2.6550, 0.6725)
    _ACCOMMODATED_FORWARD_SHIFT: ClassVar[float] = 0.4

    accommodated: bool = False

    @property
    def lens_type(self) -> str:
        """The name of this kind of lens."""
        return "gullstrand"

    @property
    def radii(self) -> tuple[float, ...]:
        """Radii of the four surfaces from front to back in mm."""
        return self._ACCOMMODATED_RADII if self.accommodated else self._RELAXED_RADII

    @property
    def thicknesses(self) -> tuple[float, ...]:
        """Thicknesses of the front cortex, the core and the back cortex in mm."""
        return self._ACCOMMODATED_THICKNESSES if self.accommodated else self._RELAXED_THICKNESSES

    @property
    def thickness(self) -> float:
        """Distance between the front and the back vertex in mm."""
        return sum(self.thicknesses)

    @property
    def forward_shift(self) -> float:
        """Distance in mm by which the front vertex has moved toward the cornea."""
        return self._ACCOMMODATED_FORWARD_SHIFT if self.accommodated else 0.0

    def own_surfaces(self) -> list[Surface]:
        """The four spherical surfaces from front to back, in the own frame of the lens."""
        front_cortex, core, _ = self.thicknesses
        vertex_depths = (0.0, front_cortex, front_cortex + core, self.thickness)
        return [
            ConicSurface(np.array([0.0, 0.0, depth]), radius, 0.0, diameter=self.diameter)
            for depth, radius in zip(vertex_depths, self.radii, strict=True)
        ]

    def refractive_indices(self) -> list[float]:
        """The refractive indices of the front cortex, the core and the back cortex."""
        return [self.CORTEX_INDEX, self.CORE_INDEX, self.CORTEX_INDEX]


# ---------------------------------------------------------------------------
# Lenses with a gradient index
# ---------------------------------------------------------------------------


class PolynomialLens(Lens):
    """A lens whose refractive index is a polynomial, in one part or in a front and a back part.

    In each part the index is ``a0 + a1 z + a2 z^2 + a3 z^3 + a4 z^4 + b1 r^2 + b2 r^4``, with r the distance from
    the axis of the lens. In the front part z is the depth behind the front vertex. A lens with a back part has a
    flat surface ``join_depth`` behind the front vertex, and in the back part z is the depth behind that surface.
    The lenses of Goncharov & Dainty (2007), Atchison (2006) and Liou & Brennan (1997) have this form.

    A class of this kind has ``front_radius``, ``front_k``, ``back_radius``, ``back_k``, ``thickness``,
    ``front_axial`` (a0 to a4), ``front_radial`` (b1 and b2), ``join_depth``, ``back_axial`` and ``back_radial``,
    as fields or as properties. ``join_depth``, ``back_axial`` and ``back_radial`` are None for a lens with one
    part.
    """

    def own_surfaces(self) -> list[Surface]:
        """The front surface, the flat surface where a back part starts, and the back surface, in the own frame."""
        front = ConicSurface(np.zeros(3), self.front_radius, self.front_k, diameter=self.diameter)
        back = ConicSurface(
            np.array([0.0, 0.0, self.thickness]), self.back_radius, self.back_k, diameter=self.diameter
        )
        if self.join_depth is None:
            return [front, back]
        return [front, _flat_surface_at(self.join_depth), back]

    def refractive_indices(self) -> list[RefractiveIndex]:
        """The gradient index of each part of the lens, in the own frame of the lens."""
        front_part = PolynomialIndex(np.zeros(3), self.front_axial, self.front_radial)
        if self.join_depth is None:
            return [front_part]
        join = np.array([0.0, 0.0, self.join_depth])
        return [front_part, PolynomialIndex(join, self.back_axial, self.back_radial)]


GONCHAROV_AGES = (20, 30, 40)
GONCHAROV_KINDS = ("unbalanced", "balanced", "simplified")

# Table 2 of Goncharov & Dainty (2007) for the ages 20, 30 and 40: lens thickness, front radius, back radius, and
# the depth of the aqueous behind a cornea of 0.55 mm.
_GONCHAROV_SHAPE = {
    20: (3.49, 12.28, -7.87, 3.28),
    30: (3.69, 11.51, -7.67, 3.06),
    40: (3.89, 10.74, -7.47, 2.84),
}
_GONCHAROV_CORNEAL_THICKNESS = 0.55
# Table 3: the index at the lens surface, the rise of the index to its highest value, the conic constants of the
# front and the back surface, and the depth of the plane of the highest index behind the front vertex.
# The surface index of the unbalanced lenses is assigned to the ages as section 5.A describes it, falling by 0.004
# per decade. With these values the lenses have the powers of Table 6 and the eyes the powers of Table 3.
_GONCHAROV_OPTICS = {
    (20, "unbalanced"): (1.377, 0.035, -2.8, 2.9, 1.47),
    (30, "unbalanced"): (1.373, 0.035, -2.9, 2.8, 1.67),
    (40, "unbalanced"): (1.369, 0.035, -3.0, 2.7, 1.87),
    (20, "balanced"): (1.376, 0.040, 0.0, 2.0, 1.77),
    (30, "balanced"): (1.376, 0.040, -1.0, 1.0, 2.00),
    (40, "balanced"): (1.376, 0.040, -2.0, 0.0, 2.22),
    (20, "simplified"): (1.362, 0.040, -1.0, 0.5, 1.54),
    (30, "simplified"): (1.362, 0.040, -1.0, 0.5, 1.68),
    (40, "simplified"): (1.362, 0.040, -1.0, 0.5, 1.81),
}
# Tables 4 and 5: the coefficients n1 to n6 of their Eq. 1. For the unbalanced and the balanced lenses they are
# followed by n4,2, n5,2 and n6,2 of their Eq. 2, in which n3,2 is 0.
# The coefficient n5 of the simplified lens for age 20 has the sign that Eq. 9 gives. With it the index on the axis
# is 1.362 at the back vertex and 1.402 at the plane of the highest index, the values of the caption of Fig. 9.
_GONCHAROV_COEFFICIENTS = {
    (20, "unbalanced"): (
        -0.0017476,
        0.0000218,
        0.0429220,
        -0.0100135,
        -0.0019289,
        -0.0000707,
        -0.0041134,
        0.0,
        -0.0003318,
    ),
    (30, "unbalanced"): (
        -0.0015986,
        0.0000183,
        0.0367995,
        -0.0063555,
        -0.0015967,
        -0.0000659,
        -0.003927,
        0.0,
        -0.0002636,
    ),
    (40, "unbalanced"): (
        -0.0014833,
        0.0000157,
        0.0318609,
        -0.0042843,
        -0.0013502,
        -0.0000629,
        -0.0037343,
        0.0,
        -0.0002151,
    ),
    (20, "balanced"): (
        -0.0019829,
        0.0000246,
        0.0486997,
        -0.0168058,
        0.0012071,
        -0.0000246,
        -0.0082314,
        -0.0026985,
        -0.0002212,
    ),
    (30, "balanced"): (-0.0017358, 0.0000188, 0.0399587, -0.0099794, 0.0, 0.0, -0.0107824, -0.0018025, -0.0000753),
    (40, "balanced"): (
        -0.0015200,
        0.0000144,
        0.0326487,
        -0.0051421,
        -0.0006203,
        -0.0000144,
        -0.0128755,
        -0.0008624,
        -0.0000144,
    ),
    (20, "simplified"): (-0.0023783, -0.0000110, 0.0584122, -0.0258500, 0.0035000, -0.0002547),
    (30, "simplified"): (-0.0021490, -0.0000106, 0.0494670, -0.0159580, 0.0001715, 0.0001410),
    (40, "simplified"): (-0.0019508, -0.0000090, 0.0419020, -0.0085090, -0.0020070, 0.0003663),
}


@dataclass
class Goncharov2007Lens(PolynomialLens):
    """A gradient-index lens of the wide-field schematic eyes of Goncharov & Dainty (2007).

    The paper gives eyes for the ages 20, 30 and 40, and three lenses for each age. In the unbalanced and the
    balanced lens the refractive index is a polynomial in a front and a back part, which join at the plane of the
    highest index, and the surfaces of equal index follow the lens surfaces. Such a lens has that plane as a flat
    surface between its front and its back surface. The balanced lens has the same index
    at its front and its back vertex. In the unbalanced lens the index at the back surface is higher than at the
    front surface. The simplified lens has one polynomial for the whole lens. The lenses do not accommodate.

    The shape of the lens comes from Table 2 of the paper, the surface index, the rise of the index and the conic
    constants from Table 3, and the coefficients of the index from Tables 4 and 5. The surface index of the
    unbalanced lens is 1.377, 1.373 and 1.369 for the ages 20, 30 and 40. It follows section 5.A, where this index
    falls by 0.004 per decade, and the lens powers of Table 6. The coefficient n5 of the simplified lens for age 20
    is +0.0035000, with the sign that Eq. 9 gives. Goncharov & Dainty (2007) do not give a lens diameter, so the lens
    uses the default diameter of 9.1 mm from Atchison (2006).

    Attributes:
        age: Age of the eye in years: 20, 30 or 40.
        kind: "unbalanced", "balanced" or "simplified".

    Raises:
        ValueError: If the age or the kind is not one of those in the paper.

    """

    age: int = 30
    kind: str = "balanced"

    def __post_init__(self) -> None:
        """Check the age and the kind."""
        super().__post_init__()
        if self.age not in GONCHAROV_AGES:
            raise ValueError(f"age must be one of {GONCHAROV_AGES}, got {self.age}.")
        if self.kind not in GONCHAROV_KINDS:
            raise ValueError(f"kind must be one of {GONCHAROV_KINDS}, got {self.kind!r}.")

    @property
    def lens_type(self) -> str:
        """The name of this kind of lens."""
        return "goncharov_2007"

    @property
    def paper_chamber_depth(self) -> float:
        """Depth of the front vertex behind the corneal apex in the eye of the paper for this age, in mm."""
        return _GONCHAROV_CORNEAL_THICKNESS + _GONCHAROV_SHAPE[self.age][3]

    @property
    def thickness(self) -> float:
        """Distance between the front and the back vertex in mm."""
        return _GONCHAROV_SHAPE[self.age][0]

    @property
    def front_radius(self) -> float:
        """Radius of curvature of the front surface in mm."""
        return _GONCHAROV_SHAPE[self.age][1]

    @property
    def back_radius(self) -> float:
        """Radius of curvature of the back surface in mm."""
        return _GONCHAROV_SHAPE[self.age][2]

    @property
    def front_k(self) -> float:
        """Conic constant of the front surface."""
        return _GONCHAROV_OPTICS[self.age, self.kind][2]

    @property
    def back_k(self) -> float:
        """Conic constant of the back surface."""
        return _GONCHAROV_OPTICS[self.age, self.kind][3]

    @property
    def surface_index(self) -> float:
        """Refractive index at the front vertex of the lens."""
        return _GONCHAROV_OPTICS[self.age, self.kind][0]

    @property
    def highest_index(self) -> float:
        """The highest refractive index in the lens, on its axis."""
        surface_index, rise = _GONCHAROV_OPTICS[self.age, self.kind][:2]
        return surface_index + rise

    @property
    def highest_index_depth(self) -> float:
        """Depth behind the front vertex of the plane where the index on the axis is highest, in mm."""
        return _GONCHAROV_OPTICS[self.age, self.kind][4]

    @property
    def _coefficients(self) -> tuple[float, ...]:
        """The coefficients n1 to n6 of Eq. 1, followed by n4,2, n5,2 and n6,2 of Eq. 2 for a lens with two parts."""
        return _GONCHAROV_COEFFICIENTS[self.age, self.kind]

    @property
    def front_axial(self) -> tuple[float, ...]:
        """The axial coefficients a0 to a4 of the front part, or of the whole simplified lens."""
        _, _, n3, n4, n5, n6, *_ = self._coefficients
        return (self.surface_index, n3, n4, n5, n6)

    @property
    def front_radial(self) -> tuple[float, float]:
        """The radial coefficients b1 and b2 of the front part, or of the whole simplified lens."""
        n1, n2, *_ = self._coefficients
        return (n1, n2)

    @property
    def join_depth(self) -> float | None:
        """Depth of the plane of the highest index behind the front vertex in mm, or None for the simplified lens."""
        return None if self.kind == "simplified" else self.highest_index_depth

    @property
    def back_axial(self) -> tuple[float, ...] | None:
        """The axial coefficients a0 to a4 of the back part, or None for the simplified lens."""
        if self.kind == "simplified":
            return None
        *_, n42, n52, n62 = self._coefficients
        return (self.highest_index, 0.0, n42, n52, n62)

    @property
    def back_radial(self) -> tuple[float, float] | None:
        """The radial coefficients b1 and b2 of the back part, or None for the simplified lens."""
        return None if self.kind == "simplified" else self.front_radial


@dataclass
class Atchison2006Lens(PolynomialLens):
    """The gradient-index lens of the emmetropic eye model of Atchison (2006), for a 25-year-old eye.

    The refractive index rises from 1.371 at the edge to 1.418 in the middle. It is a parabola along the axis in
    a front part of 1.44 mm and a back part of 2.16 mm, and a parabola across the axis. The values are those of
    section 2.3.5 of the paper. The lens does not accommodate.
    """

    # Depth of the front vertex behind the corneal apex in the paper: cornea 0.55 mm and anterior chamber 3.15 mm.
    PAPER_CHAMBER_DEPTH: ClassVar[float] = 3.70
    front_radius: ClassVar[float] = 11.48
    front_k: ClassVar[float] = -5.0
    back_radius: ClassVar[float] = -5.9
    back_k: ClassVar[float] = -2.0
    # A front part of 1.44 mm and a back part of 2.16 mm.
    join_depth: ClassVar[float] = 1.44
    thickness: ClassVar[float] = 3.6
    # The paper's Eqs. 16 and 17: the index of the front part with Z from the front vertex, and of the back part
    # with Z from the plane where the two parts join.
    front_axial: ClassVar[tuple[float, ...]] = (1.371, 0.0652778, -0.0226659, 0.0, 0.0)
    front_radial: ClassVar[tuple[float, float]] = (-0.0020399, 0.0)
    back_axial: ClassVar[tuple[float, ...]] = (1.418, 0.0, -0.0100737, 0.0, 0.0)
    back_radial: ClassVar[tuple[float, float]] = (-0.0020399, 0.0)

    @property
    def lens_type(self) -> str:
        """The name of this kind of lens."""
        return "atchison_2006"


@dataclass
class LiouBrennan1997Lens(PolynomialLens):
    """The gradient-index lens of the model eye of Liou & Brennan (1997).

    The refractive index is a parabola along the axis in a front part of 1.59 mm and a back part of 2.43 mm, and a
    parabola across the axis. It is 1.368 at the front vertex and 1.407 where the two parts join. The values are
    those of Tables A3.15 and A3.16 of Atchison & Smith (2023), *Optics of the Human Eye*. The lens does not
    accommodate.
    """

    # Depth of the front vertex behind the corneal apex in the paper: cornea 0.50 mm and aqueous 3.16 mm.
    PAPER_CHAMBER_DEPTH: ClassVar[float] = 3.66
    front_radius: ClassVar[float] = 12.40
    front_k: ClassVar[float] = -0.94
    back_radius: ClassVar[float] = -8.10
    back_k: ClassVar[float] = 0.96
    # A front part of 1.59 mm and a back part of 2.43 mm.
    join_depth: ClassVar[float] = 1.59
    thickness: ClassVar[float] = 4.02
    front_axial: ClassVar[tuple[float, ...]] = (1.368, 0.049057, -0.015427, 0.0, 0.0)
    front_radial: ClassVar[tuple[float, float]] = (-0.001978, 0.0)
    back_axial: ClassVar[tuple[float, ...]] = (1.407, 0.0, -0.006605, 0.0, 0.0)
    back_radial: ClassVar[tuple[float, float]] = (-0.001978, 0.0)

    @property
    def lens_type(self) -> str:
        """The name of this kind of lens."""
        return "liou_brennan_1997"


@dataclass
class CustomPolynomialLens(PolynomialLens):
    """A lens whose refractive index is a polynomial, from the user's own values.

    The form of the index is that of ``PolynomialLens``. With ``join_depth`` None the lens has one polynomial,
    and ``back_axial`` and ``back_radial`` must be None too. With a ``join_depth`` the lens has a front and a back
    part, and the coefficients of the back part must be given.

    Attributes:
        front_radius: Radius of curvature of the front surface at its vertex in mm, positive.
        front_k: Conic constant of the front surface.
        back_radius: Radius of curvature of the back surface at its vertex in mm, negative.
        back_k: Conic constant of the back surface.
        thickness: Distance between the front and the back vertex in mm.
        front_axial: The coefficients a0 to a4 of the front part, with z in mm from the front vertex.
        front_radial: The coefficients b1 and b2 of the front part.
        join_depth: Depth in mm behind the front vertex of the flat surface where the back part starts, or None.
        back_axial: The coefficients a0 to a4 of the back part, with z in mm from the flat surface, or None.
        back_radial: The coefficients b1 and b2 of the back part, or None.

    Raises:
        ValueError: If the front radius is not above 0, the back radius is not below 0, the thickness is not above
            0, ``join_depth`` is not between the two vertices, the coefficients of the back part are given without
            a ``join_depth`` or missing with one, a part has not 5 axial and 2 radial coefficients, or the index
            at the front vertex is below 1.

    """

    front_radius: float
    front_k: float
    back_radius: float
    back_k: float
    thickness: float
    front_axial: tuple[float, ...]
    front_radial: tuple[float, float]
    join_depth: float | None = None
    back_axial: tuple[float, ...] | None = None
    back_radial: tuple[float, float] | None = None

    def __post_init__(self) -> None:
        """Check the values of the lens, and store the coefficients as tuples."""
        super().__post_init__()
        _check_own_shape(self.front_radius, self.back_radius, self.thickness)
        back_given = (self.back_axial is not None, self.back_radial is not None)
        if self.join_depth is None and any(back_given):
            raise ValueError("back_axial and back_radial need a join_depth.")
        if self.join_depth is not None:
            if not all(back_given):
                raise ValueError("A lens with a join_depth needs back_axial and back_radial.")
            if not 0.0 < self.join_depth < self.thickness:
                raise ValueError(f"join_depth must lie between 0 and the thickness, got {self.join_depth}.")
            self.back_axial, self.back_radial = tuple(self.back_axial), tuple(self.back_radial)
        self.front_axial, self.front_radial = tuple(self.front_axial), tuple(self.front_radial)
        self.refractive_indices()
        _check_own_index("front_axial[0]", self.front_axial[0])

    @property
    def lens_type(self) -> str:
        """The name of this kind of lens."""
        return "custom_polynomial"


class PowerLawLens(Lens):
    """A lens whose refractive index follows a power law in a front and a back part.

    This is the lens of Navarro et al. (2007a). The index rises from ``surface_index`` to
    ``center_index``, which it has at the point on the axis that lies ``front_part`` behind the front vertex. In
    each part the surfaces of equal index are conic surfaces with the apex radius of the lens surface of that
    part and a conic constant of their own, ``front_index_k`` or ``back_index_k``.

    The lens has five surfaces from front to back: the front surface, the outermost surface of equal index of the
    front part, the surface on which the two parts join, the outermost surface of equal index of the back part,
    and the back surface. Between a lens surface and the outermost surface of equal index next to it the index is
    ``surface_index``. This zone has no thickness on the axis. Where the surfaces of equal index have the conic
    constant of the lens surface, the zone has no thickness anywhere. The two parts join on the conic surface on
    which their indices are equal.

    A class of this kind has ``front_radius``, ``front_k``, ``back_radius``, ``back_k``, ``thickness``,
    ``front_part``, ``front_index_k``, ``back_index_k``, ``surface_index``, ``center_index`` and ``exponent``,
    as fields or as properties.

    Raises:
        ValueError: If a conic constant of the surfaces of equal index is below the conic constant of the lens
            surface of that part. The outermost surface of equal index would then lie outside the lens.

    """

    def __post_init__(self) -> None:
        """Check that the outermost surfaces of equal index lie inside the lens."""
        super().__post_init__()
        for part in ("front", "back"):
            index_k, surface_k = getattr(self, f"{part}_index_k"), getattr(self, f"{part}_k")
            if not index_k >= surface_k:
                raise ValueError(f"{part}_index_k must be at least {part}_k ({surface_k}), got {index_k}.")

    def _join_surface(self) -> Surface:
        """The surface on which the index of the front part equals the index of the back part.

        With r the distance from the axis and u the depth behind the point of the center index, the levels of
        the two parts differ by ``a r^2 + b u^2 + c u``. The surface on which they are equal is a conic with its
        apex at the point of the center index, the apex radius ``-c / (2 a)`` and the conic constant
        ``b / a - 1``, and the plane through that point where a is 0. It is the surface of Eq. 4 of Navarro
        (2014).
        """
        front_part, back_part = self.front_part, self.thickness - self.front_part
        front_shape, back_shape = 1.0 + self.front_index_k, 1.0 + self.back_index_k
        front_at_center = front_shape * front_part**2 - 2.0 * self.front_radius * front_part
        back_at_center = back_shape * back_part**2 + 2.0 * self.back_radius * back_part
        a = 1.0 / front_at_center - 1.0 / back_at_center
        b = front_shape / front_at_center - back_shape / back_at_center
        c = (2.0 * front_shape * front_part - 2.0 * self.front_radius) / front_at_center + (
            2.0 * back_shape * back_part + 2.0 * self.back_radius
        ) / back_at_center
        if not abs(a) > 0.0:
            return _flat_surface_at(front_part)
        return ConicSurface(np.array([0.0, 0.0, front_part]), -c / (2.0 * a), b / a - 1.0, diameter=self.diameter)

    def own_surfaces(self) -> list[Surface]:
        """The five surfaces of the lens from front to back, in the own frame of the lens."""
        front_vertex, back_vertex = np.zeros(3), np.array([0.0, 0.0, self.thickness])
        return [
            ConicSurface(front_vertex, self.front_radius, self.front_k, diameter=self.diameter),
            ConicSurface(front_vertex, self.front_radius, self.front_index_k, diameter=self.diameter),
            self._join_surface(),
            ConicSurface(back_vertex, self.back_radius, self.back_index_k, diameter=self.diameter),
            ConicSurface(back_vertex, self.back_radius, self.back_k, diameter=self.diameter),
        ]

    def refractive_indices(self) -> list[RefractiveIndex]:
        """The index of the front zone, of the front part, of the back part and of the back zone, in the own frame."""
        front = PowerLawIndex(
            np.zeros(3),
            self.front_radius,
            self.front_index_k,
            self.front_part,
            self.center_index,
            self.surface_index,
            self.exponent,
        )
        back = PowerLawIndex(
            np.array([0.0, 0.0, self.thickness]),
            self.back_radius,
            self.back_index_k,
            self.front_part - self.thickness,
            self.center_index,
            self.surface_index,
            self.exponent,
        )
        return [self.surface_index, front, back, self.surface_index]


@dataclass
class CustomPowerLawLens(PowerLawLens):
    """A lens whose refractive index follows a power law, from the user's own values.

    The form of the index is that of ``PowerLawLens``.

    Attributes:
        front_radius: Radius of curvature of the front surface at its vertex in mm, positive.
        front_k: Conic constant of the front surface.
        back_radius: Radius of curvature of the back surface at its vertex in mm, negative.
        back_k: Conic constant of the back surface.
        thickness: Distance between the front and the back vertex in mm.
        front_part: Depth in mm behind the front vertex of the point on the axis with the center index.
        front_index_k: Conic constant of the surfaces of equal index in the front part.
        back_index_k: Conic constant of the surfaces of equal index in the back part.
        surface_index: Refractive index at the lens surface.
        center_index: Refractive index at the center of the lens.
        exponent: Exponent of the power law, at least 1.

    Raises:
        ValueError: If the front radius is not above 0, the back radius is not below 0, the thickness is not above
            0, ``front_part`` is not between the two vertices, an index is below 1, a conic constant of the
            surfaces of equal index is below that of the lens surface of its part, or the exponent is below 1.

    """

    front_radius: float
    front_k: float
    back_radius: float
    back_k: float
    thickness: float
    front_part: float
    front_index_k: float
    back_index_k: float
    surface_index: float
    center_index: float
    exponent: float

    def __post_init__(self) -> None:
        """Check the values of the lens."""
        super().__post_init__()
        _check_own_shape(self.front_radius, self.back_radius, self.thickness)
        if not 0.0 < self.front_part < self.thickness:
            raise ValueError(f"front_part must lie between 0 and the thickness, got {self.front_part}.")
        _check_own_index("surface_index", self.surface_index)
        _check_own_index("center_index", self.center_index)
        self.refractive_indices()

    @property
    def lens_type(self) -> str:
        """The name of this kind of lens."""
        return "custom_power_law"


NAVARRO_2014_AGES = (20.0, 70.0)
NAVARRO_2014_MAX_ACCOMMODATION = 8.0


@dataclass
class Navarro2014Lens(PowerLawLens):
    """The gradient-index lens of the eye model of Navarro (2014), which changes with age and accommodation.

    The shape of the lens, the conic constants of its surfaces of equal index and the share of its front part
    come from Table 2 of the paper. The index at the lens surface, the index at the center and the exponent come
    from Table 3, and the depth of the aqueous from Table 1. The indices are those for 555 nm, the wavelength
    for which the paper gives the power of the eye. The paper describes eyes from 20 to 70 years and accommodation
    up to 8 D.

    Attributes:
        age: Age of the eye in years, from 20 to 70.
        accommodation: Accommodation stimulus in diopters, from 0 to 8. 0 is the relaxed lens.

    Raises:
        ValueError: If the age is not between 20 and 70, or the accommodation is not between 0 and 8.

    """

    age: float = 30.0
    accommodation: float = 0.0

    def __post_init__(self) -> None:
        """Check the age and the accommodation."""
        youngest, oldest = NAVARRO_2014_AGES
        if not youngest <= self.age <= oldest:
            raise ValueError(f"age must be between {youngest} and {oldest} years, got {self.age}.")
        if not 0.0 <= self.accommodation <= NAVARRO_2014_MAX_ACCOMMODATION:
            raise ValueError(
                f"accommodation must be between 0 and {NAVARRO_2014_MAX_ACCOMMODATION} diopters, "
                f"got {self.accommodation}."
            )
        super().__post_init__()

    @property
    def lens_type(self) -> str:
        """The name of this kind of lens."""
        return "navarro_2014"

    @property
    def paper_chamber_depth(self) -> float:
        """Depth of the front vertex of the relaxed lens behind the corneal apex in the eye of the paper, in mm.

        The cornea of the paper is 0.55 mm thick.
        """
        return 0.55 + 3.87 - 0.010 * self.age

    @property
    def front_radius(self) -> float:
        """Radius of curvature of the front surface in mm."""
        return 1.0 / (1.0 / (12.7 - 0.058 * self.age) + 0.0077 * self.accommodation)

    @property
    def front_k(self) -> float:
        """Conic constant of the front surface."""
        return -4.0 - 0.5 * self.accommodation

    @property
    def back_radius(self) -> float:
        """Radius of curvature of the back surface in mm."""
        return -1.0 / (1.0 / (5.9 - 0.013 * self.age) + 0.0043 * self.accommodation)

    @property
    def back_k(self) -> float:
        """Conic constant of the back surface."""
        return -3.0

    @property
    def thickness(self) -> float:
        """Distance between the front and the back vertex in mm."""
        return 2.93 + 0.0236 * self.age + (0.058 - 0.0005 * self.age) * self.accommodation

    @property
    def front_part(self) -> float:
        """Depth behind the front vertex of the point on the axis with the center index, in mm."""
        return 0.6 * self.thickness

    @property
    def front_index_k(self) -> float:
        """Conic constant of the surfaces of equal index in the front part."""
        return -0.1480 * self.age + 1.458e-3 * self.age**2

    @property
    def back_index_k(self) -> float:
        """Conic constant of the surfaces of equal index in the back part."""
        return 0.422 - 0.131 * self.age + 1.295e-3 * self.age**2

    @property
    def surface_index(self) -> float:
        """Refractive index at the lens surface."""
        return 1.3726

    @property
    def center_index(self) -> float:
        """Refractive index at the center of the lens, the highest in the lens."""
        return 1.4264 + 3.55e-4 * self.age - 7.5e-6 * self.age**2

    @property
    def exponent(self) -> float:
        """Exponent of the power law by which the index falls from the center to the surface."""
        return 2.85 + 1.1e-7 * self.age**4

    @property
    def forward_shift(self) -> float:
        """Distance in mm by which the front vertex has moved toward the cornea."""
        return (0.048 - 0.0004 * self.age) * self.accommodation


_LENS_CLASSES: dict[str, type[Lens]] = {
    "custom_conic": CustomConicLens,
    "navarro_1985": Navarro1985Lens,
    "arizona": ArizonaLens,
    "le_grand": LeGrandLens,
    "gullstrand": GullstrandLens,
    "goncharov_2007": Goncharov2007Lens,
    "atchison_2006": Atchison2006Lens,
    "liou_brennan_1997": LiouBrennan1997Lens,
    "navarro_2014": Navarro2014Lens,
    "custom_polynomial": CustomPolynomialLens,
    "custom_power_law": CustomPowerLawLens,
}
