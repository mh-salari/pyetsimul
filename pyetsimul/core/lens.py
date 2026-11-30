"""The crystalline lens: a sequence of surfaces behind the pupil with a refractive index between them."""

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass, fields
from typing import ClassVar

import numpy as np

from ..geometry.listings_law import calculate_eye_rotation
from ..optics.surfaces import ConicSurface, PlacedSurface, Surface
from ..types import Vector3D
from .default_configs import LensDefaults

VACUUM_REFRACTIVE_INDEX = 1.0  # no medium has a lower refractive index
MAX_TILT_DEG = 90.0  # a tilt of 90 degrees would turn the lens axis across the axis of the eye
EYE_SIDES = ("right", "left")

# The outward direction of an untilted lens axis in eye-local coordinates, toward the cornea.
_OUTWARD_AXIS = np.array([0.0, 0.0, -1.0])


# ---------------------------------------------------------------------------
# The lens type
# ---------------------------------------------------------------------------


@dataclass(kw_only=True)
class Lens(ABC):
    """A crystalline lens.

    A lens is a sequence of surfaces from front to back with one refractive index between each pair of
    neighboring surfaces. In its own frame the front vertex is at the origin and the axis points along +z, into
    the eye.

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
    def refractive_indices(self) -> list[float]:
        """The refractive index behind each surface except the last, from front to back."""

    @property
    def forward_shift(self) -> float:
        """Distance in mm by which accommodation moves the front vertex toward the cornea. It is 0 for a relaxed lens."""
        return 0.0

    def surfaces_in_eye(self, front_vertex_z: float, which_eye: str) -> list[Surface]:
        """The surfaces of the lens from front to back, in eye-local coordinates.

        The untilted and centered lens has its axis on the z axis of the eye and its front vertex at
        ``front_vertex_z``. A tilt turns the lens about the midpoint of its axis, by the smallest rotation without
        a roll. Temporal is +x for the right eye and -x for the left eye.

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
        surfaces = self.own_surfaces()
        if not (abs(self.tilt_temporal_deg) > 0.0 or abs(self.tilt_up_deg) > 0.0):
            return [surface.shifted(translation) for surface in surfaces]

        temporal, up = np.radians(self.tilt_temporal_deg), np.radians(self.tilt_up_deg)
        tilted_axis = np.array([
            temporal_x * np.sin(temporal) * np.cos(up),
            np.sin(up),
            -np.cos(temporal) * np.cos(up),
        ])
        rotation = np.asarray(calculate_eye_rotation(Vector3D(*_OUTWARD_AXIS), Vector3D(*tilted_axis)))
        pivot = np.array([0.0, 0.0, self.thickness / 2.0])
        return [PlacedSurface(surface, rotation, pivot - rotation @ pivot + translation) for surface in surfaces]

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
class ConicLens(TwoSurfaceLens):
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
        if not self.front_radius > 0.0:
            raise ValueError(f"front_radius must be above 0 mm, got {self.front_radius}.")
        if not self.back_radius < 0.0:
            raise ValueError(f"back_radius must be below 0 mm, got {self.back_radius}.")
        if not self.thickness > 0.0:
            raise ValueError(f"thickness must be above 0 mm, got {self.thickness}.")
        if not self.refractive_index >= VACUUM_REFRACTIVE_INDEX:
            raise ValueError(f"refractive_index must be at least 1, got {self.refractive_index}.")

    @property
    def lens_type(self) -> str:
        """The name of this kind of lens."""
        return "conic"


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


_LENS_CLASSES: dict[str, type[Lens]] = {
    "conic": ConicLens,
    "navarro_1985": Navarro1985Lens,
    "arizona": ArizonaLens,
    "le_grand": LeGrandLens,
    "gullstrand": GullstrandLens,
}
