"""Eye rotation center: the point the rigid eye pivots about as gaze direction changes.

The human eye has no unique center of rotation: it lies about 15 mm behind the cornea in horizontal
gaze and about 12.5 mm in vertical gaze (Atchison & Smith, *Optics of the Human Eye*, 2nd ed., 2023,
Section 1.7, after Fry & Hill 1962 and Ohlendorf et al. 2022).

Two models are provided. :class:`EyeballCenter` rotates the whole eye rigidly about one center, the
same point for every gaze direction. :class:`RotationCenter` makes the rotation-center depth (corneal
apex to pivot, in millimeters) depend on the gaze direction, blending the horizontal and vertical
values by the horizontal fraction of the gaze eccentricity. Both change only *where* the rigid eye
pivots; the cornea, pupil and every optical surface are left untouched.
"""

from dataclasses import asdict, dataclass


@dataclass
class EyeballCenter:
    """A single fixed rotation center on the optical axis.

    The eye rotates rigidly about one point for every gaze direction -- the simplest rotation model,
    carrying no depth or lateral offset of its own (unlike the gaze-dependent :class:`RotationCenter`).
    Where the point lies follows the cornea's placement convention. Under "center" it is the eye-local
    origin, which that convention defines as the center the eye turns about, so the origin stays at the
    eye's placement. Under "apex" the origin is the corneal apex, and the center is the center of the
    globe, half the axial length behind the apex.
    """

    def serialize(self) -> dict:  # noqa: PLR6301
        """Serialize to dictionary representation."""
        return {"type": "EyeballCenter"}


@dataclass
class RotationCenter:
    """Separate horizontal (azimuth) and vertical (elevation) rotation centers.

    Each center is a corneal-apex-to-pivot depth (mm) plus an optional lateral displacement off the
    optical axis: the horizontal center is displaced nasally by ``horizontal_nasal_mm`` and the
    vertical center superiorly by ``vertical_superior_mm``. Fry & Hill measured the azimuthal center
    about 14.8 mm behind the apex and 0.79 mm nasal, and the elevation center about 12.2 mm behind the
    apex and 0.33 mm superior; Aguirre's model uses two such centers to model the appearance of the
    rotated eye.

    ``depth_for`` and ``lateral_for`` blend the two centers linearly by the horizontal fraction of the
    gaze eccentricity, so purely horizontal gaze pivots about the azimuth center and purely vertical
    gaze about the elevation center. The lateral magnitudes default to zero, and setting both depths
    equal to the model's geometric apex-to-center distance reproduces the single fixed-center
    behavior exactly.

    References:
        Fry, G. A., & Hill, W. W. (1962). The center of rotation of the eye.
            Optometry and Vision Science, 39(11), 581-595.
        Fry, G. A., & Hill, W. W. (1963). The mechanics of elevating the eye.
            Optometry and Vision Science, 40(12), 707-716.
        Aguirre, G. K. (2021). A model of the appearance of the moving human eye.
            bioRxiv preprint. https://doi.org/10.1101/2021.02.02.429411

    """

    horizontal_depth_mm: float
    vertical_depth_mm: float
    horizontal_nasal_mm: float = 0.0
    vertical_superior_mm: float = 0.0
    # Optional gaze-varying vertical center: the elevation rotation-center depth may differ between up-gaze and
    # down-gaze, since the human center of rotation is not a single fixed point even within the vertical
    # meridian. ``None`` falls back to ``vertical_depth_mm`` for that direction, so an unset pair reproduces the
    # single fixed vertical depth.
    vertical_up_depth_mm: float | None = None
    vertical_down_depth_mm: float | None = None
    # When True, azimuth and elevation rotate about their own centers applied sequentially (Fick), as in
    # Aguirre (2021) / gkaModelEye, instead of blending both into a single on-axis pivot. The depth/lateral
    # fields above become the azimuth (horizontal) and elevation (vertical) Fick centers.
    fick: bool = False

    def vertical_depth(self, elevation: float) -> float:
        """Elevation rotation-center depth (mm) for a gaze elevation (rad; ``>= 0`` up, ``< 0`` down).

        Returns ``vertical_up_depth_mm`` for up-gaze and ``vertical_down_depth_mm`` for down-gaze when those
        are set, otherwise ``vertical_depth_mm`` for both -- so an unset gaze-varying center reproduces the
        single vertical depth exactly.
        """
        if elevation >= 0.0:
            return self.vertical_depth_mm if self.vertical_up_depth_mm is None else self.vertical_up_depth_mm
        return self.vertical_depth_mm if self.vertical_down_depth_mm is None else self.vertical_down_depth_mm

    def depth_for(self, horizontal_fraction: float, elevation: float = 0.0) -> float:
        """Rotation-center depth (mm) for a gaze with the given horizontal eccentricity fraction.

        Args:
            horizontal_fraction: Horizontal share of the gaze eccentricity, in ``[0, 1]`` (0 = purely
                vertical gaze, 1 = purely horizontal gaze).
            elevation: Gaze elevation (rad; ``>= 0`` up, ``< 0`` down), selecting the up/down vertical
                center when a gaze-varying vertical depth is set.

        Returns:
            The blended corneal-apex-to-pivot depth in millimeters.

        """
        vertical = self.vertical_depth(elevation)
        return vertical + (self.horizontal_depth_mm - vertical) * horizontal_fraction

    def lateral_for(self, horizontal_fraction: float, which_eye: str) -> tuple[float, float]:
        """Eye-local lateral pivot offset ``(x, y)`` in mm for the given horizontal fraction.

        The azimuth center's nasal displacement is signed by eye side (nasal is +x for the left eye
        and -x for the right, matching :mod:`~pyetsimul.core.off_axis_pupil`); the elevation center's
        superior displacement is +y for both eyes. Each is weighted by how horizontal (nasal) or
        vertical (superior) the gaze is, so the lateral offset vanishes at the center and matches the
        relevant center at the cardinal directions.

        Args:
            horizontal_fraction: Horizontal share of the gaze eccentricity, in ``[0, 1]``.
            which_eye: ``"left"`` or ``"right"``; sets the nasal sign.

        Returns:
            The eye-local ``(x, y)`` pivot offset in millimeters.

        """
        nasal = -self.horizontal_nasal_mm if which_eye == "right" else self.horizontal_nasal_mm
        return nasal * horizontal_fraction, self.vertical_superior_mm * (1.0 - horizontal_fraction)

    def serialize(self) -> dict:
        """Serialize to dictionary representation."""
        return {"type": "RotationCenter", **asdict(self)}


def deserialize_rotation_center(data: dict) -> EyeballCenter | RotationCenter:
    """Deserialize the rotation center of the class that ``type`` names from dictionary representation."""
    values = {name: value for name, value in data.items() if name != "type"}
    if data["type"] == "EyeballCenter":
        return EyeballCenter(**values)
    if data["type"] == "RotationCenter":
        return RotationCenter(**values)
    raise ValueError(f"Unknown rotation center type: {data['type']!r}")
