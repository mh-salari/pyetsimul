"""Eyelid model, a sphere around the eye with an elliptical opening."""

from dataclasses import dataclass

import numpy as np

from ..types import Position3D
from .default_configs import EyelidDefaults


@dataclass
class Eyelid:
    """Eyelids as a sphere around the eye with an elliptical opening on its front half.

    The opening is an ellipse in the frontal plane, between the upper and the lower lid margin. The two margins
    are placed from the centre of the pupil. When the eye looks up or down they follow it, by the distances that
    Mastropietro et al. (2009) measured at seven vertical gaze angles. Beyond 30 degrees, where the measurements
    end, the distances at 30 degrees are used. The lids do not move when the eye looks sideways.

    ``openness`` closes the eye from above. The lower lid margin stays where it is and the upper one comes down,
    because a blink is mostly a movement of the upper lid (Nyström et al., 2024).

    Attributes:
        center: Centre of the sphere, in eyelid coordinates.
        sphere_radius: Radius of the sphere in mm, half the axial length of the eye.
        openness: Position of the upper lid, from 0 (closed) to 1 (open).
        width: Width of the opening in mm, between the two corners of the eye.
        upper_margin: Distance in mm from the pupil centre up to the upper lid margin, for an open eye that looks
            straight ahead.
        lower_margin: Distance in mm from the pupil centre down to the lower lid margin, for an eye that looks
            straight ahead.
        gaze_elevation_deg: How far the eye is turned up (positive) or down from straight ahead, in degrees. The
            eye sets it.
        pupil_height: Height in mm of the pupil centre above the centre of the sphere. The eye sets it.

    Raises:
        ValueError: If the width or one of the two margins is not above 0.

    """

    center: Position3D
    sphere_radius: float
    openness: float
    width: float = EyelidDefaults.WIDTH
    upper_margin: float = EyelidDefaults.UPPER_MARGIN
    lower_margin: float = EyelidDefaults.LOWER_MARGIN
    gaze_elevation_deg: float = 0.0
    pupil_height: float = 0.0

    def __post_init__(self) -> None:
        """Check the size of the opening."""
        for name in ("width", "upper_margin", "lower_margin"):
            if not getattr(self, name) > 0:
                raise ValueError(f"{name} must be above 0 mm, got {getattr(self, name)}.")

    def lid_margins(self) -> tuple[float, float]:
        """Heights of the lower and the upper lid margin above the centre of the sphere, in mm."""
        angles = EyelidDefaults.GAZE_ANGLES_DEG
        straight = angles.index(0.0)
        upper_at_gaze = np.interp(self.gaze_elevation_deg, angles, EyelidDefaults.UPPER_MARGIN_AT_GAZE)
        lower_at_gaze = np.interp(self.gaze_elevation_deg, angles, EyelidDefaults.LOWER_MARGIN_AT_GAZE)
        # The measured change from straight gaze is added to this eyelid's own margins.
        upper_distance = self.upper_margin + upper_at_gaze - EyelidDefaults.UPPER_MARGIN_AT_GAZE[straight]
        lower_distance = self.lower_margin + lower_at_gaze - EyelidDefaults.LOWER_MARGIN_AT_GAZE[straight]
        lower = self.pupil_height - lower_distance
        open_upper = self.pupil_height + upper_distance
        openness = float(np.clip(self.openness, 0.0, 1.0))
        return float(lower), float(lower + openness * (open_upper - lower))

    def ellipse_axes(self) -> tuple[float, float]:
        """Width and height of the elliptical opening, in mm. The height is the distance between the lid margins."""
        lower, upper = self.lid_margins()
        return float(self.width), upper - lower

    def ellipse_center_offset(self) -> float:
        """Height of the centre of the ellipse above the centre of the sphere, in mm."""
        lower, upper = self.lid_margins()
        return 0.5 * (lower + upper)

    def point_within_eyelid(self, p: Position3D) -> bool:
        """Predicate: True if a point lies on the eyelid surface (not the opening).

        Assumes points near the spherical surface. Front hemisphere is toward -Z.

        Args:
            p: Point to test

        """
        cx, cy, cz = self.center.x, self.center.y, self.center.z
        px, py, pz = p.x, p.y, p.z

        # Back hemisphere (pz > cz) is always eyelid skin for occlusion purposes
        if pz > cz:
            return True

        width, height = self.ellipse_axes()
        if width <= 0.0 or height <= 0.0:
            return True

        y_rel = (py - cy) - self.ellipse_center_offset()
        ellipse_test = ((px - cx) / (width / 2.0)) ** 2 + (y_rel / (height / 2.0)) ** 2

        # Inside ellipse is opening (not eyelid)
        return not ellipse_test <= 1.0

    def serialize(self) -> dict:
        """Serialize to dictionary representation."""
        return {
            "center": self.center.serialize(),
            "sphere_radius": float(self.sphere_radius),
            "openness": float(self.openness),
            "width": float(self.width),
            "upper_margin": float(self.upper_margin),
            "lower_margin": float(self.lower_margin),
            "gaze_elevation_deg": float(self.gaze_elevation_deg),
            "pupil_height": float(self.pupil_height),
        }

    @classmethod
    def deserialize(cls, data: dict) -> "Eyelid":
        """Deserialize from dictionary representation."""
        return cls(
            center=Position3D.deserialize(data["center"]),
            sphere_radius=data["sphere_radius"],
            openness=data["openness"],
            width=data["width"],
            upper_margin=data["upper_margin"],
            lower_margin=data["lower_margin"],
            gaze_elevation_deg=data["gaze_elevation_deg"],
            pupil_height=data["pupil_height"],
        )


def create_eyelid(
    center: Position3D,
    sphere_radius: float,
    openness: float,
    width: float = EyelidDefaults.WIDTH,
    upper_margin: float = EyelidDefaults.UPPER_MARGIN,
    lower_margin: float = EyelidDefaults.LOWER_MARGIN,
) -> Eyelid:
    """Factory function to create an Eyelid with explicit parameters.

    Eye should pass its center and axial radius to avoid circular dependencies.
    """
    return Eyelid(
        center=center,
        sphere_radius=sphere_radius,
        openness=openness,
        width=width,
        upper_margin=upper_margin,
        lower_margin=lower_margin,
    )
