"""Tilt of the cornea's axis from a reference axis of the eye, for the right and the left eye."""

from dataclasses import asdict, dataclass

import numpy as np

from .default_configs import CornealTiltDefaults

# The axes a corneal tilt can be measured from. "optical_axis" is the eye's own axis; "keratometric_axis" is the
# axis of a corneal topographer whose distant fixation light the eye looks at.
CORNEAL_TILT_REFERENCES = ("optical_axis", "keratometric_axis")
# A tilt of 90 degrees would turn the corneal axis across the reference axis.
MAX_TILT_DEG = 90.0


@dataclass(frozen=True)
class CornealTilt:
    """Tilt of the cornea's axis from a reference axis of the eye, for the right and the left eye, in degrees.

    ``reference`` names the axis the angles are measured from. Positive temporal turns the cornea's outward axis
    toward the temple, positive up turns it upward.

    Raises:
        ValueError: If the reference is not one of ``CORNEAL_TILT_REFERENCES``, or an angle is not finite and
            below 90 degrees.

    """

    reference: str
    right_temporal_deg: float
    right_up_deg: float
    left_temporal_deg: float
    left_up_deg: float

    def __post_init__(self) -> None:
        """Check the reference axis and the angles."""
        if self.reference not in CORNEAL_TILT_REFERENCES:
            raise ValueError(f"reference must be one of {CORNEAL_TILT_REFERENCES}, got {self.reference!r}.")
        for name in ("right_temporal_deg", "right_up_deg", "left_temporal_deg", "left_up_deg"):
            angle = getattr(self, name)
            if not (np.isfinite(angle) and abs(angle) < MAX_TILT_DEG):
                raise ValueError(f"{name} must be between -{MAX_TILT_DEG} and {MAX_TILT_DEG} degrees, got {angle}.")

    def for_eye(self, which_eye: str) -> tuple[float, float]:
        """The (temporal, up) tilt of ``which_eye``, "right" or "left", in degrees.

        Raises:
            ValueError: If ``which_eye`` is neither "right" nor "left".

        """
        if which_eye == "right":
            return self.right_temporal_deg, self.right_up_deg
        if which_eye == "left":
            return self.left_temporal_deg, self.left_up_deg
        raise ValueError(f'which_eye must be "right" or "left", got {which_eye!r}.')

    def serialize(self) -> dict:
        """Serialize to dictionary representation."""
        return asdict(self)

    @classmethod
    def deserialize(cls, data: dict) -> "CornealTilt":
        """Deserialize from dictionary representation."""
        return cls(**data)


def navarro_2006_corneal_tilt() -> CornealTilt:
    """The mean corneal tilt from the keratometric axis measured by Navarro, González & Hernández (2006)."""
    return CornealTilt(
        reference=CornealTiltDefaults.REFERENCE,
        right_temporal_deg=CornealTiltDefaults.RIGHT_EYE_TEMPORAL_DEG,
        right_up_deg=CornealTiltDefaults.RIGHT_EYE_UP_DEG,
        left_temporal_deg=CornealTiltDefaults.LEFT_EYE_TEMPORAL_DEG,
        left_up_deg=CornealTiltDefaults.LEFT_EYE_UP_DEG,
    )
