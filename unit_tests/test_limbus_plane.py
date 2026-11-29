"""Unit tests for the limbus plane: centered on the eye axis, and not moved by a tilt of the corneal surfaces."""

import numpy as np
import pytest

from pyetsimul.core import CornealTilt, Eye
from pyetsimul.core.eye_model import get_eye_model

UNTILTED = CornealTilt("optical_axis", 0.0, 0.0, 0.0, 0.0)
TILTED = CornealTilt("optical_axis", 8.0, 3.0, 8.0, 3.0)


def eye_with_cornea_tilt(cornea_tilt: CornealTilt, which_eye: str = "right") -> Eye:
    """An eye of the default model with the given corneal tilt."""
    return Eye(model=get_eye_model("PyEtSimul").copy(cornea_tilt=cornea_tilt), which_eye=which_eye)


def sag(rho: np.ndarray, radius: float, k: float) -> np.ndarray:
    """Depth behind the apex of a conic surface at a distance rho from its axis."""
    return rho**2 / (radius * (1 + np.sqrt(1 - (1 + k) * (rho / radius) ** 2)))


@pytest.mark.parametrize("which_eye", ["right", "left"])
def test_limbus_stays_on_the_eye_axis_when_the_cornea_tilts(which_eye: str) -> None:
    """A tilt of the corneal surfaces leaves the limbus plane centered on the eye axis and facing along it."""
    expected_center, expected_normal = eye_with_cornea_tilt(UNTILTED, which_eye).cornea._limbus_plane()
    center, normal = eye_with_cornea_tilt(TILTED, which_eye).cornea._limbus_plane()
    np.testing.assert_allclose(center, expected_center, atol=1e-12)
    np.testing.assert_allclose(normal, expected_normal, atol=1e-12)
    np.testing.assert_allclose(center[:2], 0.0, atol=1e-12)
    np.testing.assert_allclose(normal, [0.0, 0.0, 1.0], atol=1e-12)


@pytest.mark.parametrize("cornea_tilt", [UNTILTED, TILTED])
def test_limbus_ring_lies_on_the_limbus_plane(cornea_tilt: CornealTilt) -> None:
    """Every point of the limbus ring on the corneal surface lies on the limbus plane, also for a tilted cornea."""
    cornea = eye_with_cornea_tilt(cornea_tilt).cornea
    center, normal = cornea._limbus_plane()
    apex = cornea._apex_array()
    phi = np.linspace(0.0, 2.0 * np.pi, 73)
    rho = cornea.limbus_ring_radius(phi)
    ring_own = apex + np.column_stack([
        rho * np.cos(phi),
        rho * np.sin(phi),
        sag(rho, cornea.anterior_radius, cornea.anterior_k),
    ])
    ring_local = (np.column_stack([ring_own, np.ones(len(phi))]) @ cornea.trans.T)[:, :3]
    np.testing.assert_allclose((ring_local - center) @ normal, 0.0, atol=1e-12)


def test_points_in_front_of_the_limbus_plane_are_on_the_cornea() -> None:
    """Just in front of the limbus plane is on the cornea, just behind it is not."""
    cornea = eye_with_cornea_tilt(TILTED).cornea
    center, normal = cornea._limbus_plane()
    points = np.array([center - 1e-6 * normal, center + 1e-6 * normal])
    assert cornea.points_within_cornea(points).tolist() == [True, False]


def test_corneal_tilt_that_turns_the_cornea_off_the_limbus_raises() -> None:
    """A tilt so large that the limbus plane no longer cuts the cornea all the way round raises ValueError."""
    with pytest.raises(ValueError, match="does not cut"):
        eye_with_cornea_tilt(CornealTilt("optical_axis", 60.0, 0.0, 60.0, 0.0))
