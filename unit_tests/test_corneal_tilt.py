"""Unit tests for CornealTilt: its checks, its per-eye values, saving, and the Navarro (2006) default."""

import pytest

from pyetsimul.core import CornealTilt
from pyetsimul.core.corneal_tilt import navarro_2006_corneal_tilt


def test_navarro_2006_values() -> None:
    """The default is the mean tilt from the keratometric axis that Navarro et al. (2006) measured."""
    tilt = navarro_2006_corneal_tilt()
    assert tilt.reference == "keratometric_axis"
    assert tilt.for_eye("right") == (2.34, 0.85)
    assert tilt.for_eye("left") == (2.37, -0.15)


def test_each_eye_has_its_own_values() -> None:
    """for_eye returns the values of the eye asked for."""
    tilt = CornealTilt("optical_axis", 1.0, 2.0, 3.0, 4.0)
    assert tilt.for_eye("right") == (1.0, 2.0)
    assert tilt.for_eye("left") == (3.0, 4.0)
    with pytest.raises(ValueError, match="which_eye"):
        tilt.for_eye("middle")


@pytest.mark.parametrize(
    ("fields", "message"),
    [
        (("visual_axis", 0.0, 0.0, 0.0, 0.0), "reference"),
        (("optical_axis", 90.0, 0.0, 0.0, 0.0), "right_temporal_deg"),
        (("optical_axis", 0.0, float("nan"), 0.0, 0.0), "right_up_deg"),
        (("optical_axis", 0.0, 0.0, -95.0, 0.0), "left_temporal_deg"),
    ],
)
def test_impossible_values_raise(fields: tuple, message: str) -> None:
    """An unknown reference axis or an angle that is not finite and below 90 degrees raises ValueError."""
    with pytest.raises(ValueError, match=message):
        CornealTilt(*fields)


def test_save_and_load() -> None:
    """A saved tilt loads back unchanged."""
    tilt = navarro_2006_corneal_tilt()
    assert CornealTilt.deserialize(tilt.serialize()) == tilt
