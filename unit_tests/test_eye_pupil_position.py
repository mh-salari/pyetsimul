"""Unit tests for a pupil center that is set or moved by hand."""

import pytest

from pyetsimul.core.default_configs import PupilDecentrationDefaults
from pyetsimul.core.eye import Eye
from pyetsimul.core.eye_model import EyeModel
from pyetsimul.core.pupil_decentration import PupilDecentrationConfig

# Eye-local point in mm that the pupil center is set to.
GIVEN_CENTER = (0.3, -0.2, 3.4)
# Pupil diameters in mm before and after the size change.
LARGE_DIAMETER = 6.0
SMALL_DIAMETER = 4.0


def pupil_center(eye: Eye) -> tuple[float, float, float]:
    """The pupil center in eye-local coordinates, in mm."""
    center = eye.pupil.pos_pupil
    return (center.x, center.y, center.z)


def test_set_pupil_position_places_the_pupil_center() -> None:
    """The pupil center is at the eye-local point that was given."""
    eye = Eye()
    eye.set_pupil_position(*GIVEN_CENTER)
    assert pupil_center(eye) == pytest.approx(GIVEN_CENTER)


def test_pupil_center_set_by_hand_stays_when_the_pupil_size_changes() -> None:
    """Without decentration, a pupil center set by hand is the same at every pupil size."""
    eye = Eye()
    eye.set_pupil_diameter(LARGE_DIAMETER)
    eye.set_pupil_position(*GIVEN_CENTER)
    eye.set_pupil_diameter(SMALL_DIAMETER)
    assert pupil_center(eye) == pytest.approx(GIVEN_CENTER)


def test_pupil_center_set_by_hand_shifts_with_decentration() -> None:
    """With decentration, a size change shifts a pupil center set by hand by the change in decentration."""
    eye = Eye(model=EyeModel(decentration_config=PupilDecentrationConfig(enabled=True)), which_eye="right")
    eye.set_pupil_diameter(LARGE_DIAMETER)
    eye.set_pupil_position(*GIVEN_CENTER)
    eye.set_pupil_diameter(SMALL_DIAMETER)

    change = SMALL_DIAMETER - LARGE_DIAMETER
    expected = (
        GIVEN_CENTER[0] + PupilDecentrationDefaults.RIGHT_EYE_X_COEFF * change,
        GIVEN_CENTER[1] + PupilDecentrationDefaults.RIGHT_EYE_Y_COEFF * change,
        GIVEN_CENTER[2],
    )
    assert pupil_center(eye) == pytest.approx(expected)


def test_two_moves_of_the_pupil_position_add_up() -> None:
    """Each move shifts the pupil center from where the move before left it."""
    eye = Eye()
    start = pupil_center(eye)
    eye.move_pupil_position(0.1, 0.0, 0.02)
    eye.move_pupil_position(0.1, -0.05, 0.0)
    assert pupil_center(eye) == pytest.approx((start[0] + 0.2, start[1] - 0.05, start[2] + 0.02))


def test_moved_pupil_center_keeps_its_offset_when_the_pupil_size_changes() -> None:
    """A move of the pupil center stays with the eye after the pupil size changes."""
    eye = Eye()
    eye.set_pupil_diameter(LARGE_DIAMETER)
    start = pupil_center(eye)
    eye.move_pupil_position(0.1, -0.05, 0.0)
    eye.set_pupil_diameter(SMALL_DIAMETER)
    assert pupil_center(eye) == pytest.approx((start[0] + 0.1, start[1] - 0.05, start[2]))
