"""Unit tests for an orientation set by hand: it turns the eye about its rotation centre and is kept in the world."""

import numpy as np
import pytest

from pyetsimul.core import Eye
from pyetsimul.core.eye_model import get_eye_model
from pyetsimul.core.rotation_center import EyeballCenter
from pyetsimul.types import Position3D

PLACEMENT = Position3D(0, 250, 100)
TARGET = Position3D(-80, 0, 150)


def placed_eye(model: object = "PyEtSimul", hold_fixation: bool = True) -> Eye:
    """An eye at PLACEMENT resting with its visual axis on the point straight ahead of it."""
    eye = Eye(model=model, hold_fixation=hold_fixation)
    eye.position = PLACEMENT
    eye.set_rest_orientation_at_target(Position3D(0, 0, 100), up=Position3D(0, 0, 1))
    return eye


@pytest.mark.parametrize("model", ["PyEtSimul", get_eye_model("PyEtSimul").copy(rotation_center=EyeballCenter())])
def test_orientation_turns_about_the_rotation_centre(model: object) -> None:
    """Setting the orientation that look_at reached gives the same pose, origin included."""
    looking = placed_eye(model)
    looking.look_at(TARGET)
    turned = placed_eye(model)
    turned.orientation = looking.orientation
    np.testing.assert_allclose(turned.trans, looking.trans, atol=1e-12)


def test_orientation_drops_the_target() -> None:
    """An eye given an orientation by hand no longer looks at its target."""
    eye = placed_eye()
    eye.look_at(TARGET)
    eye.orientation = eye.rest_orientation
    assert eye.current_target_point is None


def test_held_orientation_stays_fixed_in_the_world() -> None:
    """Moving the eye or changing its rest orientation keeps the orientation set by hand."""
    eye = placed_eye()
    eye.look_at(TARGET)
    held = np.asarray(eye.orientation).copy()
    eye.orientation = held
    eye.position = Position3D(20, 260, 90)
    np.testing.assert_allclose(eye.orientation, held, atol=1e-12)
    eye.set_rest_orientation_at_target(Position3D(30, 0, 100), up=Position3D(0, 0, 1))
    np.testing.assert_allclose(eye.orientation, held, atol=1e-12)


def test_without_hold_fixation_the_eye_returns_to_rest() -> None:
    """With hold_fixation off, placing the eye again drops the orientation set by hand."""
    eye = placed_eye(hold_fixation=False)
    eye.look_at(TARGET)
    eye.orientation = eye.orientation
    eye.position = Position3D(20, 260, 90)
    np.testing.assert_allclose(eye.orientation, eye.rest_orientation, atol=1e-12)


def test_look_at_replaces_a_held_orientation() -> None:
    """After look_at the eye follows its target again, not the orientation set before."""
    eye = placed_eye()
    eye.orientation = eye.rest_orientation
    eye.look_at(TARGET)
    eye.position = Position3D(20, 260, 90)
    assert eye.current_target_point == TARGET


def test_saved_eye_keeps_its_held_orientation() -> None:
    """A saved and loaded eye turns to its held orientation again when it is placed again."""
    eye = placed_eye()
    eye.look_at(TARGET)
    eye.orientation = eye.orientation
    loaded = Eye.deserialize(eye.serialize())
    for moved in (eye, loaded):
        moved.position = Position3D(20, 260, 90)
    np.testing.assert_allclose(loaded.trans, eye.trans, atol=1e-12)


def test_trans_is_read_only() -> None:
    """The transformation matrix cannot be written, so the pose rule cannot be bypassed."""
    with pytest.raises(ValueError, match="read-only"):
        placed_eye().trans[0, 3] = 1.0
