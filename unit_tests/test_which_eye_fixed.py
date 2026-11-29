"""Unit tests for the side of an eye: given when the eye is built, and fixed afterwards."""

import copy

import pytest

from pyetsimul.core import Eye


def test_which_eye_cannot_be_changed_on_a_built_eye() -> None:
    """Setting which_eye on a built eye raises, and the eye keeps its side."""
    eye = Eye(which_eye="left")
    with pytest.raises(AttributeError, match="build a new eye"):
        eye.which_eye = "right"
    assert eye.which_eye == "left"


def test_unknown_side_raises_when_the_eye_is_built() -> None:
    """A side other than "right" or "left" raises ValueError."""
    with pytest.raises(ValueError, match="which_eye"):
        Eye(which_eye="middle")


@pytest.mark.parametrize("which_eye", ["right", "left"])
def test_copies_keep_the_side(which_eye: str) -> None:
    """Eye.copy, copy.deepcopy and saving and loading keep the side of the eye."""
    eye = Eye(which_eye=which_eye)
    assert eye.copy().which_eye == which_eye
    assert copy.deepcopy(eye).which_eye == which_eye
    assert Eye.deserialize(eye.serialize()).which_eye == which_eye
