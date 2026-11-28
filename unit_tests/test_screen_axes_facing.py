"""Unit tests for the screen axes the interactive camera plots move the target and the eyes along."""

import pytest

from pyetsimul.types import Position3D
from pyetsimul.visualization.interactive_controls import screen_axes_facing


@pytest.mark.parametrize(
    ("eye", "target", "axes"),
    [
        (Position3D(0, 250, 100), Position3D(0, 0, 100), ("x", "z")),  # looking along -y
        (Position3D(0, 0, 0), Position3D(10, 5, 600), ("x", "y")),  # looking along +z
        (Position3D(0, 0, 0), Position3D(-500, 20, 30), ("y", "z")),  # looking along -x
    ],
)
def test_screen_axes_are_across_the_line_of_sight(eye: Position3D, target: Position3D, axes: tuple[str, str]) -> None:
    """The screen axes are the two world axes across the direction from the eye to the target."""
    assert screen_axes_facing(eye, target) == axes


def test_eye_at_the_target_raises() -> None:
    """An eye at its target looks in no direction, so the screen plane is not defined."""
    with pytest.raises(ValueError, match="not defined"):
        screen_axes_facing(Position3D(1, 2, 3), Position3D(1, 2, 3))
