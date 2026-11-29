"""Unit tests for the direction of the visual axis: nasal and upward from the optical axis, with the fovea below."""

import numpy as np
import pytest

from pyetsimul.core import Eye
from pyetsimul.types import Position3D

TARGET = Position3D(0.0, 0.0, -600.0)  # straight ahead of an eye at the origin, which faces -z with +y up


@pytest.mark.parametrize(("which_eye", "temporal_x"), [("right", 1.0), ("left", -1.0)])
def test_fovea_is_temporal_and_below_the_optical_axis(which_eye: str, temporal_x: float) -> None:
    """The fovea lies on the temporal side of the optical axis and below it."""
    fovea = Eye(which_eye=which_eye).fovea_position
    assert fovea.x * temporal_x > 0
    assert fovea.y < 0


@pytest.mark.parametrize(("which_eye", "nasal_x"), [("right", -1.0), ("left", 1.0)])
def test_visual_axis_leaves_the_eye_nasally_and_upward(which_eye: str, nasal_x: float) -> None:
    """The visual axis runs from the fovea through the eyeball center, so it points nasally and upward."""
    eye = Eye(which_eye=which_eye)
    axis = eye._visual_axis_local()
    assert axis[0] * nasal_x > 0
    assert axis[1] > 0
    fovea = eye.fovea_position
    from_fovea = np.array([0.0, 0.0, eye.eyeball_center_z]) - np.array([fovea.x, fovea.y, fovea.z])
    np.testing.assert_allclose(axis, from_fovea / np.linalg.norm(from_fovea), atol=1e-12)


@pytest.mark.parametrize("method", ["visual_axis", "optical_then_kappa"])
@pytest.mark.parametrize(("which_eye", "temporal_x"), [("right", 1.0), ("left", -1.0)])
def test_optical_axis_points_below_and_temporal_of_a_fixated_target(
    method: str, which_eye: str, temporal_x: float
) -> None:
    """Both ways of aiming the fovea at a target leave the optical axis below the target and temporal of it."""
    eye = Eye(which_eye=which_eye)
    eye.look_at(TARGET, method=method)
    optical_axis = np.asarray(eye.trans)[:3, :3] @ np.array([0.0, 0.0, -1.0])
    assert optical_axis[1] < 0
    assert optical_axis[0] * temporal_x > 0
