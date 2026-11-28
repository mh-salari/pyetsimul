"""Unit tests for the anterior chamber depth: it places the pupil and leaves the limbus where it is."""

import pytest

from pyetsimul.core.eye import Eye
from pyetsimul.core.eye_model import EyeModel, get_eye_model


def pupil_depth(eye: Eye) -> float:
    """Distance on the optical axis from the corneal apex to the pupil centre, in mm."""
    return eye.get_pupil_position().z - eye.cornea.get_apex_position().z


def test_default_pupil_depth() -> None:
    """The default eye has its pupil 3.54 mm behind the apex, the same depth as its limbus."""
    eye = Eye()
    assert pupil_depth(eye) == pytest.approx(3.54)
    assert eye.cornea.get_corneal_depth() == pytest.approx(3.54)


def test_anterior_chamber_depth_moves_only_the_pupil() -> None:
    """Setting the anterior chamber depth moves the pupil and keeps the limbus depth of the cornea."""
    eye = Eye(model=EyeModel(anterior_chamber_depth=3.0))
    assert pupil_depth(eye) == pytest.approx(3.0)
    assert eye.cornea.get_corneal_depth() == pytest.approx(3.54)


def test_et_simul_pupil_depth_scales_with_corneal_radius() -> None:
    """In et_simul the pupil depth scales with the corneal radius, as in eye_make.m."""
    eye = Eye(model=get_eye_model("et_simul").with_parameter("cornea.anterior_radius", 9.0))
    assert pupil_depth(eye) == pytest.approx(3.54 * 9.0 / 7.98)
    assert eye.get_anterior_chamber_depth() == pytest.approx(3.54 * 9.0 / 7.98)


def test_gka_model_eye_pupil_depth() -> None:
    """The gkaModelEye eye model has its pupil at its aperture stop, 3.9 mm behind the apex."""
    eye = Eye(model="gkaModelEye")
    assert pupil_depth(eye) == pytest.approx(3.9)
