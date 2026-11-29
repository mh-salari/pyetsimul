"""Unit tests for Eye.find_cr_simple method."""

import numpy as np
import pytest

from pyetsimul.core.camera import Camera
from pyetsimul.core.eye import Eye
from pyetsimul.core.light import Light
from pyetsimul.optics.reflections import find_corneal_reflection, find_corneal_reflection_simple
from pyetsimul.types import Position3D


def test_basic_simple_corneal_reflex() -> None:
    """Test basic simple corneal reflex with MATLAB reference values."""
    e = Eye(model="et_simul")
    l = Light(position=Position3D(0, 0, -50000))
    c = Camera()

    # Position camera to the side
    c.trans[0:3, 3] = np.array([30000, 0, -40000])

    cr = find_corneal_reflection_simple(e, l, c)

    # MATLAB reference values
    expected_cr = Position3D(0.0, 0.0, -9.3376952886582)

    assert cr is not None
    cr.assert_close(expected_cr, rtol=1e-10, atol=1e-12)

    # Test 4D homogeneous coordinates
    arr = np.array(cr)
    assert arr.shape == (4,)
    assert arr[3] == pytest.approx(1.0)


def test_angled_positions() -> None:
    """Test simple corneal reflex with angled light and camera positions."""
    e = Eye(model="et_simul")
    l = Light(position=Position3D(15000, -10000, -45000))
    c = Camera()

    # Camera at different position
    c.trans[0:3, 3] = np.array([-20000, 8000, -35000])

    cr = find_corneal_reflection_simple(e, l, c)

    # MATLAB reference values
    expected_cr = Position3D(2.0587253340034, -1.3724835560023, -10.5255789716633)

    assert cr is not None
    cr.assert_close(expected_cr, rtol=1e-10, atol=1e-12)

    # Test 4D homogeneous coordinates
    arr = np.array(cr)
    assert arr.shape == (4,)
    assert arr[3] == pytest.approx(1.0)


def test_reflex_outside_cornea_boundary() -> None:
    """Test case where simple reflex falls outside cornea boundary - should return None."""
    e = Eye(model="et_simul")
    l = Light(position=Position3D(10000, 50000, -30000))
    c = Camera()

    # Eye looking down, light and camera positioned to create reflex outside boundary
    target_down = Position3D(0, -100000, 0)
    e.look_at(target_down)
    c.trans[0:3, 3] = np.array([20000, 80000, -20000])

    cr = find_corneal_reflection_simple(e, l, c)

    # Should return None when reflex is outside cornea boundary
    assert cr is None


def test_output_properties() -> None:
    """Test that output has correct properties."""
    e = Eye(model="et_simul")
    l = Light(position=Position3D(0, 0, -50000))
    c = Camera()
    c.trans[0:3, 3] = np.array([30000, 0, -40000])

    cr = find_corneal_reflection_simple(e, l, c)
    assert cr is not None, "cr should not be None for these inputs"

    # Check types and shapes
    arr = np.array(cr)
    assert arr.shape == (4,)
    assert arr[3] == pytest.approx(1.0)  # Homogeneous coordinate


def direction_from_axis(angle_deg: float) -> np.ndarray:
    """Direction turned from the eye's outward axis (-z) toward +x."""
    a = np.radians(angle_deg)
    return np.array([np.sin(a), 0.0, -np.cos(a)])


def test_default_eye_has_a_simple_reflex_where_the_traced_glint_is() -> None:
    """For the default eye, the camera sees the simple reflex within 1 arcsec of the traced glint."""
    e = Eye()
    l = Light(position=Position3D(0, 0, -50000))
    c = Camera()
    c.trans[0:3, 3] = np.array([30000, 0, -40000])

    cr = find_corneal_reflection_simple(e, l, c)
    traced = find_corneal_reflection(e, l, c)

    assert cr is not None
    assert traced is not None
    to_simple = np.array(cr)[:3] - c.trans[0:3, 3]
    to_traced = np.array(traced)[:3] - c.trans[0:3, 3]
    cos_angle = to_simple @ to_traced / np.linalg.norm(to_simple) / np.linalg.norm(to_traced)
    assert np.degrees(np.arccos(min(cos_angle, 1.0))) * 3600 < 1.0


def test_default_eye_simple_reflex_off_the_cornea() -> None:
    """A glint whose surface point lies beyond the limbus gives None, as the traced glint does."""
    e = Eye()
    l = Light(position=Position3D(*(50000 * direction_from_axis(75.0))))
    c = Camera()
    c.trans[0:3, 3] = 50000 * direction_from_axis(45.0)

    assert find_corneal_reflection(e, l, c) is None
    assert find_corneal_reflection_simple(e, l, c) is None
