"""Unit tests for SphericalCornea scaling behavior."""

import pytest

from pyetsimul.core.cornea import SphericalCornea
from pyetsimul.core.eye_model import get_eye_model
from pyetsimul.types import Position3D

# Width of et_simul's 7.98 mm cornea 3.54 mm behind its apex, where eye_make.m puts the limbus.
ET_SIMUL_LIMBUS_DIAMETER = SphericalCornea().diameter_at_depth(3.54)


def test_default_scaling() -> None:
    """Test that default cornea has scale factor 1.0."""
    cornea = SphericalCornea()
    cornea.center = Position3D(x=0.0, y=0.0, z=-4.35)  # Set center for testing

    assert cornea.get_scale_factor() == pytest.approx(1.0)
    assert cornea.anterior_radius == pytest.approx(7.98)
    assert cornea.posterior_radius == pytest.approx(6.22)
    assert cornea.thickness == pytest.approx(0.55)


def test_custom_radius_scaling() -> None:
    """Test scaling with custom anterior radius."""
    custom_radius = 10  # 10mm
    cornea = SphericalCornea(anterior_radius=custom_radius, scale_with_radius=True)
    cornea.center = Position3D(x=0.0, y=0.0, z=-5)  # Set center for testing

    expected_scale = custom_radius / 7.98  # ~1.2531

    # Test scale factor
    assert abs(cornea.get_scale_factor() - expected_scale) < 1e-6

    # Test anterior radius (not scaled - it's the input)
    assert cornea.anterior_radius == custom_radius

    # Test posterior radius (should be scaled)
    expected_posterior = expected_scale * 6.22
    assert abs(cornea.posterior_radius - expected_posterior) < 1e-9

    # Test thickness (should be scaled)
    expected_thickness = expected_scale * 0.55
    assert abs(cornea.thickness - expected_thickness) < 1e-9


def test_small_radius_scaling() -> None:
    """Test scaling with smaller anterior radius."""
    custom_radius = 6.98  # 6.98mm (from eye_anatomy example)
    cornea = SphericalCornea(anterior_radius=custom_radius, scale_with_radius=True)
    cornea.center = Position3D(x=0.0, y=0.0, z=-4)  # Set center for testing

    expected_scale = custom_radius / 7.98  # ~0.8747

    # Test scale factor
    assert abs(cornea.get_scale_factor() - expected_scale) < 1e-6

    # Test scaled parameters
    expected_posterior = expected_scale * 6.22
    expected_thickness = expected_scale * 0.55

    assert abs(cornea.posterior_radius - expected_posterior) < 1e-9
    assert abs(cornea.thickness - expected_thickness) < 1e-9

    # Verify specific values for regression testing
    assert abs(cornea.posterior_radius - 5.441) < 0.001  # 5.441mm
    assert abs(cornea.thickness - 0.481) < 0.001  # 0.481mm


def test_thickness_calculation() -> None:
    """Test that the central thickness is the distance between the two apexes and scales with the radius."""
    default_cornea = SphericalCornea()
    assert abs(default_cornea.thickness - 0.55) < 1e-9

    custom_radius = 10
    custom_cornea = SphericalCornea(anterior_radius=custom_radius, scale_with_radius=True)
    scale = custom_radius / 7.98
    assert abs(custom_cornea.thickness - scale * 0.55) < 1e-9

    custom_cornea.thickness = 0.5
    assert abs(custom_cornea.thickness - 0.5) < 1e-9
    assert custom_cornea.anterior_radius == custom_radius


def test_posterior_center_scaling() -> None:
    """Test that posterior center calculation uses scaled parameters."""
    custom_radius = 8.5
    cornea = SphericalCornea(anterior_radius=custom_radius, scale_with_radius=True)
    cornea.center = Position3D(x=0.0, y=0.0, z=-5)

    # Calculate expected posterior center
    scale = custom_radius / 7.98
    expected_posterior_radius = scale * 6.22
    expected_thickness = scale * 0.55
    thickness_term = custom_radius - expected_posterior_radius - expected_thickness

    # Expected posterior center position
    expected_posterior = Position3D(
        x=0.0,  # x stays same
        y=0.0,  # y stays same
        z=-5 - thickness_term,  # z shifts by thickness
    )

    actual_posterior = cornea.get_posterior_center()
    actual_posterior.assert_close(expected_posterior, rtol=1e-12)


def test_corneal_depth_scaling() -> None:
    """Test that corneal depth scales with anterior radius."""
    # Default cornea
    default_cornea = SphericalCornea(_limbus_diameter_default=ET_SIMUL_LIMBUS_DIAMETER)
    assert abs(default_cornea.get_corneal_depth() - 3.54) < 1e-9

    # Custom cornea
    custom_radius = 9
    custom_cornea = SphericalCornea(
        anterior_radius=custom_radius, scale_with_radius=True, _limbus_diameter_default=ET_SIMUL_LIMBUS_DIAMETER
    )
    expected_scale = custom_radius / 7.98
    expected_depth = expected_scale * 3.54
    assert abs(custom_cornea.get_corneal_depth() - expected_depth) < 1e-9


def test_apex_position_scaling() -> None:
    """Test that apex position calculation works with any radius."""
    custom_radius = 11
    cornea = SphericalCornea(anterior_radius=custom_radius, scale_with_radius=True)
    cornea.center = Position3D(x=0.0, y=0.0, z=-6)

    # Expected apex position (same x,y, but z shifted by radius)
    expected_apex = Position3D(
        x=0.0,  # x stays same
        y=0.0,  # y stays same
        z=-6 - custom_radius,  # z shifts by radius
    )

    actual_apex = cornea.get_apex_position()
    actual_apex.assert_close(expected_apex, rtol=1e-12)


def test_scaling_consistency() -> None:
    """Test that all scaled parameters maintain proper relationships."""
    custom_radius = 7.5
    cornea = SphericalCornea(
        anterior_radius=custom_radius, scale_with_radius=True, _limbus_diameter_default=ET_SIMUL_LIMBUS_DIAMETER
    )

    scale = cornea.get_scale_factor()

    # All scaled parameters should use the same scale factor
    expected_posterior = scale * 6.22
    expected_thickness = scale * 0.55
    expected_depth = scale * 3.54

    assert abs(cornea.posterior_radius - expected_posterior) < 1e-9
    assert abs(cornea.thickness - expected_thickness) < 1e-9
    assert abs(cornea.get_corneal_depth() - expected_depth) < 1e-9


def test_reference_values() -> None:
    """Test that reference values are preserved."""
    cornea = SphericalCornea()

    # Check that reference values match Boff and Lincoln [1988] constants
    assert cornea._r_cornea_default == pytest.approx(7.98)
    assert cornea._posterior_radius_default == pytest.approx(6.22)
    assert cornea._cornea_center_to_rotation_center_default == pytest.approx(10.20)
    # The thickness is that of the Navarro eye (Escudero-Sanz & Navarro, 1999)
    assert cornea._thickness_default == pytest.approx(0.55)
    # The limbus is the white-to-white diameter of Niknahad et al. (2025), as for every cornea model
    assert cornea._limbus_diameter_default == pytest.approx(12.06)


@pytest.mark.parametrize("radius", [5, 6.5, 7.98, 9, 12])
def test_multiple_radii(radius: float) -> None:
    """Test scaling with various corneal radii."""
    cornea = SphericalCornea(
        anterior_radius=radius, scale_with_radius=True, _limbus_diameter_default=ET_SIMUL_LIMBUS_DIAMETER
    )
    cornea.center = Position3D(x=0.0, y=0.0, z=-5)

    expected_scale = radius / 7.98

    # Test that scale factor is correct
    assert abs(cornea.get_scale_factor() - expected_scale) < 1e-10

    # Test that all parameters scale consistently
    assert abs(cornea.posterior_radius - expected_scale * 6.22) < 1e-12
    assert abs(cornea.thickness - expected_scale * 0.55) < 1e-12
    assert abs(cornea.get_corneal_depth() - expected_scale * 3.54) < 1e-12

    # Test anatomical constraint: anterior > posterior
    assert cornea.anterior_radius > cornea.posterior_radius

    # Test that thickness is positive
    assert cornea.thickness > 0


def test_et_simul_keeps_its_thickness() -> None:
    """The et_simul eye model keeps the 1.15 mm central thickness of et_simul's eye_make.m."""
    assert get_eye_model("et_simul").cornea.thickness == pytest.approx(1.15)
