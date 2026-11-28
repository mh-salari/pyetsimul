"""Unit tests for the limbus: its diameter, the depth that follows from the corneal shape, and diameter_at_depth."""

import pytest

from pyetsimul.core.cornea import ConicCornea, SphericalCornea
from pyetsimul.core.eye import Eye
from pyetsimul.core.eye_model import EyeModel, get_eye_model
from pyetsimul.types import Direction3D, Position3D, Ray


def surface_depth_at_limbus(eye: Eye) -> float:
    """Depth behind the apex at which the anterior surface is limbus_diameter wide, found by ray intersection."""
    apex = eye.cornea.get_apex_position()
    half_width = eye.cornea.limbus_diameter / 2.0
    ray = Ray(origin=Position3D(apex.x + half_width, apex.y, apex.z - 5.0), direction=Direction3D(0.0, 0.0, 1.0))
    return eye.cornea.intersect(ray).point.z - apex.z


@pytest.mark.parametrize("model", [EyeModel(), EyeModel(cornea=SphericalCornea()), get_eye_model("et_simul")])
def test_limbus_depth_lies_on_the_anterior_surface(model: EyeModel) -> None:
    """At the limbus depth, the anterior surface is exactly limbus_diameter wide."""
    eye = Eye(model=model)
    assert eye.cornea.get_corneal_depth() == pytest.approx(surface_depth_at_limbus(eye), abs=1e-9)


def test_default_limbus_diameter() -> None:
    """The default cornea and the gkaModelEye eye model have the white-to-white diameter of Niknahad et al. (2025)."""
    assert EyeModel().cornea.limbus_diameter == pytest.approx(12.06)
    assert get_eye_model("gkaModelEye").cornea.limbus_diameter == pytest.approx(12.06)


def test_et_simul_limbus_depth() -> None:
    """The et_simul eye model keeps the limbus 3.54 mm behind the apex, scaled with the corneal radius."""
    assert get_eye_model("et_simul").cornea.get_corneal_depth() == pytest.approx(3.54)
    scaled = get_eye_model("et_simul").with_parameter("cornea.anterior_radius", 9.0)
    assert scaled.cornea.get_corneal_depth() == pytest.approx(3.54 * 9.0 / 7.98)


@pytest.mark.parametrize(
    "cornea",
    [ConicCornea(anterior_radius=8.0, anterior_k=-0.2), SphericalCornea(anterior_radius=9.0, scale_with_radius=True)],
)
def test_diameter_at_depth_places_the_limbus_at_that_depth(cornea: ConicCornea | SphericalCornea) -> None:
    """Setting limbus_diameter to diameter_at_depth(d) puts the limbus d mm behind the apex."""
    cornea.limbus_diameter = cornea.diameter_at_depth(2.5)
    assert cornea.get_corneal_depth() == pytest.approx(2.5)


def test_limbus_wider_than_the_cornea_raises() -> None:
    """A limbus the anterior surface can never reach raises ValueError when the cornea is built."""
    with pytest.raises(ValueError, match="limbus_diameter"):
        ConicCornea(limbus_diameter=20.0)  # this surface is at most 16.36 mm wide
    with pytest.raises(ValueError, match="limbus_diameter"):
        SphericalCornea(_limbus_diameter_default=16.0)  # a 7.98 mm sphere is at most 15.96 mm wide


@pytest.mark.parametrize("depth", [0.0, 10.0])
def test_diameter_at_depth_outside_the_surface_raises(depth: float) -> None:
    """A depth at or behind the apex, or beyond the widest point of the surface, raises ValueError."""
    with pytest.raises(ValueError, match="depth"):
        ConicCornea().diameter_at_depth(depth)  # widest point 8.62 mm behind the apex
