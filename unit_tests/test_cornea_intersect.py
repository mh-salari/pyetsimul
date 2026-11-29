"""Unit tests for the intersect and normal methods of the corneas."""

import numpy as np
import pytest

from pyetsimul.core.cornea import ConicCornea, Cornea, SphericalCornea, ToricCornea
from pyetsimul.types import Direction3D, Point3D, Ray

AXIAL_LENGTH = 24.75
CORNEAS = [SphericalCornea, ConicCornea, ToricCornea]


def cornea_of(cornea_class: type[Cornea]) -> Cornea:
    """A cornea of the given class with its default values, set up in an eye of the default length."""
    cornea = cornea_class()
    cornea.setup_eye_geometry(AXIAL_LENGTH)
    return cornea


def ray_along_axis(cornea: Cornea, x: float, y: float, toward_eye: bool = True) -> Ray:
    """A ray parallel to the axis of the cornea that starts 100 mm in front of its apex."""
    apex = cornea.get_apex_position()
    return Ray(
        origin=Point3D(apex.x + x, apex.y + y, apex.z - 100.0), direction=Direction3D(0, 0, 1 if toward_eye else -1)
    )


@pytest.mark.parametrize("cornea_class", CORNEAS)
def test_ray_along_the_axis_meets_the_apex(cornea_class: type[Cornea]) -> None:
    """A ray along the axis meets the anterior surface at the apex, where the surface faces straight forward."""
    cornea = cornea_of(cornea_class)
    apex = cornea.get_apex_position()
    hit = cornea.intersect(ray_along_axis(cornea, 0.0, 0.0))
    assert hit.intersects
    assert hit.point.z == pytest.approx(apex.z, abs=1e-9)
    assert hit.distance == pytest.approx(100.0, abs=1e-9)
    normal = cornea.normal_at(hit.point)
    assert (normal.x, normal.y, normal.z) == pytest.approx((0.0, 0.0, -1.0), abs=1e-9)


@pytest.mark.parametrize("cornea_class", CORNEAS)
def test_posterior_surface_lies_one_thickness_behind_the_apex(cornea_class: type[Cornea]) -> None:
    """A ray along the axis meets the posterior surface one corneal thickness behind the apex."""
    cornea = cornea_of(cornea_class)
    hit = cornea.intersect_posterior(ray_along_axis(cornea, 0.0, 0.0))
    assert hit.intersects
    assert hit.point.z == pytest.approx(cornea.get_apex_position().z + cornea.thickness, abs=1e-9)
    normal = cornea.normal_at_posterior(hit.point)
    assert (normal.x, normal.y, normal.z) == pytest.approx((0.0, 0.0, -1.0), abs=1e-9)


@pytest.mark.parametrize("cornea_class", CORNEAS)
def test_ray_that_misses_gives_a_result_that_does_not_intersect(cornea_class: type[Cornea]) -> None:
    """A ray far beside the cornea, and a ray that points away from it, give a result with intersects False."""
    cornea = cornea_of(cornea_class)
    beside = cornea.intersect(ray_along_axis(cornea, 40.0, 0.0))
    away = cornea.intersect(ray_along_axis(cornea, 0.0, 0.0, toward_eye=False))
    assert beside is not None
    assert not beside.intersects
    assert away is not None
    assert not away.intersects


def test_conic_cornea_is_the_same_all_round_its_axis() -> None:
    """Rays 3 mm beside the axis meet a conic cornea at the same depth in every direction."""
    cornea = cornea_of(ConicCornea)
    horizontal = cornea.intersect(ray_along_axis(cornea, 3.0, 0.0)).point.z
    vertical = cornea.intersect(ray_along_axis(cornea, 0.0, 3.0)).point.z
    assert horizontal == pytest.approx(vertical, abs=1e-12)


def test_toric_cornea_is_steeper_in_its_steep_meridian() -> None:
    """A toric cornea with its steep meridian vertical is deeper 3 mm above the axis than 3 mm beside it."""
    cornea = cornea_of(ToricCornea)
    assert cornea.anterior_astigmatism_axis_deg == pytest.approx(90.0)
    beside = cornea.intersect(ray_along_axis(cornea, 3.0, 0.0))
    above = cornea.intersect(ray_along_axis(cornea, 0.0, 3.0))
    assert above.point.z - beside.point.z > 1e-3

    # The normal leans away from the axis more where the surface is steeper.
    lean_beside = np.degrees(np.arcsin(cornea.normal_at(beside.point).x))
    lean_above = np.degrees(np.arcsin(cornea.normal_at(above.point).y))
    assert lean_above > lean_beside
