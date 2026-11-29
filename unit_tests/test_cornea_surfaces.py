"""Unit tests for the anterior and the posterior surface that a cornea gives."""

import numpy as np
import numpy.testing as npt
import pytest

from pyetsimul.core.cornea import ConicCornea, Cornea, SphericalCornea, ToricCornea
from pyetsimul.optics.surfaces import Surface

AXIAL_LENGTH = 24.75
CORNEAS = [SphericalCornea, ConicCornea, ToricCornea]
TOWARD_THE_EYE = np.array([[0.0, 0.0, 1.0]])


def cornea_of(cornea_class: type[Cornea]) -> Cornea:
    """A cornea of the given class with its default values, set up in an eye of the default length."""
    cornea = cornea_class()
    cornea.setup_eye_geometry(AXIAL_LENGTH)
    return cornea


def crossing(cornea: Cornea, surface: Surface, x: float, y: float) -> np.ndarray:
    """Where a ray parallel to the axis of the cornea, at (x, y) beside it, meets a surface of the cornea."""
    apex = cornea.get_apex_position()
    points, meets = surface.intersect(np.array([[apex.x + x, apex.y + y, apex.z - 100.0]]), TOWARD_THE_EYE)
    assert meets[0]
    return points[0]


@pytest.mark.parametrize("cornea_class", CORNEAS)
def test_anterior_surface_has_its_apex_at_the_apex_of_the_cornea(cornea_class: type[Cornea]) -> None:
    """A ray along the axis meets the anterior surface at the apex, where the surface faces straight forward."""
    cornea = cornea_of(cornea_class)
    surface = cornea.anterior_surface()
    point = crossing(cornea, surface, 0.0, 0.0)
    assert point[2] == pytest.approx(cornea.get_apex_position().z, abs=1e-9)
    npt.assert_allclose(surface.normal(point[None, :])[0], [0.0, 0.0, -1.0], atol=1e-9)


@pytest.mark.parametrize("cornea_class", CORNEAS)
def test_posterior_surface_lies_one_thickness_behind_the_apex(cornea_class: type[Cornea]) -> None:
    """A ray along the axis meets the posterior surface one corneal thickness behind the apex."""
    cornea = cornea_of(cornea_class)
    surface = cornea.posterior_surface()
    point = crossing(cornea, surface, 0.0, 0.0)
    assert point[2] == pytest.approx(cornea.get_apex_position().z + cornea.thickness, abs=1e-9)
    npt.assert_allclose(surface.normal(point[None, :])[0], [0.0, 0.0, -1.0], atol=1e-9)


def test_conic_cornea_is_the_same_all_round_its_axis() -> None:
    """Rays 3 mm beside the axis meet the anterior surface of a conic cornea at the same depth in every direction."""
    cornea = cornea_of(ConicCornea)
    surface = cornea.anterior_surface()
    beside = crossing(cornea, surface, 3.0, 0.0)
    above = crossing(cornea, surface, 0.0, 3.0)
    assert beside[2] == pytest.approx(above[2], abs=1e-12)


def test_toric_cornea_is_steeper_in_its_steep_meridian() -> None:
    """A toric cornea with its steep meridian vertical is deeper 3 mm above the axis than 3 mm beside it."""
    cornea = cornea_of(ToricCornea)
    assert cornea.anterior_astigmatism_axis_deg == pytest.approx(90.0)
    surface = cornea.anterior_surface()
    beside = crossing(cornea, surface, 3.0, 0.0)
    above = crossing(cornea, surface, 0.0, 3.0)
    assert above[2] - beside[2] > 1e-3

    # The normal leans away from the axis more where the surface is steeper.
    lean_beside = np.degrees(np.arcsin(surface.normal(beside[None, :])[0, 0]))
    lean_above = np.degrees(np.arcsin(surface.normal(above[None, :])[0, 1]))
    assert lean_above > lean_beside


def test_posterior_surface_of_a_toric_cornea_is_the_same_all_round_its_axis() -> None:
    """Only the anterior surface of a toric cornea is toric."""
    cornea = cornea_of(ToricCornea)
    surface = cornea.posterior_surface()
    beside = crossing(cornea, surface, 3.0, 0.0)
    above = crossing(cornea, surface, 0.0, 3.0)
    assert beside[2] == pytest.approx(above[2], abs=1e-12)
