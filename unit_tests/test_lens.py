"""Unit tests for the crystalline lens: the values of each lens model, its power, and its place in the eye."""

import math
from itertools import pairwise, starmap

import numpy as np
import numpy.testing as npt
import pytest

from pyetsimul.core.eye import Eye
from pyetsimul.core.eye_model import EyeModel, get_eye_model
from pyetsimul.core.lens import (
    GONCHAROV_AGES,
    GONCHAROV_KINDS,
    ArizonaLens,
    Atchison2006Lens,
    CustomConicLens,
    CustomPolynomialLens,
    CustomPowerLawLens,
    Goncharov2007Lens,
    GullstrandLens,
    LeGrandLens,
    Lens,
    LiouBrennan1997Lens,
    Navarro1985Lens,
    Navarro2014Lens,
)
from pyetsimul.optics import refraction_batch
from pyetsimul.optics.gradient_index import GradientIndex, RefractiveIndex
from pyetsimul.optics.refraction_batch import Refraction, trace_path
from pyetsimul.optics.surfaces import PlacedSurface, PlaneSurface

# Refractive indices of the aqueous and the vitreous in the eyes that the lenses come from.
N_AQUEOUS_NAVARRO = 1.3374
N_VITREOUS = 1.336
N_AQUEOUS_GULLSTRAND = 1.336

# Height above the axis, in mm, of the ray that measures the power of a lens. It is small enough for the ray to
# follow the paraxial equations to more digits than the papers print.
PARAXIAL_HEIGHT = 1e-3
MM_PER_M = 1000.0


def lens_power(lens: Lens, n_front: float, n_back: float) -> float:
    """Equivalent power of a lens in diopters, from a ray that enters parallel to the axis."""
    indices = [*lens.refractive_indices(), n_back]
    path = list(starmap(Refraction, zip(lens.own_surfaces(), indices, strict=True)))
    origin = np.array([[PARAXIAL_HEIGHT, 0.0, -1.0]])
    _, direction, passes = trace_path(origin, np.array([[0.0, 0.0, 1.0]]), path, n_front)
    assert passes[0]
    slope = direction[0, 0] / direction[0, 2]
    return -n_back * slope / PARAXIAL_HEIGHT * MM_PER_M


# ---------------------------------------------------------------------------
# The values of each lens model
# ---------------------------------------------------------------------------


def test_relaxed_navarro_lens_has_the_values_of_table_a3_13() -> None:
    """The relaxed lens of Navarro et al. (1985), as printed in Table A3.13 of Atchison & Smith (2023)."""
    lens = Navarro1985Lens()
    assert (lens.front_radius, lens.front_k) == pytest.approx((10.2, -3.1316))
    assert (lens.back_radius, lens.back_k) == pytest.approx((-6.0, -1.0))
    assert lens.thickness == pytest.approx(4.0)
    assert lens.refractive_index == pytest.approx(1.42)
    assert lens.forward_shift == pytest.approx(0.0)


def test_navarro_lens_at_10_diopters_has_the_values_of_table_a3_14() -> None:
    """The lens of Navarro et al. (1985) at 10 D, as printed in Table A3.14 of Atchison & Smith (2023)."""
    lens = Navarro1985Lens(accommodation=10.0)
    assert (lens.front_radius, lens.front_k) == pytest.approx((6.00368, -3.94688), abs=5e-6)
    assert (lens.back_radius, lens.back_k) == pytest.approx((-5.44992, -1.29974), abs=5e-6)
    assert lens.thickness == pytest.approx(4.23979, abs=5e-6)
    assert lens.refractive_index == pytest.approx(1.4380, abs=5e-5)
    # The table prints the depth of the aqueous, which is 3.05 mm in the relaxed eye, as 2.930110. The equation
    # of the same table gives 2.930105, so the depth is compared to five decimals.
    assert 3.05 - lens.forward_shift == pytest.approx(2.93011, abs=5e-6)


def test_arizona_lens_has_the_values_of_its_author() -> None:
    """The lens of the Arizona eye, relaxed and at 2 D, from the equations in Schwiegerling's lecture notes."""
    relaxed = ArizonaLens()
    assert (relaxed.front_radius, relaxed.front_k) == pytest.approx((12.0, -7.518749))
    assert (relaxed.back_radius, relaxed.back_k) == pytest.approx((-5.224557, -1.353971))
    assert (relaxed.thickness, relaxed.refractive_index, relaxed.forward_shift) == pytest.approx((3.767, 1.42, 0.0))

    at_2_diopters = ArizonaLens(accommodation=2.0)
    assert (at_2_diopters.front_radius, at_2_diopters.front_k) == pytest.approx((11.2, -4.947309))
    assert (at_2_diopters.back_radius, at_2_diopters.back_k) == pytest.approx((-4.824557, -2.217495))
    assert at_2_diopters.thickness == pytest.approx(3.847)
    assert at_2_diopters.refractive_index == pytest.approx(1.42424)
    assert at_2_diopters.forward_shift == pytest.approx(0.08)


def test_le_grand_lens_has_the_values_of_tables_a3_2_and_a3_7() -> None:
    """The relaxed and the accommodated lens of Le Grand's eye, as printed in Atchison & Smith (2023)."""
    relaxed, accommodated = LeGrandLens(), LeGrandLens(accommodated=True)
    assert (relaxed.front_radius, relaxed.back_radius, relaxed.thickness) == pytest.approx((10.2, -6.0, 4.0))
    assert (relaxed.refractive_index, relaxed.forward_shift) == pytest.approx((1.42, 0.0))
    assert (accommodated.front_radius, accommodated.back_radius, accommodated.thickness) == pytest.approx((
        6.0,
        -5.5,
        4.5,
    ))
    # The aqueous is 3.05 mm deep in the relaxed eye and 2.65 mm in the accommodated one.
    assert (accommodated.refractive_index, accommodated.forward_shift) == pytest.approx((1.427, 3.05 - 2.65))
    assert relaxed.front_k == relaxed.back_k == accommodated.front_k == accommodated.back_k == 0.0  # noqa: RUF069


def test_gullstrand_lens_has_the_values_of_tables_a3_1_and_a3_6() -> None:
    """The relaxed and the accommodated lens of Gullstrand's number 1 eye, as printed in Atchison & Smith (2023)."""
    relaxed, accommodated = GullstrandLens(), GullstrandLens(accommodated=True)
    assert relaxed.radii == pytest.approx((10.0, 7.911, -5.76, -6.0))
    assert relaxed.thicknesses == pytest.approx((0.546, 2.419, 0.635))
    assert relaxed.thickness == pytest.approx(3.6)
    assert accommodated.radii == pytest.approx((5.333, 2.655, -2.655, -5.333))
    assert accommodated.thicknesses == pytest.approx((0.6725, 2.655, 0.6725))
    assert accommodated.thickness == pytest.approx(4.0)
    # The aqueous is 3.1 mm deep in the relaxed eye and 2.7 mm in the accommodated one.
    assert accommodated.forward_shift == pytest.approx(3.1 - 2.7)
    assert relaxed.refractive_indices() == accommodated.refractive_indices() == [1.386, 1.406, 1.386]
    assert len(relaxed.own_surfaces()) == 4


# ---------------------------------------------------------------------------
# The power of each lens
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("lens", "n_aqueous", "printed_power"),
    [
        (Navarro1985Lens(), N_AQUEOUS_NAVARRO, 21.779),
        (Navarro1985Lens(accommodation=10.0), N_AQUEOUS_NAVARRO, 34.548),
        (LeGrandLens(), N_AQUEOUS_NAVARRO, 21.779),
        (LeGrandLens(accommodated=True), N_AQUEOUS_NAVARRO, 30.700),
        (GullstrandLens(), N_AQUEOUS_GULLSTRAND, 19.111),
        (GullstrandLens(accommodated=True), N_AQUEOUS_GULLSTRAND, 33.057),
    ],
    ids=["Navarro", "Navarro at 10 D", "Le Grand", "Le Grand accommodated", "Gullstrand", "Gullstrand accommodated"],
)
def test_power_of_a_lens_equals_the_power_printed_for_it(lens: Lens, n_aqueous: float, printed_power: float) -> None:
    """A ray traced through the lens gives the equivalent power that Appendix 3 of Atchison & Smith (2023) prints."""
    assert lens_power(lens, n_aqueous, N_VITREOUS) == pytest.approx(printed_power, abs=5e-4)


# Lens power in diopters that Table 6 of Goncharov & Dainty (2007) prints for each of their lenses: in a medium
# with the index of the lens surface, and in the eye, where the index in front of and behind the lens is 1.336.
GONCHAROV_POWERS = {
    (20, "unbalanced"): (12.5, 22.1),
    (30, "unbalanced"): (12.0, 21.5),
    (40, "unbalanced"): (11.6, 21.0),
    (20, "balanced"): (13.8, 21.9),
    (30, "balanced"): (12.8, 21.3),
    (40, "balanced"): (11.8, 20.6),
    (20, "simplified"): (16.5, 21.8),
    (30, "simplified"): (15.8, 21.3),
    (40, "simplified"): (15.1, 20.8),
}
# The table prints one decimal, so a traced power may differ from it by up to this much.
PRINTED_TO_ONE_DECIMAL = 0.1


@pytest.mark.parametrize("kind", GONCHAROV_KINDS)
@pytest.mark.parametrize("age", GONCHAROV_AGES)
def test_goncharov_lens_in_the_eye_has_the_power_of_table_6(age: int, kind: str) -> None:
    """A ray traced through each gradient-index lens gives the power that the paper prints for the lens in the eye."""
    in_the_eye = GONCHAROV_POWERS[age, kind][1]
    assert lens_power(Goncharov2007Lens(age=age, kind=kind), 1.336, 1.336) == pytest.approx(
        in_the_eye, abs=PRINTED_TO_ONE_DECIMAL
    )


@pytest.mark.parametrize("kind", ["balanced", "simplified"])
@pytest.mark.parametrize("age", GONCHAROV_AGES)
def test_goncharov_lens_in_a_medium_of_its_surface_index_has_the_power_of_table_6(age: int, kind: str) -> None:
    """With the index of the lens surface around the lens, only the gradient index bends the ray.

    Table 6 is checked in this medium for the balanced and the simplified lenses, which have the same index at
    both vertices. The unbalanced lenses are checked in the eye.
    """
    lens = Goncharov2007Lens(age=age, kind=kind)
    in_surface_index = GONCHAROV_POWERS[age, kind][0]
    assert lens_power(lens, lens.surface_index, lens.surface_index) == pytest.approx(
        in_surface_index, abs=PRINTED_TO_ONE_DECIMAL
    )


@pytest.mark.parametrize("kind", GONCHAROV_KINDS)
@pytest.mark.parametrize("age", GONCHAROV_AGES)
def test_index_on_the_axis_of_a_goncharov_lens_has_the_values_of_the_paper(age: int, kind: str) -> None:
    """The index is the surface index at the front vertex and the highest index at the depth that the paper names."""
    lens = Goncharov2007Lens(age=age, kind=kind)
    indices = lens.refractive_indices()
    front_vertex = np.zeros((1, 3))
    highest = np.array([[0.0, 0.0, lens.highest_index_depth]])
    back_vertex = np.array([[0.0, 0.0, lens.thickness]])
    assert indices[0].index(front_vertex)[0] == pytest.approx(lens.surface_index)
    assert indices[0].index(highest)[0] == pytest.approx(lens.highest_index, abs=1e-3)
    if kind == "unbalanced":
        assert indices[-1].index(back_vertex)[0] > lens.surface_index + 0.01
    else:
        assert indices[-1].index(back_vertex)[0] == pytest.approx(lens.surface_index, abs=2e-4)


def test_goncharov_lens_has_the_shape_of_table_2() -> None:
    """Thickness, radii and chamber depth of the lens for the ages 20, 30 and 40."""
    by_age = {age: Goncharov2007Lens(age=age) for age in GONCHAROV_AGES}
    assert [by_age[age].thickness for age in GONCHAROV_AGES] == pytest.approx([3.49, 3.69, 3.89])
    assert [by_age[age].front_radius for age in GONCHAROV_AGES] == pytest.approx([12.28, 11.51, 10.74])
    assert [by_age[age].back_radius for age in GONCHAROV_AGES] == pytest.approx([-7.87, -7.67, -7.47])
    assert [by_age[age].paper_chamber_depth for age in GONCHAROV_AGES] == pytest.approx([3.83, 3.61, 3.39])
    default = Goncharov2007Lens()
    assert (default.age, default.kind, default.front_k, default.back_k) == (30, "balanced", -1.0, 1.0)


def test_atchison_lens_has_the_power_of_its_paper() -> None:
    """The lens of Atchison (2006) has 23.2 D between an aqueous of 1.3374 and a vitreous of 1.336."""
    assert lens_power(Atchison2006Lens(), 1.3374, 1.336) == pytest.approx(23.2, abs=0.05)


def test_liou_brennan_lens_has_the_power_of_table_a3_15() -> None:
    """The lens of Liou & Brennan (1997) has the 22.134 D that Atchison & Smith (2023) prints for it."""
    assert lens_power(LiouBrennan1997Lens(), 1.336, 1.336) == pytest.approx(22.134, abs=2e-3)


@pytest.mark.parametrize(
    "lens",
    [Goncharov2007Lens(), Goncharov2007Lens(kind="unbalanced"), Atchison2006Lens(), LiouBrennan1997Lens()],
    ids=["Goncharov balanced", "Goncharov unbalanced", "Atchison", "Liou and Brennan"],
)
def test_lens_in_two_parts_has_the_same_index_on_both_sides_of_its_flat_surface(lens: Lens) -> None:
    """Where the front and the back part join, both give the same index, to the rounding of the printed values.

    The papers print the depth of the flat surface to 0.01 mm, which leaves a step of up to 0.0008 in the index of
    the unbalanced lens of Goncharov & Dainty (2007) there.
    """
    _, flat, _ = lens.own_surfaces()
    front_part, back_part = lens.refractive_indices()
    on_the_flat_surface = flat.point + np.array([[0.0, 0.0, 0.0], [1.5, -1.0, 0.0], [-3.0, 2.0, 0.0]])
    npt.assert_allclose(back_part.index(on_the_flat_surface), front_part.index(on_the_flat_surface), rtol=0, atol=1e-3)


def test_simplified_goncharov_lens_has_one_index_and_no_flat_surface() -> None:
    """The simplified lens has one polynomial for the whole lens."""
    lens = Goncharov2007Lens(kind="simplified")
    assert len(lens.own_surfaces()) == 2
    assert len(lens.refractive_indices()) == 1


@pytest.mark.parametrize(
    "lens",
    [
        Goncharov2007Lens(),
        Goncharov2007Lens(tilt_temporal_deg=4.0, tilt_up_deg=-2.0, decentration_nasal_mm=0.2),
        Navarro2014Lens(),
        Navarro2014Lens(tilt_temporal_deg=4.0, tilt_up_deg=-2.0, decentration_nasal_mm=0.2),
    ],
    ids=["Goncharov", "Goncharov tilted and decentered", "Navarro 2014", "Navarro 2014 tilted and decentered"],
)
def test_gradient_index_of_a_lens_is_placed_like_its_surfaces(lens: Lens) -> None:
    """In the eye the index at the front and at the back vertex of the placed lens is the surface index."""
    indices = [index for index in lens.refractive_indices_in_eye(3.54, "right") if isinstance(index, GradientIndex)]
    surfaces = lens.surfaces_in_eye(3.54, "right")
    for surface, index in ((surfaces[0], indices[0]), (surfaces[-1], indices[-1])):
        if isinstance(surface, PlacedSurface):
            vertex = surface.rotation @ surface.surface.apex + surface.translation
        else:
            vertex = surface.apex
        assert index.index(vertex[None, :])[0] == pytest.approx(lens.surface_index, abs=2e-4)


def test_goncharov_lens_exists_only_for_the_ages_and_kinds_of_the_paper() -> None:
    """An age or a kind that the paper does not have is rejected."""
    with pytest.raises(ValueError, match="age"):
        Goncharov2007Lens(age=25)
    with pytest.raises(ValueError, match="kind"):
        Goncharov2007Lens(kind="gradient")


def test_ray_outside_the_diameter_of_a_lens_does_not_pass() -> None:
    """A ray that reaches the front of the lens farther from the axis than half its diameter does not pass."""
    lens = Navarro1985Lens(diameter=9.1)
    front = lens.own_surfaces()[0]
    origins = np.array([[4.5, 0.0, -1.0], [4.6, 0.0, -1.0]])
    _, meets = front.intersect(origins, np.tile([0.0, 0.0, 1.0], (2, 1)))
    npt.assert_array_equal(meets, [True, False])


# ---------------------------------------------------------------------------
# The lens with a power-law index
# ---------------------------------------------------------------------------


def lens_of_navarro_2007(age: float, front_k: float, back_k: float) -> CustomPowerLawLens:
    """The relaxed lens of Navarro et al. (2007b), from the expressions of its Table 1.

    Its surfaces of equal index have the conic constants of the lens surfaces.
    """
    thickness = 2.93 + 0.0236 * age
    return CustomPowerLawLens(
        front_radius=12.7 - 0.058 * age,
        front_k=front_k,
        back_radius=-(5.9 - 0.013 * age),
        back_k=back_k,
        thickness=thickness,
        front_part=0.6 * thickness,
        front_index_k=front_k,
        back_index_k=back_k,
        surface_index=1.3709,
        center_index=1.4181,
        exponent=2.85 + 1.1e-7 * age**4,
    )


def rays_along_the_axis(heights: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Rays parallel to the axis of a lens that start 5 mm in front of it, at the given heights above the axis."""
    origins = np.column_stack([heights, np.zeros_like(heights), np.full_like(heights, -5.0)])
    return origins, np.tile([0.0, 0.0, 1.0], (len(heights), 1))


def index_values(refractive_index: RefractiveIndex, points: np.ndarray) -> np.ndarray:
    """The value of a refractive index at each point, for one number and for a gradient index."""
    if isinstance(refractive_index, GradientIndex):
        return refractive_index.index(points)
    return np.full(len(points), refractive_index)


# The corners of the ages and the accommodations of Navarro (2014), and its default.
NAVARRO_2014_LENSES = [
    Navarro2014Lens(),
    Navarro2014Lens(age=20.0),
    Navarro2014Lens(age=20.0, accommodation=8.0),
    Navarro2014Lens(age=70.0),
    Navarro2014Lens(age=70.0, accommodation=8.0),
]
NAVARRO_2014_IDS = ["age 30", "age 20", "age 20 at 8 D", "age 70", "age 70 at 8 D"]


def test_power_law_lens_has_the_powers_of_navarro_2007() -> None:
    """A ray traced through the lens of Navarro et al. (2007b) gives the powers of its section 4.

    Between an aqueous of 1.3374 and a vitreous of 1.336 the paper prints 22 D for the lens at age 20 with spherical
    surfaces, 19.8 D with the conic constants -4 and -3 of its Table 1, and a rise of 2.6 D from age 20 to age 60.
    """
    with_spheres = lens_power(lens_of_navarro_2007(20.0, 0.0, 0.0), N_AQUEOUS_NAVARRO, N_VITREOUS)
    at_20 = lens_power(lens_of_navarro_2007(20.0, -4.0, -3.0), N_AQUEOUS_NAVARRO, N_VITREOUS)
    at_60 = lens_power(lens_of_navarro_2007(60.0, -4.0, -3.0), N_AQUEOUS_NAVARRO, N_VITREOUS)
    assert with_spheres == pytest.approx(22.0, abs=PRINTED_TO_ONE_DECIMAL)
    assert at_20 == pytest.approx(19.8, abs=PRINTED_TO_ONE_DECIMAL)
    assert at_60 - at_20 == pytest.approx(2.6, abs=PRINTED_TO_ONE_DECIMAL)


@pytest.mark.parametrize(
    ("age", "front_radius", "back_radius", "printed_power"),
    [(7.0, 7.6063, -5.7800, 25.8), (82.0, 12.5439, -8.1460, 16.6)],
    ids=["age 7", "age 82"],
)
def test_power_law_lens_outside_the_eye_has_the_powers_of_navarro_2007(
    age: float, front_radius: float, back_radius: float, printed_power: float
) -> None:
    """A ray traced through the lens of Navarro et al. (2007a) gives the powers of its section 4.C.

    The lens lies in a medium of 1.336 and has spherical surfaces with the radii of Table 1 of the paper. The paper
    prints 25.8 D for the youngest lens, of 7 years, and 16.6 D for the oldest, of 82 years.
    """
    thickness = 4.87 + 3.26e-3 * age
    lens = CustomPowerLawLens(
        front_radius=front_radius,
        front_k=0.0,
        back_radius=back_radius,
        back_k=0.0,
        thickness=thickness,
        front_part=0.6 * thickness,
        front_index_k=0.0,
        back_index_k=0.0,
        surface_index=1.3709,
        center_index=1.4181,
        exponent=2.85 + 1.1e-7 * age**4,
        diameter=8.0,
    )
    assert lens_power(lens, N_VITREOUS, N_VITREOUS) == pytest.approx(printed_power, abs=0.05)


def test_navarro_2014_lens_has_the_values_of_its_tables() -> None:
    """The lens for age 30 without accommodation and for age 20 at 8 D, from the expressions of Tables 1 to 3."""
    lens = Navarro2014Lens()
    assert (lens.age, lens.accommodation) == (30.0, 0.0)
    assert (lens.front_radius, lens.front_k) == pytest.approx((10.96, -4.0))
    assert (lens.back_radius, lens.back_k) == pytest.approx((-5.51, -3.0))
    assert (lens.thickness, lens.front_part) == pytest.approx((3.638, 2.1828))
    assert (lens.front_index_k, lens.back_index_k) == pytest.approx((-3.1278, -2.3425))
    assert (lens.surface_index, lens.center_index, lens.exponent) == pytest.approx((1.3726, 1.4303, 2.9391))
    assert lens.paper_chamber_depth == pytest.approx(4.12)
    assert lens.forward_shift == pytest.approx(0.0)

    accommodated = Navarro2014Lens(age=20.0, accommodation=8.0)
    assert accommodated.front_radius == pytest.approx(1.0 / (1.0 / 11.54 + 0.0616))
    assert accommodated.back_radius == pytest.approx(-1.0 / (1.0 / 5.64 + 0.0344))
    assert accommodated.front_k == pytest.approx(-8.0)
    assert accommodated.thickness == pytest.approx(3.786)
    assert accommodated.forward_shift == pytest.approx(0.32)


@pytest.mark.parametrize("lens", NAVARRO_2014_LENSES, ids=NAVARRO_2014_IDS)
def test_index_of_a_power_law_lens_is_the_same_on_both_sides_of_its_inner_surfaces(lens: Lens) -> None:
    """On each of the three inner surfaces the index in front of the surface equals the index behind it."""
    surfaces, indices = lens.own_surfaces(), lens.refractive_indices()
    origins, directions = rays_along_the_axis(np.linspace(0.0, 4.0, 9))
    for position in (1, 2, 3):
        on_surface, meets = surfaces[position].intersect(origins, directions)
        assert meets.all()
        in_front = index_values(indices[position - 1], on_surface)
        behind = index_values(indices[position], on_surface)
        npt.assert_allclose(behind, in_front, rtol=0, atol=1e-13)


@pytest.mark.parametrize("lens", NAVARRO_2014_LENSES, ids=NAVARRO_2014_IDS)
def test_surfaces_of_the_navarro_2014_lens_lie_in_order_from_front_to_back(lens: Lens) -> None:
    """Within the diameter no surface lies in front of the one before it, and the join lies between its neighbors."""
    origins, directions = rays_along_the_axis(np.linspace(0.0, lens.diameter / 2.0, 30))
    depths = []
    for surface in lens.own_surfaces():
        on_surface, meets = surface.intersect(origins, directions)
        assert meets.all()
        depths.append(on_surface[:, 2])
    for nearer, farther in pairwise(depths):
        assert (farther - nearer >= -1e-12).all()
    assert (depths[2] - depths[1] > 0.0).all()
    assert (depths[3] - depths[2] > 0.0).all()


def test_ray_on_the_axis_and_rays_near_it_pass_a_power_law_lens() -> None:
    """The zones of the surface index have no thickness on the axis, and a ray there passes all five surfaces."""
    lens = Navarro2014Lens()
    heights = np.array([0.0, 1e-9, 1e-6, 1e-3])
    path = list(starmap(Refraction, zip(lens.own_surfaces(), [*lens.refractive_indices(), 1.3374], strict=True)))
    _, directions, passes = trace_path(*rays_along_the_axis(heights), path, 1.3374)
    assert passes.all()
    npt.assert_allclose(directions[0], [0.0, 0.0, 1.0], rtol=0, atol=1e-15)
    slopes = directions[1:, 0] / directions[1:, 2] / heights[1:]
    npt.assert_allclose(slopes, slopes[-1], rtol=1e-6)


def test_ray_through_the_navarro_2014_lens_does_not_depend_on_the_step(monkeypatch: pytest.MonkeyPatch) -> None:
    """With steps that are 8 times shorter a ray through the lens for age 70 ends at the same point.

    The index of this lens changes fastest of all the lenses, in a thin layer at its surface.
    """
    lens = Navarro2014Lens(age=70.0)
    path = list(starmap(Refraction, zip(lens.own_surfaces(), [*lens.refractive_indices(), 1.3374], strict=True)))
    rays = rays_along_the_axis(np.linspace(-4.0, 4.0, 17))
    points, directions, passes = trace_path(*rays, path, 1.3374)
    monkeypatch.setattr(refraction_batch, "_GRADIENT_STEP", refraction_batch._GRADIENT_STEP / 8.0)
    fine_points, fine_directions, fine_passes = trace_path(*rays, path, 1.3374)
    assert passes.all()
    assert fine_passes.all()
    npt.assert_allclose(points, fine_points, rtol=0, atol=1e-7)
    npt.assert_allclose(directions, fine_directions, rtol=0, atol=1e-7)


def test_symmetric_power_law_lens_joins_on_the_plane_through_its_center() -> None:
    """Where the back part mirrors the front part the two parts join on a plane, and the power changes smoothly."""
    symmetric = CustomPowerLawLens(8.0, -1.0, -8.0, -1.0, 4.0, 2.0, -0.5, -0.5, 1.37, 1.42, 3.0)
    join = symmetric.own_surfaces()[2]
    assert isinstance(join, PlaneSurface)
    npt.assert_allclose(join.point, [0.0, 0.0, 2.0], rtol=0, atol=1e-15)
    nearly_symmetric = CustomPowerLawLens(8.0, -1.0, -8.0 * (1.0 + 1e-6), -1.0, 4.0, 2.0, -0.5, -0.5, 1.37, 1.42, 3.0)
    assert lens_power(nearly_symmetric, 1.336, 1.336) == pytest.approx(lens_power(symmetric, 1.336, 1.336), abs=1e-4)


def test_navarro_2014_lens_exists_only_for_the_ages_and_the_accommodations_of_the_paper() -> None:
    """The paper describes eyes from 20 to 70 years and accommodation up to 8 D."""
    for age in (19.0, 71.0, float("nan")):
        with pytest.raises(ValueError, match="age"):
            Navarro2014Lens(age=age)
    for accommodation in (-1.0, 8.5):
        with pytest.raises(ValueError, match="accommodation"):
            Navarro2014Lens(accommodation=accommodation)


@pytest.mark.parametrize(
    ("index_k", "name"), [((-2.0, -0.5), "front_index_k"), ((-0.5, -2.0), "back_index_k")], ids=["front", "back"]
)
def test_power_law_lens_rejects_surfaces_of_equal_index_outside_the_lens(
    index_k: tuple[float, float], name: str
) -> None:
    """A conic constant of the surfaces of equal index below that of the lens surface puts them outside the lens."""
    with pytest.raises(ValueError, match=name):
        CustomPowerLawLens(8.0, -1.0, -8.0, -1.0, 4.0, 2.0, *index_k, 1.37, 1.42, 3.0)


# ---------------------------------------------------------------------------
# Lenses from the user's own values
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "published",
    [Atchison2006Lens(), LiouBrennan1997Lens(), Goncharov2007Lens(), Goncharov2007Lens(kind="simplified")],
    ids=["Atchison", "Liou and Brennan", "Goncharov balanced", "Goncharov simplified"],
)
def test_custom_polynomial_lens_with_the_values_of_a_published_lens_is_that_lens(published: Lens) -> None:
    """A custom polynomial lens given the values of a published lens has its surfaces, its index and its power."""
    custom = CustomPolynomialLens(
        published.front_radius,
        published.front_k,
        published.back_radius,
        published.back_k,
        published.thickness,
        published.front_axial,
        published.front_radial,
        join_depth=published.join_depth,
        back_axial=published.back_axial,
        back_radial=published.back_radial,
    )
    assert len(custom.own_surfaces()) == len(published.own_surfaces())
    assert lens_power(custom, 1.336, 1.336) == pytest.approx(lens_power(published, 1.336, 1.336), abs=1e-12)


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"join_depth": None}, "join_depth"),
        ({"back_axial": None}, "back_axial"),
        ({"join_depth": 3.6}, "join_depth"),
        ({"front_axial": (1.371, 0.06)}, "axial"),
        ({"back_radial": (0.0,)}, "radial"),
        ({"front_axial": (0.9, 0.0, 0.0, 0.0, 0.0)}, "front_axial"),
        ({"back_radius": 5.9}, "back_radius"),
    ],
    ids=[
        "back part without join",
        "join without back part",
        "join at the back vertex",
        "too few axial coefficients",
        "too few radial coefficients",
        "index below 1",
        "back radius",
    ],
)
def test_custom_polynomial_lens_rejects_values_that_describe_no_lens(changes: dict, message: str) -> None:
    """Values that do not fit together raise an error that names the value."""
    values = {
        "front_radius": 11.48,
        "front_k": -5.0,
        "back_radius": -5.9,
        "back_k": -2.0,
        "thickness": 3.6,
        "front_axial": (1.371, 0.0652778, -0.0226659, 0.0, 0.0),
        "front_radial": (-0.0020399, 0.0),
        "join_depth": 1.44,
        "back_axial": (1.418, 0.0, -0.0100737, 0.0, 0.0),
        "back_radial": (-0.0020399, 0.0),
    }
    with pytest.raises(ValueError, match=message):
        CustomPolynomialLens(**{**values, **changes})


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"front_part": 4.0}, "front_part"),
        ({"surface_index": 0.9}, "surface_index"),
        ({"exponent": 0.5}, "exponent"),
        ({"front_radius": -8.0}, "front_radius"),
    ],
    ids=["center at the back vertex", "index below 1", "exponent below 1", "front radius"],
)
def test_custom_power_law_lens_rejects_values_that_describe_no_lens(changes: dict, message: str) -> None:
    """Values that do not fit together raise an error that names the value."""
    values = {
        "front_radius": 8.0,
        "front_k": -1.0,
        "back_radius": -8.0,
        "back_k": -1.0,
        "thickness": 4.0,
        "front_part": 2.0,
        "front_index_k": -0.5,
        "back_index_k": -0.5,
        "surface_index": 1.37,
        "center_index": 1.42,
        "exponent": 3.0,
    }
    with pytest.raises(ValueError, match=message):
        CustomPowerLawLens(**{**values, **changes})


# ---------------------------------------------------------------------------
# The lens in the eye
# ---------------------------------------------------------------------------


def test_front_vertex_of_the_lens_lies_at_the_anterior_chamber_depth() -> None:
    """The lens starts the anterior chamber depth behind the corneal apex and ends its thickness behind that."""
    eye = Eye(model=EyeModel(lens=Navarro1985Lens()))
    front, back = eye.lens_surfaces
    apex_z = eye.cornea.apex_position.z
    npt.assert_allclose(front.apex, [0.0, 0.0, apex_z + 3.54], rtol=0, atol=1e-12)
    npt.assert_allclose(back.apex, [0.0, 0.0, apex_z + 3.54 + 4.0], rtol=0, atol=1e-12)


def test_accommodated_lens_moves_forward_by_its_forward_shift() -> None:
    """At 10 D the front vertex of the Navarro lens lies 0.05 ln(11) mm in front of the chamber depth."""
    eye = Eye(model=EyeModel(lens=Navarro1985Lens(accommodation=10.0)))
    front_z = eye.lens_surfaces[0].apex[2] - eye.cornea.apex_position.z
    assert front_z == pytest.approx(3.54 - 0.05 * math.log(11.0))


@pytest.mark.parametrize(("which_eye", "nasal_x"), [("right", -1.0), ("left", 1.0)])
def test_decentered_lens_moves_toward_the_nose_and_upward(which_eye: str, nasal_x: float) -> None:
    """Nasal is -x for a right eye and +x for a left eye, and superior is +y."""
    lens = Navarro1985Lens(decentration_nasal_mm=0.2, decentration_superior_mm=0.1)
    front, back = lens.surfaces_in_eye(3.54, which_eye)
    npt.assert_allclose(front.apex, [nasal_x * 0.2, 0.1, 3.54], rtol=0, atol=1e-12)
    npt.assert_allclose(back.apex, [nasal_x * 0.2, 0.1, 7.54], rtol=0, atol=1e-12)


@pytest.mark.parametrize(("which_eye", "temporal_x"), [("right", 1.0), ("left", -1.0)])
def test_tilted_lens_turns_about_its_center(which_eye: str, temporal_x: float) -> None:
    """The axis of a tilted lens points along the tilted direction, and the midpoint of the axis stays in place."""
    lens = Navarro1985Lens(tilt_temporal_deg=3.0, tilt_up_deg=2.0)
    front, back = lens.surfaces_in_eye(3.54, which_eye)
    temporal, up = np.radians(3.0), np.radians(2.0)
    outward = np.array([temporal_x * np.sin(temporal) * np.cos(up), np.sin(up), -np.cos(temporal) * np.cos(up)])

    # Both centers of curvature lie on the lens axis, the one of the back surface in front of the other.
    axis = back.center - front.center
    npt.assert_allclose(axis / np.linalg.norm(axis), outward, rtol=0, atol=1e-12)

    center_of_lens = np.array([[0.0, 0.0, 3.54 + lens.thickness / 2.0]])
    on_front, meets_front = front.intersect(center_of_lens, outward[None, :])
    on_back, meets_back = back.intersect(center_of_lens, -outward[None, :])
    assert meets_front[0]
    assert meets_back[0]
    assert np.linalg.norm(on_front - center_of_lens) == pytest.approx(lens.thickness / 2.0)
    assert np.linalg.norm(on_back - center_of_lens) == pytest.approx(lens.thickness / 2.0)


def test_eye_holds_its_own_copy_of_the_lens() -> None:
    """The lens of an eye equals the lens of its model and is another object."""
    model = EyeModel(lens=Navarro1985Lens(accommodation=1.0))
    eye = Eye(model=model)
    assert eye.lens == model.lens
    assert eye.lens is not model.lens


def test_accommodation_of_a_placed_eye_is_changed_through_its_model() -> None:
    """A model with another accommodation gives the eye a lens with that accommodation."""
    eye = Eye(model=EyeModel(lens=Navarro1985Lens()))
    eye.set_model(eye.model.with_parameter("lens.accommodation", 2.0))
    assert eye.lens.accommodation == pytest.approx(2.0)
    assert eye.lens_surfaces[0].radius == pytest.approx(10.2 - 1.75 * math.log(3.0))


def test_default_eye_has_the_balanced_lens_for_age_30_of_goncharov_and_dainty() -> None:
    """The default eye model, also under its name, has the lens of Goncharov & Dainty (2007), as its cornea does."""
    for model in (EyeModel(), get_eye_model("PyEtSimul")):
        assert model.lens == Goncharov2007Lens(age=30, kind="balanced")
    front, flat, back = Eye().lens_surfaces
    apex_z = Eye().cornea.apex_position.z
    assert front.apex[2] - apex_z == pytest.approx(3.54)
    assert flat.point[2] - apex_z == pytest.approx(3.54 + 2.00)
    assert back.apex[2] - apex_z == pytest.approx(3.54 + 3.69)


@pytest.mark.parametrize("name", ["et_simul", "gkaModelEye"])
def test_eye_models_of_other_simulators_have_no_lens(name: str) -> None:
    """The et_simul and the gkaModelEye eye model have no lens, and asking such an eye for its lens is an error."""
    eye = Eye(model=name)
    assert eye.lens is None
    with pytest.raises(ValueError, match="no lens"):
        _ = eye.lens_surfaces
    with pytest.raises(ValueError, match="no lens"):
        _ = eye.lens_refractive_indices


@pytest.mark.parametrize("which_eye", ["right", "left"])
def test_refractive_index_of_the_lens_in_the_eye_is_placed_with_its_surfaces(which_eye: str) -> None:
    """At the front and the back vertex of the lens in the eye, its gradient index has the surface index."""
    lens = Navarro2014Lens(accommodation=2.0, tilt_temporal_deg=3.0, decentration_nasal_mm=0.2)
    eye = Eye(model=EyeModel(lens=lens), which_eye=which_eye)
    surfaces, indices = eye.lens_surfaces, eye.lens_refractive_indices
    front_vertex = surfaces[0].rotation @ surfaces[0].surface.apex + surfaces[0].translation
    back_vertex = surfaces[-1].rotation @ surfaces[-1].surface.apex + surfaces[-1].translation
    assert indices[1].index(front_vertex[None, :])[0] == pytest.approx(lens.surface_index, abs=1e-12)
    assert indices[2].index(back_vertex[None, :])[0] == pytest.approx(lens.surface_index, abs=1e-12)


@pytest.mark.parametrize(
    "lens",
    [
        CustomConicLens(10.2, -3.13, -6.0, -1.0, 4.0, 1.42, tilt_up_deg=1.5),
        Navarro1985Lens(accommodation=2.5, decentration_nasal_mm=0.1),
        ArizonaLens(accommodation=1.0, diameter=8.0),
        LeGrandLens(accommodated=True),
        GullstrandLens(accommodated=True, tilt_temporal_deg=-2.0),
        Goncharov2007Lens(age=40, kind="unbalanced"),
        Atchison2006Lens(diameter=9.0),
        LiouBrennan1997Lens(decentration_superior_mm=0.1),
        Navarro2014Lens(age=45.0, accommodation=2.0, tilt_up_deg=1.0),
        CustomPowerLawLens(8.0, -1.0, -8.0, -1.0, 4.0, 2.0, -0.5, -0.5, 1.37, 1.42, 3.0),
        CustomPolynomialLens(
            11.48,
            -5.0,
            -5.9,
            -2.0,
            3.6,
            (1.371, 0.0652778, -0.0226659, 0.0, 0.0),
            (-0.0020399, 0.0),
            join_depth=1.44,
            back_axial=(1.418, 0.0, -0.0100737, 0.0, 0.0),
            back_radial=(-0.0020399, 0.0),
        ),
    ],
    ids=[
        "conic",
        "Navarro",
        "Arizona",
        "Le Grand",
        "Gullstrand",
        "Goncharov",
        "Atchison",
        "Liou and Brennan",
        "Navarro 2014",
        "custom power law",
        "custom polynomial",
    ],
)
def test_lens_is_saved_and_loaded_with_the_eye_model(lens: Lens) -> None:
    """An eye model that is saved and loaded has an equal lens of the same class."""
    loaded = EyeModel.deserialize(EyeModel(lens=lens).serialize())
    assert type(loaded.lens) is type(lens)
    assert loaded.lens == lens


def test_eye_model_without_a_lens_is_saved_and_loaded_without_one() -> None:
    """A model without a lens stays without one."""
    assert EyeModel.deserialize(EyeModel(lens=None).serialize()).lens is None


# ---------------------------------------------------------------------------
# Values that no lens can have
# ---------------------------------------------------------------------------


def test_lens_that_does_not_fit_in_the_eye_is_rejected() -> None:
    """A lens whose back vertex lies behind the back of the eye cannot be part of an eye model."""
    with pytest.raises(ValueError, match="lens"):
        EyeModel(lens=CustomConicLens(10.2, 0.0, -6.0, 0.0, 30.0, 1.42))


@pytest.mark.parametrize("lens_class", [Navarro1985Lens, ArizonaLens], ids=["Navarro", "Arizona"])
def test_accommodation_below_0_is_rejected(lens_class: type[Lens]) -> None:
    """A lens cannot accommodate by a negative amount."""
    with pytest.raises(ValueError, match="accommodation"):
        lens_class(accommodation=-1.0)


@pytest.mark.parametrize(
    ("values", "name"),
    [
        ((-10.2, 0.0, -6.0, 0.0, 4.0, 1.42), "front_radius"),
        ((10.2, 0.0, 6.0, 0.0, 4.0, 1.42), "back_radius"),
        ((10.2, 0.0, -6.0, 0.0, 0.0, 1.42), "thickness"),
        ((10.2, 0.0, -6.0, 0.0, 4.0, 0.9), "refractive_index"),
    ],
    ids=["front radius", "back radius", "thickness", "refractive index"],
)
def test_conic_lens_rejects_values_that_describe_no_lens(values: tuple[float, ...], name: str) -> None:
    """The front surface curves toward the eye, the back surface toward the cornea, and the lens has a thickness."""
    with pytest.raises(ValueError, match=name):
        CustomConicLens(*values)


@pytest.mark.parametrize(
    ("setting", "value"),
    [
        ("diameter", 0.0),
        ("tilt_temporal_deg", 90.0),
        ("tilt_up_deg", float("nan")),
        ("decentration_nasal_mm", float("inf")),
    ],
    ids=["diameter", "tilt of 90 degrees", "tilt that is not a number", "decentration without end"],
)
def test_lens_rejects_a_placement_that_is_not_possible(setting: str, value: float) -> None:
    """The diameter is above 0, a tilt is below 90 degrees, and a decentration is a finite number."""
    with pytest.raises(ValueError, match=setting):
        Navarro1985Lens(**{setting: value})
