"""Unit tests for the Purkinje images P1 to P4: the reflections off the cornea and the crystalline lens."""

import numpy as np
import numpy.testing as npt
import pytest
from scipy.optimize import brentq

from pyetsimul.core.camera import Camera
from pyetsimul.core.cornea import ConicCornea
from pyetsimul.core.corneal_tilt import CornealTilt
from pyetsimul.core.eye import Eye
from pyetsimul.core.eye_model import EyeModel
from pyetsimul.core.lens import CustomConicLens, LeGrandLens
from pyetsimul.core.light import Light
from pyetsimul.core.off_axis_pupil import OffAxisPupilConfig
from pyetsimul.optics.purkinje import find_purkinje_images, purkinje_path
from pyetsimul.optics.reflections import find_reflection
from pyetsimul.optics.refraction_batch import trace_path
from pyetsimul.types import Position3D

# A cornea that is not turned against the optical axis, so that the eye is symmetric about its axis.
UNTILTED_CORNEA = CornealTilt("optical_axis", 0.0, 0.0, 0.0, 0.0)
# Distance in mm of the light and the camera in front of the corneal apex, as in a desktop eye tracker.
DISTANCE = 600.0
# The shape of the relaxed Le Grand lens (Atchison & Smith, 2023, Table A3.2): front and back radius and thickness,
# in mm. The tests without refraction give a lens of this shape the index 1.
LENS_FRONT_RADIUS = 10.2
LENS_BACK_RADIUS = -6.0
LENS_THICKNESS = 4.0
# Degrees on either side of a closed-form limit at which a test looks for an image.
ANGLE_MARGIN = 0.2
# Angles in degrees between which the closed-form limit for the limbus is searched.
LIMBUS_SEARCH_DEG = (10.0, 60.0)


def to_world(eye: Eye, local: np.ndarray) -> np.ndarray:
    """``(N, 3)`` eye-local points in world coordinates."""
    trans = np.asarray(eye.trans)
    return (np.column_stack([local, np.ones(len(local))]) @ trans.T)[:, :3]


def to_local(eye: Eye, world: np.ndarray) -> np.ndarray:
    """``(N, 3)`` world points in eye-local coordinates."""
    inverse = np.linalg.inv(np.asarray(eye.trans))
    return (np.column_stack([world, np.ones(len(world))]) @ inverse.T)[:, :3]


def in_front(eye: Eye, angle_deg: float) -> np.ndarray:
    """A point DISTANCE in front of the corneal apex, turned by an angle toward +x, in world coordinates."""
    angle = np.radians(angle_deg)
    apex_z = eye.cornea.apex_position.z
    local = np.array([[DISTANCE * np.sin(angle), 0.0, apex_z - DISTANCE * np.cos(angle)]])
    return to_world(eye, local)[0]


def about_axis_point(eye: Eye, point_z: float, angle_deg: float) -> np.ndarray:
    """A point DISTANCE in front of a point of the eye axis, turned about it by an angle toward +x, in world coordinates.

    ``point_z`` is the eye-local depth of the point on the axis.
    """
    angle = np.radians(angle_deg)
    local = np.array([[DISTANCE * np.sin(angle), 0.0, point_z - DISTANCE * np.cos(angle)]])
    return to_world(eye, local)[0]


def no_refraction_eye() -> Eye:
    """An eye with the refractive index 1 everywhere, a lens with spherical surfaces, and its pupil on the axis."""
    model = EyeModel(
        cornea_tilt=UNTILTED_CORNEA,
        n_aqueous_humor=1.0,
        off_axis_pupil=OffAxisPupilConfig(enabled=False),
        lens=CustomConicLens(LENS_FRONT_RADIUS, 0.0, LENS_BACK_RADIUS, 0.0, LENS_THICKNESS, 1.0),
    ).with_parameter("cornea.refractive_index", 1.0)
    return Eye(model=model)


@pytest.mark.parametrize("image", [1, 2, 3, 4])
def test_purkinje_image_lies_on_the_axis_when_the_light_and_the_camera_do(image: int) -> None:
    """In an eye that is symmetric about its axis, a light and a camera on the axis see each image on the axis."""
    eye = Eye(model=EyeModel(cornea_tilt=UNTILTED_CORNEA))
    on_axis = in_front(eye, 0.0)
    points, found = find_purkinje_images(eye, on_axis[None, :], on_axis, image)
    assert found[0]
    npt.assert_allclose(to_local(eye, points)[0, :2], 0.0, atol=1e-9)


@pytest.mark.parametrize(("image", "surface_position"), [(3, 0), (4, -1)], ids=["P3", "P4"])
def test_without_refraction_a_lens_image_follows_the_law_of_reflection(image: int, surface_position: int) -> None:
    """With the index 1 everywhere, the ray to the camera comes straight from a point of the lens surface.

    At that point the directions to the light and to the camera are mirror images about the normal of the surface.
    """
    model = EyeModel(
        cornea_tilt=UNTILTED_CORNEA,
        n_aqueous_humor=1.0,
        lens=CustomConicLens(10.2, -3.13, -6.0, -1.0, 4.0, 1.0),
    ).with_parameter("cornea.refractive_index", 1.0)
    eye = Eye(model=model)
    light, camera = in_front(eye, 8.0), in_front(eye, -3.0)
    points, found = find_purkinje_images(eye, light[None, :], camera, image)
    assert found[0]
    light_local, camera_local = to_local(eye, np.array([light, camera]))
    exit_point = to_local(eye, points)[0]
    surface = eye.lens_surfaces[surface_position]
    reflection, meets = surface.intersect(exit_point[None, :], (exit_point - camera_local)[None, :])
    assert meets[0]
    to_light = (light_local - reflection[0]) / np.linalg.norm(light_local - reflection[0])
    to_camera = (camera_local - reflection[0]) / np.linalg.norm(camera_local - reflection[0])
    normal = surface.normal(reflection)[0]
    npt.assert_allclose(np.cross(to_light + to_camera, normal), 0.0, atol=1e-9)


def test_p1_equals_the_glint_on_the_outer_surface_of_the_cornea_in_eye_coordinates() -> None:
    """The surfaces of a tilted cornea in eye coordinates give the glint that the cornea finds in its own frame."""
    eye = Eye()
    light, camera = in_front(eye, 12.0), in_front(eye, -4.0)
    points, found = find_purkinje_images(eye, light[None, :], camera, 1)
    assert found[0]
    light_local, camera_local = to_local(eye, np.array([light, camera]))
    glint = find_reflection(Position3D(*light_local), Position3D(*camera_local), eye.cornea.surfaces_in_eye[0])
    npt.assert_allclose(to_local(eye, points)[0], [glint.x, glint.y, glint.z], atol=1e-9)


@pytest.mark.parametrize("image", [2, 3, 4])
def test_lights_found_together_are_found_as_one_by_one(image: int) -> None:
    """Several lights in one call give the images that each light gives on its own."""
    eye = Eye()
    lights = np.array([in_front(eye, angle) for angle in (-10.0, 3.0, 9.0)])
    camera = in_front(eye, 0.0)
    together, found_together = find_purkinje_images(eye, lights, camera, image)
    assert found_together.all()
    for light, point in zip(lights, together, strict=True):
        alone, found_alone = find_purkinje_images(eye, light[None, :], camera, image)
        assert found_alone[0]
        npt.assert_allclose(alone[0], point, atol=1e-6)


def test_without_refraction_p3_vanishes_where_its_ray_would_miss_the_lens() -> None:
    """With the index 1 everywhere and no iris, P3 is found up to the angle at which its ray reaches the edge of the lens.

    The ray of P3 to a light at the camera meets the front of the lens head-on, so it runs straight toward the center
    of curvature of that surface. It meets the surface at R sin(angle) from the axis, where R is the radius of the
    surface and the angle is that of the light about the center of curvature. The ray misses the lens once this
    exceeds the radius of the lens.
    """
    eye = no_refraction_eye()
    center_z = eye.cornea.apex_position.z + eye.anterior_chamber_depth + LENS_FRONT_RADIUS
    limit = np.degrees(np.arcsin(eye.lens.diameter / 2 / LENS_FRONT_RADIUS))
    for angle, reaches in ((limit - ANGLE_MARGIN, True), (limit + ANGLE_MARGIN, False)):
        light = about_axis_point(eye, center_z, angle)
        points, found = find_purkinje_images(eye, light[None, :], light, 3, use_iris=False)
        assert found[0] == reaches
    assert np.isnan(points).all()


@pytest.mark.parametrize(
    ("image", "center_behind_pupil", "diameter"),
    [(3, LENS_FRONT_RADIUS, 4.0), (4, LENS_THICKNESS + LENS_BACK_RADIUS, 2.0)],
    ids=["P3", "P4"],
)
def test_without_refraction_the_iris_hides_an_image_once_its_ray_crosses_the_pupil_plane_outside_the_pupil(
    image: int, center_behind_pupil: float, diameter: float
) -> None:
    """With the index 1 everywhere, the iris hides P3 or P4 beyond the angle at which its ray meets the iris.

    The ray to a light at the camera meets the reflecting surface head-on, so it runs straight through the center of
    curvature of that surface. It crosses the pupil plane at d tan(angle) from the axis, where d is the distance from
    the pupil plane to that center and the angle is that of the light about the center. The iris hides the image
    once this exceeds the pupil radius. The pupil plane and the front vertex of the lens both lie the anterior
    chamber depth behind the corneal apex, so the center of curvature of the front of the lens lies 10.2 mm behind
    the pupil plane and that of the back of the lens 2 mm in front of it.
    """
    eye = no_refraction_eye()
    eye.set_pupil_diameter(diameter)
    center_z = eye.cornea.apex_position.z + eye.anterior_chamber_depth + center_behind_pupil
    limit = np.degrees(np.arctan(diameter / 2 / abs(center_behind_pupil)))
    for angle, visible in ((limit - ANGLE_MARGIN, True), (limit + ANGLE_MARGIN, False)):
        light = about_axis_point(eye, center_z, angle)
        points, found = find_purkinje_images(eye, light[None, :], light, image)
        _, found_without_iris = find_purkinje_images(eye, light[None, :], light, image, use_iris=False)
        assert found[0] == visible
        assert found_without_iris[0]
    assert np.isnan(points).all()


@pytest.mark.parametrize("image", [3, 4])
@pytest.mark.parametrize("diameter", [2.0, 6.0])
def test_iris_does_not_hide_an_image_on_the_axis(image: int, diameter: float) -> None:
    """In an eye that is symmetric about its axis, the ray of P3 or P4 of a light on the axis passes any pupil.

    With the light and the camera on the axis, the ray runs along the axis and crosses the pupil at its center.
    """
    eye = Eye(model=EyeModel(cornea_tilt=UNTILTED_CORNEA, off_axis_pupil=OffAxisPupilConfig(enabled=False)))
    eye.set_pupil_diameter(diameter)
    on_axis = in_front(eye, 0.0)
    _, found = find_purkinje_images(eye, on_axis[None, :], on_axis, image)
    assert found[0]


def test_without_refraction_p3_is_not_found_once_its_ray_from_the_light_enters_beyond_the_limbus() -> None:
    """With the index 1 everywhere and no iris, P3 vanishes when its ray in from the light crosses the limbus.

    The light and the camera are placed so that the ray of P3 reflects off the front of the lens at the angle a/2
    about its center of curvature, with the ray in from the light at the angle a to the axis and the ray out to the
    camera parallel to the axis. The normal of the surface bisects the two rays, so this is the point of reflection.
    The ray out crosses the cornea R sin(a/2) from the axis, inside the limbus, where R is the radius of the front
    of the lens. The ray in reaches the depth of the limbus at R sin(a/2) + (z - L) tan(a) from the axis, where z
    is the depth of the point of reflection and L the depth at which the anterior conic of the cornea is as wide as
    the limbus. P3 is found below the angle at which this equals the limbus radius and not above it.
    """
    eye = no_refraction_eye()
    radius, conic, limbus_radius = eye.cornea.anterior_radius, eye.cornea.anterior_k, eye.cornea.limbus_diameter / 2
    limbus_depth = (radius - np.sqrt(radius**2 - (1 + conic) * limbus_radius**2)) / (1 + conic)
    center_depth = eye.anterior_chamber_depth + LENS_FRONT_RADIUS

    def reflection_point(angle: float) -> np.ndarray:
        half = angle / 2
        return np.array([LENS_FRONT_RADIUS * np.sin(half), 0.0, center_depth - LENS_FRONT_RADIUS * np.cos(half)])

    def beyond_limbus(angle: float) -> float:
        point = reflection_point(angle)
        return point[0] + (point[2] - limbus_depth) * np.tan(angle) - limbus_radius

    limit = brentq(beyond_limbus, np.radians(LIMBUS_SEARCH_DEG[0]), np.radians(LIMBUS_SEARCH_DEG[1]))
    assert reflection_point(limit)[0] < limbus_radius
    apex = np.array([0.0, 0.0, eye.cornea.apex_position.z])
    for angle_deg, enters in ((np.degrees(limit) - ANGLE_MARGIN, True), (np.degrees(limit) + ANGLE_MARGIN, False)):
        angle = np.radians(angle_deg)
        point = apex + reflection_point(angle)
        light = point + DISTANCE * np.array([np.sin(angle), 0.0, -np.cos(angle)])
        camera = point + DISTANCE * np.array([0.0, 0.0, -1.0])
        light_world, camera_world = to_world(eye, np.array([light, camera]))
        _, found = find_purkinje_images(eye, light_world[None, :], camera_world, 3, use_iris=False)
        assert found[0] == enters


def test_closed_eyelid_hides_every_purkinje_image() -> None:
    """With the eyelid closed, the camera sees no Purkinje image of a light on the axis, and with it open all four."""
    eye = Eye(model=EyeModel(cornea_tilt=UNTILTED_CORNEA, fovea_displacement=False, eyelid_enabled=True))
    eye.set_rest_orientation_at_target(Position3D(*in_front(eye, 0.0)))
    on_axis = in_front(eye, 0.0)
    camera = Camera()
    camera.position = Position3D(*on_axis)
    camera.point_at(Position3D(*to_world(eye, np.array([[0.0, 0.0, eye.cornea.apex_position.z]]))[0]))
    lights = [Light(position=Position3D(*on_axis))]
    picture = camera.take_image(eye, lights, purkinje_images=(2, 3, 4))
    assert picture.corneal_reflections[0] is not None
    assert all(picture.purkinje_reflections[image][0] is not None for image in (2, 3, 4))
    eye.eyelid.openness = 0.0
    with pytest.warns(UserWarning, match="No refracted pupil points"):
        picture = camera.take_image(eye, lights, purkinje_images=(2, 3, 4))
    assert picture.corneal_reflections[0] is None
    assert all(picture.purkinje_reflections[image][0] is None for image in (2, 3, 4))


def test_camera_finds_only_purkinje_images_2_3_and_4_and_only_of_lights() -> None:
    """P1 is the glint, so take_image takes Purkinje images 2, 3 and 4 only, and only with lights."""
    eye = Eye()
    camera = Camera()
    with pytest.raises(ValueError, match="2, 3 or 4"):
        camera.take_image(eye, [Light(position=Position3D(*in_front(eye, 0.0)))], purkinje_images=(1,))
    with pytest.raises(ValueError, match="needs lights"):
        camera.take_image(eye, None, purkinje_images=(4,))


def test_purkinje_image_that_the_eye_does_not_have_is_an_error() -> None:
    """Only P1 to P4 exist, P2 needs a posterior surface of the cornea, and P3 and P4 need a lens."""
    eye = Eye()
    light = in_front(eye, 0.0)
    with pytest.raises(ValueError, match="image"):
        find_purkinje_images(eye, light[None, :], light, 5)
    one_surface = Eye(model=EyeModel().with_parameter("cornea.use_posterior_surface", False))
    with pytest.raises(ValueError, match="posterior"):
        find_purkinje_images(one_surface, light[None, :], light, 2)
    without_lens = Eye(model=EyeModel(lens=None))
    for image in (3, 4):
        with pytest.raises(ValueError, match="no lens"):
            find_purkinje_images(without_lens, light[None, :], light, image)


# ---------------------------------------------------------------------------
# The Purkinje images of the Le Grand full theoretical eye
# ---------------------------------------------------------------------------

# The relaxed Le Grand full theoretical eye in front of the lens (Atchison & Smith, 2023, Table A3.2). Radii and
# distances are in mm, and the depth of the lens is that of its front behind the corneal pole.
LE_GRAND_CORNEA_FRONT_RADIUS = 7.8
LE_GRAND_CORNEA_BACK_RADIUS = 6.5
LE_GRAND_CORNEA_THICKNESS = 0.55
LE_GRAND_N_CORNEA = 1.3771
LE_GRAND_N_AQUEOUS = 1.3374
LE_GRAND_LENS_DEPTH = 3.6
# Distance of each Purkinje image behind the corneal pole in mm, and its size relative to P1, for a distant light on
# the axis of the Le Grand full theoretical eye (Atchison & Smith, 2023, Table 12.1).
LE_GRAND_IMAGES = {1: (3.90, 1.000), 2: (3.61, 0.82), 3: (10.73, 1.95), 4: (4.34, -0.76)}
# Half a unit of the last decimal that Table 12.1 of Atchison & Smith (2023) prints.
PRINTED_TO_TWO_DECIMALS = 0.005
# Height of the entering rays above the axis in mm, and the angle of the tilted pair in radians. Both are small
# enough that smaller values do not change the traced positions and sizes in the decimals that Table 12.1 of
# Atchison & Smith (2023) prints.
PARAXIAL_HEIGHT = 1e-3
PARAXIAL_ANGLE = 1e-4


def le_grand_eye() -> Eye:
    """The relaxed Le Grand full theoretical eye of Atchison & Smith (2023, Table A3.2), with its pupil on the axis."""
    cornea = ConicCornea(
        anterior_radius=LE_GRAND_CORNEA_FRONT_RADIUS,
        anterior_k=0.0,
        posterior_radius=LE_GRAND_CORNEA_BACK_RADIUS,
        posterior_k=0.0,
        thickness=LE_GRAND_CORNEA_THICKNESS,
        refractive_index=LE_GRAND_N_CORNEA,
    )
    model = EyeModel(
        cornea=cornea,
        cornea_tilt=UNTILTED_CORNEA,
        n_aqueous_humor=LE_GRAND_N_AQUEOUS,
        anterior_chamber_depth=LE_GRAND_LENS_DEPTH,
        off_axis_pupil=OffAxisPupilConfig(enabled=False),
        lens=LeGrandLens(),
    )
    return Eye(model=model)


def image_of_a_distant_light(path: list, angle: float, start_z: float) -> np.ndarray:
    """The point where two parallel rays at an angle to the axis cross after the path, or their backward extensions."""
    direction = np.array([np.sin(angle), 0.0, np.cos(angle)])
    origins = np.array([[0.0, 0.0, start_z], [PARAXIAL_HEIGHT, 0.0, start_z]])
    points, out, passes = trace_path(origins, np.tile(direction, (2, 1)), path, 1.0)
    assert passes.all()
    distances = np.linalg.solve(
        np.array([[out[0, 0], -out[1, 0]], [out[0, 2], -out[1, 2]]]), (points[1] - points[0])[[0, 2]]
    )
    return points[0] + distances[0] * out[0]


def test_purkinje_images_of_the_le_grand_eye_have_the_positions_and_sizes_of_table_12_1() -> None:
    """The images of a distant light in the Le Grand eye have the positions and sizes of Atchison & Smith (2023).

    Table 12.1 of Atchison & Smith (2023) prints 1.95 for the size of P3 relative to P1. The traced size is 1.971,
    as is the size from paraxial ray-transfer matrices with the surface values in Table A3.2 of Atchison & Smith
    (2023), so the size of P3 is not compared.
    """
    eye = le_grand_eye()
    apex_z = eye.cornea.apex_position.z
    heights = {}
    for image, (printed_distance, printed_size) in LE_GRAND_IMAGES.items():
        path = purkinje_path(eye, image)
        on_axis = image_of_a_distant_light(path, 0.0, apex_z - 50.0)
        tilted = image_of_a_distant_light(path, PARAXIAL_ANGLE, apex_z - 50.0)
        heights[image] = (tilted[0] - on_axis[0]) / PARAXIAL_ANGLE
        assert on_axis[2] - apex_z == pytest.approx(printed_distance, abs=PRINTED_TO_TWO_DECIMALS)
        if image != 3:
            assert heights[image] / heights[1] == pytest.approx(printed_size, abs=PRINTED_TO_TWO_DECIMALS)


# ---------------------------------------------------------------------------
# The Purkinje images of a turning Le Grand eye
# ---------------------------------------------------------------------------

# The setup of Barry et al. (1997), in mm: the eye turns about a point of its axis this far behind the corneal
# vertex, the limbus has this diameter, and the pupil has this diameter.
BARRY_PIVOT_DEPTH = 13.6
BARRY_LIMBUS_DIAMETER = 11.0
BARRY_PUPIL_DIAMETER = 5.0
# Distance in mm of the light and of the camera in front of the corneal vertex, and the eye rotations in degrees,
# from which Table 2 of Barry et al. (1997) is fitted.
TABLE_2_LIGHT_DISTANCE = 100000.0
TABLE_2_CAMERA_DISTANCE = 500.0
TABLE_2_ROTATIONS = np.linspace(-5.0, 5.0, 21)
# Shift of P1, P3 and P4 in mm per degree of eye rotation, relative to the limbus center: the coefficients E, F and
# G of Table 2 of Barry et al. (1997). The table prints magnitudes.
TABLE_2_SHIFTS = {1: 0.09678, 3: 0.28014, 4: 0.01487}
# Half a unit of the last decimal that Table 2 of Barry et al. (1997) prints.
PRINTED_TO_FIVE_DECIMALS = 5e-6
# Distance in mm of the light and of the camera in front of the corneal vertex, and the eye rotation in degrees, of
# Fig. 3 of Barry et al. (1997).
FIG_3_DISTANCE = 1000.0
FIG_3_ROTATION = 5.0


def turned_about_pivot(eye: Eye, point: np.ndarray, angle_deg: float) -> np.ndarray:
    """An eye-local point turned about the vertical axis through the pivot of Barry et al. (1997)."""
    angle = np.radians(angle_deg)
    turn = np.array([[np.cos(angle), 0.0, np.sin(angle)], [0.0, 1.0, 0.0], [-np.sin(angle), 0.0, np.cos(angle)]])
    pivot = np.array([0.0, 0.0, eye.cornea.apex_position.z + BARRY_PIVOT_DEPTH])
    return pivot + turn @ (point - pivot)


def barry_setup(
    eye: Eye, light_distance: float, camera_distance: float, rotation: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """The light, the camera, the limbus center and the direction of measurement of Barry et al. (1997), eye-local.

    The eye turns by ``rotation`` degrees about the pivot. Here the light and the camera turn the other way about it,
    which places them the same relative to the eye. The limbus center lies on the corneal axis, sqrt(r^2 - (l/2)^2)
    in front of the center of curvature of the cornea, where r is the corneal radius and l the limbus diameter
    (Barry et al., 1997, Fig. 4). Positions are measured on the plane through the limbus center that is
    perpendicular to the line from the camera to the limbus center, toward the side to which a positive rotation
    turns the front of the eye. The last array is that direction, of length 1.
    """
    apex_z = eye.cornea.apex_position.z
    in_front_of_center = np.sqrt(LE_GRAND_CORNEA_FRONT_RADIUS**2 - (BARRY_LIMBUS_DIAMETER / 2) ** 2)
    limbus_center = np.array([0.0, 0.0, apex_z + LE_GRAND_CORNEA_FRONT_RADIUS - in_front_of_center])
    light = turned_about_pivot(eye, np.array([0.0, 0.0, apex_z - light_distance]), -rotation)
    camera = turned_about_pivot(eye, np.array([0.0, 0.0, apex_z - camera_distance]), -rotation)
    along_turn = np.cross([0.0, 1.0, 0.0], camera - limbus_center)
    return light, camera, limbus_center, along_turn / np.linalg.norm(along_turn)


def limbal_position(eye: Eye, light_distance: float, camera_distance: float, rotation: float, image: int) -> float:
    """Position in mm of a Purkinje image relative to the limbus center of a turned eye, as Barry et al. (1997) give it.

    The image is projected through the camera onto the plane of ``barry_setup``.
    """
    light, camera, limbus_center, along_turn = barry_setup(eye, light_distance, camera_distance, rotation)
    light_world, camera_world = to_world(eye, np.array([light, camera]))
    points, found = find_purkinje_images(eye, light_world[None, :], camera_world, image)
    assert found[0]
    point = to_local(eye, points)[0]
    toward_camera = (camera - limbus_center) / np.linalg.norm(camera - limbus_center)
    scale = ((limbus_center - camera) @ toward_camera) / ((point - camera) @ toward_camera)
    on_plane = camera + scale * (point - camera)
    return float((on_plane - limbus_center) @ along_turn)


def limbal_position_in_camera_image(eye: Eye, rotation: float, image: int) -> float:
    """The position of ``limbal_position`` in the setup of Table 2, measured in the image that ``take_image`` gives.

    A pinhole camera aimed at the limbus center images the plane of ``barry_setup`` at the scale f/D, where f is its
    focal length in pixels and D its distance to the limbus center. The position in pixels times D/f is therefore
    the position on that plane.
    """
    light, camera, limbus_center, along_turn = barry_setup(
        eye, TABLE_2_LIGHT_DISTANCE, TABLE_2_CAMERA_DISTANCE, rotation
    )
    light_world, camera_world, center_world, along_world = to_world(
        eye, np.array([light, camera, limbus_center, limbus_center + along_turn])
    )
    camera_model = Camera()
    camera_model.position = Position3D(*camera_world)
    camera_model.point_at(Position3D(*center_world))
    picture = camera_model.take_image(
        eye, [Light(position=Position3D(*light_world))], purkinje_images=() if image == 1 else (image,)
    )
    seen = picture.corneal_reflections[0] if image == 1 else picture.purkinje_reflections[image][0]
    assert seen is not None
    center_px = camera_model.project(Position3D(*center_world)).image_points[:2, 0]
    along_px = camera_model.project(Position3D(*along_world)).image_points[:2, 0] - center_px
    offset_px = np.array([seen.x, seen.y]) - center_px
    distance = np.linalg.norm(camera_world - center_world)
    return float(offset_px @ along_px / np.linalg.norm(along_px) * distance / camera_model.camera_matrix.focal_length)


def test_shifts_of_the_images_with_eye_rotation_agree_with_table_2_of_barry_et_al_1997() -> None:
    """P1, P3 and P4 of the Le Grand eye shift with eye rotation by the coefficients E, F and G of Barry et al. (1997).

    Each coefficient is the slope of a line fitted to the positions at eye rotations from -5 to 5 degrees in steps
    of 0.5 degrees, as in Table 2 of Barry et al. (1997).
    """
    eye = le_grand_eye()
    eye.set_pupil_diameter(BARRY_PUPIL_DIAMETER)
    for image, printed in TABLE_2_SHIFTS.items():
        positions = [
            limbal_position(eye, TABLE_2_LIGHT_DISTANCE, TABLE_2_CAMERA_DISTANCE, rotation, image)
            for rotation in TABLE_2_ROTATIONS
        ]
        slope = np.polyfit(TABLE_2_ROTATIONS, positions, 1)[0]
        assert abs(slope) == pytest.approx(printed, abs=PRINTED_TO_FIVE_DECIMALS)


def test_camera_image_shows_the_shifts_of_table_2_of_barry_et_al_1997() -> None:
    """In the image of a camera, P1, P3 and P4 shift with eye rotation by the coefficients of Barry et al. (1997)."""
    eye = le_grand_eye()
    eye.set_pupil_diameter(BARRY_PUPIL_DIAMETER)
    for image, printed in TABLE_2_SHIFTS.items():
        positions = [limbal_position_in_camera_image(eye, rotation, image) for rotation in TABLE_2_ROTATIONS]
        slope = np.polyfit(TABLE_2_ROTATIONS, positions, 1)[0]
        assert abs(slope) == pytest.approx(printed, abs=PRINTED_TO_FIVE_DECIMALS)


def test_p1_and_p3_move_against_the_eye_rotation_and_p4_with_it() -> None:
    """Relative to the limbus center, P1 and P3 move against the eye rotation and P4 moves with it.

    Barry et al. (1997) describe these directions for the setup of their Fig. 3: the Le Grand eye turned by 5
    degrees, with the light and the camera 1000 mm in front of it. Their light is an arrow of 11 point lights, and
    here one point light on the axis stands for it.
    """
    eye = le_grand_eye()
    eye.set_pupil_diameter(BARRY_PUPIL_DIAMETER)
    shift = {
        image: limbal_position(eye, FIG_3_DISTANCE, FIG_3_DISTANCE, FIG_3_ROTATION, image)
        - limbal_position(eye, FIG_3_DISTANCE, FIG_3_DISTANCE, 0.0, image)
        for image in (1, 3, 4)
    }
    assert shift[1] < 0.0
    assert shift[3] < 0.0
    assert shift[4] > 0.0
