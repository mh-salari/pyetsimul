"""Unit tests for the eyelid opening: its measured size, how the lids follow vertical gaze, and how it closes."""

import numpy as np
import pytest

from pyetsimul.core import Camera, Eye, Eyelid, Light
from pyetsimul.core.default_configs import EyelidDefaults
from pyetsimul.core.eye_model import get_eye_model
from pyetsimul.types import Position3D

RADIUS = 12.375
DISTANCE = 600.0


def eyelid(openness: float = 1.0, gaze_elevation_deg: float = 0.0, pupil_height: float = 0.0) -> Eyelid:
    """An eyelid with the default opening around a sphere at the origin."""
    return Eyelid(
        center=Position3D(0.0, 0.0, 0.0),
        sphere_radius=RADIUS,
        openness=openness,
        gaze_elevation_deg=gaze_elevation_deg,
        pupil_height=pupil_height,
    )


def front(x: float, y: float) -> Position3D:
    """A point on the front half of the sphere, in the frontal plane position (x, y)."""
    return Position3D(x, y, -((RADIUS**2 - x**2 - y**2) ** 0.5))


def eye_with_eyelid(vertical_deg: float, horizontal_deg: float = 0.0, pupil_diameter: float = 4.0) -> Eye:
    """An eye with an eyelid that looks at a target the given angles away from straight ahead."""
    eye = Eye(model=get_eye_model("PyEtSimul").copy(eyelid_enabled=True))
    eye.position = Position3D(0, DISTANCE, 0)
    eye.set_rest_orientation_at_target(Position3D(0, 0, 0), up=Position3D(0, 0, 1))
    eye.set_pupil_diameter(pupil_diameter)
    eye.look_at(
        Position3D(DISTANCE * np.tan(np.radians(horizontal_deg)), 0, DISTANCE * np.tan(np.radians(vertical_deg)))
    )
    return eye


def pupil_points_seen(eye: Eye) -> int:
    """Number of pupil boundary points that a camera in front of the eye sees."""
    camera = Camera()
    camera.point_at(eye.position)
    image = camera.take_image(eye, [Light(position=Position3D(50, 0, 0))])
    return 0 if image.pupil_boundary is None else len(image.pupil_boundary)


def test_default_opening_at_straight_gaze() -> None:
    """At straight gaze the lid margins are 4.1 mm above and 6.6 mm below the pupil center, 32.7 mm apart in width."""
    lid = eyelid(pupil_height=0.2)
    assert lid.width == pytest.approx(32.7)
    lower, upper = lid.lid_margins()
    assert upper == pytest.approx(0.2 + 4.1)
    assert lower == pytest.approx(0.2 - 6.6)


@pytest.mark.parametrize(
    ("gaze_deg", "upper_distance", "lower_distance"),
    [(-30.0, 3.1, 4.8), (-20.0, 3.4, 5.3), (20.0, 3.13, 8.5), (30.0, 2.55, 9.0), (15.0, 3.39, 8.025)],
)
def test_lid_margins_follow_the_pupil_as_measured(
    gaze_deg: float, upper_distance: float, lower_distance: float
) -> None:
    """At each gaze angle the margins are at the measured distances from the pupil center, with lines in between."""
    pupil_height = 9.0 * np.sin(np.radians(gaze_deg))
    lower, upper = eyelid(gaze_elevation_deg=gaze_deg, pupil_height=pupil_height).lid_margins()
    assert upper - pupil_height == pytest.approx(upper_distance)
    assert pupil_height - lower == pytest.approx(lower_distance)


@pytest.mark.parametrize(("gaze_deg", "measured_end"), [(45.0, 30.0), (-45.0, -30.0)])
def test_beyond_the_measured_angles_the_last_distances_are_used(gaze_deg: float, measured_end: float) -> None:
    """Beyond 30 degrees up or down the margins keep the distances measured at 30 degrees."""
    assert eyelid(gaze_elevation_deg=gaze_deg).lid_margins() == eyelid(gaze_elevation_deg=measured_end).lid_margins()


def test_own_margins_keep_the_measured_change_with_gaze() -> None:
    """An eyelid with its own margins moves them with gaze by the same amounts as the default one."""
    lid = Eyelid(
        center=Position3D(0.0, 0.0, 0.0), sphere_radius=RADIUS, openness=1.0, upper_margin=5.0, lower_margin=6.0
    )
    lower_straight, upper_straight = lid.lid_margins()
    lid.gaze_elevation_deg = 30.0
    lower, upper = lid.lid_margins()
    assert upper - upper_straight == pytest.approx(2.55 - 4.1)
    assert lower_straight - lower == pytest.approx(9.0 - 6.6)


def test_open_eye_is_bounded_by_the_two_lid_margins() -> None:
    """A point is visible between the lid margins and hidden above or below them, and sclera beside the cornea shows."""
    lid = eyelid()
    assert not lid.point_within_eyelid(front(0.0, 0.0))
    assert not lid.point_within_eyelid(front(0.0, EyelidDefaults.UPPER_MARGIN - 0.1))
    assert lid.point_within_eyelid(front(0.0, EyelidDefaults.UPPER_MARGIN + 0.1))
    assert not lid.point_within_eyelid(front(0.0, -EyelidDefaults.LOWER_MARGIN + 0.1))
    assert lid.point_within_eyelid(front(0.0, -EyelidDefaults.LOWER_MARGIN - 0.1))
    assert not lid.point_within_eyelid(front(10.0, 0.0))
    assert not lid.point_within_eyelid(front(-10.0, 0.0))


@pytest.mark.parametrize("openness", [1.0, 0.65, 0.3])
def test_closing_moves_the_upper_lid_only(openness: float) -> None:
    """As the eye closes, the lower lid margin stays and the upper one comes down in proportion."""
    lower_open, upper_open = eyelid().lid_margins()
    lower, upper = eyelid(openness).lid_margins()
    assert lower == pytest.approx(lower_open)
    assert upper == pytest.approx(lower_open + openness * (upper_open - lower_open))


def test_closed_eye_and_back_of_the_sphere_are_hidden() -> None:
    """A closed eye hides every point, and the back half of the sphere is always hidden."""
    assert eyelid(0.0).point_within_eyelid(front(0.0, -1.0))
    assert eyelid().point_within_eyelid(Position3D(0.0, 0.0, RADIUS))


@pytest.mark.parametrize("name", ["width", "upper_margin", "lower_margin"])
def test_opening_sizes_must_be_positive(name: str) -> None:
    """A width or a lid margin that is not above 0 raises ValueError."""
    with pytest.raises(ValueError, match=name):
        Eyelid(center=Position3D(0.0, 0.0, 0.0), sphere_radius=RADIUS, openness=1.0, **{name: 0.0})


def test_saved_eyelid_loads_back() -> None:
    """A saved eyelid loads back with the same opening and the same gaze."""
    lid = Eyelid(center=Position3D(0.0, 0.0, 1.0), sphere_radius=RADIUS, openness=0.65, width=30.0, upper_margin=4.5)
    lid.gaze_elevation_deg, lid.pupil_height = 12.0, 1.9
    assert Eyelid.deserialize(lid.serialize()) == lid


@pytest.mark.parametrize("vertical_deg", [-20.0, 0.0, 20.0])
def test_eye_tells_its_eyelid_how_far_it_is_turned(vertical_deg: float) -> None:
    """The eyelid of an eye that looks up or down knows the gaze elevation and the height of the pupil."""
    eye = eye_with_eyelid(vertical_deg)
    straight = eye_with_eyelid(0.0)
    assert eye.eyelid.gaze_elevation_deg == pytest.approx(vertical_deg, abs=3.0)
    pupil_rise = eye.eyelid.pupil_height - straight.eyelid.pupil_height
    assert pupil_rise == pytest.approx(9.0 * np.sin(np.radians(vertical_deg)), abs=1.0)
    loaded = Eye.deserialize(eye.serialize())
    assert loaded.eyelid.lid_margins() == pytest.approx(eye.eyelid.lid_margins())


@pytest.mark.parametrize(("vertical_deg", "horizontal_deg"), [(0, 0), (20, 0), (-20, 0), (0, 30), (0, -30)])
def test_pupil_stays_visible_when_the_eye_turns(vertical_deg: float, horizontal_deg: float) -> None:
    """With an open lid a 4 mm pupil is fully visible at 20 degrees up or down and at 30 degrees sideways."""
    assert pupil_points_seen(eye_with_eyelid(vertical_deg, horizontal_deg)) == 100


def test_eye_keeps_its_eyelid_opening_when_the_model_changes() -> None:
    """Changing the model of an eye keeps the openness and the size of its eyelid opening."""
    eye = Eye(model=get_eye_model("PyEtSimul").copy(eyelid_enabled=True))
    eye.eyelid.openness = 0.65
    eye.eyelid.width = 30.0
    eye.set_model(eye.model.copy(axial_length=24.0))
    assert eye.eyelid.openness == pytest.approx(0.65)
    assert eye.eyelid.width == pytest.approx(30.0)
    assert eye.eyelid.sphere_radius == pytest.approx(12.0)
