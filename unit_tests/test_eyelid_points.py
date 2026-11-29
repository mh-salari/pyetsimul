"""Unit tests for the points that are drawn on the eyelid for a plot."""

import numpy as np
import numpy.testing as npt

from pyetsimul.core import Eyelid
from pyetsimul.types import Position3D
from pyetsimul.visualization.anatomy_points import generate_eyelid_points_local

RADIUS = 12.375
N_POINTS = 800


def eyelid(openness: float = 1.0) -> Eyelid:
    """An eyelid with the default opening around a sphere that is not at the origin."""
    return Eyelid(center=Position3D(1.0, -2.0, 3.0), sphere_radius=RADIUS, openness=openness)


def points_of(lid: Eyelid, seed: int = 0) -> np.ndarray:
    """The points on an eyelid for a random number generator with the given seed."""
    return generate_eyelid_points_local(lid, n_points=N_POINTS, rng=np.random.default_rng(seed))


def test_points_lie_on_the_sphere_of_the_eyelid() -> None:
    """Every point is one radius away from the centre of the eyelid."""
    lid = eyelid()
    center = np.array([lid.center.x, lid.center.y, lid.center.z])
    npt.assert_allclose(np.linalg.norm(points_of(lid) - center, axis=1), RADIUS, atol=1e-9)


def test_no_point_lies_in_the_opening() -> None:
    """Every point is on the lid, and an open eye leaves out the points that fall in its opening."""
    lid = eyelid()
    points = points_of(lid)
    assert all(lid.point_within_eyelid(Position3D(*point)) for point in points)
    assert 0 < len(points) < N_POINTS


def test_closed_eyelid_keeps_every_point() -> None:
    """A closed eye has no opening, so no point is left out."""
    assert len(points_of(eyelid(openness=0.0))) == N_POINTS


def test_same_random_numbers_give_the_same_points() -> None:
    """Two calls with generators of the same seed give the same points, and another seed gives others."""
    lid = eyelid()
    npt.assert_array_equal(points_of(lid, seed=1), points_of(lid, seed=1))
    assert not np.array_equal(points_of(lid, seed=1), points_of(lid, seed=2))
