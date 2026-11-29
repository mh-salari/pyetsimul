"""Unit tests for the center-of-mass pupil center of a pupil that reaches beyond the image edge."""

from itertools import starmap

import numpy as np
import pytest
from matplotlib.path import Path

from pyetsimul.optics.pupil_imaging import calculate_pupil_center_from_boundary
from pyetsimul.types import Point2D

WIDTH, HEIGHT = 40, 30


def test_center_of_a_pupil_beyond_the_image_edge() -> None:
    """The center is the centroid of the pixels inside both the outline and the image."""
    # A triangle in image coordinates (origin at the image center) whose slanted edge leaves the image. The corners
    # are not on whole pixels, so no pixel center lies exactly on the outline.
    corners = [(-15.3, -10.6), (40.7, -10.6), (-15.3, 45.2)]
    outline = list(starmap(Point2D, corners))
    result = calculate_pupil_center_from_boundary(outline, Point2D(WIDTH, HEIGHT), center_method="center_of_mass")

    # The pixel centers inside the outline, found independently with matplotlib
    cols, rows = np.meshgrid(np.arange(WIDTH), np.arange(HEIGHT))
    centers = np.column_stack([cols.ravel() - WIDTH // 2, rows.ravel() - HEIGHT // 2])
    inside = centers[Path(corners).contains_points(centers)]
    assert result.x == pytest.approx(inside[:, 0].mean())
    assert result.y == pytest.approx(inside[:, 1].mean())
