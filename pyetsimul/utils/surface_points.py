"""Surface point generation utilities"""

import numpy as np

from ..optics.surfaces import Surface


def generate(surface: Surface, n_points: int = 40) -> np.ndarray:
    """Generate points spread over a surface.

    The points lie in a grid of directions from the centre of the surface, on both sides of it.

    Args:
        surface: The surface to take the points from.
        n_points: Number of sampling points per dimension

    Returns:
        points: (N, 3) array of surface points

    """
    sample_range = np.linspace(-0.8, 0.8, n_points)
    x_norm, y_norm, z_norm = np.meshgrid(sample_range, sample_range, np.array([-0.5, 0.5]), indexing="ij")
    directions = np.column_stack([x_norm.ravel(), y_norm.ravel(), z_norm.ravel()])
    points, found = surface.point_along(directions)
    return np.unique(points[found], axis=0)
