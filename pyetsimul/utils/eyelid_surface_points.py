"""Eyelid surface point generation utilities.

Provides functions for generating eyelid surface points and opening boundaries
for visualization and analysis.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from ..types import Position3D

if TYPE_CHECKING:
    from ..core import Eyelid


def generate_eyelid_points_local(
    eyelid: Eyelid, n_points: int = 500, rng: np.random.Generator | None = None
) -> np.ndarray:
    """Generate points on the eyelid itself, as an (M, 3) array in eyelid coordinates.

    The points are drawn at random on the sphere of the eyelid. A point in the opening is left out, so M is at
    most ``n_points``.

    Args:
        eyelid: The eyelid to take the points from.
        n_points: Number of points drawn on the sphere.
        rng: Random number generator. Without one, a new generator is used.

    Returns:
        Array of shape (M, 3) with the points that lie on the eyelid.

    """
    if rng is None:
        rng = np.random.default_rng()

    sphere_radius = float(eyelid.sphere_radius)
    phi_vals = rng.uniform(0.0, np.pi, n_points)
    theta_vals = rng.uniform(0.0, 2.0 * np.pi, n_points)

    eyelid_points = []
    for phi, theta in zip(phi_vals, theta_vals, strict=True):
        x = eyelid.center.x + sphere_radius * np.sin(phi) * np.cos(theta)
        y = eyelid.center.y + sphere_radius * np.cos(phi)
        z = eyelid.center.z - sphere_radius * np.sin(phi) * np.sin(theta)
        if eyelid.point_within_eyelid(Position3D(x, y, z)):
            eyelid_points.append([x, y, z])

    return np.array(eyelid_points, dtype=float)


def generate_eyelid_opening_edge_local(eyelid: Eyelid, n_edge_points: int = 100) -> np.ndarray:
    """Generate opening boundary points on the sphere as (M, 3) array.

    Projects a tilted ellipse onto the spherical surface (front hemisphere).

    Args:
        eyelid: Eyelid object with sphere and ellipse parameters
        n_edge_points: Number of edge points to generate

    Returns:
        Array of shape (n_edge_points, 3) containing opening boundary points

    """
    center_coordinates_array = np.array([eyelid.center.x, eyelid.center.y, eyelid.center.z], dtype=float)
    sphere_radius = float(eyelid.sphere_radius)
    width, height = eyelid.ellipse_axes()
    y_center = eyelid.ellipse_center_offset()
    # No rotation angle - ellipse aligned with coordinate axes
    cos_a = 1.0
    sin_a = 0.0

    opening_edge_points = []

    # Where the ellipse is wider than the sphere, its edge is drawn along the outline of the sphere.
    r_xy = sphere_radius

    for i in range(n_edge_points):
        t = (i / n_edge_points) * 2.0 * np.pi
        x_ellipse = (width / 2.0) * np.cos(t)
        y_ellipse = (height / 2.0) * np.sin(t)

        x_rot = x_ellipse * cos_a - y_ellipse * sin_a
        y_rot = x_ellipse * sin_a + y_ellipse * cos_a
        y_rot += y_center  # shift ellipse center to keep lower edge stationary

        # Keep the edge on the sphere
        r = np.hypot(x_rot, y_rot)
        if r > r_xy and r > 0:
            scale_xy = r_xy / r
            x_rot *= scale_xy
            y_rot *= scale_xy

        r_sq = x_rot * x_rot + y_rot * y_rot
        # Project to front hemisphere of the sphere
        z_sphere = center_coordinates_array[2] - np.sqrt(max(sphere_radius * sphere_radius - r_sq, 0.0))
        opening_edge_points.append([
            center_coordinates_array[0] + x_rot,
            center_coordinates_array[1] + y_rot,
            z_sphere,
        ])

    return np.array(opening_edge_points, dtype=float)


def transform_eyelid_points_to_world(points_local: np.ndarray, transformation_matrix: np.ndarray) -> np.ndarray:
    """Transform eyelid points from local to world coordinates.

    Args:
        points_local: Array of shape (N, 3) with local coordinates
        transformation_matrix: 4x4 transformation matrix (local→world)

    Returns:
        Array of shape (N, 3) with world coordinates

    """
    if len(points_local) == 0:
        return points_local

    # Add homogeneous coordinate
    points_h = np.column_stack([points_local, np.ones(len(points_local))])

    # Transform to world coordinates
    world_h = (transformation_matrix @ points_h.T).T

    # Return 3D coordinates
    return world_h[:, :3]
