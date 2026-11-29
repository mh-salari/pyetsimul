"""The pupil of an eye in the image of a camera, with its outline, its center and its size."""

import warnings
from typing import TYPE_CHECKING

import numpy as np
from scipy import ndimage
from scipy.optimize import least_squares
from scipy.spatial import ConvexHull
from skimage.draw import polygon

from ..types.geometry import Direction3D, Point2D, Position3D, Ray
from ..types.imaging import PupilData

if TYPE_CHECKING:
    from ..core.camera import Camera
    from ..core.eye import Eye

N_AIR = 1.0  # refractive index of the air in front of the eye
MIN_ELLIPSE_POINTS = 5  # fewest points that determine an ellipse
_MIN_AXIAL_DIRECTION = 1e-9  # a ray whose direction along the eye axis is smaller than this runs along the pupil plane
PUPIL_CENTER_METHODS = ("ellipse", "convex_hull", "center_of_mass")

# Back-projection of an image point to the pupil plane.
_BACK_PROJECTION_SOLVER_TOL = 1e-14  # stopping tolerance of the solve on the offset, the cost and the gradient
_BACK_PROJECTION_TOL_PX = 1e-9  # largest accepted distance between the image point and the projected solution
_UNPROJECTABLE_RESIDUAL_PX = 1e6  # residual of a pupil-plane point that does not refract to the camera


def find_refracted_positions(eye: "Eye", viewpoint: Position3D, points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Find where ``(N, 3)`` points inside an eye appear on its cornea when they are seen from a viewpoint.

    The points and the viewpoint are in world coordinates. Returns the points on the cornea in world coordinates,
    and an array that is True for the points that are seen through the visible cornea.
    """
    refracted, valid = eye.cornea.find_refraction_batch(
        viewpoint, points, N_AIR, eye.cornea.refractive_index, eye.trans, eye.model.n_aqueous_humor
    )
    return refracted, valid & eye.point_on_visible_cornea_batch(refracted)


def get_pupil_image(
    eye: "Eye", camera: "Camera", use_refraction: bool = True, center_method: str = "ellipse"
) -> PupilData:
    """Find the pupil of an eye in the image of a camera, as its outline and its center.

    The points of the pupil outline are refracted at the cornea and projected into the image. A point is kept
    when the camera sees it through the visible cornea and it falls inside the image. The center is found from
    the kept points.

    Args:
        eye: The eye.
        camera: The camera that images the eye.
        use_refraction: Whether the cornea refracts the outline. Without it, the outline is projected directly.
        center_method: How the center is found from the outline: "ellipse", "convex_hull" or "center_of_mass".

    Returns:
        PupilData with the outline as a list of Point2D and with the center. Both are None when no point of the
        outline is in the image.

    Raises:
        ValueError: If ``center_method`` is not one of the three methods.

    """
    if center_method not in PUPIL_CENTER_METHODS:
        raise ValueError(f"Unknown center_method '{center_method}'. Use one of {PUPIL_CENTER_METHODS}")

    pupil_world = eye.get_pupil().boundary_points  # 4 x N homogeneous world points
    if use_refraction:
        on_cornea, seen = find_refracted_positions(eye, camera.position, pupil_world[:3, :].T)
        observed = [Position3D(*on_cornea[i]) for i in np.nonzero(seen)[0]]
        if not observed:
            warnings.warn(
                "No refracted pupil points could be computed. Check camera-eye setup.", UserWarning, stacklevel=2
            )
            return PupilData.empty()
    else:
        observed = [Position3D.from_array(pupil_world[:, i]) for i in range(pupil_world.shape[1])]

    projection = camera.project(observed)
    in_image = projection.valid_mask & ~np.isnan(projection.image_points).any(axis=0)
    boundary = [
        Point2D(x=float(projection.image_points[0, i]), y=float(projection.image_points[1, i]))
        for i in np.nonzero(in_image)[0]
    ]
    if not boundary:
        refraction = "with" if use_refraction else "without"
        warnings.warn(
            f"No valid pupil points found in camera image ({refraction} refraction). Check camera-eye setup.",
            UserWarning,
            stacklevel=2,
        )
        return PupilData.empty()

    center = calculate_pupil_center_from_boundary(boundary, camera.camera_matrix.resolution, center_method)
    return PupilData(boundary_points=boundary, center=center)


def calculate_pupil_center_from_boundary(
    boundary_points: list[Point2D], camera_resolution: Point2D, center_method: str = "ellipse"
) -> Point2D | None:
    """Calculate pupil center from boundary points using specified method.

    Args:
        boundary_points: List of Point2D boundary points in image coordinates
        camera_resolution: Camera resolution as Point2D
        center_method: Method to use for center detection ("ellipse", "convex_hull" or "center_of_mass")

    Returns:
        Point2D with pupil center coordinates, or None if calculation fails

    Raises:
        ValueError: If center_method is not recognized

    """
    if boundary_points is None or len(boundary_points) < 3:
        return None

    # Convert to numpy array format for existing helper functions
    boundary_array = np.array([[p.x for p in boundary_points], [p.y for p in boundary_points]])

    if center_method == "ellipse":
        return _fit_ellipse_center(boundary_array)
    if center_method == "convex_hull":
        return _fit_convex_hull_center(boundary_array)
    if center_method == "center_of_mass":
        return _calculate_center_of_mass(boundary_array, camera_resolution)
    raise ValueError(f"Unknown center_method '{center_method}'. Use 'ellipse', 'convex_hull', or 'center_of_mass'")


def calculate_pupil_diameter_from_boundary(boundary_points: list[Point2D]) -> float | None:
    """Mean-axis diameter (px) of the ellipse fitted to the boundary: (major + minor) / 2.

    Matches the ``(axis1 + axis2) / 2`` diameter a contour detector reports, so a simulated boundary and a
    detected one are sized the same way. Returns None for fewer than five points; falls back to the boundary
    bounding-box extent only when the ellipse fit is degenerate.
    """
    if boundary_points is None or len(boundary_points) < MIN_ELLIPSE_POINTS:
        return None
    points = np.array([[p.x, p.y] for p in boundary_points])
    fitted = fit_ellipse(points)
    if fitted is not None:
        return (fitted[2] + fitted[3]) / 2.0
    warnings.warn(
        f"Ellipse fit failed for {len(points)} boundary points; reporting the mean bounding-box "
        f"extent instead, which is not the same quantity.",
        RuntimeWarning,
        stacklevel=2,
    )
    extent = (points[:, 0].max() - points[:, 0].min()) + (points[:, 1].max() - points[:, 1].min())
    return float(extent / 2.0)


def project_point_to_image(
    eye: "Eye", camera: "Camera", point: Position3D, use_refraction: bool = True
) -> Point2D | None:
    """Projects a single intraocular point to camera image coordinates.

    Forward of what a camera observes for one point inside the eye: the point is imaged through corneal
    refraction (the apparent, entrance-side position) and then projected to the image plane. With
    use_refraction disabled the point is projected directly, ignoring the cornea.

    Args:
        eye: Eye object providing the corneal refraction.
        camera: "Camera" object to project into.
        point: Intraocular point in world coordinates.
        use_refraction: Whether to apply corneal refraction (default True).

    Returns:
        Point2D image coordinates, or None if the point does not refract to the camera or projects to NaN.

    """
    observed = point
    if use_refraction:
        on_cornea, seen = find_refracted_positions(
            eye, camera.position, np.array([[point.x, point.y, point.z]], dtype=float)
        )
        if not seen[0]:
            return None
        observed = Position3D(*on_cornea[0])
    image_points = camera.project([observed]).image_points
    if np.any(np.isnan(image_points[:, 0])):
        return None
    return Point2D(x=float(image_points[0, 0]), y=float(image_points[1, 0]))


def _backproject_image_point(eye: "Eye", camera: "Camera", image_point: Point2D) -> tuple[float, float] | None:
    """Eye-local (x, y) on the pupil plane that a camera image point maps to, through the cornea.

    The image point is unprojected to a ray from the camera, the ray is refracted inward through the cornea, and
    it is intersected with the pupil plane. The ray is carried in eye-local coordinates. Returns None if the ray
    does not pass through the cornea to the pupil plane.
    """
    inv_transform = np.linalg.inv(eye.trans)
    far_world = camera.unproject(image_point, 1.0)  # any positive distance; only the ray direction matters
    camera_local = Position3D.from_array(
        inv_transform @ np.array([camera.position.x, camera.position.y, camera.position.z, 1.0])
    )
    far_local = inv_transform @ np.array([far_world.x, far_world.y, far_world.z, 1.0])
    direction = Direction3D(
        far_local[0] - camera_local.x, far_local[1] - camera_local.y, far_local[2] - camera_local.z
    ).normalize()
    ray = Ray(origin=camera_local.to_point3d(), direction=direction)

    refracted = eye.cornea.refract_ray_inward(ray, N_AIR, eye.cornea.refractive_index, eye.model.n_aqueous_humor)
    if refracted is None:
        return None

    pupil_z = eye.pupil.pos_pupil.z
    if abs(refracted.direction.z) < _MIN_AXIAL_DIRECTION:
        return None
    t = (pupil_z - refracted.origin.z) / refracted.direction.z
    point = refracted.point_at(t)
    return point.x, point.y


def backproject_contour(eye: "Eye", camera: "Camera", boundary: list[Point2D]) -> np.ndarray:
    """Take the outline of a pupil in a camera image back through the cornea to the pupil plane of the eye.

    Each image point is followed as a ray from the camera, through the cornea, to the pupil plane, with the eye
    in the orientation it has now.

    Args:
        eye: The eye that was imaged.
        camera: The camera that produced the outline.
        boundary: The points of the outline in the camera image.

    Returns:
        (N, 2) array of the points in the pupil plane, as eye-local x and y in mm.

    Raises:
        ValueError: If the ray of an image point does not reach the pupil plane through the cornea.

    """
    local = [_backproject_image_point(eye, camera, point) for point in boundary]
    if any(point is None for point in local):
        raise ValueError("Pupil contour back-projection failed for one or more boundary points.")
    return np.array(local, dtype=float)


def reverse_project_to_pupil_plane(eye: "Eye", camera: "Camera", image_points: list[Point2D]) -> np.ndarray:
    """Recovers eye-frame points in the pupil plane that image to the given camera points.

    Inverse of project_point_to_image for points constrained to the pupil plane at the eye's current
    orientation. For each image point it solves for the in-plane offset from the pupil center whose refracted
    projection is the image point (least squares on the two image coordinates), then expresses the result in
    eye-frame coordinates. The solve is confined to the pupil plane because a single camera cannot resolve the
    depth of an unconstrained point; recovering the axial component requires combining two cameras (see
    image_jacobian).

    Args:
        eye: Eye object providing the corneal refraction and current orientation.
        camera: "Camera" object the points were imaged in.
        image_points: Camera-image points to invert.

    Returns:
        Nx3 array of eye-frame coordinates, one row per input point.

    Raises:
        ValueError: If no point of the pupil plane projects to one of the image points.

    """
    transform = np.asarray(eye.trans)
    x_axis, y_axis = transform[:3, 0], transform[:3, 1]
    pupil_center = np.asarray(eye.get_pupil().boundary_points)[:3].mean(axis=1)

    def residual(offset: np.ndarray, target: np.ndarray) -> np.ndarray:
        world = pupil_center + offset[0] * x_axis + offset[1] * y_axis
        projected = project_point_to_image(eye, camera, Position3D(float(world[0]), float(world[1]), float(world[2])))
        if projected is None:
            return np.full(2, _UNPROJECTABLE_RESIDUAL_PX)
        return np.array([projected.x - target[0], projected.y - target[1]])

    eye_frame_points = []
    for image_point in image_points:
        target = np.array([image_point.x, image_point.y])
        solution = least_squares(
            residual,
            [0.0, 0.0],
            args=(target,),
            xtol=_BACK_PROJECTION_SOLVER_TOL,
            ftol=_BACK_PROJECTION_SOLVER_TOL,
            gtol=_BACK_PROJECTION_SOLVER_TOL,
        )
        miss = float(np.hypot(*solution.fun))
        if miss > _BACK_PROJECTION_TOL_PX:
            raise ValueError(
                f"No point of the pupil plane projects to image point ({image_point.x}, {image_point.y}): "
                f"the nearest point found projects {miss:.3g} px from it."
            )
        world = pupil_center + solution.x[0] * x_axis + solution.x[1] * y_axis
        eye_frame_points.append((np.linalg.inv(transform) @ np.array([world[0], world[1], world[2], 1.0]))[:3])
    return np.array(eye_frame_points)


def image_jacobian(
    eye: "Eye", camera: "Camera", eye_frame_point: np.ndarray, epsilon: float = 0.05
) -> np.ndarray | None:
    """Central-difference Jacobian d(image px)/d(eye-frame mm) of the refracted projection at a point.

    Evaluated at the eye's current orientation by displacing the point along each eye-frame axis and
    re-projecting. The third (axial) column is the depth sensitivity a single camera cannot resolve but
    that two cameras can jointly invert when their Jacobians are stacked.

    Args:
        eye: Eye object providing the corneal refraction and current orientation.
        camera: "Camera" object to project into.
        eye_frame_point: Point in eye-frame coordinates at which to evaluate the Jacobian.
        epsilon: Central-difference step in millimeters (default 0.05).

    Returns:
        2x3 Jacobian array, or None if any perturbed point fails to project.

    """
    transform = np.asarray(eye.trans)
    columns = []
    for axis in range(3):
        step = np.zeros(3)
        step[axis] = epsilon
        plus_world = (transform @ np.append(eye_frame_point + step, 1.0))[:3]
        minus_world = (transform @ np.append(eye_frame_point - step, 1.0))[:3]
        plus = project_point_to_image(
            eye, camera, Position3D(float(plus_world[0]), float(plus_world[1]), float(plus_world[2]))
        )
        minus = project_point_to_image(
            eye, camera, Position3D(float(minus_world[0]), float(minus_world[1]), float(minus_world[2]))
        )
        if plus is None or minus is None:
            return None
        columns.append((np.array([plus.x, plus.y]) - np.array([minus.x, minus.y])) / (2 * epsilon))
    return np.array(columns).T


def fit_ellipse(points: np.ndarray) -> tuple[float, float, float, float, float] | None:
    """(center x, center y, major axis, minor axis, angle in degrees) of the least-squares ellipse.

    Direct conic fit under the constraint that keeps the solution an ellipse, so any point set that
    determines one is fitted without iteration. The coordinates are centered and scaled first, because
    the conic design matrix on raw pixel values is ill-conditioned.

    Returns None only when the points determine no ellipse: fewer than five of them, or a singular
    system, which near-collinear points produce.
    """
    points = np.asarray(points, dtype=float)
    if points.shape[0] < MIN_ELLIPSE_POINTS:
        return None
    origin = points.mean(axis=0)
    centered = points - origin
    scale = float(np.sqrt((centered**2).sum(axis=1)).max())
    if not np.isfinite(scale) or scale <= 0:
        return None
    x, y = (centered / scale).T

    quadratic = np.column_stack([x * x, x * y, y * y])
    linear = np.column_stack([x, y, np.ones_like(x)])
    try:
        linear_terms = -np.linalg.solve(linear.T @ linear, (quadratic.T @ linear).T)
    except np.linalg.LinAlgError:
        return None
    reduced = quadratic.T @ quadratic + (quadratic.T @ linear) @ linear_terms
    # The ellipse constraint 4ac - b^2 = 1, inverted and applied to the reduced scatter matrix.
    constrained = np.array([reduced[2] / 2.0, -reduced[1], reduced[0] / 2.0])

    _eigenvalues, eigenvectors = np.linalg.eig(constrained)
    elliptical = np.where(4.0 * eigenvectors[0] * eigenvectors[2] - eigenvectors[1] ** 2 > 0)[0]
    if elliptical.size == 0:
        return None
    quadratic_terms = np.real(eigenvectors[:, elliptical[0]])
    a, b, c = quadratic_terms
    d, e, f = linear_terms @ quadratic_terms

    discriminant = b * b - 4.0 * a * c
    if not np.isfinite(discriminant) or discriminant == 0:
        return None
    center_x = (2.0 * c * d - b * e) / discriminant
    center_y = (2.0 * a * e - b * d) / discriminant

    # In the eigenbasis of the quadratic form the conic is curvature[i] * u[i]^2 = -constant, so each
    # eigenvector carries a semi-axis of sqrt(-constant / curvature[i]) and the major axis is simply the
    # longer of the two. Reading both from one decomposition keeps the axes and the angle consistent
    # whichever overall sign the conic solution came back with.
    constant = a * center_x**2 + b * center_x * center_y + c * center_y**2 + d * center_x + e * center_y + f
    curvature, directions = np.linalg.eigh(np.array([[a, b / 2.0], [b / 2.0, c]]))
    squared = -constant / curvature
    if np.any(squared <= 0) or not np.all(np.isfinite(squared)):
        return None
    semi_axes = np.sqrt(squared)
    major = int(np.argmax(semi_axes))
    if not (np.isfinite(center_x) and np.isfinite(center_y)):
        return None
    return (
        float(origin[0] + scale * center_x),
        float(origin[1] + scale * center_y),
        float(2.0 * scale * semi_axes[major]),
        float(2.0 * scale * semi_axes[1 - major]),
        float(np.degrees(np.arctan2(directions[1, major], directions[0, major])) % 180.0),
    )


def _safe_ellipse_center(points: np.ndarray) -> tuple[float, float] | None:
    """Center (x, y) of the least-squares ellipse, or None when the points determine none."""
    fitted = fit_ellipse(points)
    return None if fitted is None else (fitted[0], fitted[1])


def _fit_ellipse_center(pupil_boundary: np.ndarray) -> Point2D | None:
    """Fit ellipse to pupil boundary points and return center.

    Uses least-squares ellipse fitting for robust center estimation, falling back to the boundary
    centroid when the fit is degenerate.

    Args:
        pupil_boundary: 2xN numpy array representing pupil boundary points

    Returns:
        Point2D with center coordinates, or None if there are too few points

    """
    if pupil_boundary.shape[1] < MIN_ELLIPSE_POINTS:
        return None
    center = _safe_ellipse_center(pupil_boundary.T)
    if center is not None:
        return Point2D(x=center[0], y=center[1])
    warnings.warn(
        f"Ellipse fit failed for {pupil_boundary.shape[1]} boundary points; reporting the boundary "
        f"centroid instead, which depends on how the boundary is sampled.",
        RuntimeWarning,
        stacklevel=2,
    )
    return Point2D(x=float(np.mean(pupil_boundary[0, :])), y=float(np.mean(pupil_boundary[1, :])))


def _fit_convex_hull_center(pupil_boundary: np.ndarray) -> Point2D | None:
    """Fit an ellipse to the convex hull of the boundary points and return its center.

    The hull fills concavities before the ellipse is fit, so a notch in the boundary (such as one a
    corneal reflection cuts into a detected pupil contour) does not pull the center toward it. For a
    smooth, already convex boundary the result matches the plain ellipse-center method.

    Args:
        pupil_boundary: 2xN numpy array representing pupil boundary points.

    Returns:
        Point2D with center coordinates, or None if fitting fails.

    """
    if pupil_boundary.shape[1] < MIN_ELLIPSE_POINTS:
        return None
    points = pupil_boundary.T
    hull_points = points[ConvexHull(points).vertices]
    if len(hull_points) < MIN_ELLIPSE_POINTS:
        return None
    center = _safe_ellipse_center(hull_points)
    if center is not None:
        return Point2D(x=center[0], y=center[1])
    warnings.warn(
        f"Ellipse fit failed for a convex hull of {len(hull_points)} vertices; reporting the mean of "
        f"those vertices instead, which depends on how densely the hull is sampled.",
        RuntimeWarning,
        stacklevel=2,
    )
    return Point2D(x=float(np.mean(hull_points[:, 0])), y=float(np.mean(hull_points[:, 1])))


def _calculate_center_of_mass(pupil_boundary: np.ndarray, camera_resolution: Point2D) -> Point2D | None:
    """Calculate center of mass from pupil boundary points using binary mask.

    Fills the boundary polygon into a mask of the image and returns the centroid of its pixels, so a pupil that
    reaches beyond the image edge gives the centroid of its part inside the image.

    Args:
        pupil_boundary: 2xN numpy array representing pupil boundary points
        camera_resolution: Point2D with camera width (x) and height (y)

    Returns:
        Point2D with center of mass coordinates, or None if calculation fails

    """
    if pupil_boundary.shape[1] < 3:
        return None

    # Convert camera coordinates to image array coordinates
    width, height = int(camera_resolution.x), int(camera_resolution.y)
    pupil_array_x = pupil_boundary[0, :] + width // 2
    pupil_array_y = pupil_boundary[1, :] + height // 2

    # Fill the polygon; shape= leaves out the pixels outside the image. The corner points are not clipped to the
    # image first, as that would change the slope of the edges that cross the image border.
    mask = np.zeros((height, width), dtype=bool)
    rr, cc = polygon(pupil_array_y, pupil_array_x, shape=(height, width))
    mask[rr, cc] = True

    if not np.any(mask):
        return None

    # Calculate center of mass
    y_center, x_center = ndimage.center_of_mass(mask.astype(float))

    # Convert back to camera coordinates
    x_camera = x_center - width // 2
    y_camera = y_center - height // 2

    return Point2D(x=float(x_camera), y=float(y_camera))
