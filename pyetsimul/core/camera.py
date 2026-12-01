"""Pinhole camera model for eye tracking simulation.

Implements camera projection, pan-tilt, and image capture for synthetic eye tracking experiments.
Supports both simple pinhole cameras and realistic cameras with distortion from OpenCV calibration.
"""

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import cv2
import numpy as np

from pyetsimul.log import debug, info, table

from ..camera_noise import GlintNoiseConfig, apply_glint_noise
from ..optics.glint_size import compute_glint_diameter
from ..optics.pupil_imaging import get_pupil_image
from ..optics.purkinje import find_purkinje_images
from ..optics.reflections import find_corneal_reflection
from ..types import (
    CameraImage,
    CameraMatrix,
    Point2D,
    Position3D,
    ProjectionResult,
    RotationMatrix,
    TransformationMatrix,
)
from .default_configs import CameraDefaults
from .light import Light

if TYPE_CHECKING:
    from .eye import Eye


# Rows map a world-frame offset (x = right, y = depth away from the screen, z = up) into the reference
# frame the FickRotation projection uses (x = right, y = up, z = forward).
_REFERENCE_AXES = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]])
# The Purkinje images that take_image finds besides the glint, which is P1.
_CAMERA_PURKINJE_IMAGES = (2, 3, 4)


def _fick_rotation_angles(camera_position: np.ndarray, target: np.ndarray) -> list[float]:
    """``[elevation, azimuth, torsion]`` degrees that aim a camera at ``camera_position`` toward ``target``.

    Both points are in the projection's reference frame. The rotation is the shortest arc turning the
    camera's initial facing (``-Z``) onto the target direction, decomposed into the three sequential angle
    rotations the FickRotation projection consumes. A camera already facing the target needs no turn.
    """
    initial = np.array([0.0, 0.0, -1.0])
    direction = np.asarray(target, float) - np.asarray(camera_position, float)
    direction /= np.linalg.norm(direction)
    cos_angle = float(np.clip(initial @ direction, -1.0, 1.0))
    axis = np.cross(initial, direction)
    axis_norm = np.linalg.norm(axis)
    if axis_norm < 1e-12:  # already aligned or anti-aligned: no usable turn axis
        return [0.0, 0.0, 0.0]
    axis /= axis_norm
    skew = np.array([[0.0, -axis[2], axis[1]], [axis[2], 0.0, -axis[0]], [-axis[1], axis[0], 0.0]])
    angle = np.arccos(cos_angle)
    rotation = np.eye(3) + np.sin(angle) * skew + (1.0 - np.cos(angle)) * (skew @ skew)
    pitch = np.arcsin(np.clip(-rotation[2, 0], -1.0, 1.0))
    yaw = np.arctan2(rotation[1, 0], rotation[0, 0])
    torsion = np.arctan2(rotation[2, 1], rotation[2, 2])
    return [float(np.degrees(-pitch)), float(np.degrees(-torsion)), float(np.degrees(yaw))]


@dataclass
class Camera:
    """Pinhole camera model for eye tracking.

    Key components:
    - trans: Camera to world transformation matrix
    - rest_trans: Rest pose that pan_tilt pans and tilts from; follows the position and orientation setters
    - camera_matrix: CameraMatrix with focal_length and resolution properties
    - dist_coeffs: OpenCV distortion coefficients (default: no distortion)
    - err: Random error amount (default: 0.0)
    - err_type: Error distribution type ('gaussian' or 'uniform')
    - err_seed: Seed of the random error; with a seed the error is the same in every run (default: None)
    - glint_noise_config: GlintNoiseConfig for corneal reflection detection noise (default: None)

    Usage:
    - Default pinhole: Camera()
    - Custom pinhole: c = Camera(); c.camera_matrix.focal_length = 1000
    - Realistic camera: Camera(camera_matrix=CameraMatrix(matrix, Point2D(width, height)), dist_coeffs=coeffs)
    """

    camera_matrix: CameraMatrix = field(default_factory=CameraMatrix)
    dist_coeffs: np.ndarray | None = None
    err: float = CameraDefaults.MEASUREMENT_ERROR
    err_type: str = "gaussian"
    glint_noise_config: GlintNoiseConfig | None = None
    name: str | None = None
    trans: TransformationMatrix = field(default_factory=TransformationMatrix.identity)
    err_seed: int | None = None
    rest_trans: TransformationMatrix = field(init=False)

    # Internal field to track where camera is pointing (set by point_at method)
    _pointing_at: Position3D | None = field(default=None, init=False)
    # Orientation that point_at pans and tilts from, and the orientation its last call gave. While the camera
    # still has the second, the next call starts from the first again, so an aim does not depend on the aims
    # before it. An orientation set since then is taken as the new one to start from.
    _aim_start_orientation: np.ndarray | None = field(default=None, init=False)
    _aimed_orientation: np.ndarray | None = field(default=None, init=False)

    # World->pixel matrix when the camera is switched to the FickRotation projection; None = default pinhole.
    _fick_projection: np.ndarray | None = field(default=None, init=False)

    def __post_init__(self) -> None:
        """Initialize camera with default values."""
        self.restart_noise()

        # Store rest position for pan-tilt operations
        self.rest_trans = self.trans.copy()

        if self.dist_coeffs is None:
            self.dist_coeffs = np.zeros(5)
        else:
            self.dist_coeffs = np.asarray(self.dist_coeffs, dtype=np.float64)

    def restart_noise(self, *stream: int) -> None:
        """Start the sequence of random errors again.

        With ``err_seed``, the sequence is the same every time it is started with the same stream numbers,
        and different stream numbers give independent sequences. Dataset generation starts one stream per
        measurement, so the error of a measurement does not depend on the worker process that takes it.
        Without a seed every start gives a new sequence.
        """
        self._err_rng = np.random.default_rng(None if self.err_seed is None else [self.err_seed, *stream])

    @property
    def orientation(self) -> RotationMatrix:
        """Get/set the camera's orientation (3x3 rotation matrix).

        Setting it also makes it the orientation of the rest pose, from which ``pan_tilt`` and ``point_at``
        turn the camera.
        """
        return self.trans.rotation

    @orientation.setter
    def orientation(self, value: RotationMatrix) -> None:
        """Set the camera's orientation matrix.

        Args:
            value: 3x3 rotation matrix (must be right-handed with determinant = +1)

        Raises:
            ValueError: If the matrix is not right-handed (det ≠ +1)

        """
        # RotationMatrix type already validates during construction

        self.trans[:3, :3] = value
        self.rest_trans[:3, :3] = value

    @property
    def position(self) -> Position3D:
        """Get/set the camera's position (3D vector).

        Setting it moves the rest pose with the camera, so a later ``pan_tilt`` turns the camera where it is.
        """
        return Position3D.from_array(self.trans[:3, 3])

    @position.setter
    def position(self, value: Position3D) -> None:
        self.trans[:3, 3] = np.array(value)[:3]  # Extract x,y,z from homogeneous coordinates
        self.rest_trans[:3, 3] = self.trans[:3, 3]

    @property
    def pointing_at(self) -> Position3D | None:
        """Get the position that the camera is currently pointing at.

        Returns None if point_at() has never been called.
        """
        return self._pointing_at

    def project(self, pos: Position3D | list[Position3D]) -> ProjectionResult:
        """Projects points in space onto the camera's image plane.

        Transforms 3D positions to camera coordinates and projects to image plane.
        Adds random error based on camera settings and validates image bounds.
        Uses OpenCV with the camera matrix and the distortion coefficients, or the FickRotation
        projection when the camera is in that mode.

        Args:
            pos: 3D positions to project. Can be:
                - Single Position3D object
                - list of Position3D objects

        Returns:
            ProjectionResult containing:
            - image_points: 2xn matrix of image coordinates (NaN for invalid points)
            - distances: 1xn array of distances from camera along optical axis
            - valid_mask: 1xn boolean array indicating points within image bounds

        """
        # Convert input to homogeneous coordinates matrix
        if isinstance(pos, Position3D):
            # Single position
            pos_homogeneous = np.array(pos).reshape(-1, 1)
        elif isinstance(pos, list) and all(isinstance(p, Position3D) for p in pos):
            # list of positions
            pos_homogeneous = np.column_stack([np.array(p) for p in pos])
        else:
            raise ValueError(f"Position must be Position3D or list of Position3D objects, got: {type(pos)}")

        # Pixel coordinates counted from the top-left corner, and distances along the optical axis
        if self._fick_projection is not None:
            x, dist = self._project_fick(pos_homogeneous)
        else:
            x, dist = self._project_pinhole(pos_homogeneous)

        # Convert to center-origin coordinate system: the origin is the center of the image
        resolution = self.camera_matrix.resolution
        x[0, :] -= resolution.x / 2
        x[1, :] -= resolution.y / 2

        # Add error based on error type
        rng = self._err_rng
        n_points = pos_homogeneous.shape[1]
        if self.err_type == "uniform":
            x += self.err * (2 * rng.random((2, n_points)) - 1)
        elif self.err_type == "gaussian":
            x += self.err * rng.normal(0, 1, (n_points, 2)).T
        else:
            raise ValueError(f"Unknown error type: {self.err_type}")

        # Check which points are within image bounds and in front of camera
        # Small tolerance for floating-point boundary comparisons
        boundary_tol = 1e-10
        condition = (
            (x[0, :] >= -resolution.x / 2 - boundary_tol)
            & (x[0, :] <= resolution.x / 2 + boundary_tol)
            & (x[1, :] >= -resolution.y / 2 - boundary_tol)
            & (x[1, :] <= resolution.y / 2 + boundary_tol)
            & (dist > 0)  # Points must be in front of camera
        )

        # Set out-of-bounds points to NaN
        invalid_mask = ~condition
        x[:, invalid_mask] = np.nan

        return ProjectionResult(image_points=x, distances=dist, valid_mask=condition)

    def _project_pinhole(self, pos_homogeneous: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Pixel coordinates (2xn, top-left origin) and distances along the optical axis for world points.

        Uses OpenCV with the camera matrix and the distortion coefficients.
        """
        # Transform to camera coordinates
        pos_camera = np.linalg.solve(self.trans, pos_homogeneous)

        # Calculate distances along optical axis
        dist = -pos_camera[2, :]

        points_3d = pos_camera[:3, :].T
        points_3d_opencv = points_3d.copy()
        points_3d_opencv[:, 2] = -points_3d_opencv[:, 2]  # Flip Z coordinate system
        points_3d_opencv = points_3d_opencv.reshape(-1, 1, 3).astype(np.float64)

        points_2d, _ = cv2.projectPoints(
            points_3d_opencv, np.zeros(3), np.zeros(3), self.camera_matrix.matrix, self.dist_coeffs
        )
        return points_2d.reshape(-1, 2).T, dist

    def _set_fick_projection(
        self,
        reference_origin: Position3D,
        rotation_deg: list[float],
        translation: list[float],
        intrinsic: np.ndarray,
    ) -> None:
        """Build and store the FickRotation projection from explicit angles and translation.

        The world-to-camera rotation is composed by applying, in order, a torsion rotation about the
        optical axis, an elevation rotation about the horizontal axis and an azimuth rotation about the
        vertical axis. The azimuth term carries matching (both-negative) off-diagonal signs, so it is not a
        pure rotation: it scales the image as well as turning it, magnifying points more the further they
        fall from the center. This is the projection of gkaModelEye (``projectToImagePlane.m``), which the
        mode reproduces. Everything else is an ordinary pinhole without lens distortion.

        Args:
            reference_origin: World point that is the origin of the projection's reference frame.
            rotation_deg: ``[elevation, azimuth, torsion]`` angles in degrees.
            translation: Camera position in the reference frame as ``[right, up, forward]``.
            intrinsic: 3x3 matrix of focal lengths and principal point in pixels.

        """
        origin = np.asarray(reference_origin, float)[:3]
        r1, r2, r3 = np.radians(rotation_deg)
        c1, s1 = np.cos(r1), np.sin(r1)
        c2, s2 = np.cos(r2), np.sin(r2)
        c3, s3 = np.cos(r3), np.sin(r3)
        torsion = np.array([[c3, -s3, 0.0], [s3, c3, 0.0], [0.0, 0.0, 1.0]])
        elevation = np.array([[c1, 0.0, -s1], [0.0, 1.0, 0.0], [s1, 0.0, c1]])
        azimuth = np.array([[1.0, 0.0, 0.0], [0.0, c2, -s2], [0.0, -s2, c2]])
        rotation = (torsion @ elevation @ azimuth) @ np.array([[1.0, 0, 0], [0, -1.0, 0], [0, 0, -1.0]])

        translation = np.asarray(translation, float)
        rotation_t_axes = rotation.T @ _REFERENCE_AXES
        # Fold the world->reference-frame change into the extrinsic so callers project world points directly.
        offset = -(rotation_t_axes @ origin) - rotation.T @ translation
        self._fick_projection = np.asarray(intrinsic, float) @ np.hstack([rotation_t_axes, offset.reshape(3, 1)])
        # Keep the world position consistent with the projection for the optics that read it.
        self.position = Position3D(*(origin + _REFERENCE_AXES.T @ translation))

    def _project_fick(self, pos_homogeneous: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Pixel coordinates (2xn, top-left origin) and depths of world points in the FickRotation projection.

        The depth is the third component of the projected point, which stands in for the distance along the
        optical axis.
        """
        projected = self._fick_projection @ pos_homogeneous
        depth = projected[2, :]
        return projected[:2, :] / depth, depth

    def _aim_fick(self, eye: "Eye") -> None:
        """Configure the FickRotation projection aimed at ``eye``'s rotation center.

        The rotation and the reference-frame translation are derived from this camera's own world position
        and the eye -- nothing precomputed is supplied -- and the camera's intrinsic is used as-is. The
        camera pose is aimed at the same point as a pinhole camera would be, so that its orientation, which
        the projection does not use, describes a camera that faces the eye.

        Raises:
            ValueError: If the camera has lens distortion, which the FickRotation projection does not model.

        """
        if np.any(self.dist_coeffs):
            raise ValueError(
                "The FickRotation projection does not model lens distortion; use a camera without distortion "
                "coefficients, or the ordinary point_at."
            )
        origin = np.array([eye.placement.x, eye.placement.y, eye.placement.z], dtype=float)
        camera = np.array([self.position.x, self.position.y, self.position.z], dtype=float)
        center = eye.rotation_center
        target = np.array([center.x, center.y, center.z], dtype=float)
        translation = _REFERENCE_AXES @ (camera - origin)
        rotation = _fick_rotation_angles(translation, _REFERENCE_AXES @ (target - origin))
        self._set_fick_projection(eye.placement, rotation, list(translation), self.camera_matrix.matrix)
        self.pan_tilt(center)

    def unproject(
        self, image_points: Point2D | list[Point2D], distance: float | np.ndarray
    ) -> Position3D | list[Position3D]:
        """Unprojects points on the image plane back into 3D space.

        Reconstructs 3D positions from 2D image points at specified distance.
        Uses inverse projection to map image coordinates to world coordinates.
        Uses OpenCV to undo the lens distortion given by the distortion coefficients, or the inverse of the
        FickRotation projection when the camera is in that mode.

        Args:
            image_points: 2D image points. Can be:
                - Single Point2D object
                - list of Point2D objects
            distance: Distance from camera along optical axis

        Returns:
            Position3D object(s) in world coordinates

        """
        # Convert input to numpy array format
        if isinstance(image_points, Point2D):
            # Single point
            x = np.array([[image_points.x], [image_points.y]])
            single_point = True
        elif isinstance(image_points, list) and all(isinstance(p, Point2D) for p in image_points):
            # list of points
            x = np.array([[p.x for p in image_points], [p.y for p in image_points]])
            single_point = False
        else:
            raise ValueError(f"Image points must be Point2D or list of Point2D objects, got: {type(image_points)}")

        n = x.shape[1]

        # Convert distance to numpy array if needed
        d = np.full(n, distance) if isinstance(distance, (int, float)) else np.asarray(distance)

        # Convert from center-origin to top-left-origin coordinate system
        resolution = self.camera_matrix.resolution
        x_opencv = x.copy().astype(np.float64)
        x_opencv[0, :] += resolution.x / 2
        x_opencv[1, :] += resolution.y / 2

        if self._fick_projection is not None:
            # The projection maps a world point X to depth * (u, v, 1) = M X + p; solve it for X.
            linear, shift = self._fick_projection[:, :3], self._fick_projection[:, 3]
            pixels = np.vstack([x_opencv, np.ones(n)])
            world = np.linalg.solve(linear, d * pixels - shift[:, None])
            if single_point:
                return Position3D(*world[:, 0])
            return [Position3D(*world[:, i]) for i in range(n)]

        points_2d_normalized = cv2.undistortPoints(
            x_opencv.T.reshape(-1, 1, 2).astype(np.float64), self.camera_matrix.matrix, self.dist_coeffs
        )

        points_3d = points_2d_normalized.reshape(-1, 2) * d.reshape(-1, 1)

        camera_coords = np.column_stack([
            points_3d[:, 0],
            points_3d[:, 1],
            -d,  # Camera faces -Z axis
            np.ones(len(points_3d)),
        ]).T

        # Transform to world coordinates
        world_coords = self.trans @ camera_coords

        # Convert result back to Position3D objects
        if single_point:
            return Position3D.from_array(world_coords[:, 0])
        return [Position3D.from_array(world_coords[:, i]) for i in range(n)]

    def pan_tilt(self, look_at: Position3D, world_frame: RotationMatrix | None = None) -> None:
        """Pans and tilts a camera towards a certain location.

        Orients camera to look directly at specified point in world coordinates.
        Modifies transformation matrix around camera's coordinate system origin.

        Args:
            look_at: Point to look at in world coordinates
            world_frame: Optional world coordinate frame for camera orientation

        """
        # Convert to homogeneous coordinates for transformation
        look_at_homogeneous = np.array(look_at)

        # Transform look_at point to camera's rest coordinate system
        axis_homogeneous = np.linalg.solve(self.rest_trans, look_at_homogeneous)

        # Extract and normalize the 3D direction vector
        axis = axis_homogeneous[:3] / np.linalg.norm(axis_homogeneous[:3])

        # Calculate pan and tilt angles
        # Handle special case where both axis[2] and axis[0] are zero
        alpha = 0.0 if abs(axis[2]) < 1e-10 and abs(axis[0]) < 1e-10 else np.pi / 2 - np.arctan2(-axis[2], axis[0])
        beta = np.arcsin(axis[1])

        # Construct pan matrix (rotation around Y axis)
        pan_matrix = np.array([
            [np.cos(alpha), 0, -np.sin(alpha), 0],
            [0, 1, 0, 0],
            [np.sin(alpha), 0, np.cos(alpha), 0],
            [0, 0, 0, 1],
        ])

        # Construct tilt matrix (rotation around X axis)
        tilt_matrix = np.array([
            [1, 0, 0, 0],
            [0, np.cos(beta), -np.sin(beta), 0],
            [0, np.sin(beta), np.cos(beta), 0],
            [0, 0, 0, 1],
        ])

        # Apply pan and tilt transformations
        self.trans = TransformationMatrix(self.rest_trans @ pan_matrix @ tilt_matrix)

        # If world_frame is specified, align camera with world coordinate frame
        if world_frame is not None:
            self._align_with_world_frame(world_frame)

    def _align_with_world_frame(self, world_frame: RotationMatrix) -> None:
        """Align camera orientation with world coordinate frame while preserving viewing direction."""
        # Get current camera viewing direction (where camera is pointing)
        current_rotation = self.trans[:3, :3]
        viewing_direction = -current_rotation[:, 2]  # Camera looks along -Z
        viewing_direction /= np.linalg.norm(viewing_direction)

        # Use the world's up vector as a reference to define the camera's orientation
        world_up = -world_frame[:, 2]

        # Create the camera's x-axis (perpendicular to viewing direction and world up)
        camera_x = np.cross(viewing_direction, world_up)

        # If viewing direction is parallel to world up, use world x-axis as fallback
        if np.linalg.norm(camera_x) < 1e-6:
            world_x = world_frame[:, 0]
            camera_x = np.cross(viewing_direction, world_x)

        camera_x /= np.linalg.norm(camera_x)

        # Compute camera y-axis orthogonal to x-axis and viewing direction
        camera_y = np.cross(camera_x, viewing_direction)

        # Construct orthogonal rotation matrix: [x, y, -viewing] as columns
        camera_rotation = np.column_stack((camera_x, camera_y, -viewing_direction))

        # Update camera's orientation
        self.trans[:3, :3] = camera_rotation

    def point_at(
        self, target: "Position3D | Eye", world_frame: RotationMatrix | None = None, mode: str | None = None
    ) -> None:
        """Point the camera at a target.

        By default the camera is oriented (pan-tilt) toward a 3D ``target`` point, which the ordinary
        projection then uses. With ``mode='fick'`` the camera is instead given the FickRotation projection
        aimed at an ``Eye``'s rotation center, derived from the camera's own position and intrinsic.

        The camera pans and tilts from the orientation it had before it was first aimed, or from the
        orientation set on it since, so the result does not depend on where it was aimed before. The aimed
        pose becomes the rest pose.

        Args:
            target: A ``Position3D`` to look at (default), or an ``Eye`` to aim at when ``mode='fick'``.
            world_frame: Optional world coordinate frame for the default orientation.
            mode: ``None`` for the ordinary pan-tilt orientation, ``'fick'`` for the FickRotation projection.

        Raises:
            TypeError: If ``target`` does not match ``mode``.
            ValueError: If ``mode`` is neither ``None`` nor ``'fick'``.

        """
        if mode == "fick":
            from .eye import Eye  # noqa: PLC0415  (deferred to avoid a circular import with eye.py)

            if not isinstance(target, Eye):
                raise TypeError(f"point_at(mode='fick') expects an Eye, got {type(target).__name__}")
            self._aim_fick(target)
            return
        if mode is not None:
            raise ValueError(f"unknown point_at mode {mode!r}; expected None or 'fick'")
        if not isinstance(target, Position3D):
            raise TypeError(f"point_at expects a Position3D target, got {type(target).__name__}")

        # The camera starts from the orientation of its last aim only if that was changed by hand since.
        orientation = np.asarray(self.trans[:3, :3])
        if self._aimed_orientation is None or not np.array_equal(orientation, self._aimed_orientation):
            self._aim_start_orientation = orientation.copy()
        self.trans[:3, :3] = self._aim_start_orientation

        self._pointing_at = target
        self.rest_trans = self.trans.copy()
        self.pan_tilt(target, world_frame)
        self.rest_trans = self.trans.copy()
        self._aimed_orientation = np.asarray(self.trans[:3, :3]).copy()

    def point_at_binocular(self, left_eye_pos: Position3D, right_eye_pos: Position3D) -> None:
        """Point camera at the midpoint between two eyes, rolled so the inter-eye axis is horizontal.

        Computes the correct camera roll from the inter-eye vector so that both eyes
        appear horizontally aligned in the camera image. Delegates to point_at().

        Args:
            left_eye_pos: Position of the left eye in world coordinates.
            right_eye_pos: Position of the right eye in world coordinates.

        Raises:
            ValueError: If the camera lies on the inter-eye line (roll is undefined).

        """
        midpoint = left_eye_pos + (right_eye_pos - left_eye_pos) * 0.5

        # Inter-eye vector defines the camera's horizontal axis
        inter_eye = np.array(right_eye_pos)[:3] - np.array(left_eye_pos)[:3]
        inter_eye /= np.linalg.norm(inter_eye)

        # Viewing direction: camera to midpoint
        view_dir = np.array(midpoint)[:3] - np.array(self.position)[:3]
        view_dir /= np.linalg.norm(view_dir)

        # Camera "up" is perpendicular to both inter-eye axis and viewing direction
        up = np.cross(inter_eye, view_dir)
        up_norm = np.linalg.norm(up)
        if up_norm < 1e-10:
            msg = "Camera lies on the inter-eye line — roll is undefined for point_at_binocular."
            raise ValueError(msg)
        up /= up_norm

        # Build world frame: inter-eye as x, derived forward as y, -up as z
        forward = np.cross(-up, inter_eye)
        forward /= np.linalg.norm(forward)
        world_frame = RotationMatrix(np.column_stack([inter_eye, forward, -up]))

        self.point_at(midpoint, world_frame)

    def take_image(
        self,
        eye: "Eye",
        lights: list[Light] | None = None,
        use_refraction: bool = True,
        center_method: str = "ellipse",
        purkinje_images: tuple[int, ...] = (),
    ) -> CameraImage:
        """Computes the image of an eye seen by a camera.

        Generates synthetic eye image with corneal reflections and pupil detection.
        Uses light sources to create corneal reflections (CRs) on the cornea.

        Args:
            eye: Eye object
            lights: list of light source objects (optional, if None no CRs are computed)
            use_refraction: Whether to use refraction model for pupil (default True)
            center_method: Method to use for pupil center detection (default "ellipse")
                          Options: "ellipse", "convex_hull", "center_of_mass"
            purkinje_images: Purkinje images 2, 3 or 4 to find besides the glint, which is P1. Each is found as
                ``find_purkinje_images`` finds it, so the iris, the limbus and the eyelid can hide it. Glint noise
                and glint size apply to P1 only.

        Returns:
            CameraImage object containing corneal reflections, Purkinje images, pupil boundary, and pupil center

        Raises:
            ValueError: If ``purkinje_images`` holds a number other than 2, 3 or 4, or is given without lights.

        """
        if not set(purkinje_images) <= set(_CAMERA_PURKINJE_IMAGES):
            raise ValueError(
                f"purkinje_images takes 2, 3 or 4, got {purkinje_images!r}. P1 is the glint in corneal_reflections."
            )
        if purkinje_images and lights is None:
            raise ValueError("purkinje_images needs lights.")
        # Find the corneal reflections for each light (if lights provided)
        corneal_reflections: list[Point2D | None] = []
        glint_sizes_px: list[float | None] = []
        has_any_glint_size = False
        if lights is not None:
            for light in lights:
                # Find 3D corneal reflection position
                cr_3d = find_corneal_reflection(eye, light, self)

                if cr_3d is None:
                    corneal_reflections.append(None)
                    glint_sizes_px.append(None)
                else:
                    # Project to camera image coordinates using refactored interface
                    projection_result = self.project(cr_3d)
                    if np.any(np.isnan(projection_result.image_points)):
                        debug(f"No glint found: the reflection of the light at {light.position} is outside the image")
                        corneal_reflections.append(None)
                        glint_sizes_px.append(None)
                    else:
                        # Convert to Point2D
                        cr_2d = Point2D(
                            x=float(projection_result.image_points[0, 0]),
                            y=float(projection_result.image_points[1, 0]),
                        )
                        # Add noise to glint position
                        if self.glint_noise_config is not None:
                            cr_2d_noisy = apply_glint_noise(cr_2d, self.glint_noise_config)
                        else:
                            cr_2d_noisy = cr_2d
                        corneal_reflections.append(cr_2d_noisy)

                        # Compute glint size if the light has a physical diameter
                        if light.diameter is not None:
                            glint_diameter_3d = compute_glint_diameter(
                                light.position, cr_3d, self.position, eye.cornea, eye.cornea_trans, light.diameter
                            )
                            distance_to_cr = float(projection_result.distances[0])
                            glint_size = self.camera_matrix.focal_length * glint_diameter_3d / distance_to_cr
                            glint_sizes_px.append(glint_size)
                            has_any_glint_size = True
                        else:
                            glint_sizes_px.append(None)

        pupil = get_pupil_image(eye, self, use_refraction=use_refraction, center_method=center_method)
        purkinje_reflections = {}
        if lights is not None:
            purkinje_reflections = {image: self._image_of_purkinje(eye, lights, image) for image in purkinje_images}

        return CameraImage(
            corneal_reflections=corneal_reflections,
            pupil_boundary=pupil.boundary_points,
            pupil_center=pupil.center,
            resolution=self.camera_matrix.resolution,
            glint_sizes_px=glint_sizes_px if has_any_glint_size else None,
            purkinje_reflections=purkinje_reflections,
        )

    def _image_of_purkinje(self, eye: "Eye", lights: list[Light], image: int) -> list[Point2D | None]:
        """Pixel position of Purkinje image 2, 3 or 4 of each light, or None where the camera does not see it."""
        light_positions = np.array([[light.position.x, light.position.y, light.position.z] for light in lights])
        camera_position = np.array([self.position.x, self.position.y, self.position.z])
        points, found = find_purkinje_images(eye, light_positions, camera_position, image)
        positions: list[Point2D | None] = []
        for point, seen in zip(points, found, strict=True):
            image_points = self.project(Position3D(*point)).image_points if seen else None
            if image_points is None or np.any(np.isnan(image_points)):
                positions.append(None)
            else:
                positions.append(Point2D(x=float(image_points[0, 0]), y=float(image_points[1, 0])))
        return positions

    def __str__(self) -> str:
        """Basic string representation of the camera."""
        res = self.camera_matrix.resolution
        pos = self.position
        return f"Camera(pos=({pos.x:.1f}, {pos.y:.1f}, {pos.z:.1f})mm, f={self.camera_matrix.focal_length:.0f}px, {res.x}x{res.y})"

    def pprint(self) -> None:
        """Print detailed camera parameters in a formatted table."""
        pos = self.position
        matrix = self.camera_matrix.matrix
        res = self.camera_matrix.resolution

        # Prepare distortion coefficients display, in OpenCV order
        if self.dist_coeffs is not None:
            names = ("k1", "k2", "p1", "p2", "k3")
            dist_info = ", ".join(f"{name}={value:.3f}" for name, value in zip(names, self.dist_coeffs, strict=False))
        else:
            dist_info = "None (pinhole)"

        data = [
            ["Focal length (px)", f"{self.camera_matrix.focal_length:.1f}"],
            ["Resolution", f"{res.x} x {res.y}"],
            ["Principal point (px)", f"({matrix[0, 2]:.1f}, {matrix[1, 2]:.1f})"],
            ["Position (x,y,z) mm", f"({pos.x:.1f}, {pos.y:.1f}, {pos.z:.1f})"],
            ["Distortion coefficients", dist_info],
            ["Measurement error", f"{self.err:.4f}"],
            ["Error type", self.err_type],
            ["Glint noise", "Enabled" if self.glint_noise_config else "Disabled"],
        ]

        headers = ["Parameter", "Value"]
        info("Camera Parameters:")
        table(data, headers=headers, tablefmt="grid")

    def serialize(self) -> dict:
        """Serialize to dictionary representation."""
        return {
            "position": self.position.serialize(),
            # Taken from trans, not from the orientation getter, which normalizes the columns and so
            # changes their last bits.
            "orientation": self.trans[:3, :3].tolist(),
            "resolution": self.camera_matrix.resolution.serialize(),
            "camera_matrix": self.camera_matrix.matrix.tolist(),
            "distortion_coefficients": self.dist_coeffs.tolist() if self.dist_coeffs is not None else None,
            "measurement_error": float(self.err),
            "error_type": self.err_type,
            "error_seed": self.err_seed,
            "name": self.name,
            "pointing_at": self._pointing_at.serialize() if self._pointing_at else None,
            "rest_transformation": self.rest_trans.tolist(),
            "glint_noise_config": self.glint_noise_config.serialize() if self.glint_noise_config else None,
            "fick_projection": None if self._fick_projection is None else self._fick_projection.tolist(),
            "aim_start_orientation": (
                None if self._aim_start_orientation is None else self._aim_start_orientation.tolist()
            ),
            "aimed_orientation": None if self._aimed_orientation is None else self._aimed_orientation.tolist(),
        }

    @classmethod
    def deserialize(cls, data: dict) -> "Camera":
        """Deserialize from dictionary representation."""
        # Create camera with basic parameters
        camera = cls(
            err=data["measurement_error"], err_type=data["error_type"], err_seed=data["error_seed"], name=data["name"]
        )

        # Restore position and orientation
        camera.position = Position3D.deserialize(data["position"])
        camera.orientation = RotationMatrix(np.array(data["orientation"]))

        # Restore camera matrix
        camera.camera_matrix = CameraMatrix(np.array(data["camera_matrix"]), Point2D.deserialize(data["resolution"]))

        # Restore distortion coefficients
        camera.dist_coeffs = np.array(data["distortion_coefficients"])

        # Restore rest transformation
        camera.rest_trans = TransformationMatrix(np.array(data["rest_transformation"]))

        # Restore pointing direction
        if data["pointing_at"]:
            camera._pointing_at = Position3D.deserialize(data["pointing_at"])

        # Restore glint noise config
        if data["glint_noise_config"]:
            camera.glint_noise_config = GlintNoiseConfig.deserialize(data["glint_noise_config"])

        if data["fick_projection"] is not None:
            camera._fick_projection = np.array(data["fick_projection"], dtype=float)
        if data["aim_start_orientation"] is not None:
            camera._aim_start_orientation = np.array(data["aim_start_orientation"], dtype=float)
        if data["aimed_orientation"] is not None:
            camera._aimed_orientation = np.array(data["aimed_orientation"], dtype=float)

        return camera
