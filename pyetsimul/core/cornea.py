"""Cornea model definitions for eye tracking simulation.

Defines abstract and concrete cornea models (spherical, conic, toric) for anatomical and optical simulation.
"""

from abc import ABC, abstractmethod
from dataclasses import InitVar, dataclass, field, fields, replace

import numpy as np

from pyetsimul.log import info, table, warning

from ..geometry import intersections
from ..optics import reflections, refraction_batch, refractions
from ..optics.surfaces import ConicSurface, SphereSurface, Surface
from ..types import Direction3D, IntersectionResult, Point3D, Position3D, Ray, TransformationMatrix
from .default_configs import CorneaDefaults

# ---------------------------------------------------------------------------
# Width and depth of the anterior surface (a sphere is the conic with k = 0)
# ---------------------------------------------------------------------------


def _limbus_depth(radius: float, conic_k: float, limbus_diameter: float) -> float:
    """Depth behind the apex, in mm, at which an anterior surface with this apex radius and k is that wide.

    Raises:
        ValueError: If the diameter is not above 0, or the surface is never that wide.

    """
    half_width = limbus_diameter / 2.0
    if not half_width > 0:
        raise ValueError(f"limbus_diameter must be above 0 mm, got {limbus_diameter}.")
    one_plus_k = 1.0 + conic_k
    root = 1.0 - one_plus_k * half_width**2 / radius**2
    if not root > 0:
        raise ValueError(
            f"limbus_diameter must be below the widest diameter of the anterior corneal surface, "
            f"{2.0 * radius / np.sqrt(one_plus_k):.3f} mm, got {limbus_diameter} mm."
        )
    # Sag of a conic surface at a distance half_width from its axis.
    return half_width**2 / (radius * (1.0 + float(np.sqrt(root))))


def _anterior_diameter_at_depth(radius: float, conic_k: float, depth: float) -> float:
    """Diameter, in mm, of an anterior surface with this apex radius and k at ``depth`` mm behind its apex.

    Raises:
        ValueError: If the depth is not between the apex and the widest point of the surface.

    """
    one_plus_k = 1.0 + conic_k
    if not depth > 0:
        raise ValueError(f"depth must be above 0 mm, got {depth}.")
    if one_plus_k > 0 and not depth < radius / one_plus_k:
        raise ValueError(
            f"depth must be in front of the widest point of the anterior corneal surface, "
            f"{radius / one_plus_k:.3f} mm behind the apex, got {depth} mm."
        )
    return 2.0 * float(np.sqrt(2.0 * radius * depth - one_plus_k * depth**2))


def _limbus_ring_radius(
    radius: float, conic_k: float, depth: float, normal: np.ndarray, phi: np.ndarray
) -> np.ndarray:
    """Distance from the axis, in mm, at which a plane meets an anterior surface in each meridian ``phi``.

    The surface is the conic with this apex radius and k, with its axis along +z into the eye from the apex. The
    plane passes through the point ``depth`` mm behind the apex on the axis, with inward unit normal ``normal``;
    ``phi`` is in radians from +x toward +y.

    Raises:
        ValueError: If the plane does not meet the surface in front of its widest point in every meridian.

    """
    tilt_deg = float(np.degrees(np.arccos(np.clip(normal[2], -1.0, 1.0))))
    does_not_cut = ValueError(
        f"A limbus plane turned {tilt_deg:.1f} degrees from the cornea's axis does not cut the anterior corneal "
        "surface all the way round in front of its widest point."
    )
    if not (normal[2] > 0 and depth > 0):
        raise does_not_cut
    one_plus_k = 1.0 + conic_k
    # Depth the plane gains per mm away from the axis in each meridian
    slope = -(normal[0] * np.cos(phi) + normal[1] * np.sin(phi)) / normal[2]
    # The plane's depth, depth + slope * rho, in the conic rho^2 + (1 + k) z^2 - 2 R z = 0 gives
    # a * rho^2 + b * rho + c = 0. c < 0 because the point on the axis is inside the surface, so for a > 0 one root
    # is positive. a <= 0 only for a hyperboloid whose asymptote is less steep than the plane: they never meet.
    a = 1.0 + one_plus_k * slope**2
    b = 2.0 * slope * (one_plus_k * depth - radius)
    c = one_plus_k * depth**2 - 2.0 * radius * depth
    if not np.all(a > 0):
        raise does_not_cut
    rho = (-b + np.sqrt(b**2 - 4.0 * a * c)) / (2.0 * a)
    if one_plus_k > 0 and not np.all(depth + slope * rho < radius / one_plus_k):
        raise does_not_cut
    return rho


@dataclass
class Cornea(ABC):
    """Abstract base class for different corneal models.

    Defines common interface for corneal models to ensure interchangeability.
    Provides unified interface for intersection, reflection, and refraction calculations.
    """

    center_init: InitVar[Position3D | None] = None
    _center: Position3D | None = field(default=None, init=False)

    _cornea_center_to_rotation_center_default: float = CorneaDefaults.CENTER_TO_ROTATION

    # When True, find_refraction models refraction at both corneal surfaces (posterior aqueous->cornea and
    # anterior cornea->air) instead of the anterior surface alone. The real cornea has both, so this is on;
    # set it False for a single-surface cornea.
    use_posterior_surface: bool = True

    # When True, a thin tear film is modelled as a third refracting surface in front of the anterior cornea
    # (air -> tears -> cornea): the anterior shape shifted forward by ``tear_film_thickness`` mm, with
    # ``tear_refractive_index`` between air and the cornea. Requires use_posterior_surface. It lowers the
    # anterior surface's outside index from the cornea to the tears, reducing the corneal magnification of
    # the pupil.
    use_tear_film: bool = False
    tear_film_thickness: float = CorneaDefaults.TEAR_FILM_THICKNESS
    tear_refractive_index: float = CorneaDefaults.TEAR_REFRACTIVE_INDEX

    # Which corneal point is held at a fixed eye-local depth: the apex or the curvature centre.
    # "apex" fixes the apex at the eye-local origin (z=0), so the eye-local origin IS the corneal apex,
    # and the apex depth is independent of the corneal radius and shape. "center" fixes the curvature
    # centre at a radius-scaled depth (via CENTER_TO_ROTATION) and derives the apex, so the apex moves
    # with the radius.
    placement_convention: str = "apex"

    # Rotation of the corneal surfaces about the centre of curvature of the anterior surface, from the cornea's own
    # frame to eye-local coordinates, or None for a cornea on the eye axis. The eye sets it from its model's corneal
    # tilt. Both surfaces turn as a rigid body, so the rotation reorients the refraction of the pupil and the
    # reflection of the glint. The centre of curvature stays on the eye axis, and the limbus does not move.
    _rotation_matrix: np.ndarray | None = field(default=None, init=False, repr=False)

    def __post_init__(self, center_init: Position3D | None) -> None:
        """Initialize cornea center if provided."""
        if center_init is not None:
            self._center = center_init

    @property
    def center(self) -> Position3D:
        """The center of curvature of the anterior surface, in the cornea's own frame.

        ``trans`` takes it to eye-local coordinates, and ``Eye.cornea_trans`` to world coordinates.
        """
        if self._center is None:
            raise ValueError("Center has not been initialized. Did you call setup_eye_geometry() already?")
        return self._center

    @center.setter
    def center(self, value: Position3D) -> None:
        self._center = value

    def serialize(self) -> dict:
        """Serialize to dictionary representation: the cornea type, every field, and the centre if it is set."""
        data = {"cornea_type": self.cornea_type}
        data.update({
            cornea_field.name: getattr(self, cornea_field.name) for cornea_field in fields(self) if cornea_field.init
        })
        data["center"] = None if self._center is None else self._center.serialize()
        return data

    @staticmethod
    def deserialize(data: dict) -> "Cornea":
        """Deserialize a cornea of the class that ``cornea_type`` names from dictionary representation."""
        cornea_class = _CORNEA_CLASSES[data["cornea_type"]]
        cornea = cornea_class(**{
            cornea_field.name: data[cornea_field.name] for cornea_field in fields(cornea_class) if cornea_field.init
        })
        if data["center"] is not None:
            cornea.center = Position3D.deserialize(data["center"])
        return cornea

    @property
    def cornea_center_to_rotation_center_default(self) -> float:
        """Get the default cornea center to rotation center distance."""
        return self._cornea_center_to_rotation_center_default

    @property
    @abstractmethod
    def cornea_type(self) -> str:
        """Return the type name of this cornea model."""

    @abstractmethod
    def intersect(self, ray: Ray) -> IntersectionResult | None:
        """Calculates the intersection point of a light ray with the cornea."""

    @abstractmethod
    def normal_at(self, point: Point3D) -> Direction3D:
        """Calculates the normal vector at a given point on the cornea's surface."""

    @abstractmethod
    def intersect_posterior(self, ray: Ray) -> IntersectionResult | None:
        """Calculates the intersection of a ray with the posterior corneal surface."""

    @abstractmethod
    def normal_at_posterior(self, point: Point3D) -> Direction3D:
        """Calculates the normal vector at a given point on the posterior corneal surface."""

    @abstractmethod
    def _anterior_conic_k(self) -> float:
        """Conic constant of the anterior surface, or of the conic it is built on; 0 for a sphere."""

    # ---------------------------------------------------------------------------
    # The cornea's own frame: its axis on the eye-local z-axis, as every surface solver assumes
    # ---------------------------------------------------------------------------

    def _set_rotation(self, rotation: np.ndarray | None) -> None:
        """Turn the corneal surfaces about the centre of curvature of the anterior surface.

        None keeps the cornea's axis on the eye axis. The eye sets this.

        Raises:
            ValueError: If the limbus plane does not cut the turned anterior surface all the way round in front of
                its widest point. The rotation is then left as it was.

        """
        previous = self._rotation_matrix
        self._rotation_matrix = None if rotation is None else np.array(rotation, dtype=float)
        try:
            depth_on_axis, normal = self._limbus_plane_in_own_frame()
            # The deepest meridian of the ring is the one the normal leans away from; the plane must meet the
            # surface there.
            deepest_phi = np.array([np.arctan2(-normal[1], -normal[0])])
            _limbus_ring_radius(self.anterior_radius, self._anterior_conic_k(), depth_on_axis, normal, deepest_phi)
        except ValueError:
            self._rotation_matrix = previous
            raise

    def _tilt_active(self) -> bool:
        """True when the cornea is turned away from the eye's optical axis."""
        return self._rotation_matrix is not None

    def _rotation(self) -> np.ndarray:
        """Rotation R from the cornea's own frame to eye-local coordinates, about the centre of curvature.

        R.T maps eye-local into the cornea's own frame.
        """
        return self._rotation_matrix

    @property
    def trans(self) -> np.ndarray:
        """The 4x4 transformation from the cornea's own frame to eye-local coordinates.

        It is the tilt of the corneal surfaces about the centre of curvature of the anterior surface, and the
        identity for a cornea on the eye axis. The cornea's positions (``center``, ``get_posterior_center``,
        ``get_apex_position``) are in its own frame.
        """
        trans = np.eye(4)
        if self._tilt_active():
            rotation = self._rotation()
            pivot = self._pivot_array()
            trans[:3, :3] = rotation
            trans[:3, 3] = pivot - rotation @ pivot
        return trans

    def _apex_array(self) -> np.ndarray:
        """The anterior apex in the cornea's own frame.

        Its coordinates are also those of the point where the eye axis meets the untilted cornea, in eye-local
        coordinates.
        """
        apex = self.get_apex_position()
        return np.array([apex.x, apex.y, apex.z])

    def _axis_array(self) -> np.ndarray:
        """Unit vector along the cornea's axis into the eye, in its own frame; in eye-local coordinates, the eye axis."""
        axis = np.array([self.center.x, self.center.y, self.center.z]) - self._apex_array()
        return axis / np.linalg.norm(axis)

    def _pivot_array(self) -> np.ndarray:
        """The centre of curvature of the anterior surface at its apex, which the tilt pivots about.

        The glint of a light follows this point. It is the same point in the cornea's own frame and in eye-local
        coordinates, so a tilt leaves it on the eye axis.
        """
        return self._apex_array() + self.anterior_radius * self._axis_array()

    def _to_own_frame(self, points: np.ndarray) -> np.ndarray:
        """Eye-local ``(N, 3)`` points in the cornea's own frame."""
        if not self._tilt_active():
            return points
        pivot = self._pivot_array()
        return (points - pivot) @ self._rotation() + pivot

    def _from_own_frame(self, points: np.ndarray) -> np.ndarray:
        """``(N, 3)`` points in the cornea's own frame, in eye-local coordinates."""
        if not self._tilt_active():
            return points
        pivot = self._pivot_array()
        return (points - pivot) @ self._rotation().T + pivot

    # ---------------------------------------------------------------------------
    # The surfaces of the cornea, in its own frame
    # ---------------------------------------------------------------------------

    @abstractmethod
    def _anterior_surface(self) -> Surface:
        """The anterior surface of the cornea, in the cornea's own frame."""

    @abstractmethod
    def _posterior_surface(self) -> Surface:
        """The posterior surface of the cornea, in the cornea's own frame."""

    def _tear_surface(self) -> Surface:
        """The front surface of the tear film, in the cornea's own frame.

        It has the shape of the anterior surface and lies in front of it by the thickness of the tear film.
        """
        anterior = self._anterior_surface()
        return replace(anterior, center=anterior.center - np.array([0.0, 0.0, self.tear_film_thickness]))

    def _refracting_surfaces(
        self, n_outside: float, n_cornea: float, n_aqueous: float
    ) -> tuple[list[tuple[Surface, float]], float]:
        """The refracting surfaces of this cornea, in its own frame, and the index of the medium the pupil lies in.

        The surfaces are listed from the pupil outward, each with the refractive index of the medium in front
        of it. With the posterior surface these are the posterior surface, the anterior surface and, with a
        tear film, the front surface of the tear film. The pupil then lies in the aqueous humor. Without the
        posterior surface the anterior surface is the only one, and the pupil lies in the corneal medium.
        """
        anterior = self._anterior_surface()
        if not self.use_posterior_surface:
            return [(anterior, n_outside)], n_cornea
        posterior = self._posterior_surface()
        if not self.use_tear_film:
            return [(posterior, n_cornea), (anterior, n_outside)], n_aqueous
        return [
            (posterior, n_cornea),
            (anterior, self.tear_refractive_index),
            (self._tear_surface(), n_outside),
        ], n_aqueous

    # ---------------------------------------------------------------------------
    # The limbus: a plane in eye-local coordinates that the tilt of the corneal surfaces does not move
    # ---------------------------------------------------------------------------

    def _limbus_plane(self) -> tuple[np.ndarray, np.ndarray]:
        """The plane of the limbus, given by its centre and the direction it faces.

        Returns the centre of the limbus and a vector of length 1 that is perpendicular to the plane and points
        into the eye, both in eye-local coordinates. The centre lies on the eye axis, at the corneal depth behind
        the point where the axis meets the untilted cornea. The plane faces along the eye axis. A tilt of the
        corneal surfaces does not move the limbus.
        """
        axis = self._axis_array()
        return self._apex_array() + self.get_corneal_depth() * axis, axis

    def _limbus_plane_in_own_frame(self) -> tuple[float, np.ndarray]:
        """Depth behind the apex at which the limbus plane crosses the cornea's axis, and its inward normal.

        Both are in the cornea's own frame, where the anterior surface is a conic about the z-axis.
        """
        centre, normal = self._limbus_plane()
        if self._tilt_active():
            centre = self._to_own_frame(centre[np.newaxis])[0]
            normal = self._rotation().T @ normal
        along_axis = normal @ self._axis_array()
        depth_on_axis = (centre - self._apex_array()) @ normal / along_axis if along_axis > 0 else np.nan
        return float(depth_on_axis), normal

    def limbus_ring_radius(self, phi: np.ndarray) -> np.ndarray:
        """Distance from the cornea's axis to the limbus, in mm, in each meridian ``phi`` of the cornea's own frame.

        ``phi`` is in radians from +x toward +y. The distance is measured on the conic the anterior surface is built
        on, so a toric cornea is taken as its base conic.
        """
        depth_on_axis, normal = self._limbus_plane_in_own_frame()
        return _limbus_ring_radius(
            self.anterior_radius, self._anterior_conic_k(), depth_on_axis, normal, np.asarray(phi, float)
        )

    def points_within_cornea(self, points: np.ndarray) -> np.ndarray:
        """Whether each of ``(N, 3)`` eye-local points lies in front of the limbus plane; returns an ``(N,)`` mask.

        The plane is centred on the eye axis and faces along it. NaN rows (no refraction) are False.
        """
        centre, normal = self._limbus_plane()
        return (np.asarray(points, dtype=float) - centre) @ normal < 0

    def point_within_cornea(self, p: Position3D) -> bool:
        """Whether an eye-local point lies in front of the limbus plane."""
        return bool(self.points_within_cornea(np.array([[p.x, p.y, p.z]]))[0])

    def find_reflection(
        self, light_pos: Position3D, camera_pos: Position3D, eye_transform: TransformationMatrix
    ) -> Point3D | None:
        """Finds position of a glint on the corneal surface, in world coordinates.

        The light and the camera are taken into the cornea's own frame, the glint is found there, and it is
        returned to world coordinates.
        """
        to_local = np.linalg.inv(eye_transform)
        light = (to_local @ np.array([light_pos.x, light_pos.y, light_pos.z, 1.0]))[:3]
        camera = (to_local @ np.array([camera_pos.x, camera_pos.y, camera_pos.z, 1.0]))[:3]
        light, camera = self._to_own_frame(np.array([light, camera]))
        glint = self._find_reflection_own_frame(Position3D(*light), Position3D(*camera))
        if glint is None:
            return None
        local = self._from_own_frame(np.array([[glint.x, glint.y, glint.z]]))[0]
        world = eye_transform @ np.array([local[0], local[1], local[2], 1.0])
        return Point3D(world[0], world[1], world[2])

    @abstractmethod
    def _find_reflection_own_frame(self, light: Position3D, camera: Position3D) -> Point3D | None:
        """Glint on the corneal surface, with the light, the camera and the result in the cornea's own frame."""

    def find_refraction(
        self,
        camera_pos: Position3D,
        object_pos: Position3D,
        n_outside: float,
        n_cornea: float,
        eye_transform: TransformationMatrix,
        n_aqueous: float,
    ) -> Point3D | None:
        """Corneal point where ``object_pos`` refracts toward ``camera_pos``, or None.

        A single-point call into ``find_refraction_batch``, which is the one refraction implementation.
        """
        points, valid = self.find_refraction_batch(
            camera_pos,
            np.array([[object_pos.x, object_pos.y, object_pos.z]]),
            n_outside,
            n_cornea,
            eye_transform,
            n_aqueous,
        )
        if not valid[0]:
            return None
        return Point3D(points[0, 0], points[0, 1], points[0, 2])

    def find_refraction_batch(
        self,
        camera_pos: Position3D,
        object_points: np.ndarray,
        n_outside: float,
        n_cornea: float,
        eye_transform: TransformationMatrix,
        n_aqueous: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Corneal points where ``(N, 3)`` object points refract toward ``camera_pos``; returns (points, valid).

        Camera and objects are taken into the cornea's own frame, all points are solved together, and the
        results are returned to world coordinates. Invalid rows hold NaN.
        """
        et = np.asarray(eye_transform)
        inv = np.linalg.inv(et)
        camera = (inv @ np.array([camera_pos.x, camera_pos.y, camera_pos.z, 1.0]))[:3]
        objects = (np.column_stack([object_points, np.ones(len(object_points))]) @ inv.T)[:, :3]
        local_points, valid = self._find_refraction_batch_own_frame(
            self._to_own_frame(camera[None, :])[0], self._to_own_frame(objects), n_outside, n_cornea, n_aqueous
        )
        local_points = self._from_own_frame(local_points)
        world = (np.column_stack([local_points, np.ones(len(local_points))]) @ et.T)[:, :3]
        return np.where(valid[:, None], world, np.nan), valid

    @abstractmethod
    def _find_refraction_batch_own_frame(
        self, camera: np.ndarray, objects: np.ndarray, n_outside: float, n_cornea: float, n_aqueous: float
    ) -> tuple[np.ndarray, np.ndarray]:
        """Corneal points where ``(N, 3)`` objects refract toward the camera, all in the cornea's own frame."""

    def refract_ray_inward(self, ray: Ray, n_outside: float, n_cornea: float, n_aqueous: float) -> Ray | None:
        """Trace a ray arriving from the air inward through the cornea.

        Inverse of find_refraction: a ray is followed from outside the eye, refracted at the anterior
        surface (air -> cornea) and, when use_posterior_surface is enabled, again at the posterior surface
        (cornea -> aqueous). The returned ray continues in the medium behind the last refracting surface.
        The ray is traced in the cornea's own frame.

        Args:
            ray: Incoming ray in eye-local coordinates, with its origin outside the eye.
            n_outside: Refractive index outside the cornea (air).
            n_cornea: Refractive index of the cornea.
            n_aqueous: Refractive index of the aqueous humor.

        Returns:
            Refracted ray in eye-local coordinates, or None if the ray does not pass through.

        """
        origin = self._to_own_frame(np.array([[ray.origin.x, ray.origin.y, ray.origin.z]], dtype=float))[0]
        direction = np.array([ray.direction.x, ray.direction.y, ray.direction.z], dtype=float)
        if self._tilt_active():
            direction @= self._rotation()
        refracted = self._refract_ray_inward_own_frame(
            Ray(origin=Point3D(*origin), direction=Direction3D(*direction)), n_outside, n_cornea, n_aqueous
        )
        if refracted is None or not self._tilt_active():
            return refracted
        point = self._from_own_frame(np.array([[refracted.origin.x, refracted.origin.y, refracted.origin.z]]))[0]
        out = np.array([refracted.direction.x, refracted.direction.y, refracted.direction.z]) @ self._rotation().T
        return Ray(origin=Point3D(*point), direction=Direction3D(*out))

    def _refract_ray_inward_own_frame(
        self, ray: Ray, n_outside: float, n_cornea: float, n_aqueous: float
    ) -> Ray | None:
        """Trace a ray inward through the anterior and posterior surfaces, in the cornea's own frame."""
        anterior_hit = self.intersect(ray)
        if anterior_hit is None or not anterior_hit.intersects:
            return None
        into_cornea = refractions.refract_direction(
            ray.direction, self.normal_at(anterior_hit.point), n_outside, n_cornea
        )
        if into_cornea is None:
            return None
        if not self.use_posterior_surface:
            return Ray(origin=anterior_hit.point, direction=into_cornea)

        posterior_hit = self.intersect_posterior(Ray(origin=anterior_hit.point, direction=into_cornea))
        if posterior_hit is None or not posterior_hit.intersects:
            return None
        into_aqueous = refractions.refract_direction(
            into_cornea, self.normal_at_posterior(posterior_hit.point), n_cornea, n_aqueous
        )
        if into_aqueous is None:
            return None
        return Ray(origin=posterior_hit.point, direction=into_aqueous)

    def __str__(self) -> str:
        """Basic string representation of the cornea."""
        # _center is read directly: the center property raises until the cornea is set up in an eye.
        center = self._center
        center_str = f"({center.x:.1f}, {center.y:.1f}, {center.z:.1f})mm" if center is not None else "unset"
        return f"{self.__class__.__name__}(center={center_str}, type={self.cornea_type})"

    def pprint(self) -> None:
        """Print detailed cornea parameters in a formatted table."""
        # _center is read directly: the center property raises until the cornea is set up in an eye.
        center = self._center
        data = [
            ["Cornea type", self.cornea_type],
            [
                "Center (x,y,z) mm",
                f"({center.x:.3f}, {center.y:.3f}, {center.z:.3f})" if center is not None else "unset",
            ],
        ]

        # SphericalCornea and ConicCornea parameters
        if isinstance(self, (SphericalCornea, ConicCornea)):
            data.extend([
                ["Anterior radius (mm)", f"{self.anterior_radius:.3f}"],
                ["Posterior radius (mm)", f"{self.posterior_radius:.3f}"],
                ["Refractive index", f"{self.refractive_index:.3f}"],
                ["Thickness (mm)", f"{self.thickness:.3f}"],
                ["Corneal depth (mm)", f"{self.get_corneal_depth():.3f}"],
            ])

            if center is not None:
                apex = self.get_apex_position()
                data.append([
                    "Apex position (x,y,z) mm",
                    f"({apex.x:.3f}, {apex.y:.3f}, {apex.z:.3f})",
                ])

        # ConicCornea-specific parameters
        if isinstance(self, ConicCornea):
            data.extend([
                ["Anterior k (conic)", f"{self.anterior_k:.3f}"],
                ["Posterior k (conic)", f"{self.posterior_k:.3f}"],
            ])

        headers = ["Parameter", "Value"]
        info(f"{self.__class__.__name__} Parameters:")
        table(data, headers=headers, tablefmt="grid")


@dataclass
class SphericalCornea(Cornea):
    """Represents a cornea with dual spherical surfaces.

    Uses anatomical scaling based on Boff and Lincoln [1988] parameters.
    Implements proportional scaling of all eye dimensions based on corneal radius.

    Attributes:
        anterior_radius (float): The radius of the anterior (outer) corneal surface.
        posterior_radius (float): The radius of the posterior (inner) corneal surface.
        thickness (float): Central corneal thickness.
        center (Point4D): Inherited from parent. If None, will be calculated by Eye based on anatomical scaling.

    """

    anterior_radius: float = CorneaDefaults.ANTERIOR_RADIUS
    refractive_index: float = CorneaDefaults.REFRACTIVE_INDEX

    # When True, the posterior radius, thickness and limbus diameter scale proportionally with the anterior
    # radius, so resizing the cornea resizes the whole eye. False keeps those dimensions at their reference
    # values, independent of the corneal radius.
    scale_with_radius: bool = False

    # Reference values, which scale with the anterior radius when scale_with_radius is on
    _posterior_radius_default: float = CorneaDefaults.POSTERIOR_RADIUS
    _thickness_default: float = CorneaDefaults.THICKNESS
    _limbus_diameter_default: float = CorneaDefaults.LIMBUS_DIAMETER

    def __post_init__(self, center_init: Position3D | None) -> None:
        """Initialize spherical cornea; a tear film is rejected because this model has none.

        Raises:
            ValueError: If a tear film is requested, or the sphere is narrower than the limbus diameter.

        """
        super().__post_init__(center_init)
        if self.use_tear_film:
            raise ValueError(
                "SphericalCornea does not model a tear film. Use a ConicCornea with use_posterior_surface=True."
            )
        self.get_corneal_depth()  # a limbus that does not fit on the sphere raises here rather than on first use

    @property
    def limbus_diameter(self) -> float:
        """Diameter of the limbus in mm, scaled from the reference value.

        The limbus is where the cornea ends. A reflection or refraction point counts as on the cornea only
        inside it.
        """
        return self.get_scale_factor() * self._limbus_diameter_default

    @limbus_diameter.setter
    def limbus_diameter(self, value: float) -> None:
        """Set the limbus diameter in mm."""
        # The diameter is the reference diameter times the scale factor.
        self._limbus_diameter_default = value / self.get_scale_factor()

    @property
    def cornea_type(self) -> str:
        """Return the type name of this cornea model."""
        return "spherical"

    # Sphere-specific constants from Boff and Lincoln [1988, Section 1.210]
    _r_cornea_default: float = CorneaDefaults.ANTERIOR_RADIUS

    @property
    def posterior_radius(self) -> float:
        """Calculate the scaled posterior corneal radius.

        Returns:
            Posterior corneal radius in mm (scaled from reference)

        """
        scale = self.get_scale_factor()
        return scale * self._posterior_radius_default

    @property
    def thickness(self) -> float:
        """Central corneal thickness in mm, scaled from the reference value.

        The distance on the optical axis from the apex of the anterior surface to the apex of the
        posterior surface.
        """
        return self.get_scale_factor() * self._thickness_default

    @thickness.setter
    def thickness(self, value: float) -> None:
        """Set the central corneal thickness in mm; the radii of the two surfaces stay as they are."""
        # The thickness is the reference thickness times the scale factor.
        self._thickness_default = value / self.get_scale_factor()

    def get_posterior_center(self) -> Position3D:
        """The center of curvature of the posterior surface, in the cornea's own frame, from the thickness."""
        thickness_term = self.anterior_radius - self.posterior_radius - self.thickness
        return Position3D(self.center.x, self.center.y, self.center.z - thickness_term)

    def calculate_center_position(self, axial_length: float) -> Position3D:
        """Place the spherical curvature centre in eye-local coordinates per the placement convention.

        "apex" holds the apex at a fixed depth and derives the centre from the radius; "center" holds
        the curvature centre at a fixed depth and derives the apex.

        Args:
            axial_length: Total axial length of eye (mm)

        Returns:
            Cornea center position

        """
        if self.placement_convention == "center":
            # Curvature centre at a radius-scaled depth (axial_length - 2*CENTER_TO_ROTATION) in front
            # of the origin; the apex, one radius further forward, therefore moves with the radius.
            scale = self.get_scale_factor()
            cornea_z_offset = axial_length - 2.0 * self._cornea_center_to_rotation_center_default
            return Position3D(0, 0, -scale * cornea_z_offset)
        if self.placement_convention == "apex":
            # Apex at the eye-local origin (z=0), so the origin IS the corneal apex; the curvature
            # centre is one radius behind (positive z). Radius-independent, so rescaling the cornea
            # leaves the apex at the origin.
            apex_z = 0.0
            return Position3D(0, 0, apex_z + self.anterior_radius)
        raise ValueError(f"Unknown cornea placement convention: {self.placement_convention!r}")

    def get_apex_position(self) -> Position3D:
        """Calculate the apex position for spherical cornea.

        For spherical cornea, apex is at center + [0, 0, -radius, 0]

        Returns:
            Corneal apex position

        """
        return Position3D(self.center.x, self.center.y, self.center.z - self.anterior_radius)

    def get_scale_factor(self) -> float:
        """Proportional scaling factor for the eye's dimensions.

        With ``scale_with_radius`` the dimensions scale by the corneal radius (radius / reference
        radius); otherwise they are absolute and the factor is 1.

        Returns:
            Scale factor (dimensionless)

        """
        if not self.scale_with_radius:
            return 1.0
        return self.anterior_radius / self._r_cornea_default

    def get_corneal_depth(self) -> float:
        """Depth of the limbus behind the anterior apex in mm: where the anterior sphere is limbus_diameter wide.

        Raises:
            ValueError: If the sphere is narrower than the limbus diameter.

        """
        return _limbus_depth(self.anterior_radius, 0.0, self.limbus_diameter)

    def _anterior_conic_k(self) -> float:  # noqa: PLR6301
        """Conic constant of the anterior sphere, 0."""
        return 0.0

    def diameter_at_depth(self, depth: float) -> float:
        """Diameter of the anterior sphere ``depth`` mm behind the apex, in mm.

        The diameter follows from the current anterior radius. To place the limbus at a depth, set the radius
        first and then ``limbus_diameter = diameter_at_depth(depth)``. A radius changed afterwards keeps the
        limbus diameter and moves its depth.

        Raises:
            ValueError: If the depth is not between the apex and the widest point of the sphere.

        """
        return _anterior_diameter_at_depth(self.anterior_radius, 0.0, depth)

    def setup_eye_geometry(self, axial_length: float) -> dict:
        """Setup all sphere-specific eye geometry parameters.

        This method encapsulates all the sphere-specific scaling logic
        that was previously scattered in the Eye class.

        Args:
            axial_length: Total axial length of the eye (general eye parameter)

        Returns:
            Dictionary containing all calculated geometry parameters

        """
        scale = self.get_scale_factor()

        # Calculate center position if not already set
        if self._center is None:
            self.center = self.calculate_center_position(axial_length)

        return {
            "scale": scale,
            "corneal_depth": self.get_corneal_depth(),
            "apex_position": self.get_apex_position(),
            "cornea_center_to_rotation_center": self._cornea_center_to_rotation_center_default,
        }

    def intersect(self, ray: Ray) -> IntersectionResult | None:
        """Calculates intersection for a spherical cornea.

        Returns the intersection result closer to the ray origin.
        """
        intersection_result, _ = intersections.intersect_ray_sphere(ray, self.center, self.anterior_radius)
        return intersection_result

    def normal_at(self, point: Point3D) -> Direction3D:
        """Calculates the normal vector for a spherical surface."""
        # Calculate normal vector from center to point
        normal_vec = Direction3D(point.x - self.center.x, point.y - self.center.y, point.z - self.center.z)
        return normal_vec.normalize()

    def intersect_posterior(self, ray: Ray) -> IntersectionResult | None:
        """Calculates intersection with the posterior spherical surface (closer root)."""
        result, _ = intersections.intersect_ray_sphere(ray, self.get_posterior_center(), self.posterior_radius)
        return result

    def normal_at_posterior(self, point: Point3D) -> Direction3D:
        """Calculates the normal vector on the posterior spherical surface."""
        center = self.get_posterior_center()
        return Direction3D(point.x - center.x, point.y - center.y, point.z - center.z).normalize()

    def _anterior_surface(self) -> SphereSurface:
        """The anterior sphere, in the cornea's own frame."""
        return SphereSurface(np.array([self.center.x, self.center.y, self.center.z]), self.anterior_radius)

    def _posterior_surface(self) -> SphereSurface:
        """The posterior sphere, in the cornea's own frame."""
        center = self.get_posterior_center()
        return SphereSurface(np.array([center.x, center.y, center.z]), self.posterior_radius)

    def _find_reflection_own_frame(self, light: Position3D, camera: Position3D) -> Point3D | None:
        """Glint on the anterior sphere."""
        return reflections.find_reflection_sphere(light, camera, self.center, self.anterior_radius)

    def _find_refraction_batch_own_frame(
        self, camera: np.ndarray, objects: np.ndarray, n_outside: float, n_cornea: float, n_aqueous: float
    ) -> tuple[np.ndarray, np.ndarray]:
        """Corneal points where ``(N, 3)`` objects refract toward the camera, through one or both spheres."""
        if self.use_posterior_surface:
            stack, n_start = self._refracting_surfaces(n_outside, n_cornea, n_aqueous)
            return refraction_batch.find_refraction_stack_batch(camera, objects, stack, n_start)
        return refraction_batch.find_refraction_sphere_batch(
            camera, objects, self._anterior_surface(), n_outside, n_cornea
        )


@dataclass
class ConicCornea(Cornea):
    """Represents a cornea with dual conic surfaces.

    Uses conic section geometry with formula: (x-cx)² + (y-cy)² + (1+k)(z-cz)² - 2*R*(z-cz) = 0
    Implements absolute dimensions without scaling for mathematical consistency.

    Default parameters are 30-year-old values from Goncharov & Dainty (2007).

    Attributes:
        center (Point4D): The 4D homogeneous coordinate of the conic center.
        anterior_radius (float): Anterior surface radius of curvature at apex in mm.
        anterior_k (float): Anterior surface conic constant.
        posterior_radius (float): Posterior surface radius of curvature at apex in mm.
        posterior_k (float): Posterior surface conic constant.
        thickness (float): Central corneal thickness in mm: the distance on the optical axis from the
            anterior apex to the posterior apex.
        refractive_index (float): Refractive index of cornea.

        k-value meanings:
                  - k = 0: Perfect sphere
                  - k < 0: Prolate ellipsoid (typical cornea, flattens toward periphery)
                  - k > 0: Oblate ellipsoid (steepens toward periphery)

    """

    # Anterior surface (30-year defaults from Goncharov & Dainty 2007)
    anterior_radius: float = CorneaDefaults.CONIC_ANTERIOR_RADIUS
    anterior_k: float = CorneaDefaults.CONIC_ANTERIOR_K

    # Posterior surface (30-year defaults from Goncharov & Dainty 2007)
    posterior_radius: float = CorneaDefaults.CONIC_POSTERIOR_RADIUS
    posterior_k: float = CorneaDefaults.CONIC_POSTERIOR_K

    @property
    def cornea_type(self) -> str:
        """Return the type name of this cornea model."""
        return "conic"

    # Corneal properties
    thickness: float = CorneaDefaults.CONIC_THICKNESS
    refractive_index: float = CorneaDefaults.REFRACTIVE_INDEX

    # Diameter of the limbus, where the cornea ends, in mm: a reflection or refraction point counts as on the
    # cornea only inside it, and the eyelid meets the eye there.
    limbus_diameter: float = CorneaDefaults.LIMBUS_DIAMETER

    def get_posterior_center(self) -> Position3D:
        """The center of the posterior surface, in the cornea's own frame, from the conic geometry and thickness."""
        # Calculate anterior apex position relative to anterior center
        anterior_apex_offset = -self.anterior_radius / (1 + self.anterior_k)

        # Calculate posterior apex position relative to posterior center
        posterior_apex_offset = -self.posterior_radius / (1 + self.posterior_k)

        # The cornea faces -z, so the anterior apex is the point with the most negative z, and the
        # posterior apex lies thickness behind it, at a more positive z:
        #
        # anterior_apex_z = anterior_center_z + anterior_apex_offset
        # posterior_apex_z = anterior_apex_z + thickness
        # posterior_center_z = posterior_apex_z - posterior_apex_offset

        anterior_apex_z = self.center.z + anterior_apex_offset
        posterior_apex_z = anterior_apex_z + self.thickness  # Behind anterior apex
        posterior_center_z = posterior_apex_z - posterior_apex_offset  # Account for posterior apex offset

        return Position3D(self.center.x, self.center.y, posterior_center_z)

    def get_apex_position(self) -> Position3D:
        """Calculate the apex position for conic cornea.

        For conic cornea, apex is mathematically at z = -R/(1+k) from center.
        This is the foremost point along the -Z axis.

        Returns:
            Corneal apex position

        """
        # Mathematical apex position: z = -R/(1+k) from center
        apex_z = -self.anterior_radius / (1 + self.anterior_k)
        return Position3D(self.center.x, self.center.y, self.center.z + apex_z)

    def get_corneal_depth(self) -> float:
        """Depth of the limbus behind the anterior apex in mm: where the anterior surface is limbus_diameter wide.

        Raises:
            ValueError: If the anterior surface is never as wide as the limbus diameter.

        """
        return _limbus_depth(self.anterior_radius, self.anterior_k, self.limbus_diameter)

    def _anterior_conic_k(self) -> float:
        """Conic constant of the anterior surface, or of the conic a toric surface is built on."""
        return self.anterior_k

    def diameter_at_depth(self, depth: float) -> float:
        """Diameter of the anterior surface ``depth`` mm behind the apex, in mm.

        The diameter follows from the current anterior radius and conic constant. To place the limbus at a
        depth, set those first and then ``limbus_diameter = diameter_at_depth(depth)``. A shape changed
        afterwards keeps the limbus diameter and moves its depth.

        Raises:
            ValueError: If the depth is not between the apex and the widest point of the surface.

        """
        return _anterior_diameter_at_depth(self.anterior_radius, self.anterior_k, depth)

    def get_scale_factor(self) -> float:  # noqa: PLR6301
        """Get scale factor for conic cornea.

        Conic cornea uses absolute dimensions, so scale factor is always 1.0.

        Returns:
            Scale factor of 1.0 (no scaling)

        """
        return 1.0

    def calculate_center_position(self, axial_length: float) -> Position3D:
        """Place the conic geometric centre in eye-local coordinates per the placement convention.

        "apex" holds the apex at a fixed depth and derives the centre; "center" holds the geometric
        centre at a fixed depth and derives the apex. The conic apex sits ``R / (1 + k)`` in front of
        the geometric centre.

        Args:
            axial_length: Total axial length of eye (mm)

        Returns:
            Cornea center position

        """
        if self.placement_convention == "center":
            # Geometric centre at a fixed depth (axial_length - 2*CENTER_TO_ROTATION) in front of the
            # origin (a conic carries no radius scaling); the apex, R/(1+k) further forward, moves with
            # R and k.
            cornea_z_offset = axial_length - 2.0 * self._cornea_center_to_rotation_center_default
            return Position3D(0, 0, -cornea_z_offset)
        if self.placement_convention == "apex":
            # Apex at the eye-local origin (z=0), so the origin IS the corneal apex; the geometric
            # centre is R/(1+k) behind (positive z). Shape-independent, so the apex stays at the
            # origin as R or k change.
            apex_z = 0.0
            center_z = apex_z + self.anterior_radius / (1.0 + self.anterior_k)
            return Position3D(0, 0, center_z)
        raise ValueError(f"Unknown cornea placement convention: {self.placement_convention!r}")

    def setup_eye_geometry(self, axial_length: float) -> dict:
        """Setup conic cornea geometry parameters.

        Unlike spherical cornea, conic cornea does not use scaling - it uses absolute dimensions.

        Args:
            axial_length: Total axial length of the eye (not used for conic cornea)

        Returns:
            Dictionary containing geometry parameters

        """
        if self._center is None:
            self.center = self.calculate_center_position(axial_length)

        return {
            "scale": 1.0,  # No scaling for conic cornea
            "corneal_depth": self.get_corneal_depth(),
            "apex_position": self.get_apex_position(),
            "cornea_center_to_rotation_center": 0.0,  # Not applicable for conic #CHECK
        }

    def __post_init__(self, center_init: Position3D | None) -> None:
        """Initialize conic cornea with validation of the tear film setting, the k parameters and the limbus.

        Raises:
            ValueError: If a tear film is requested without the posterior surface, or the anterior surface is
                never as wide as the limbus diameter.

        """
        super().__post_init__(center_init)
        if self.use_tear_film and not self.use_posterior_surface:
            raise ValueError(
                "The tear film is modelled only with the posterior surface: set use_posterior_surface=True."
            )
        # Validate k parameter ranges for both surfaces
        if self.anterior_k < -1:
            warning(f"anterior_k = {self.anterior_k} < -1 may represent unusual corneal geometry")
        if self.posterior_k < -1:
            warning(f"posterior_k = {self.posterior_k} < -1 may represent unusual corneal geometry")

        # Calculate (1+k) values for reference
        anterior_1_plus_k = 1 + self.anterior_k
        posterior_1_plus_k = 1 + self.posterior_k
        if anterior_1_plus_k <= 0:
            warning(f"anterior (1+k) = {anterior_1_plus_k} ≤ 0 may cause numerical issues in conic calculations")
        if posterior_1_plus_k <= 0:
            warning(f"posterior (1+k) = {posterior_1_plus_k} ≤ 0 may cause numerical issues in conic calculations")
        self.get_corneal_depth()  # a limbus that does not fit on the anterior surface raises here, not on first use

    def intersect(self, ray: Ray) -> IntersectionResult | None:
        """Calculates intersection for the anterior conic surface.

        Returns the intersection result closer to the ray origin.
        """
        intersection_result, _ = intersections.intersect_ray_conic(
            ray, self.center, self.anterior_radius, self.anterior_k
        )
        return intersection_result

    def normal_at(self, point: Point3D) -> Direction3D:
        """Calculates the normal vector for the anterior conic surface."""
        return intersections.conic_surface_normal(point, self.center, self.anterior_radius, self.anterior_k)

    def intersect_posterior(self, ray: Ray) -> IntersectionResult | None:
        """Calculates intersection with the posterior conic surface (closer root)."""
        result, _ = intersections.intersect_ray_conic(
            ray, self.get_posterior_center(), self.posterior_radius, self.posterior_k
        )
        return result

    def normal_at_posterior(self, point: Point3D) -> Direction3D:
        """Calculates the normal vector on the posterior conic surface."""
        return intersections.conic_surface_normal(
            point, self.get_posterior_center(), self.posterior_radius, self.posterior_k
        )

    @staticmethod
    def _anterior_lateral_coeffs() -> tuple[float, float, float]:
        """Lateral quadric coefficients (axx, ayy, axy) of the anterior surface.

        The rotationally symmetric conic returns (1, 1, 0); ToricCornea overrides this so the anterior surface
        becomes astigmatic (two principal-meridian radii at an axis).
        """
        return 1.0, 1.0, 0.0

    def _find_reflection_own_frame(self, light: Position3D, camera: Position3D) -> Point3D | None:
        """Glint on the outermost surface: the tear surface with a tear film, else the anterior one.

        The reflection solver works on that surface, toric when the lateral coefficients are not symmetric.
        """
        axx, ayy, axy = self._anterior_lateral_coeffs()
        return reflections.find_reflection_conic(
            light, camera, self._outer_surface_center(), self.anterior_radius, self.anterior_k, axx, ayy, axy
        )

    def _outer_surface_center(self) -> Position3D:
        """Centre of the outermost surface, the one light reflects off for the glint.

        With a tear film it is the tear surface: the anterior shape shifted forward by the film thickness.
        Without one it is the anterior surface.
        """
        if not self.use_tear_film:
            return self.center
        return Position3D(self.center.x, self.center.y, self.center.z - self.tear_film_thickness)  # toward the apex

    def _anterior_surface(self) -> ConicSurface:
        """The anterior conic, in the cornea's own frame. It is toric when the cornea is."""
        return ConicSurface(
            np.array([self.center.x, self.center.y, self.center.z]),
            self.anterior_radius,
            self.anterior_k,
            *self._anterior_lateral_coeffs(),
        )

    def _posterior_surface(self) -> ConicSurface:
        """The posterior conic, in the cornea's own frame."""
        center = self.get_posterior_center()
        return ConicSurface(np.array([center.x, center.y, center.z]), self.posterior_radius, self.posterior_k)

    def _refract_ray_inward_own_frame(
        self, ray: Ray, n_outside: float, n_cornea: float, n_aqueous: float
    ) -> Ray | None:
        """Trace a ray inward through every refracting surface (and the tear film when used), in the own frame."""
        origin = np.array([ray.origin.x, ray.origin.y, ray.origin.z], dtype=float)
        direction = np.array([ray.direction.x, ray.direction.y, ray.direction.z], dtype=float)
        stack, n_start = self._refracting_surfaces(n_outside, n_cornea, n_aqueous)
        points, directions, valid = refraction_batch.refract_rays_inward(
            origin[None, :], direction[None, :], stack, n_start
        )
        if not valid[0]:
            return None
        return Ray(origin=Point3D(*points[0]), direction=Direction3D(*directions[0]))

    def _find_refraction_batch_own_frame(
        self, camera: np.ndarray, objects: np.ndarray, n_outside: float, n_cornea: float, n_aqueous: float
    ) -> tuple[np.ndarray, np.ndarray]:
        """Corneal points where ``(N, 3)`` objects refract toward the camera, through every refracting surface."""
        if self.use_posterior_surface:
            stack, n_start = self._refracting_surfaces(n_outside, n_cornea, n_aqueous)
            return refraction_batch.find_refraction_stack_batch(camera, objects, stack, n_start)
        return refraction_batch.find_refraction_conic_batch(
            camera, objects, self._anterior_surface(), n_outside, n_cornea
        )


@dataclass
class ToricCornea(ConicCornea):
    """Conic cornea with a toric (astigmatic) anterior surface.

    The anterior surface has two principal-meridian apex radii differing by ``anterior_astigmatism_mm`` about the
    conic ``anterior_radius``, with the steeper meridian oriented at ``anterior_astigmatism_axis_deg``. The
    posterior surface stays rotationally symmetric, and all other geometry (asphericity, posterior surface,
    thickness) is the conic base.

    Defaults are population means for young adults from Atchison & Smith, Optics of the Human Eye, 2nd ed., 2023,
    section 2.2.4: anterior corneal astigmatism is predominantly with-the-rule (steeper vertical meridian, axis
    ~90 deg) and about 0.5-1 D (about three quarters of eyes have >= 0.5 D; Hoffmann & Hutz 2010), which is
    ~0.1 mm of meridian-radius difference at the 7.76 mm anterior radius. Mirror symmetry of the axis between
    fellow eyes is common (Read et al. 2017). Set the fields like any other cornea to model a specific eye.

    References:
        Atchison DA & Smith G. Optics of the Human Eye, 2nd ed., 2023, section 2.2.4 (corneal astigmatism).
        Hoffmann PC & Hutz WW. J Cataract Refract Surg 2010, 36(9):1479-1485 (astigmatism prevalence).
        Read SA et al. 2017 (mirror symmetry of fellow-eye corneal-astigmatism axes), cited therein.

    """

    anterior_astigmatism_mm: float = 0.10  # radius difference between principal meridians (~0.6 D at 7.76 mm)
    anterior_astigmatism_axis_deg: float = 90.0  # steep-meridian orientation; 90 deg = with-the-rule

    @property
    def cornea_type(self) -> str:
        """Return the type name of this cornea model."""
        return "toric"

    def _anterior_lateral_coeffs(self) -> tuple[float, float, float]:
        """Anterior lateral quadric coefficients (axx, ayy, axy) for the two principal meridians at the axis."""
        r = self.anterior_radius
        flat = r / (r + self.anterior_astigmatism_mm / 2.0)  # flatter (larger-radius) meridian coefficient
        steep = r / (r - self.anterior_astigmatism_mm / 2.0)  # steeper (smaller-radius) meridian coefficient
        phi = np.radians(self.anterior_astigmatism_axis_deg)  # orientation of the steep meridian
        cos2, sin2, cs = np.cos(phi) ** 2, np.sin(phi) ** 2, np.sin(phi) * np.cos(phi)
        return float(steep * cos2 + flat * sin2), float(steep * sin2 + flat * cos2), float((steep - flat) * cs)


# Cornea class by the name its cornea_type property returns, as saved by Cornea.serialize.
_CORNEA_CLASSES: dict[str, type[Cornea]] = {"spherical": SphericalCornea, "conic": ConicCornea, "toric": ToricCornea}


def create_cornea(cornea_model_type: str, center: Position3D, **kwargs: float) -> Cornea:
    """Factory function to create a cornea object of specified type.

    Provides unified interface for creating different corneal models.
    Supports both spherical and conic corneal geometries.

    Args:
        cornea_model_type (str): The type of cornea model to create.
                                 Supported types: "spherical", "conic".
        center (Point4D): The center of the cornea.
        **kwargs: Additional parameters required for the specific cornea model.
                  For "spherical": anterior_radius, refractive_index
                  For "conic": anterior_radius, anterior_k, posterior_radius, posterior_k, refractive_index, thickness

    Returns:
        Cornea: An instance of the specified Cornea subclass.

    Raises:
        ValueError: If an unsupported cornea_model_type is provided.

    """
    if cornea_model_type == "spherical":
        return SphericalCornea(center_init=center, **kwargs)
    if cornea_model_type == "conic":
        return ConicCornea(center_init=center, **kwargs)
    if cornea_model_type == "toric":
        return ToricCornea(center_init=center, **kwargs)
    raise ValueError(f"Unknown cornea model type: '{cornea_model_type}'")
