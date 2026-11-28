"""Cornea model definitions for eye tracking simulation.

Defines abstract and concrete cornea models (spherical, conic, toric) for anatomical and optical simulation.
"""

from abc import ABC, abstractmethod
from dataclasses import InitVar, dataclass, field, fields
from typing import TYPE_CHECKING

import numpy as np

from pyetsimul.log import info, table, warning

from ..geometry import intersections
from ..optics import reflections, refraction_batch, refractions
from ..types import Direction3D, IntersectionResult, Point3D, Position3D, Ray, TransformationMatrix, Vector3D
from .default_configs import CorneaDefaults

if TYPE_CHECKING:
    from .eye import Eye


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

    def __post_init__(self, center_init: Position3D | None) -> None:
        """Initialize cornea center if provided."""
        if center_init is not None:
            self._center = center_init

    @property
    def center(self) -> Position3D:
        """Get the cornea center position."""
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

    def point_within_cornea(self, p: Position3D, eye: "Eye") -> bool:
        """Tests whether a point lies within the cornea boundaries.

        Uses projection distance calculation to determine if point is within corneal depth.

        Args:
            p: Point to test in local eye coordinates
            eye: Eye object containing apex position and cornea depth

        Returns:
            bool: True if point lies within cornea boundaries, False otherwise

        """
        # Calculate direction from apex to cornea center
        apex_pos = eye.cornea.get_apex_position()
        direction = Vector3D(self.center.x - apex_pos.x, self.center.y - apex_pos.y, self.center.z - apex_pos.z)
        diff = Vector3D(p.x - apex_pos.x, p.y - apex_pos.y, p.z - apex_pos.z)

        # Use dot product for projection distance calculation
        projection_distance = diff.dot(direction) / direction.magnitude()
        return projection_distance < eye.cornea.get_corneal_depth()

    @abstractmethod
    def find_reflection(
        self, light_pos: Position3D, camera_pos: Position3D, eye_transform: TransformationMatrix
    ) -> Point3D | None:
        """Finds position of a glint on the corneal surface."""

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

    @abstractmethod
    def find_refraction_batch(
        self,
        camera_pos: Position3D,
        object_points: np.ndarray,
        n_outside: float,
        n_cornea: float,
        eye_transform: TransformationMatrix,
        n_aqueous: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Corneal points where ``(N, 3)`` object points refract toward ``camera_pos``; returns (points, valid)."""

    def refract_ray_inward(self, ray: Ray, n_outside: float, n_cornea: float, n_aqueous: float) -> Ray | None:
        """Trace a ray arriving from the air inward through the cornea.

        Inverse of find_refraction: a ray is followed from outside the eye, refracted at the anterior
        surface (air -> cornea) and, when use_posterior_surface is enabled, again at the posterior surface
        (cornea -> aqueous). The returned ray continues in the medium behind the last refracting surface.
        Works in eye-local coordinates, where the conic axis is aligned with the Z-axis.

        Args:
            ray: Incoming ray in eye-local coordinates, with its origin outside the eye.
            n_outside: Refractive index outside the cornea (air).
            n_cornea: Refractive index of the cornea.
            n_aqueous: Refractive index of the aqueous humor.

        Returns:
            Refracted ray in eye-local coordinates, or None if the ray does not pass through.

        """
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

        The limbus is where the cornea ends: a reflection or refraction point counts as on the cornea only
        inside it, and the eyelid meets the eye there.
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
        """Calculate the center of the posterior surface based on thickness."""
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

    def find_reflection(
        self, light_pos: Position3D, camera_pos: Position3D, eye_transform: TransformationMatrix
    ) -> Point3D | None:
        """Finds position of a glint on the spherical corneal surface."""
        world_center_homogeneous = eye_transform @ np.array(self.center)
        world_center = Position3D.from_array(world_center_homogeneous)
        return reflections.find_reflection_sphere(light_pos, camera_pos, world_center, self.anterior_radius)

    def find_refraction_batch(
        self,
        camera_pos: Position3D,
        object_points: np.ndarray,
        n_outside: float,
        n_cornea: float,
        eye_transform: TransformationMatrix,
        n_aqueous: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Corneal points where ``(N, 3)`` object points refract toward the camera; returns (points, valid).

        Spherical surfaces are searched in world coordinates; invalid rows hold NaN.
        """
        et = np.asarray(eye_transform)
        camera = np.array([camera_pos.x, camera_pos.y, camera_pos.z])
        world_center = (et @ np.array(self.center))[:3]
        if self.use_posterior_surface:
            world_posterior = (et @ np.array(self.get_posterior_center()))[:3]
            return refraction_batch.find_refraction_dual_sphere_batch(
                camera,
                object_points,
                world_center,
                self.anterior_radius,
                world_posterior,
                self.posterior_radius,
                n_outside,
                n_cornea,
                n_aqueous,
            )
        return refraction_batch.find_refraction_sphere_batch(
            camera, object_points, world_center, self.anterior_radius, n_outside, n_cornea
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

    # Static tilt of the corneal surface relative to the eye optical axis, in degrees, pivoting about the apex.
    # tilt_x_deg rotates the corneal axis about the eye-local x-axis (a vertical tilt: the cornea points up/down);
    # tilt_y_deg rotates about the y-axis (a horizontal tilt). 0 = the corneal axis is aligned with the eye axis.
    # Models corneal misalignment (Navarro et al. 2013, "rotated about three meridians"; Atchison & Smith, Optics
    # of the Human Eye, 2nd ed.). The whole cornea (anterior and posterior surfaces) tilts as a rigid body, so it
    # reorients both the refraction of the pupil and the reflection of the glint.
    tilt_x_deg: float = 0.0
    tilt_y_deg: float = 0.0

    def get_posterior_center(self) -> Position3D:
        """Calculate the center of the posterior surface based on conic geometry and thickness."""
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

    def _tilt_active(self) -> bool:
        """True when the corneal surface is tilted relative to the eye axis."""
        return bool(self.tilt_x_deg or self.tilt_y_deg)

    def _tilt_rotation(self) -> np.ndarray:
        """Rotation R mapping the (un-tilted) cornea frame to eye-local; R.T maps eye-local into the cornea frame.

        The corneal axis is tilted by tilt_x_deg about the eye-local x-axis and tilt_y_deg about the y-axis. Both
        the reflection and the refraction solvers assume the conic axis is the eye-local Z-axis, so a tilt is
        applied by rotating the light/camera/object points into the un-tilted cornea frame (about the apex,
        through which the conic axis passes), solving, and rotating the result back.
        """
        ax, ay = np.radians(self.tilt_x_deg), np.radians(self.tilt_y_deg)
        rx = np.array([[1.0, 0.0, 0.0], [0.0, np.cos(ax), -np.sin(ax)], [0.0, np.sin(ax), np.cos(ax)]])
        ry = np.array([[np.cos(ay), 0.0, np.sin(ay)], [0.0, 1.0, 0.0], [-np.sin(ay), 0.0, np.cos(ay)]])
        return rx @ ry

    def find_reflection(
        self, light_pos: Position3D, camera_pos: Position3D, eye_transform: TransformationMatrix
    ) -> Point3D | None:
        """Finds position of a glint on the outermost surface: the tear surface with a tear film, else the anterior one.

        Transforms light and camera positions into eye-local coordinates where
        the conic axis is aligned with the Z-axis, runs the reflection solver on
        the outermost surface (toric when the lateral coefficients are not symmetric),
        then transforms the result back to world coordinates.
        """
        inv_transform = np.linalg.inv(eye_transform)
        local_light = Position3D.from_array(inv_transform @ np.array([light_pos.x, light_pos.y, light_pos.z, 1.0]))
        local_camera = Position3D.from_array(inv_transform @ np.array([camera_pos.x, camera_pos.y, camera_pos.z, 1.0]))

        if self._tilt_active():
            rot = self._tilt_rotation()
            apex = np.array([self.get_apex_position().x, self.get_apex_position().y, self.get_apex_position().z])
            local_light = Position3D(*((np.array([local_light.x, local_light.y, local_light.z]) - apex) @ rot + apex))
            local_camera = Position3D(
                *((np.array([local_camera.x, local_camera.y, local_camera.z]) - apex) @ rot + apex)
            )

        axx, ayy, axy = self._anterior_lateral_coeffs()
        local_glint = reflections.find_reflection_conic(
            local_light,
            local_camera,
            self._outer_surface_center(),
            self.anterior_radius,
            self.anterior_k,
            axx,
            ayy,
            axy,
        )
        if local_glint is None:
            return None

        if self._tilt_active():
            local_glint = Point3D(*((np.array([local_glint.x, local_glint.y, local_glint.z]) - apex) @ rot.T + apex))

        world_glint = eye_transform @ np.array([local_glint.x, local_glint.y, local_glint.z, 1.0])
        return Point3D(world_glint[0], world_glint[1], world_glint[2])

    def _outer_surface_center(self) -> Position3D:
        """Centre of the outermost surface, the one light reflects off for the glint.

        With a tear film it is the tear surface: the anterior shape shifted forward by the film thickness.
        Without one it is the anterior surface.
        """
        if not self.use_tear_film:
            return self.center
        return Position3D(self.center.x, self.center.y, self.center.z - self.tear_film_thickness)  # toward the apex

    def _refracting_surfaces(self, n_outside: float, n_cornea: float, n_aqueous: float) -> tuple[list, float]:
        """The refracting surfaces of this cornea in its own frame, for the solvers of ``refraction_batch``.

        The surfaces are listed from the pupil outward, each with the refractive index of the medium in front
        of it, followed by the index of the medium the pupil lies in. With the posterior surface these are the
        posterior surface, the anterior surface (toric when the lateral coefficients are not symmetric) and,
        with a tear film, the tear surface: the anterior shape shifted forward by the film thickness. Without
        the posterior surface the anterior surface is the only one, and the pupil lies in the corneal medium.
        """
        center = np.array([self.center.x, self.center.y, self.center.z])
        anterior_shape = (self.anterior_radius, self.anterior_k, *self._anterior_lateral_coeffs())
        if not self.use_posterior_surface:
            return [((center, *anterior_shape), n_outside)], n_cornea
        pc = self.get_posterior_center()
        posterior = (np.array([pc.x, pc.y, pc.z]), self.posterior_radius, self.posterior_k)
        if not self.use_tear_film:
            return [(posterior, n_cornea), ((center, *anterior_shape), n_outside)], n_aqueous
        outer = self._outer_surface_center()
        tear_center = np.array([outer.x, outer.y, outer.z])
        return [
            (posterior, n_cornea),
            ((center, *anterior_shape), self.tear_refractive_index),
            ((tear_center, *anterior_shape), n_outside),
        ], n_aqueous

    def refract_ray_inward(self, ray: Ray, n_outside: float, n_cornea: float, n_aqueous: float) -> Ray | None:
        """Trace a ray arriving from the air inward through the cornea.

        Inverse of find_refraction_batch: the ray crosses the same surfaces in the opposite order (the tear
        film if there is one, the anterior surface with its toric shape, and the posterior surface if it is
        used), in the frame of a tilted cornea. The returned ray continues in the medium behind the last
        surface, in eye-local coordinates.
        """
        origin = np.array([ray.origin.x, ray.origin.y, ray.origin.z], dtype=float)
        direction = np.array([ray.direction.x, ray.direction.y, ray.direction.z], dtype=float)
        stack, n_start = self._refracting_surfaces(n_outside, n_cornea, n_aqueous)
        if not self._tilt_active():
            points, directions, valid = refraction_batch.refract_rays_inward(
                origin[None, :], direction[None, :], stack, n_start
            )
            if not valid[0]:
                return None
            return Ray(origin=Point3D(*points[0]), direction=Direction3D(*directions[0]))

        # The surfaces are those of the un-tilted cornea: the ray is taken into that frame and back.
        rot = self._tilt_rotation()
        apex = np.array([self.get_apex_position().x, self.get_apex_position().y, self.get_apex_position().z])
        points, directions, valid = refraction_batch.refract_rays_inward(
            ((origin - apex) @ rot + apex)[None, :], (direction @ rot)[None, :], stack, n_start
        )
        if not valid[0]:
            return None
        return Ray(
            origin=Point3D(*((points[0] - apex) @ rot.T + apex)), direction=Direction3D(*(directions[0] @ rot.T))
        )

    def find_refraction_batch(
        self,
        camera_pos: Position3D,
        object_points: np.ndarray,
        n_outside: float,
        n_cornea: float,
        eye_transform: TransformationMatrix,
        n_aqueous: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Corneal points where ``(N, 3)`` object points refract toward the camera; returns (points, valid).

        Camera and objects are taken to eye-local coordinates (conic axis on Z), all points are solved
        together, and the results are returned to world. Invalid rows hold NaN.
        """
        et = np.asarray(eye_transform)
        inv = np.linalg.inv(et)
        cam_local = (inv @ np.array([camera_pos.x, camera_pos.y, camera_pos.z, 1.0]))[:3]
        homog = np.column_stack([object_points, np.ones(len(object_points))])
        obj_local = (homog @ inv.T)[:, :3]
        tilt = self._tilt_active()
        if tilt:
            rot = self._tilt_rotation()
            apex = np.array([self.get_apex_position().x, self.get_apex_position().y, self.get_apex_position().z])
            cam_local = (cam_local - apex) @ rot + apex
            obj_local = (obj_local - apex) @ rot + apex
        stack, n_start = self._refracting_surfaces(n_outside, n_cornea, n_aqueous)
        if self.use_posterior_surface:
            local_points, valid = refraction_batch.find_refraction_stack_batch(cam_local, obj_local, stack, n_start)
        else:
            (center, radius, k, axx, ayy, axy), _n_in_front = stack[0]
            local_points, valid = refraction_batch.find_refraction_conic_batch(
                cam_local, obj_local, center, radius, k, n_outside, n_cornea, axx, ayy, axy
            )
        if tilt:
            local_points = (local_points - apex) @ rot.T + apex
        homog_out = np.column_stack([local_points, np.ones(len(local_points))])
        world = (homog_out @ et.T)[:, :3]
        return np.where(valid[:, None], world, np.nan), valid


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
