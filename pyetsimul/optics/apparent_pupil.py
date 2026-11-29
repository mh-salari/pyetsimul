"""The pupil size as a camera sees it through the cornea, and the pupil decentration solved from a camera image."""

from typing import TYPE_CHECKING

import numpy as np

from ..types import Point2D, Position3D
from .pupil_imaging import (
    calculate_pupil_center_from_boundary,
    calculate_pupil_diameter_from_boundary,
    get_pupil_image,
)

if TYPE_CHECKING:
    from ..core.camera import Camera
    from ..core.eye import Eye

_SIZE_ITERATIONS = 50  # most steps in the search for the physical size of an apparent size
_SIZE_TOLERANCE = 1e-10  # the search stops when a step changes the physical diameter by less than this, in mm
_DECENTRATION_ITERATIONS = 12  # most Newton steps in the search for the decentration coefficients
# Largest accepted distance between the shift of the pupil centre that is rendered and the one that was measured.
_DECENTRATION_TOLERANCE = 1e-10
_COEFFICIENT_STEP = 0.005  # change of a coefficient for the finite-difference Jacobian, in mm/mm

# ---------------------------------------------------------------------------
# Corneal magnification and the apparent pupil size
# ---------------------------------------------------------------------------


def _image_span(points: list[Point2D]) -> float:
    """Mean of the width and the height of an outline in the image, in pixels."""
    xs = [p.x for p in points]
    ys = [p.y for p in points]
    return ((max(xs) - min(xs)) + (max(ys) - min(ys))) / 2.0


def corneal_magnification(eye: "Eye", camera: "Camera") -> float:
    """Ratio of the apparent to the physical pupil size of an eye, for a camera.

    The pupil outline is projected to the camera with and without refraction at the cornea, and the ratio of
    the two sizes in the image is returned. It has no unit.

    Args:
        eye: The eye.
        camera: The camera that views the pupil.

    Returns:
        The apparent pupil size divided by the physical pupil size.

    Raises:
        ValueError: If the pupil does not project into the camera image with and without refraction.

    """
    refracted = get_pupil_image(eye, camera, use_refraction=True).boundary_points
    direct = get_pupil_image(eye, camera, use_refraction=False).boundary_points
    if not refracted or not direct:
        raise ValueError("corneal_magnification: pupil did not project into the camera image.")
    return _image_span(refracted) / _image_span(direct)


def set_apparent_pupil_diameter(eye: "Eye", camera: "Camera", diameter: float) -> None:
    """Set the pupil of an eye to the size at which it looks ``diameter`` mm wide to a camera.

    The cornea magnifies the pupil, so the physical pupil is smaller than its apparent size. The magnification
    changes with the pupil size, so the physical size is searched. Each step sets a physical size, measures the
    magnification at that size, and divides ``diameter`` by it. The magnification changes slowly with the size,
    so each step shrinks the change of the diameter by more than ten times.

    When a pupil shape is registered on the eye for ``diameter``, the pupil takes that shape first.

    Args:
        eye: The eye whose pupil is set.
        camera: The camera that the apparent size is measured through.
        diameter: Apparent pupil diameter in mm.

    Raises:
        RuntimeError: If the physical diameter does not settle.

    """
    eye.set_pupil_diameter(diameter)
    physical = float(diameter)
    for _ in range(_SIZE_ITERATIONS):
        eye.resize_pupil(physical)
        updated = diameter / corneal_magnification(eye, camera)
        if abs(updated - physical) <= _SIZE_TOLERANCE:
            eye.resize_pupil(updated)
            return
        physical = updated
    raise RuntimeError(
        f"The physical pupil diameter for an apparent diameter of {diameter} mm did not settle to "
        f"within {_SIZE_TOLERANCE} mm in {_SIZE_ITERATIONS} iterations."
    )


# ---------------------------------------------------------------------------
# Decentration from a camera image
# ---------------------------------------------------------------------------


def _pupil_centre_and_diameter(eye: "Eye", camera: "Camera", center_method: str) -> tuple[np.ndarray, float]:
    """Centre and diameter of the refracted pupil in the camera image, in pixels.

    The diameter is the mean of the two axes of the ellipse fitted to the outline.
    """
    boundary = get_pupil_image(eye, camera, use_refraction=True).boundary_points
    if not boundary:
        raise ValueError("solve_decentration_from_apparent: pupil did not project into the camera image.")
    centre = calculate_pupil_center_from_boundary(boundary, camera.camera_matrix.resolution, center_method)
    diameter = calculate_pupil_diameter_from_boundary(boundary)
    return np.array([centre.x, centre.y]), float(diameter)


def solve_decentration_from_apparent(
    eye: "Eye",
    camera: "Camera",
    image_cx: float,
    image_cy: float,
    apparent_con: float,
    apparent_dil: float,
    target: Position3D | None = None,
    center_method: str = "ellipse",
) -> tuple[float, float]:
    """Eye-local decentration coefficients whose apparent render reproduces a measured image decentration.

    The pupil centre shifts as the pupil changes size. In the camera image that is a displacement of the centre
    for each unit of change of the apparent pupil size. ``image_cx`` and ``image_cy`` are that measured shift
    divided by the change of the apparent pupil diameter (shift of the centre in px over change of the mean
    ellipse axis in px, so without a unit), between the apparent sizes ``apparent_con`` and ``apparent_dil``.

    The decentration is applied as an eye-local offset of the pupil that is proportional to the change of the
    physical diameter. The projection of that offset to the image is not linear over the shift of less than a
    millimetre, so a single linear inversion scales it wrongly by several percent. This function renders the
    pupil at the two apparent sizes, measures the shift of the pupil centre over the change of the diameter,
    and changes the eye-local coefficients by Newton steps until the rendered ratio matches the measured one.

    ``center_method`` must be the method that is later used to read the pupil centre, for example by the gaze
    model. The solve changes the eye: it looks at ``target``, decentration is enabled, the pupil has the size
    ``apparent_dil``, and ``decentration_config`` holds the returned coefficients. When the solve raises, it
    holds the last values tried.

    Args:
        eye: The eye whose decentration coefficients are solved.
        camera: The camera that the apparent decentration was measured in.
        image_cx: Measured image decentration x (shift of the centre in px over change of the diameter in px).
        image_cy: Measured image decentration y.
        apparent_con: First (constricted) apparent pupil diameter in mm.
        apparent_dil: Second (dilated) apparent pupil diameter in mm.
        target: Gaze target at which the decentration was measured. The world origin by default.
        center_method: Pupil centre method ("ellipse", "convex_hull" or "center_of_mass").

    Returns:
        ``(x_coeff, y_coeff)``, the eye-local decentration coefficients.

    Raises:
        RuntimeError: If the rendered ratio does not match the measured one.

    """
    eye.look_at(target if target is not None else Position3D(0.0, 0.0, 0.0))
    eye.decentration_config.enabled = True

    def rendered_ratio(ex: float, ey: float) -> np.ndarray:
        eye.decentration_config.x_coeff, eye.decentration_config.y_coeff = ex, ey
        set_apparent_pupil_diameter(eye, camera, apparent_con)
        con_centre, con_diameter = _pupil_centre_and_diameter(eye, camera, center_method)
        set_apparent_pupil_diameter(eye, camera, apparent_dil)
        dil_centre, dil_diameter = _pupil_centre_and_diameter(eye, camera, center_method)
        return (dil_centre - con_centre) / (dil_diameter - con_diameter)

    measured = np.array([image_cx, image_cy])
    ex, ey = image_cx, image_cy  # the value measured in the image is a good first coefficient
    for _ in range(_DECENTRATION_ITERATIONS):
        current = rendered_ratio(ex, ey)
        residual = measured - current
        if float(np.hypot(*residual)) < _DECENTRATION_TOLERANCE:
            return float(ex), float(ey)
        jacobian = np.column_stack([
            (rendered_ratio(ex + _COEFFICIENT_STEP, ey) - current) / _COEFFICIENT_STEP,
            (rendered_ratio(ex, ey + _COEFFICIENT_STEP) - current) / _COEFFICIENT_STEP,
        ])
        step = np.linalg.solve(jacobian, residual)
        ex, ey = ex + float(step[0]), ey + float(step[1])
    raise RuntimeError(
        f"The decentration coefficients for the measured image decentration ({image_cx}, {image_cy}) did not "
        f"settle to within {_DECENTRATION_TOLERANCE} in {_DECENTRATION_ITERATIONS} iterations."
    )
