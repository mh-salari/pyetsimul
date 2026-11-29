"""Where an object inside the eye appears to a camera through the cornea."""

from typing import TYPE_CHECKING

from ..types import Position3D, TransformationMatrix

if TYPE_CHECKING:
    from ..core.cornea import Cornea


def find_refraction_point(
    cornea: "Cornea",
    eye_transform: TransformationMatrix,
    camera_position: Position3D,
    object_position: Position3D,
    n_aqueous: float,
) -> Position3D | None:
    """Computes observed position of intraocular objects through corneal refraction.

    Pure function that calculates where camera observes intraocular object through corneal refraction.
    Determines corneal surface point where object ray refracts to camera.

    Note: This function does not check corneal boundaries - that should be done by the caller
    if needed (e.g., using Eye.point_within_cornea()).

    Args:
        cornea: Cornea object with find_refraction method
        eye_transform: Eye transformation matrix
        camera_position: Camera position (Position3D)
        object_position: Object position inside eye (Position3D)
        n_aqueous: Refractive index of the aqueous humor (used only by the two-surface corneal path)

    Returns:
        Position3D on corneal surface where refraction occurs, or None if no solution exists

    """
    # Find refraction point on corneal surface using cornea's refraction method
    refraction_point = cornea.find_refraction(
        camera_position,
        object_position,
        1.0,  # Air refractive index
        cornea.refractive_index,
        eye_transform,
        n_aqueous,
    )

    return None if refraction_point is None else refraction_point.to_position3d()
