"""Centralized default parameters for PyEtSimul core components.

Defaults for anatomical and hardware parameters.
"""

from dataclasses import dataclass, fields

from pyetsimul.log import info


@dataclass
class EyeAnatomyDefaults:
    """Anatomical parameters based on Böhme et al. 2008, Boff & Lincoln 1988."""

    # From et_simul's eye_make.m (Böhme et al., 2008). Niknahad et al. (2025) measured 24.11 mm (SD 1.47 mm) in
    # 1075 eyes.
    AXIAL_LENGTH: float = 24.75  # mm
    PUPIL_RADIUS: float = 3.0  # mm
    N_AQUEOUS_HUMOR: float = 1.336
    # Anterior corneal apex to pupil plane; value from et_simul's eye_make.m (Böhme et al. 2008)
    ANTERIOR_CHAMBER_DEPTH: float = 3.54  # mm
    # Angles between the visual and the optical axis, from et_simul's eye_look_at.m (Böhme et al., 2008): the
    # visual axis is nasal of and above the optical axis. They put the glint of a fixated light where it was
    # measured from the center of the limbus: 0.43 mm (SD 0.16 mm) nasal and 0.11 mm (SD 0.14 mm) superior in 130
    # eyes (Yang, Thompson & Burns, 2002), and 0.58 mm (SD 0.20 mm) nasal in 50 eyes (Pande & Hillman, 1993).
    FOVEA_ALPHA_DEG: float = 6.0  # deg, horizontal
    FOVEA_BETA_DEG: float = 2.0  # deg, vertical
    EYELID_OPENNESS: float = 1.0


@dataclass
class CorneaDefaults:
    """Corneal parameters from Böhme et al. 2008, Goncharov & Dainty 2007."""

    # Spherical model
    ANTERIOR_RADIUS: float = 7.98  # mm
    POSTERIOR_RADIUS: float = 6.22  # mm
    REFRACTIVE_INDEX: float = 1.376
    THICKNESS: float = 0.55  # mm, central thickness of the Navarro eye (Escudero-Sanz & Navarro 1999)
    CENTER_TO_ROTATION: float = 10.20  # mm

    # Conic model (30-year subject)
    CONIC_ANTERIOR_RADIUS: float = 7.76  # mm
    CONIC_ANTERIOR_K: float = -0.10
    CONIC_POSTERIOR_RADIUS: float = 6.52  # mm
    CONIC_POSTERIOR_K: float = -0.30
    CONIC_THICKNESS: float = 0.55  # mm

    # Limbus: horizontal white-to-white diameter (Niknahad et al. 2025), for every cornea model
    LIMBUS_DIAMETER: float = 12.06  # mm

    # Tear film
    TEAR_FILM_THICKNESS: float = 0.005  # mm (~5 um, Werkmeister et al. 2013)
    TEAR_REFRACTIVE_INDEX: float = 1.336


@dataclass
class CornealTiltDefaults:
    """Tilt of the axis of the anterior cornea from the keratometric axis, for each eye.

    Navarro, González & Hernández (2006) measured 107 eyes (54 right, 53 left) with an Orbscan II topographer.
    Positive temporal turns the cornea's outward axis toward the temple, positive up turns it upward.
    """

    REFERENCE: str = "keratometric_axis"
    # The paper labels the angles nasal, down and up, which names the inward end of the axis. Its apex positions,
    # 0.32 mm temporal of the keratometric axis in both eyes, show that the outward axis turns temporally.
    RIGHT_EYE_TEMPORAL_DEG: float = 2.34  # SD 2.29
    RIGHT_EYE_UP_DEG: float = 0.85  # SD 2.74
    LEFT_EYE_TEMPORAL_DEG: float = 2.37  # SD 2.13
    LEFT_EYE_UP_DEG: float = -0.15  # SD 1.69


@dataclass
class PupilDefaults:
    """Pupil parameters: the shape from Wyatt (1995), the position from Yang, Thompson & Burns (2002)."""

    BOUNDARY_POINTS_ELLIPTICAL: int = 100
    BOUNDARY_POINTS_REALISTIC: int = 360
    NONCIRCULARITY: float = 0.0166
    # Pupil center from the center of the limbus, (nasal, superior) in mm: the mean of 130 eyes in mesopic light,
    # at a pupil diameter of 6.37 mm (SD 0.123 mm and 0.146 mm; Yang, Thompson & Burns, 2002). It was measured in
    # images of the eye, so it is the position of the pupil as seen through the cornea.
    OFFSET_FROM_LIMBUS: tuple[float, float] = (0.148, 0.083)
    N_HARMONICS: int = 6
    REFERENCE_AGE: float = 35.8  # years


@dataclass
class LensDefaults:
    """Crystalline lens parameters that the lens models share."""

    # Equatorial diameter of the lens, measured by MRI in 84 subjects: 9.08 mm (SD 0.41 mm), and 9.1 mm in the
    # model eye of the same paper (Atchison, 2006). The other lens models state no diameter.
    DIAMETER: float = 9.1  # mm


@dataclass
class CameraDefaults:
    """Camera parameters for typical eye tracking configurations."""

    FOCAL_LENGTH: float = 2880.0  # pixels
    PRINCIPAL_POINT_X: float = 640.0  # pixels
    PRINCIPAL_POINT_Y: float = 512.0  # pixels
    RESOLUTION_WIDTH: int = 1280  # pixels
    RESOLUTION_HEIGHT: int = 1024  # pixels
    MEASUREMENT_ERROR: float = 0.0  # pixels


@dataclass
class EyelidDefaults:
    """Size of the eye opening, and how far the lid margins are from the pupil center at each vertical gaze angle."""

    # Width of the eye opening, between the two corners of the eye. Eze et al. (2013) measured 32.8 mm in men and
    # 32.6 mm in women, in 1000 eyes.
    WIDTH: float = 32.7  # mm
    # Distances from the pupil center to the upper and to the lower lid margin at straight gaze, measured in 10
    # people (Mastropietro et al., 2009). The opening is then 10.7 mm high. Eze et al. (2013) measured a height of
    # 10.6 mm and Hall et al. (2011) 10.9 mm.
    UPPER_MARGIN: float = 4.1  # mm
    LOWER_MARGIN: float = 6.6  # mm
    # The same two distances at seven vertical gaze angles, upgaze positive (Mastropietro et al., 2009). The upper
    # distance at -20 degrees and both distances at -10 and +10 degrees are read from Figure 1 of the paper. The
    # text of the paper states the other values.
    GAZE_ANGLES_DEG: tuple[float, ...] = (-30.0, -20.0, -10.0, 0.0, 10.0, 20.0, 30.0)
    UPPER_MARGIN_AT_GAZE: tuple[float, ...] = (3.1, 3.4, 3.85, 4.1, 3.65, 3.13, 2.55)  # mm
    LOWER_MARGIN_AT_GAZE: tuple[float, ...] = (4.8, 5.3, 5.75, 6.6, 7.55, 8.5, 9.0)  # mm


@dataclass
class PupilDecentrationDefaults:
    """Pupil decentration parameters from Wildenmann & Schaeffel (2013).

    Reference: Wildenmann U & Schaeffel F. Variations of pupil centration and their
    effects on video eye tracking. Ophthalmic Physiol Opt 2013, 33, 634-641.

    The coefficients are the shift of the pupil center in eye-local coordinates, in mm per mm of increase
    in pupil diameter. Eye-local +x points to the subject's right, which is temporal for the right eye and
    nasal for the left eye, and +y is superior. The horizontal axis of the paper has the opposite sign
    (positive is nasal in the right eye and temporal in the left eye, its Table 1), so the horizontal slopes
    of its Table 2 are negated here. A dilating pupil moves temporally and inferiorly in both eyes.

    """

    # Right eye (OD): horizontal -0.03±0.07 mm/mm on the paper's axis
    RIGHT_EYE_X_COEFF: float = 0.03  # mm/mm
    RIGHT_EYE_X_STD: float = 0.07  # mm/mm
    # Right eye (OD): vertical -0.04±0.06 mm/mm
    RIGHT_EYE_Y_COEFF: float = -0.04  # mm/mm
    RIGHT_EYE_Y_STD: float = 0.06  # mm/mm

    # Left eye (OS): horizontal +0.03±0.04 mm/mm on the paper's axis
    LEFT_EYE_X_COEFF: float = -0.03  # mm/mm
    LEFT_EYE_X_STD: float = 0.04  # mm/mm
    # Left eye (OS): vertical -0.05±0.12 mm/mm
    LEFT_EYE_Y_COEFF: float = -0.05  # mm/mm
    LEFT_EYE_Y_STD: float = 0.12  # mm/mm

    # Baseline diameter used in the original study
    BASELINE_DIAMETER: float = 4.75  # mm (4.75±0.52 mm at 800 lux)


# ---------------------------------------------------------------------------
# Printing
# ---------------------------------------------------------------------------

ANATOMICAL_DEFAULTS = (
    EyeAnatomyDefaults,
    CorneaDefaults,
    PupilDefaults,
    PupilDecentrationDefaults,
    EyelidDefaults,
    CornealTiltDefaults,
    LensDefaults,
)
HARDWARE_DEFAULTS = (CameraDefaults,)


def pprint_defaults_class(defaults_class: type) -> None:
    """Print every field of one defaults class with its value."""
    info(f"{defaults_class.__name__}:")
    for field in fields(defaults_class):
        info(f"  {field.name}: {getattr(defaults_class, field.name)}")


def pprint_anatomical_defaults() -> None:
    """Print every anatomical default: eye, cornea, pupil, pupil decentration and eyelid."""
    for defaults_class in ANATOMICAL_DEFAULTS:
        pprint_defaults_class(defaults_class)


def pprint_hardware_defaults() -> None:
    """Print every hardware default: the camera."""
    for defaults_class in HARDWARE_DEFAULTS:
        pprint_defaults_class(defaults_class)


def pprint_all_defaults() -> None:
    """Print all default parameters in formatted tables."""
    info("=== PyEtSimul Default Parameters ===")
    pprint_anatomical_defaults()
    info()
    pprint_hardware_defaults()
