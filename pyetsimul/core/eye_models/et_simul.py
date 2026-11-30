"""The original et_simul eye, reproducing the 2008 et_simul MATLAB reference."""

from ..cornea import SphericalCornea
from ..corneal_tilt import CornealTilt
from ..eye_model import EyeModel, register_eye_model
from ..off_axis_pupil import OffAxisPupilConfig
from ..pupil_decentration import PupilDecentrationConfig
from ..rotation_center import EyeballCenter

# Spherical cornea, anterior radius 7.98 mm; single anterior-surface refraction (air -> cornea 1.376).
# "center" placement fixes the curvature center via CENTER_TO_ROTATION, and scale_with_radius rescales
# the eye dimensions with the corneal radius -- together reproducing the 2008 et_simul MATLAB geometry
# this model is validated against: apex -12.33 mm, curvature center -4.35 mm, and the radius-scaled
# values for non-default corneas.
_CORNEA = SphericalCornea(
    anterior_radius=7.98,
    refractive_index=1.376,
    use_posterior_surface=False,
    placement_convention="center",
    scale_with_radius=True,
)
# eye_make.m places the limbus 3.54 mm behind the apex (Böhme et al. 2008); here it is the width of this
# cornea at that depth, which scales with the corneal radius like the depth does.
_CORNEA.limbus_diameter = _CORNEA.diameter_at_depth(3.54)
# Value from et_simul's eye_make.m (Böhme et al., 2008). The paper does not give this value or its source.
_CORNEA.thickness = 1.15  # mm

ET_SIMUL = EyeModel(
    cornea=_CORNEA,
    axial_length=24.75,  # mm
    n_aqueous_humor=1.336,
    anterior_chamber_depth=3.54,  # mm, scaled with the corneal radius
    # et_simul's eye_make.m keeps the cornea on the optical axis.
    cornea_tilt=CornealTilt("optical_axis", 0.0, 0.0, 0.0, 0.0),
    lens=None,  # et_simul has no lens
    fovea_displacement=True,
    fovea_alpha_deg=6.0,  # horizontal kappa
    fovea_beta_deg=2.0,  # vertical kappa
    look_at_method="optical_then_kappa",  # the original et_simul look-at
    torsion_deg=0.0,
    pupil_tilt_x_deg=0.0,
    pupil_tilt_y_deg=0.0,
    rotation_center=EyeballCenter(),  # single fixed pivot at the eye-local origin
    decentration_config=PupilDecentrationConfig(enabled=False),  # no size-dependent pupil decentration
    off_axis_pupil=OffAxisPupilConfig(enabled=False),  # no static off-axis pupil
    pupil_type="elliptical",
    default_pupil_diameter=6.0,  # 3 mm pupil radius
    pupil_boundary_points=None,
    pupil_random_seed=None,
    realistic_pupil_params=None,
    eyelid_enabled=False,
)

register_eye_model("et_simul", ET_SIMUL)
