"""Eye-model specification: the optics and anatomy that define how an eye behaves.

An :class:`EyeModel` is an immutable bundle of the cornea, pupil shape, angle kappa, rotation geometry and
gaze conventions -- the *what kind of eye*, separate from the placement and pose held by
:class:`~pyetsimul.core.eye.Eye`. It is frozen; derive a variant with :meth:`EyeModel.copy`.
"""

import copy
from dataclasses import asdict, dataclass, field, fields, replace

from ..optics.pupil_imaging import MIN_ELLIPSE_POINTS
from .cornea import ConicCornea, Cornea, SphericalCornea
from .corneal_tilt import CornealTilt, navarro_2006_corneal_tilt
from .default_configs import EyeAnatomyDefaults
from .eye_operations import LOOK_AT_METHODS
from .lens import Goncharov2007Lens, Lens
from .off_axis_pupil import OffAxisPupilConfig
from .pupil import RealisticPupilParams
from .pupil_decentration import PupilDecentrationConfig
from .rotation_center import EyeballCenter, RotationCenter, deserialize_rotation_center

PUPIL_TYPES = ("elliptical", "realistic")
VACUUM_REFRACTIVE_INDEX = 1.0  # no medium has a lower refractive index
# An axis turned this far from the optical axis lies across it; angle kappa and the pupil tilt stay below it.
MAX_ANGLE_DEG = 90.0


@dataclass(frozen=True)
class EyeModel:
    """An immutable eye-model specification.

    Holds the cornea, pupil model, angle kappa, rotation geometry and gaze conventions of an eye. Angle
    kappa and pupil-decentration coefficients are stored as *magnitudes*; their sign is applied per eye
    side by the placed :class:`~pyetsimul.core.eye.Eye` via its ``which_eye``.

    Frozen: build a new model rather than mutating fields. :meth:`copy` returns a copy with fields changed.
    """

    # ---------------------------------------------------------------------------
    # Cornea and ocular anatomy
    # ---------------------------------------------------------------------------
    cornea: SphericalCornea | ConicCornea = field(default_factory=ConicCornea)
    axial_length: float = EyeAnatomyDefaults.AXIAL_LENGTH  # total axial length of the eye (mm)
    n_aqueous_humor: float = EyeAnatomyDefaults.N_AQUEOUS_HUMOR  # index of the medium behind the cornea
    # Distance on the optical axis from the anterior corneal apex to the pupil plane (mm): the external anterior
    # chamber depth. With a cornea that has scale_with_radius, it scales with the corneal radius.
    anterior_chamber_depth: float = EyeAnatomyDefaults.ANTERIOR_CHAMBER_DEPTH
    # Tilt of the cornea's axis from a reference axis of the eye, for each eye: by default the mean that Navarro,
    # González & Hernández (2006) measured from the keratometric axis.
    cornea_tilt: CornealTilt = field(default_factory=navarro_2006_corneal_tilt)
    # The crystalline lens, or None for an eye without one. Its front vertex lies at the anterior chamber depth.
    # The default is the balanced gradient-index lens for age 30 of Goncharov & Dainty (2007). The default cornea
    # comes from the same paper.
    lens: Lens | None = field(default_factory=Goncharov2007Lens)

    # ---------------------------------------------------------------------------
    # Angle kappa (visual-axis offset from the optical axis; magnitudes, signed per eye side)
    # ---------------------------------------------------------------------------
    fovea_displacement: bool = True  # whether the visual axis is offset from the optical axis
    fovea_alpha_deg: float = EyeAnatomyDefaults.FOVEA_ALPHA_DEG  # horizontal kappa magnitude: visual axis nasal
    fovea_beta_deg: float = EyeAnatomyDefaults.FOVEA_BETA_DEG  # vertical kappa: positive is visual axis upward

    # ---------------------------------------------------------------------------
    # Gaze, rotation and eye-fixed surface orientation
    # ---------------------------------------------------------------------------
    # Default look_at method -- how the eye is pointed at a target (look_at can override it per call):
    # "visual_axis" aligns the fovea-to-eye-center axis to the target; "line_of_sight" aligns the
    # fovea-to-pupil-center axis, so the eye re-aims as the pupil decenters; "optical_then_kappa" aims the
    # optical axis at the target then post-rotates by angle kappa (the original Böhme 2008 et_simul construction);
    # "optical_axis_target_direction" aims the optical axis along the direction from the rest apex to the target,
    # independent of the target distance (the eyePose convention of gkaModelEye).
    look_at_method: str = "visual_axis"
    torsion_deg: float = 0.0  # extra roll about the axis look_at aims at the target, on top of Listing's law
    # Pupil-plane tilt off the optical axis (deg): a z-shear of the boundary about the pupil center, so
    # the disc plane tilts instead of lying perpendicular to the optical axis. Eye-fixed (rotates with gaze).
    pupil_tilt_x_deg: float = 0.0
    pupil_tilt_y_deg: float = 0.0
    # Rotation center the rigid eye pivots about, defaulting to the anatomical Fick centers measured by
    # Fry & Hill: azimuth 14.8 mm / 0.79 mm nasal, elevation 12.2 mm / 0.33 mm superior behind the
    # corneal apex. An EyeballCenter() instead gives a single fixed pivot: the center of the globe for an eye
    # whose origin is its corneal apex, the eye-local origin under the "center" placement convention.
    rotation_center: EyeballCenter | RotationCenter = field(
        default_factory=lambda: RotationCenter(
            horizontal_depth_mm=14.8,
            vertical_depth_mm=12.2,
            horizontal_nasal_mm=0.79,
            vertical_superior_mm=0.33,
            fick=True,
        )
    )

    # ---------------------------------------------------------------------------
    # Pupil-center displacement models
    # ---------------------------------------------------------------------------
    decentration_config: PupilDecentrationConfig = field(default_factory=PupilDecentrationConfig)
    off_axis_pupil: OffAxisPupilConfig = field(default_factory=OffAxisPupilConfig)

    # ---------------------------------------------------------------------------
    # Pupil shape and default size
    # ---------------------------------------------------------------------------
    pupil_type: str = "elliptical"  # "elliptical" (default) or "realistic"
    default_pupil_diameter: float = 2.0 * EyeAnatomyDefaults.PUPIL_RADIUS  # default (nominal) diameter (mm)
    pupil_boundary_points: int | None = None  # boundary point count (uses the pupil's own default if None)
    pupil_random_seed: int | None = None  # seed for the realistic pupil (None = random)
    realistic_pupil_params: RealisticPupilParams | None = None  # full realistic-pupil params (overrides seed)

    # ---------------------------------------------------------------------------
    # Eyelid
    # ---------------------------------------------------------------------------
    eyelid_enabled: bool = False

    # ---------------------------------------------------------------------------
    # Validation
    # ---------------------------------------------------------------------------

    def __post_init__(self) -> None:
        """Check the model's own fields when it is built.

        Raises:
            ValueError: If a field has a value no eye can have, or a setting that the model would ignore.

        """
        self._check_anatomy()
        self._check_gaze()
        self._check_pupil()

    def _check_anatomy(self) -> None:
        """The axial length, the aqueous humor index and the pupil depth must describe a possible eye."""
        if not self.axial_length > 0:
            raise ValueError(f"axial_length must be above 0 mm, got {self.axial_length}.")
        if not self.n_aqueous_humor >= VACUUM_REFRACTIVE_INDEX:
            raise ValueError(
                f"n_aqueous_humor is a refractive index and must be at least 1, got {self.n_aqueous_humor}."
            )
        if not isinstance(self.cornea_tilt, CornealTilt):
            raise TypeError(f"cornea_tilt must be a CornealTilt, got {type(self.cornea_tilt).__name__}.")
        depth = self.anterior_chamber_depth * self.cornea.scale_factor
        if not self.cornea.thickness < depth < self.axial_length:
            raise ValueError(
                f"anterior_chamber_depth must place the pupil behind the back of the cornea ({self.cornea.thickness} mm) "
                f"and in front of the back of the eye ({self.axial_length} mm), got {depth} mm."
            )
        if self.lens is None:
            return
        if not isinstance(self.lens, Lens):
            raise TypeError(f"lens must be a Lens or None, got {type(self.lens).__name__}.")
        back_of_lens = depth - self.lens.forward_shift + self.lens.thickness
        if not (self.lens.forward_shift < depth - self.cornea.thickness and back_of_lens < self.axial_length):
            raise ValueError(
                f"The lens must lie behind the back of the cornea ({self.cornea.thickness} mm) and in front of the "
                f"back of the eye ({self.axial_length} mm). Its front vertex is at {depth - self.lens.forward_shift} mm "
                f"and its back vertex at {back_of_lens} mm."
            )

    def _check_gaze(self) -> None:
        """Angle kappa must stay below 90 degrees, and the look-at method must be a known one."""
        if not 0 <= self.fovea_alpha_deg < MAX_ANGLE_DEG:
            raise ValueError(
                f"fovea_alpha_deg is a magnitude (the sign comes from which eye) and must be at least 0 and below "
                f"{MAX_ANGLE_DEG} degrees, got {self.fovea_alpha_deg}."
            )
        if not -MAX_ANGLE_DEG < self.fovea_beta_deg < MAX_ANGLE_DEG:
            raise ValueError(
                f"fovea_beta_deg must be between -{MAX_ANGLE_DEG} and {MAX_ANGLE_DEG} degrees, got {self.fovea_beta_deg}."
            )
        if self.look_at_method not in LOOK_AT_METHODS:
            raise ValueError(f"look_at_method must be one of {LOOK_AT_METHODS}, got {self.look_at_method!r}.")

    def _check_pupil(self) -> None:
        """The pupil type, size, boundary point count and tilt must be possible, and no setting may go unused."""
        if self.pupil_type not in PUPIL_TYPES:
            raise ValueError(f"pupil_type must be one of {PUPIL_TYPES}, got {self.pupil_type!r}.")
        if not self.default_pupil_diameter > 0:
            raise ValueError(f"default_pupil_diameter must be above 0 mm, got {self.default_pupil_diameter}.")
        if self.pupil_boundary_points is not None and not self.pupil_boundary_points >= MIN_ELLIPSE_POINTS:
            raise ValueError(
                f"pupil_boundary_points must be at least {MIN_ELLIPSE_POINTS}, the fewest that determine an ellipse, "
                f"got {self.pupil_boundary_points}."
            )
        for name in ("pupil_tilt_x_deg", "pupil_tilt_y_deg"):
            tilt = getattr(self, name)
            if not -MAX_ANGLE_DEG < tilt < MAX_ANGLE_DEG:
                raise ValueError(f"{name} must be between -{MAX_ANGLE_DEG} and {MAX_ANGLE_DEG} degrees, got {tilt}.")
        realistic_settings = [
            name for name in ("pupil_random_seed", "realistic_pupil_params") if getattr(self, name) is not None
        ]
        if realistic_settings and self.pupil_type != "realistic":
            raise ValueError(
                f"{' and '.join(realistic_settings)} only shape a realistic pupil, but pupil_type is "
                f"{self.pupil_type!r}."
            )
        if len(realistic_settings) > 1:
            raise ValueError(
                "Give pupil_random_seed or realistic_pupil_params, not both: the parameters already fix the shape "
                "that the seed would draw."
            )

    def copy(self, **overrides: object) -> "EyeModel":
        """Return a copy of this model with the given fields changed (the model itself is frozen).

        The copy holds the same cornea and config objects as this model, except those given as overrides.
        """
        return replace(self, **overrides)

    def with_parameter(self, path: str, value: object) -> "EyeModel":
        """Return a copy of this model with one parameter changed, named by a path.

        The path is a field of the model (``"fovea_alpha_deg"``), or a field and an attribute of the object
        it holds, joined by a dot (``"cornea.anterior_k"``). For the second form the copy holds its own copy
        of that object, so this model and its cornea stay as they are.

        Raises:
            AttributeError: If the path names no field of the model, or no attribute of the field's object.

        """
        name, _, attribute = path.partition(".")
        if name not in {model_field.name for model_field in fields(self)}:
            raise AttributeError(f"EyeModel has no field {name!r} (parameter path {path!r}).")
        if not attribute:
            return replace(self, **{name: value})
        part = copy.deepcopy(getattr(self, name))
        if not hasattr(part, attribute):
            raise AttributeError(f"{type(part).__name__} has no attribute {attribute!r} (parameter path {path!r}).")
        setattr(part, attribute, value)
        return replace(self, **{name: part})

    def serialize(self) -> dict:
        """Serialize to dictionary representation: every field, with the objects it holds as dictionaries."""
        data = {model_field.name: getattr(self, model_field.name) for model_field in fields(self)}
        data["cornea"] = self.cornea.serialize()
        data["cornea_tilt"] = self.cornea_tilt.serialize()
        data["lens"] = None if self.lens is None else self.lens.serialize()
        data["rotation_center"] = self.rotation_center.serialize()
        data["decentration_config"] = self.decentration_config.serialize()
        data["off_axis_pupil"] = self.off_axis_pupil.serialize()
        if self.realistic_pupil_params is not None:
            data["realistic_pupil_params"] = asdict(self.realistic_pupil_params)
        return data

    @classmethod
    def deserialize(cls, data: dict) -> "EyeModel":
        """Deserialize from dictionary representation."""
        values = {model_field.name: data[model_field.name] for model_field in fields(cls)}
        values["cornea"] = Cornea.deserialize(data["cornea"])
        values["cornea_tilt"] = CornealTilt.deserialize(data["cornea_tilt"])
        values["lens"] = None if data["lens"] is None else Lens.deserialize(data["lens"])
        values["rotation_center"] = deserialize_rotation_center(data["rotation_center"])
        values["decentration_config"] = PupilDecentrationConfig.deserialize(data["decentration_config"])
        values["off_axis_pupil"] = OffAxisPupilConfig.deserialize(data["off_axis_pupil"])
        if data["realistic_pupil_params"] is not None:
            values["realistic_pupil_params"] = RealisticPupilParams(**data["realistic_pupil_params"])
        return cls(**values)


# ---------------------------------------------------------------------------
# Named eye-model registry
# ---------------------------------------------------------------------------
_EYE_MODELS: dict[str, EyeModel] = {}


def register_eye_model(name: str, model: EyeModel, overwrite: bool = False) -> None:
    """Register a copy of ``model`` under ``name`` so it can be retrieved by name (matched case-insensitively).

    Raises:
        ValueError: If a model is registered under that name already and ``overwrite`` is False.

    """
    registered = next((existing for existing in _EYE_MODELS if existing.casefold() == name.casefold()), None)
    if registered is not None:
        if not overwrite:
            raise ValueError(
                f"An eye model is already registered as {registered!r}. Pass overwrite=True to replace it."
            )
        del _EYE_MODELS[registered]
    _EYE_MODELS[name] = copy.deepcopy(model)


def get_eye_model(name: str) -> EyeModel:
    """Return a copy of the eye model registered under ``name`` (matched case-insensitively).

    Changing the returned model, or the cornea and configs it holds, leaves the registered model as it is.
    """
    for registered, model in _EYE_MODELS.items():
        if registered.casefold() == name.casefold():
            return copy.deepcopy(model)
    available = ", ".join(_EYE_MODELS) or "(none registered)"
    raise KeyError(f"Unknown eye model {name!r}; registered models: {available}")


def list_eye_models() -> list[str]:
    """Return the names of the registered eye models, in registration order."""
    return list(_EYE_MODELS)
