"""Eye-model specification: the optics and anatomy that define how an eye behaves.

An :class:`EyeModel` is an immutable bundle of the cornea, pupil shape, angle kappa, rotation geometry and
gaze conventions -- the *what kind of eye*, separate from the placement and pose held by
:class:`~pyetsimul.core.eye.Eye`. It is frozen; derive a variant with :meth:`EyeModel.copy`.
"""

import copy
from dataclasses import asdict, dataclass, field, fields, replace

from .cornea import ConicCornea, Cornea, SphericalCornea
from .default_configs import EyeAnatomyDefaults
from .off_axis_pupil import OffAxisPupilConfig
from .pupil import RealisticPupilParams
from .pupil_decentration import PupilDecentrationConfig
from .rotation_center import EyeballCenter, RotationCenter, deserialize_rotation_center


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

    # ---------------------------------------------------------------------------
    # Angle kappa (visual-axis offset from the optical axis; magnitudes, signed per eye side)
    # ---------------------------------------------------------------------------
    fovea_displacement: bool = True  # whether the visual axis is offset from the optical axis
    fovea_alpha_deg: float = EyeAnatomyDefaults.FOVEA_ALPHA_DEG  # horizontal kappa magnitude
    fovea_beta_deg: float = EyeAnatomyDefaults.FOVEA_BETA_DEG  # vertical kappa

    # ---------------------------------------------------------------------------
    # Gaze, rotation and eye-fixed surface orientation
    # ---------------------------------------------------------------------------
    # Default look_at method -- how the eye is pointed at a target (look_at can override it per call):
    # "visual_axis" aligns the fovea-to-eye-centre axis to the target; "line_of_sight" aligns the
    # fovea-to-pupil-centre axis, so the eye re-aims as the pupil decentres; "optical_then_kappa" aims the
    # optical axis at the target then post-rotates by angle kappa (the original Böhme 2008 et_simul construction);
    # "optical_axis_target_direction" aims the optical axis along the direction from the rest apex to the target,
    # independent of the target distance (the eyePose convention of gkaModelEye).
    look_at_method: str = "visual_axis"
    torsion_deg: float = 0.0  # extra roll about the axis look_at aims at the target, on top of Listing's law
    # Pupil-plane tilt off the optical axis (deg): a z-shear of the boundary about the pupil centre, so
    # the disc plane tilts instead of lying perpendicular to the optical axis. Eye-fixed (rotates with gaze).
    pupil_tilt_x_deg: float = 0.0
    pupil_tilt_y_deg: float = 0.0
    # Rotation centre the rigid eye pivots about, defaulting to the anatomical Fick centres measured by
    # Fry & Hill: azimuth 14.8 mm / 0.79 mm nasal, elevation 12.2 mm / 0.33 mm superior behind the
    # corneal apex. An EyeballCenter() instead gives a single fixed pivot: the centre of the globe for an eye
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
    # Pupil-centre displacement models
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
