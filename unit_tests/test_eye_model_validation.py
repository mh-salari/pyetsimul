"""Unit tests for the checks an EyeModel runs on its own fields when it is built."""

import pytest

from pyetsimul.core.eye_model import EyeModel, get_eye_model, list_eye_models
from pyetsimul.core.pupil import RealisticPupilParams


@pytest.mark.parametrize("name", list_eye_models())
def test_registered_eye_models_pass_the_checks(name: str) -> None:
    """Every registered eye model is a valid model."""
    model = get_eye_model(name)
    assert model.copy() == model


@pytest.mark.parametrize(
    "fields",
    [
        {"axial_length": 0.0},
        {"n_aqueous_humor": 0.9},
        {"anterior_chamber_depth": 0.3},  # inside the 0.55 mm cornea
        {"anterior_chamber_depth": 30.0},  # behind the back of the 24.75 mm eye
        {"fovea_alpha_deg": -5.0},  # a magnitude; the sign comes from which eye
        {"fovea_alpha_deg": 90.0},
        {"fovea_beta_deg": -90.0},
        {"look_at_method": "visual axis"},
        {"pupil_type": "round"},
        {"default_pupil_diameter": 0.0},
        {"pupil_boundary_points": 4},
        {"pupil_tilt_x_deg": 90.0},
        {"pupil_tilt_y_deg": -95.0},
        {"pupil_random_seed": 1},  # the default pupil is elliptical
        {"realistic_pupil_params": RealisticPupilParams(random_seed=1)},
        {"pupil_type": "realistic", "pupil_random_seed": 1, "realistic_pupil_params": RealisticPupilParams()},
    ],
)
def test_impossible_or_unused_values_raise(fields: dict) -> None:
    """A field with a value no eye can have, or a setting the model would ignore, raises ValueError."""
    with pytest.raises(ValueError, match=next(iter(fields)) if len(fields) == 1 else "not both"):
        EyeModel(**fields)


def test_possible_values_build() -> None:
    """Values at the edge of what is allowed build a model."""
    EyeModel(
        fovea_alpha_deg=0.0,
        fovea_beta_deg=-3.0,
        pupil_boundary_points=5,
        pupil_type="realistic",
        pupil_random_seed=1,
        anterior_chamber_depth=2.0,
    )


def test_copy_runs_the_checks() -> None:
    """A copy with a changed field is checked like a new model."""
    with pytest.raises(ValueError, match="axial_length"):
        EyeModel().copy(axial_length=-1.0)
