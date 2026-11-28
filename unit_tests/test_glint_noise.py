"""Unit tests for glint noise: the built-in types, the parameter checks and user-registered types."""

import numpy as np
import pytest

from pyetsimul.camera_noise import GlintNoiseConfig, apply_glint_noise, list_glint_noise_types, register_glint_noise
from pyetsimul.types import Point2D


def test_no_noise() -> None:
    """Without a config the glint position is returned unchanged."""
    original_pos = Point2D(10.0, 20.0)
    assert apply_glint_noise(original_pos, None) == original_pos


def test_gaussian_noise() -> None:
    """Gaussian noise moves the glint, and a seed repeats the draws."""
    config = GlintNoiseConfig(noise_type="gaussian", params={"std": 1.0}, seed=42)
    first = apply_glint_noise(Point2D(10.0, 20.0), config)
    config.restart()
    assert apply_glint_noise(Point2D(10.0, 20.0), config) == first
    assert first != Point2D(10.0, 20.0)


def test_uniform_noise_stays_within_its_range() -> None:
    """Uniform noise with standard deviation std stays within std * sqrt(3) of the glint."""
    config = GlintNoiseConfig(noise_type="uniform", params={"std": 1.0}, seed=42)
    for _ in range(200):
        moved = apply_glint_noise(Point2D(0.0, 0.0), config)
        assert abs(moved.x) <= np.sqrt(3)
        assert abs(moved.y) <= np.sqrt(3)


def test_constant_offset_noise() -> None:
    """A constant offset moves every glint by the same amount."""
    config = GlintNoiseConfig(noise_type="constant_offset", params={"offset_x": 5.0, "offset_y": -5.0})
    assert apply_glint_noise(Point2D(10.0, 20.0), config) == Point2D(15.0, 15.0)


def test_covariance_noise_has_its_mean() -> None:
    """Covariance noise averages to its mean over many draws."""
    config = GlintNoiseConfig(
        noise_type="covariance", params={"mean": [1.0, -1.0], "covariance": [[2.0, 0.5], [0.5, 1.5]]}, seed=42
    )
    draws = np.array([config.draw() for _ in range(20000)])
    assert draws.mean(axis=0) == pytest.approx([1.0, -1.0], abs=0.05)


def test_singular_covariance_is_accepted() -> None:
    """A positive semidefinite covariance with a zero eigenvalue is valid."""
    GlintNoiseConfig(noise_type="covariance", params={"mean": [0.0, 0.0], "covariance": [[1.0, 1.0], [1.0, 1.0]]})


@pytest.mark.parametrize(
    ("noise_type", "params", "message"),
    [
        ("gaussian", {}, "Wrong parameters"),  # std missing
        ("gaussian", {"std": 1.0, "offset_x": 2.0}, "Wrong parameters"),  # a parameter of another type
        ("uniform", {"std": -1.0}, "std must be at least 0"),
        ("constant_offset", {"offset_x": 1.0}, "Wrong parameters"),  # offset_y missing
        ("unknown_noise", {}, "Unknown glint noise type"),
        ("covariance", {"mean": [0.0], "covariance": [[1.0, 0.0], [0.0, 1.0]]}, "'mean' must be"),
        ("covariance", {"mean": [0.0, 0.0], "covariance": [[1.0]]}, "'covariance' must be"),
        ("covariance", {"mean": [0.0, 0.0], "covariance": [[-1.0, 0.0], [0.0, 1.0]]}, "positive semidefinite"),
    ],
)
def test_wrong_settings_raise(noise_type: str, params: dict, message: str) -> None:
    """An unknown type, a missing or foreign parameter, or an unusable value raises when the config is created."""
    with pytest.raises(ValueError, match=message):
        GlintNoiseConfig(noise_type=noise_type, params=params)


def test_changed_noise_type_raises_when_drawn() -> None:
    """A noise type changed to an unregistered name raises instead of leaving the glint unchanged."""
    config = GlintNoiseConfig(noise_type="gaussian", params={"std": 1.0})
    config.noise_type = "gausian"
    with pytest.raises(ValueError, match="Unknown glint noise type"):
        apply_glint_noise(Point2D(0.0, 0.0), config)


def test_user_registered_noise() -> None:
    """A noise type registered by the user is used like a built-in one and survives a save and load."""

    def laplace(rng: np.random.Generator, scale: float) -> tuple[float, float]:
        return rng.laplace(0.0, scale), rng.laplace(0.0, scale)

    register_glint_noise("test_laplace", laplace, overwrite=True)
    assert "test_laplace" in list_glint_noise_types()
    config = GlintNoiseConfig(noise_type="test_laplace", params={"scale": 1.5}, seed=7)
    loaded = GlintNoiseConfig.deserialize(config.serialize())
    assert loaded.draw() == config.draw()


def test_registering_a_taken_name_raises() -> None:
    """Registering under the name of a built-in type needs overwrite=True."""
    with pytest.raises(ValueError, match="already registered"):
        register_glint_noise("gaussian", lambda _rng, _std: (0.0, 0.0))
