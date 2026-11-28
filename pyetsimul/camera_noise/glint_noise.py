"""Glint noise: errors added to the glint positions in a camera image.

Every noise type is a function registered under a name. It takes a random generator and its own parameters,
and returns the error added to one glint, ``(dx, dy)`` in pixels. The built-in types are registered here;
``register_glint_noise`` adds others.
"""

import inspect
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from ..types import Point2D

# Size of a negative eigenvalue, relative to the largest one, that counts as zero.
_EIGENVALUE_ROUNDING = 1e-12

GlintNoiseFunction = Callable[..., tuple[float, float]]

_GLINT_NOISE: dict[str, GlintNoiseFunction] = {}


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------


def register_glint_noise(name: str, function: GlintNoiseFunction, overwrite: bool = False) -> None:
    """Register a glint noise type under ``name``.

    ``function(rng, **params)`` gets a ``numpy.random.Generator`` and the ``params`` of a
    :class:`GlintNoiseConfig`, and returns the error added to one glint, ``(dx, dy)`` in pixels. It raises
    ``ValueError`` for a parameter value it cannot use.

    Raises:
        ValueError: If a noise type is registered under that name already and ``overwrite`` is False.

    """
    if name in _GLINT_NOISE and not overwrite:
        raise ValueError(f"A glint noise type is already registered as {name!r}. Pass overwrite=True to replace it.")
    _GLINT_NOISE[name] = function


def list_glint_noise_types() -> list[str]:
    """Names of the registered glint noise types."""
    return list(_GLINT_NOISE)


def _get_glint_noise(name: str) -> GlintNoiseFunction:
    """The noise function registered under ``name``.

    Raises:
        ValueError: If no noise type is registered under that name.

    """
    if name not in _GLINT_NOISE:
        raise ValueError(f"Unknown glint noise type {name!r}; the registered types are {list_glint_noise_types()}.")
    return _GLINT_NOISE[name]


# ---------------------------------------------------------------------------
# Built-in noise types
# ---------------------------------------------------------------------------


def _check_std(std: float) -> None:
    """Raise ValueError for a standard deviation below 0."""
    if not std >= 0:
        raise ValueError(f"std must be at least 0 pixels, got {std}.")


def gaussian_noise(rng: np.random.Generator, std: float) -> tuple[float, float]:
    """Independent normal errors in x and y, with standard deviation ``std`` pixels."""
    _check_std(std)
    return rng.normal(0.0, std), rng.normal(0.0, std)


def uniform_noise(rng: np.random.Generator, std: float) -> tuple[float, float]:
    """Independent uniform errors in x and y, with standard deviation ``std`` pixels."""
    _check_std(std)
    half_width = std * np.sqrt(3)  # a uniform distribution on [-a, a] has standard deviation a / sqrt(3)
    return rng.uniform(-half_width, half_width), rng.uniform(-half_width, half_width)


def constant_offset_noise(rng: np.random.Generator, offset_x: float, offset_y: float) -> tuple[float, float]:  # noqa: ARG001
    """The same error for every glint: ``offset_x`` and ``offset_y`` pixels."""
    return offset_x, offset_y


def covariance_noise(
    rng: np.random.Generator, mean: list[float], covariance: list[list[float]]
) -> tuple[float, float]:
    """Correlated normal errors with mean ``[mean_x, mean_y]`` pixels and a 2x2 ``covariance`` in pixels squared."""
    mean_array, cov_matrix = np.asarray(mean, dtype=float), np.asarray(covariance, dtype=float)
    if mean_array.shape != (2,):
        raise ValueError("'mean' must be a 2-element list [mean_x, mean_y]")
    if cov_matrix.shape != (2, 2):
        raise ValueError("'covariance' must be a 2x2 matrix [[var_x, cov_xy], [cov_xy, var_y]]")
    eigenvalues = np.linalg.eigvals(cov_matrix)
    # The zero eigenvalue of a singular matrix can round to a small negative number.
    if eigenvalues.min() < -_EIGENVALUE_ROUNDING * np.abs(eigenvalues).max():
        raise ValueError("Covariance matrix must be positive semidefinite")
    dx, dy = rng.multivariate_normal(mean_array, cov_matrix)
    return float(dx), float(dy)


register_glint_noise("gaussian", gaussian_noise)
register_glint_noise("uniform", uniform_noise)
register_glint_noise("constant_offset", constant_offset_noise)
register_glint_noise("covariance", covariance_noise)


# ---------------------------------------------------------------------------
# Configuration and use
# ---------------------------------------------------------------------------


@dataclass
class GlintNoiseConfig:
    """Glint noise of one registered type, with its parameters.

    ``noise_type`` names the type: ``"gaussian"`` (``std``), ``"uniform"`` (``std``), ``"constant_offset"``
    (``offset_x``, ``offset_y``), ``"covariance"`` (``mean``, ``covariance``), or a type added with
    :func:`register_glint_noise`. ``params`` holds the parameters of that type by name, for example
    ``GlintNoiseConfig(noise_type="gaussian", params={"std": 2.0})``. They are checked when the config is
    created: the noise function is called once with a separate random generator.

    The config draws from one random generator. With a seed the sequence of draws is the same in every run;
    without one it differs from run to run.
    """

    noise_type: str
    params: dict[str, object] = field(default_factory=dict)
    seed: int | None = None

    def __post_init__(self) -> None:
        """Check the noise type and its parameters, and start the random draws.

        Raises:
            ValueError: If the type is not registered, a parameter is missing or unknown, a value cannot be
                used, or the noise function does not return an error ``(dx, dy)``.

        """
        function = _get_glint_noise(self.noise_type)
        try:
            inspect.signature(function).bind(None, **self.params)
        except TypeError as error:
            raise ValueError(f"Wrong parameters for glint noise {self.noise_type!r}: {error}.") from error
        if len(function(np.random.default_rng(), **self.params)) != 2:
            raise ValueError(f"Glint noise {self.noise_type!r} must return the error (dx, dy) in pixels.")
        self.restart()

    def restart(self, *stream: int) -> None:
        """Start the sequence of random draws again.

        With a seed, the sequence is the same every time it is started with the same stream numbers, and
        different stream numbers give independent sequences. Dataset generation starts one stream per
        measurement, so the noise of a measurement does not depend on the worker process that takes it.
        Without a seed every start gives a new sequence.
        """
        self._rng = np.random.default_rng(None if self.seed is None else [self.seed, *stream])

    def draw(self) -> tuple[float, float]:
        """The next error to add to a glint, ``(dx, dy)`` in pixels.

        Raises:
            ValueError: If ``noise_type`` has been changed to a type that is not registered.

        """
        return _get_glint_noise(self.noise_type)(self._rng, **self.params)

    def serialize(self) -> dict:
        """Serialize to dictionary representation."""
        params = {
            name: value.tolist() if isinstance(value, np.ndarray) else value for name, value in self.params.items()
        }
        return {"noise_type": self.noise_type, "params": params, "seed": self.seed}

    @classmethod
    def deserialize(cls, data: dict) -> "GlintNoiseConfig":
        """Deserialize from dictionary representation."""
        return cls(noise_type=data["noise_type"], params=data["params"], seed=data["seed"])


def apply_glint_noise(glint_position: Point2D, config: GlintNoiseConfig | None) -> Point2D:
    """Add the next error of ``config`` to a glint position in pixels; without a config, return it unchanged."""
    if config is None:
        return glint_position
    dx, dy = config.draw()
    return Point2D(x=glint_position.x + dx, y=glint_position.y + dy)
