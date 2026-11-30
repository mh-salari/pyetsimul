"""Optical calculations for eye tracking simulations.

Exports modules for light reflection and refraction physics, supporting ray tracing and pupil/corneal imaging.
"""

from . import glint_size, gradient_index, reflections, surfaces

__all__ = ["glint_size", "gradient_index", "reflections", "surfaces"]
