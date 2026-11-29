"""Optical calculations for eye tracking simulations.

Exports modules for light reflection and refraction physics, supporting ray tracing and pupil/corneal imaging.
"""

from . import glint_size, reflections, refractions, surfaces

__all__ = ["glint_size", "reflections", "refractions", "surfaces"]
