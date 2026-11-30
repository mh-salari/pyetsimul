"""Side-on cross-section of a model eye: corneal profile, optical and visual axes, and the key centers.

A 2D schematic of an eye's optical and geometric parameters in the eye's own frame, with the corneal apex at
the origin and the optical axis along x. It draws the corneal profile (anterior, plus the posterior surface and
tear film for two-surface corneas) turned by the corneal tilt, the pupil aperture, the sclera meeting the
cornea at the limbus, the crystalline lens, the apex, pupil, corneal-center and rotation-center positions along the
optical axis, and the visual axis tilted from the optical axis by the horizontal angle kappa toward the fovea. All geometry is read
from the eye, so the figure adapts when its parameters change.
"""

from collections.abc import Callable
from typing import TYPE_CHECKING

import matplotlib.pyplot as plt
import numpy as np

from ..optics.gradient_index import GradientIndex

if TYPE_CHECKING:
    from matplotlib.axes import Axes

    from ..core import Eye

# Default color per drawn element; the apex, pupil, corneal center and rotation center each get their own hue
# so they read as separate dots alongside the axes. Pass colors={...} to override any subset; "visual_axis"
# also colors the fovea it ends at.
DEFAULT_COLORS = {
    "cornea": "black",
    "posterior_cornea": "0.45",
    "tear_film": "#5DADE2",
    "sclera": "0.45",
    "iris": "#7B4AA0",
    "lens": "#B9770E",
    "optical_axis": "black",
    "visual_axis": "#16A085",
    "apex": "#E67E22",
    "pupil": "#2980B9",
    "corneal_center": "#C0392B",
    "rotation_center": "#27AE60",
}


def _conic_sag(r: np.ndarray, radius: float, k: float) -> np.ndarray:
    """Depth into the eye of a conic surface (apex curvature ``radius``, conic ``k``) at radial distance r."""
    return r**2 / (radius * (1 + np.sqrt(1 - (1 + k) * (r / radius) ** 2)))


def _turn(depth: np.ndarray | float, lateral: np.ndarray | float, angle: float, pivot_depth: float) -> tuple:
    """Points (depth, lateral) of the slice rotated by ``angle`` radians about the point ``pivot_depth`` on the axis.

    A positive angle turns the inward axis toward temporal, so a point in front of the pivot moves nasally.
    """
    c, s = np.cos(angle), np.sin(angle)
    return pivot_depth + (depth - pivot_depth) * c - lateral * s, (depth - pivot_depth) * s + lateral * c


def _circle_through(
    p1: tuple[float, float], p2: tuple[float, float], p3: tuple[float, float]
) -> tuple[np.ndarray, float]:
    """Center and radius of the circle through three points of the slice."""
    (x1, y1), (x2, y2), (x3, y3) = p1, p2, p3
    a = np.array([[x2 - x1, y2 - y1], [x3 - x1, y3 - y1]])
    b = 0.5 * np.array([x2**2 - x1**2 + y2**2 - y1**2, x3**2 - x1**2 + y3**2 - y1**2])
    center = np.linalg.solve(a, b)
    return center, float(np.hypot(x1 - center[0], y1 - center[1]))


# Lines of equal refractive index inside a gradient-index lens are drawn at multiples of this step.
_INDEX_CONTOUR_STEP = 0.01
# Number of sample points across the lens and along its axis for the lens outline and the index contours.
_LENS_SAMPLES_ACROSS = 241
_LENS_SAMPLES_ALONG = 241


def _draw_lens(ax: "Axes", eye: "Eye", depth: Callable[[float], float], color: str) -> None:
    """Draw the crystalline lens of the eye in the horizontal plane through the axis of the eye.

    The front and the back surface form the outline, which is closed at the lens edge. The inner surfaces are
    thin dotted lines. In a gradient-index lens, lines of equal refractive index are drawn at multiples of
    ``_INDEX_CONTOUR_STEP``. The lens is found by sending lines along the axis of the eye through the plane, so a
    tilt or a decentration of the lens shows in the drawing.
    """
    surfaces, indices = eye.lens_surfaces, eye.lens_refractive_indices
    temporal_sign = -1.0 if eye.which_eye == "left" else 1.0
    half_width = eye.lens.diameter / 2.0 + abs(eye.lens.decentration_nasal_mm)
    x = np.linspace(-half_width, half_width, _LENS_SAMPLES_ACROSS)
    start_z = surfaces[0].intersect(np.zeros((1, 3)), np.array([[0.0, 0.0, 1.0]]))[0][0, 2] - 5.0
    origins = np.column_stack([x, np.zeros_like(x), np.full_like(x, start_z)])
    along_axis = np.tile([0.0, 0.0, 1.0], (len(x), 1))
    crossings = []
    for surface in surfaces:
        points, meets = surface.intersect(origins, along_axis)
        crossings.append(np.where(meets, points[:, 2], np.nan))
    crossings = np.array(crossings)
    inside = np.all(np.isfinite(crossings[[0, -1]]), axis=0)
    lateral = temporal_sign * x

    def plot_surface(z: np.ndarray, **style: object) -> None:
        ax.plot([depth(value) for value in z[inside]], lateral[inside], color=color, **style)

    plot_surface(crossings[0], lw=1.2)
    plot_surface(crossings[-1], lw=1.2)
    for edge in (np.flatnonzero(inside)[0], np.flatnonzero(inside)[-1]):
        ax.plot([depth(crossings[0, edge]), depth(crossings[-1, edge])], [lateral[edge]] * 2, color=color, lw=1.2)
    for inner in crossings[1:-1]:
        plot_surface(inner, lw=0.6, ls=":")

    if not any(isinstance(index, GradientIndex) for index in indices):
        return
    z = np.linspace(np.nanmin(crossings[0]), np.nanmax(crossings[-1]), _LENS_SAMPLES_ALONG)
    grid_x, grid_z = np.meshgrid(x, z)
    values = np.full(grid_x.shape, np.nan)
    for part, index in enumerate(indices):
        within = inside & (grid_z >= crossings[part]) & (grid_z < crossings[part + 1])
        points = np.column_stack([grid_x[within], np.zeros(within.sum()), grid_z[within]])
        values[within] = index.index(points) if isinstance(index, GradientIndex) else index
    lowest, highest = np.nanmin(values), np.nanmax(values)
    first = np.ceil(lowest / _INDEX_CONTOUR_STEP) * _INDEX_CONTOUR_STEP
    levels = np.arange(first, highest, _INDEX_CONTOUR_STEP)
    if len(levels) > 0:
        ax.contour(
            np.vectorize(depth)(grid_z),
            temporal_sign * grid_x,
            values,
            levels=levels,
            colors=color,
            linewidths=0.5,
            alpha=0.55,
        )


def plot_eye_cross_section(
    eye: "Eye", ax: "Axes | None" = None, *, colors: "dict[str, str] | None" = None, legend: bool = True
) -> "Axes":
    """Draw a horizontal cross-section of the eye along the optical axis.

    The optical axis runs along x with the corneal apex at 0; the visual axis runs through the eyeball center,
    tilted by the horizontal angle kappa (alpha), and ends at the fovea, so the vertical kappa (beta) is out of
    this plane. The
    anterior cornea is always drawn; the posterior cornea and tear film appear for two-surface corneas. The
    cornea is turned about its center of curvature by the horizontal part of the corneal tilt; its vertical
    part is out of this plane too. The apex, pupil, corneal center and rotation center are marked along the
    optical axis. The eye's current pose is not used: the schematic is in the eye's own frame, so it needs no
    prior ``look_at``.

    Args:
        eye: Eye whose model geometry is drawn.
        ax: Axis to draw on; a new figure and axis are created if None.
        colors: Override the color of any subset of elements, keyed by the names in ``DEFAULT_COLORS``;
            unknown keys raise ``ValueError``.
        legend: Whether to label and show the optical/visual-axis legend.

    Returns:
        The axis drawn on.

    """
    overrides = colors if colors is not None else {}
    unknown = set(overrides) - set(DEFAULT_COLORS)
    if unknown:
        raise ValueError(f"Unknown color keys {sorted(unknown)}; valid keys are {sorted(DEFAULT_COLORS)}")
    color = {**DEFAULT_COLORS, **overrides}

    if ax is None:
        _, ax = plt.subplots(figsize=(9, 5))

    cornea = eye.cornea
    radius = cornea.anterior_radius
    k = cornea.anterior_k
    apex_z = cornea.apex_position.z
    axial = eye.model.axial_length

    def depth(z: float) -> float:
        return abs(z - apex_z)

    # Turn of the cornea's inward axis in this slice, from the optical axis toward temporal. Temporal is +x
    # for the right eye and -x for the left eye.
    inward = cornea.trans[:3, :3] @ np.array([0.0, 0.0, 1.0])
    tilt = np.arctan2((-1.0 if eye.which_eye == "left" else 1.0) * inward[0], inward[2])

    acd = depth(eye.pupil.pos_pupil.z)
    rot_depth = eye.rotation_center_depth_mm
    pupil_d = eye.model.default_pupil_diameter

    # The cornea is a steep cap that ends at the limbus, about one corneal depth back; limbus_r, its half-width
    # there, sets the size of the iris and the labels. In this slice the limbus edge on the temporal and on the
    # nasal side each lie at their own distance from the cornea's axis, which differ when the cornea is tilted;
    # temporal is phi = 0 in the cornea's own frame for the right eye and phi = pi for the left. The globe is the
    # circle through the two limbus edges and the retina (one axial length back on the optical axis), so its
    # anterior pole sits behind the apex, the cornea protrudes, and the two join.
    limbus_depth = cornea.corneal_depth
    limbus_r = np.sqrt(max(0.0, 2 * radius * limbus_depth - (1 + k) * limbus_depth**2))
    if 1 + k > 0:
        limbus_r = min(limbus_r, 0.999 * radius / np.sqrt(1 + k))  # stay within the conic's valid radius
    temporal_phi = np.pi if eye.which_eye == "left" else 0.0
    limbus_temporal, limbus_nasal = cornea.limbus_ring_radius(np.array([temporal_phi, temporal_phi + np.pi]))
    limbus_upper = _turn(_conic_sag(limbus_temporal, radius, k), limbus_temporal, tilt, radius)
    limbus_lower = _turn(_conic_sag(limbus_nasal, radius, k), -limbus_nasal, tilt, radius)
    globe_center, globe_r = _circle_through(limbus_upper, limbus_lower, (axial, 0.0))

    r = np.linspace(-limbus_nasal, limbus_temporal, 220)
    ax.plot(*_turn(_conic_sag(r, radius, k), r, tilt, radius), color=color["cornea"], lw=2.0)
    if cornea.use_posterior_surface:  # back of the cornea (two-surface models only)
        pr, pk = cornea.posterior_radius, cornea.posterior_k
        pa = depth(cornea.posterior_center.z - pr / (1 + pk))
        rp = np.linspace(-limbus_r * 0.85, limbus_r * 0.85, 200)
        ax.plot(*_turn(pa + _conic_sag(rp, pr, pk), rp, tilt, radius), color=color["posterior_cornea"], lw=1.2, ls=":")
        ax.annotate(
            "posterior cornea",
            _turn(pa + 0.8, limbus_r * 0.55, tilt, radius),
            xytext=(pa + 4.0, limbus_r + 0.6),
            fontsize=7,
            color=color["posterior_cornea"],
            arrowprops={"arrowstyle": "-", "color": color["posterior_cornea"], "lw": 0.6},
        )
    if cornea.use_tear_film:  # thin film on the front (thickness exaggerated to be visible)
        ax.plot(*_turn(_conic_sag(r, radius, k) - 0.18, r, tilt, radius), color=color["tear_film"], lw=1.0)
        ax.annotate(
            "tear film",
            _turn(-0.18, limbus_r * 0.72, tilt, radius),
            xytext=(-2.6, limbus_r - 0.2),
            fontsize=7,
            color=color["tear_film"],
            arrowprops={"arrowstyle": "-", "color": color["tear_film"], "lw": 0.6},
        )

    # Sclera arc: from the upper limbus edge around the back of the eye to the lower one
    b = np.linspace(
        np.arctan2(limbus_upper[1] - globe_center[1], limbus_upper[0] - globe_center[0]),
        np.arctan2(limbus_lower[1] - globe_center[1], limbus_lower[0] - globe_center[0]),
        320,
    )
    ax.plot(
        globe_center[0] + globe_r * np.cos(b), globe_center[1] + globe_r * np.sin(b), color=color["sclera"], lw=2.0
    )
    if eye.lens is not None:
        _draw_lens(ax, eye, depth, color["lens"])
    for s in (1, -1):  # iris: the aperture edges from the pupil rim out to the limbus
        ax.plot([acd, acd], [s * pupil_d / 2, s * limbus_r * 0.96], color=color["iris"], lw=3.5)

    front = -3.0  # both axes and the figure start this far in front of the apex (mm)
    ax.plot([front, axial], [0, 0], color=color["optical_axis"], ls="--", lw=0.8, zorder=1, label="optical axis")
    # The visual axis is the line from the fovea through the eyeball center. The fovea is temporal in both
    # eyes, so its offset is mirrored for the left eye and the figure is the same for either side.
    fovea_local = eye.fovea_position
    temporal = -fovea_local.x if eye.which_eye == "left" else fovea_local.x
    fovea = (depth(fovea_local.z), temporal)
    center_depth = depth(eye.eyeball_center_z)
    slope = fovea[1] / (fovea[0] - center_depth)
    ax.plot(
        [front, fovea[0]],
        [slope * (front - center_depth), fovea[1]],
        color=color["visual_axis"],
        ls="-.",
        lw=1.2,
        zorder=1,
        label="visual axis (angle kappa)",
    )
    ax.plot(*fovea, "o", color=color["visual_axis"], ms=4, zorder=5)
    ax.annotate("fovea", fovea, xytext=(fovea[0], fovea[1] + 1.8), ha="center", fontsize=8, color=color["visual_axis"])

    label_y = -(limbus_r + 1.6)
    for (x, y), lbl, key in [
        ((0.0, 0.0), "apex", "apex"),
        ((acd, 0.0), "pupil", "pupil"),
        ((radius, 0.0), "corneal\ncenter", "corneal_center"),
        ((rot_depth, 0.0), "rotation\ncenter", "rotation_center"),
    ]:
        c = color[key]
        ax.plot(x, y, "o", color=c, ms=5, zorder=5)
        ax.annotate(
            lbl,
            (x, y),
            xytext=(x, label_y - (1.7 if lbl == "pupil" else 0)),
            ha="center",
            fontsize=8,
            color=c,
            arrowprops={"arrowstyle": "-", "color": c, "lw": 0.7},
        )

    ax.set_aspect("equal")
    ax.set_xlim(front, axial + 1.5)
    ax.set_ylim(-(limbus_r + 5.0), limbus_r + 3.7)
    ax.set_yticks([])
    ax.set_xlabel("mm from corneal apex")
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    if legend:
        ax.legend(loc="upper left", fontsize=8, frameon=False)
    return ax
