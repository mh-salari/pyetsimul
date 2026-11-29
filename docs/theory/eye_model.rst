Eye Model
=========

PyEtSimul adopts Le Grand's two-sphere eye model [1], which represents the eyeball and the
anterior cornea as spheres with fixed radii, assumes a uniform corneal refractive index, and
includes an angular offset between the visual and optical axes. PyEtSimul simplifies the
optical geometry by using a single nodal point located at the center of corneal curvature
and extends the model by representing the cornea as conic. Default anatomical dimensions
(corneal radii, axial length, etc.) follow Boff (1986) [2].

.. image:: /_static/images/eye_model_schematic.png
   :alt: Schematic of the eye model showing cornea surfaces, pupil, fovea, and optical geometry
   :align: center

|

Eye Rotation
------------

The eye moves as a rigid body. Which axis is aimed at the target, and which point the eye
pivots about, are both properties of the eye model: the default eye aims its visual axis and
pivots about separate horizontal and vertical centers behind the corneal apex, while the
et_simul model [4] aims its optical axis, applies the foveal displacement angles
(:math:`\alpha_{\text{fovea}}`, :math:`\beta_{\text{fovea}}`) as post-rotations, and pivots
about the eyeball center.

In every case the torsional component follows **Listing's law** [3]: the rotation occurs about
an axis perpendicular to both the initial and the final direction of the aimed axis.

:doc:`eye_rotation` covers the four gaze constructions, the two rotation-center models, and the
geometry of the pivot.

Cornea
------

PyEtSimul provides both **spherical** and **conic** corneal models. In both cases, the cornea
consists of two surfaces: an anterior (outer) surface and a posterior (inner) surface. The
corneal center refers to the center of curvature of the anterior surface, with the posterior
surface positioned relative to it based on corneal thickness.

Cornea Position
^^^^^^^^^^^^^^^

Two placement conventions fix the cornea along the optical axis. Under ``"apex"``, the default,
the corneal apex sits at the eye-local origin and the center of curvature lies behind it, so
rescaling the cornea leaves the apex in place. Under ``"center"`` the center of curvature sits
at a fixed depth in front of the origin, determined by the eyeball's axial length and the
distance from the eyeball's front surface to the corneal center, and the apex moves with the
radius. The et_simul model uses ``"center"``, which puts the eye-local origin at the eyeball
center.

Spherical Cornea
^^^^^^^^^^^^^^^^

The spherical model represents the anterior and posterior surfaces as two spheres with radii
:math:`R_{\text{anterior}}` and :math:`R_{\text{posterior}}`. Their centers both lie on the axis of
the cornea, placed so that the two apexes are the central corneal thickness apart.

Conic Cornea
^^^^^^^^^^^^

The conic model provides a more anatomically accurate representation of the human cornea [5].
The anterior and posterior corneal surfaces follow the conic formulation:

.. math::

   r^2 = 2Rz - (1 + k)z^2

where :math:`R` is the radius of curvature at the apex and :math:`k` is the conic constant.
Both surfaces have their own :math:`R` and :math:`k` parameters.

Parameter Scaling
^^^^^^^^^^^^^^^^^

The ``et_simul`` model resizes the eye the way et_simul does. When its anterior corneal radius
changes from 7.98 mm, the posterior radius, thickness, limbus diameter, anterior chamber depth,
pupil radius and position of the cornea all change by the same factor. Its spherical cornea has
``scale_with_radius=True`` for this. In every other model, changing the anterior radius changes
only that radius.

Limbus
^^^^^^

The limbus is the border between the cornea and the sclera. In the simulator it marks where the
cornea ends. A glint is found only when the light is reflected in front of the limbus, and a
point of the pupil boundary is imaged only when its ray leaves the cornea in front of the limbus.

The limbus is modeled as a circle around the optical axis, in a plane perpendicular to that axis.
Its default diameter is 12.06 mm [13].

A corneal tilt, described in the next section, changes which way the shape of the corneal surface
is oriented. It does not move the limbus.

Corneal Tilt
^^^^^^^^^^^^

The corneal surfaces of the model are symmetric about an axis. Without a tilt, this axis is the
optical axis of the eye. In real eyes the two axes differ. Navarro et al. (2006) fitted an
ellipsoid to the corneal topography of 107 eyes and found that its axis was turned by about 2.3°
from the keratometric axis [9].

The tilt is set with ``EyeModel.cornea_tilt``, which takes a ``CornealTilt``. A ``CornealTilt``
holds the axis that the angles are measured from and two angles for each eye. A positive temporal
angle turns the front of the cornea toward the temple. A positive up angle turns it upward. The
angles can be measured from one of two axes:

.. list-table::
   :header-rows: 1
   :widths: 28 72

   * - Reference axis
     - Meaning
   * - ``"optical_axis"``
     - The optical axis of the eye, which is the :math:`-Z` axis of the eye-local frame.
   * - ``"keratometric_axis"``
     - The axis of a corneal topographer, while the eye looks at the distant fixation light of
       the topographer. This axis passes through the center of curvature of the cornea and is
       parallel to the visual axis.

The default angles are those of Navarro et al. (2006), measured from the keratometric axis: 2.34°
temporal and 0.85° up in right eyes, and 2.37° temporal and 0.15° down in left eyes. The
``et_simul`` and ``gkaModelEye`` models have no corneal tilt, as in their sources.

Other studies measured the orientation of the cornea in other ways and found other angles:

.. list-table::
   :header-rows: 1
   :widths: 30 40 30

   * - Study
     - What was measured
     - Horizontal angle
   * - Navarro et al. (2006) [9], 107 eyes
     - Axis of an ellipsoid fitted to the cornea, from the keratometric axis
     - 2.34° (right eyes), 2.37° (left eyes)
   * - Abass et al. (2018) [10], 2040 eyes
     - Geometric axis of the levelled corneal topography, from the axis of the instrument
     - 3.4° to 5.4° (right eyes) and 1.5° to 2.3° (left eyes), depending on the population

To use other angles, or a cornea without tilt, give the eye model another ``CornealTilt``:

.. code-block:: python

   from pyetsimul.core import CornealTilt, EyeModel

   # Reference axis, then the temporal and up angles of the right eye and of the left eye, in degrees
   tilted = EyeModel(cornea_tilt=CornealTilt("keratometric_axis", 2.34, 0.85, 2.37, -0.15))
   untilted = EyeModel(cornea_tilt=CornealTilt("optical_axis", 0.0, 0.0, 0.0, 0.0))

Navarro et al. (2006) report the direction of the corneal axis, but not which point of the cornea
keeps its place when the cornea is tilted. The simulator keeps the center of curvature of the
anterior surface on the optical axis and turns the corneal surfaces about it.

This choice follows from measured glint positions. A camera sees the glint of a light at a place
that depends on where the center of curvature of the cornea is. Pande & Hillman (1993) and Yang
et al. (2002) recorded eyes that looked at a light next to the camera. They found the glint
0.36 mm (SD 0.21 mm) nasal of the pupil center in 50 eyes [11], and 0.43 mm (SD 0.16 mm) nasal of
the center of the limbus in 130 eyes [12]. With the center of curvature on the optical axis, the
simulated eye gives 0.36 mm and 0.54 mm. If the cornea turned about its apex instead, the center
of curvature would move about 0.5 mm toward the temple, and the glint would move away from these
measured positions.

Pupil
-----

The pupil lies in a plane behind the corneal apex. The default position of its center is set
based on Yang et al. (2002) [12], who measured it 0.148 mm nasal and 0.083 mm superior of the
center of the limbus at a pupil diameter of 6.37 mm. Beyond circular pupils,
PyEtSimul supports realistic non-circular shapes based on the formulation of Wyatt (1995) [6],
where the pupil boundary points are generated using a Fourier-series representation:

.. math::

   R(\theta) = r_{\text{base}} + r_2 \cos\bigl(2(\theta - \phi_{\text{major}})\bigr)
   + \sum_{n=3}^{N} r_n \cos\bigl(n(\theta - \phi_n)\bigr)

where:

- :math:`r_{\text{base}}` is the base pupil radius
- :math:`r_2` is the elliptical component amplitude
- :math:`\phi_{\text{major}}` is the major-axis angle
- :math:`r_n` are harmonic amplitudes
- :math:`\phi_n` are harmonic phases

In the realistic pupil model, the pupil orientation is determined automatically based on its
diameter. Wyatt (1995) observed that larger pupils in darkness (average diameter 4.93 mm) tend
to have their ellipse major axes oriented vertically (0 deg), while smaller pupils in bright
light (average diameter 3.09 mm) tend to have their major axes oriented horizontally (+/-90 deg).
Based on this observation, 4.0 mm is set as the threshold to classify pupils as either
dilated (vertical orientation) or constricted (horizontal orientation).

Wyatt (1995) also found that the shape of one pupil is stable over time and similar in light and
darkness apart from the orientation of the ellipse, while the shapes of different subjects are not
similar. Each realistic pupil therefore has a shape signature that is drawn once, when the pupil
is created, and kept at every size: the harmonic phases :math:`\phi_n`, one major-axis angle for
the dilated state, drawn around vertical, and one for the constricted state, drawn around
horizontal. The amplitudes scale with the radius, so within one state the outline keeps its shape
as the pupil changes size. With ``pupil_random_seed`` the signature is the same in every run;
without a seed every pupil has its own. The two eyes of one model are not mirrored.

Two parameters of ``RealisticPupilParams`` replace part of this behavior when they are given.
``major_axis_angle`` fixes the major-axis angle at every size, and ``ellipse_contribution`` fixes
the share of the squared noncircularity that the elliptical component carries (0.596 for a dilated
and 0.477 for a constricted pupil otherwise).

Pupil Decentration
^^^^^^^^^^^^^^^^^^

The pupil center position can shift relative to the limbus center as pupil size changes [7].
Pupil decentration is modeled using the linear decentration model of Wildenmann et al. (2013),
who measured centration changes across illumination-induced pupil size variations.

The decentration offset is calculated as:

.. math::

   \Delta \mathbf{p} = \mathbf{c} \cdot (d - d_0)

where :math:`d` is the current pupil diameter, :math:`d_0` is the baseline diameter, and
:math:`\mathbf{c} = [c_x, c_y]^T` is the coefficient vector. To simulate natural variation
across a population, the coefficient vector :math:`\mathbf{c}` for each simulated eye can be
sampled from a normal distribution.

In addition to this built-in model, PyEtSimul features an extensible registry system that
allows researchers to define and integrate their own custom decentration models.

Eyelid Occlusion
----------------

Eyelid occlusion is modeled using a geometric approach that simulates static eyelid
configurations at different openness levels. Dynamic blinks are not simulated. Following
observations by Nystrom et al. (2024) [8] that spontaneous blinks are dominated by upper
eyelid motion while the lower eyelid remains approximately stationary, the lower edge position
is fixed and only the upper eyelid position varies to control opening height.

The eyelid is modeled as a spherical surface centered at the center of the eyeball with radius
equal to half the eye axial length. The visible aperture is approximated by an ellipse in the
frontal plane. By default the ellipse is 32.7 mm wide, the width between the two corners of the
eye that Eze et al. (2013) [14] measured in 1000 eyes of 500 adults. The height of the ellipse is
the distance between the lower and the upper lid margin.

The two lid margins are positioned relative to the center of the pupil. For an eye that looks
straight ahead, the upper lid margin is 4.1 mm above the pupil center and the lower lid margin is
6.6 mm below it. Mastropietro et al. (2009) [15] measured these two distances in 10 people. The
opening is then 10.7 mm high, close to the 10.6 mm that Eze et al. (2013) [14] and the 10.9 mm
that Hall et al. (2011) [16] measured.

When the eye looks up or down, both lids follow it. Mastropietro et al. (2009) [15] measured the
two distances at seven vertical gaze angles (table below). Between two measured angles the
simulator interpolates linearly. Beyond 30°, where the measurements end, it uses the distances at
30°. A horizontal eye rotation does not move the lids.

.. list-table::
   :header-rows: 1
   :widths: 30 35 35

   * - Vertical gaze angle
     - Pupil center to upper lid margin (mm)
     - Pupil center to lower lid margin (mm)
   * - 30° down
     - 3.1
     - 4.8
   * - 20° down
     - 3.4 (from Figure 1)
     - 5.3
   * - 10° down
     - 3.85 (from Figure 1)
     - 5.75 (from Figure 1)
   * - straight ahead
     - 4.1
     - 6.6
   * - 10° up
     - 3.65 (from Figure 1)
     - 7.55 (from Figure 1)
   * - 20° up
     - 3.13
     - 8.5
   * - 30° up
     - 2.55
     - 9.0

The values marked "from Figure 1" are read from Figure 1 of Mastropietro et al. (2009) [15]. The
text of the paper states the other values.

The width and the two distances at straight gaze can be changed on the eyelid with ``width``,
``upper_margin`` and ``lower_margin``. The change of each distance with the gaze angle stays as
measured and is added to the value that was set.

The openness parameter :math:`o \in [0,1]` sets the position of the upper lid margin, where
:math:`o=0` represents a closed eyelid and :math:`o=1` the open eye described above.

A point :math:`(x,y)` in the coordinate system of the eyelid is visible (not occluded) if it
falls inside the elliptical opening:

.. math::

   \left(\frac{x}{w/2}\right)^2 + \left(\frac{y - y_{\text{center}}}{h/2}\right)^2 \le 1

where :math:`w` is the ellipse width, :math:`h = o \cdot h_{\max}` is the openness-dependent
height, :math:`h_{\max}` is the height of the opening at :math:`o=1`, and
:math:`y_{\text{center}}` is the height of the center of the ellipse, halfway between the two lid
margins.

----

| [1] Le Grand, Y. (1957). *Light, Colour and Vision*. Chapman & Hall.
| [2] Boff, K. R., & Lincoln, J. E. (1986). *Engineering Data Compendium: Human Perception and Performance*.
| [3] Haustein, W. (1989). Considerations on Listing's law and the primary position by means of a matrix description of eye position control. *Biological Cybernetics*, 60(6), 411-420.
| [4] Bohme, M., Dorr, M., Graw, M., Martinetz, T., & Barth, E. (2008). A software framework for simulating eye trackers. In *Proceedings of ETRA '08*, pp. 251-258. ACM.
| [5] Goncharov, A. V., & Dainty, C. (2007). Wide-field schematic eye models with gradient-index lens. *Journal of the Optical Society of America A*, 24(8), 2157-2174.
| [6] Wyatt, H. J. (1995). The form of the human pupil. *Vision Research*, 35(14), 2021-2036.
| [7] Wildenmann, U., & Schaeffel, F. (2013). Variations of pupil centration and their effects on video eye tracking. *Ophthalmic and Physiological Optics*, 33(6), 634-641.
| [8] Nystrom, M., et al. (2024). What is a spontaneous blink? *Behavior Research Methods*, 56, 5843-5858.
| [9] Navarro, R., González, L., & Hernández, J. L. (2006). Optics of the average normal cornea from general and canonical representations of its surface topography. *Journal of the Optical Society of America A*, 23(2), 219-232.
| [10] Abass, A., Vinciguerra, R., Lopes, B. T., Bao, F., Vinciguerra, P., Ambrósio, R., & Elsheikh, A. (2018). Positions of ocular geometrical and visual axes in Brazilian, Chinese and Italian populations. *Current Eye Research*, 43(11), 1404-1414.
| [11] Pande, M., & Hillman, J. S. (1993). Optical zone centration in keratorefractive surgery: entrance pupil center, visual axis, coaxially sighted corneal reflex, or geometric corneal center? *Ophthalmology*, 100(8), 1230-1237.
| [12] Yang, Y., Thompson, K., & Burns, S. A. (2002). Pupil location under mesopic, photopic, and pharmacologically dilated conditions. *Investigative Ophthalmology & Visual Science*, 43(7), 2508-2512.
| [13] Niknahad, A., Son, H.-S., Auffarth, G. U., Blöck, L., Savini, G., Coutinho, C. P., Fernández, J., & Łabuz, G. (2025). Multicenter European data of anatomical parameters of the anterior eye segment measured with an optical biometer. *Journal of Clinical Medicine*, 14(22), 8192.
| [14] Eze, B. I., Uche, J. N., Shiweobi, J. O., & Mba, C. N. (2013). Oculopalpebral dimensions of adult Nigerians: report from the Enugu Normative Ocular Anthropometry Study. *Medical Principles and Practice*, 22(1), 75-79.
| [15] Mastropietro, D. A., Alves, L. A., & Cruz, A. A. V. (2009). Posicionamento palpebral superior e inferior em diferentes graus de rotação ocular ao longo do meridiano vertical [Upper and lower eyelid position in different degrees of downgaze and upgaze]. *Arquivos Brasileiros de Oftalmologia*, 72(6), 771-775.
| [16] Hall, L. A., Young, G., Wolffsohn, J. S., & Riley, C. (2011). The influence of corneoscleral topography on soft contact lens fit. *Investigative Ophthalmology & Visual Science*, 52(9), 6801-6806.
