Eye Rotation
============

Pointing the eye at a target involves two independent choices: which axis is aimed at the
target, and which point the eye pivots about. The first is the gaze construction, the second is
the rotation center. Both are properties of the eye model and can be changed without touching
the optics. In every case the eye moves as a rigid body, so only its pose changes.

.. contents:: On this page
   :local:
   :depth: 2

|

.. note::

   The **optical axis** is the :math:`-Z` axis of the eye-local frame. It passes through the
   center of the limbus and the center of curvature of the cornea, and without a corneal tilt it
   is the symmetry axis of the cornea. The **visual axis** runs from the fovea to the fixation point,
   separated from the optical axis by the foveal displacement angles
   :math:`\alpha_{\text{fovea}}` (horizontal) and :math:`\beta_{\text{fovea}}` (vertical). The
   two coincide when foveal displacement is disabled. The fovea is temporal to and below the
   optical axis in both eyes, so the visual axis tilts nasally and upward [7, 8], and the
   horizontal angle changes sign between the left and the right eye. :doc:`coordinate_systems`
   sets out the eye frame both axes live in.

Listing's Law
-------------

The orientation is the shortest rotation that carries the aimed axis from its rest direction to
the target direction. For a rest direction :math:`\mathbf{u}_r` and a target direction
:math:`\mathbf{u}_n`, both unit vectors, the rotation axis is their cross product:

.. math::

   \mathbf{n} = \frac{\mathbf{u}_n \times \mathbf{u}_r}
                     {\lVert \mathbf{u}_n \times \mathbf{u}_r \rVert}

The rotation matrix is assembled from the orthonormal frame that :math:`\mathbf{n}` spans with
each of the two directions:

.. math::

   A = \bigl[\, \mathbf{n} \;\; \mathbf{u}_n \;\; \mathbf{u}_n \times \mathbf{n} \,\bigr]
       \bigl[\, \mathbf{n} \;\; \mathbf{u}_r \;\; \mathbf{u}_r \times \mathbf{n} \,\bigr]^{T}

The right factor takes :math:`\mathbf{u}_r` to :math:`[0, 1, 0]^{T}` and the left factor takes
that to :math:`\mathbf{u}_n`, while :math:`\mathbf{n}` maps to itself. :math:`A` is therefore a
rotation about :math:`\mathbf{n}` through the angle between the two directions.

The axis :math:`\mathbf{n}` is perpendicular to the rest direction, so it lies in Listing's
plane and the eye picks up no torsion about its own line of sight. This is Listing's law [1].

When the two directions are parallel to floating-point precision, the cross product drops below
:math:`10^{-9}` and the rotation is the identity. Normalizing a near-zero axis there would
produce a matrix that is not orthonormal.

Deliberate Torsion
^^^^^^^^^^^^^^^^^^

Real eyes deviate from Listing's law, so ``torsion_deg`` adds a roll on top of the Listing
rotation. The eye rolls about the axis that ``look_at`` aims at the target: the visual axis for
``visual_axis``, the line of sight for ``line_of_sight``, and the optical axis for the other two
constructions. The aimed axis therefore stays where the Listing rotation put it, and for the first
two constructions it still passes through the target. The roll is counted about the axis
direction that points into the eye. It defaults to zero.

Aiming the Eye
--------------

``look_at_method`` selects which rest-frame axis is aligned with the target. The Listing
rotation is the same in all four cases. They differ in the axis they aim, where the aim
direction is measured from, and the post-rotation they apply.

.. list-table::
   :widths: 32 68
   :header-rows: 1

   * - Method
     - Axis aimed at the target
   * - ``visual_axis``
     - The visual axis, built from the foveal angles :math:`\alpha_{\text{fovea}}` (horizontal)
       and :math:`\beta_{\text{fovea}}` (vertical). This is the default.
   * - ``line_of_sight``
     - The axis from the fovea through the current pupil center. That center carries the
       off-axis offset and the size-dependent decentration, so this axis re-aims as the pupil
       decenters.
   * - ``optical_then_kappa``
     - The optical axis, followed by a foveal (kappa) post-rotation, so neither the optical nor
       the visual axis ends up through the target. This is the original et_simul
       construction [2].
   * - ``optical_axis_target_direction``
     - The optical axis, along the apex-to-target direction measured from the fixed rest apex.
       The pose is the azimuth and elevation of that direction, independent of target distance,
       and the axis does not pass through a finite target. This is the eyePose convention of
       gkaModelEye [3].

The visual axis runs from the fovea through the eyeball center, and the line of sight from the
fovea through the pupil center. For ``visual_axis`` and ``line_of_sight`` the aim direction is
measured from a point on the aimed axis, so the axis itself passes through the target.

The model carries the magnitude of the horizontal foveal angle, and the eye applies the sign
for its side.

``look_at`` takes a method argument that overrides the model default for a single call.

Rotation Center
---------------

The human eye has no single center of rotation. It lies about 15 mm behind the cornea in
horizontal gaze and about 12.5 mm in vertical gaze [4], so one fixed pivot cannot match both
directions. PyEtSimul provides two models, and both change only where the rigid eye pivots.

Fixed Center
^^^^^^^^^^^^

``EyeballCenter`` pivots the eye about one point for every gaze direction. Where that point
lies follows the placement convention of the cornea.

Under the ``"center"`` convention it is the eye-local origin, which that convention defines as
the center the eye turns about, so the origin never translates. This is where the original
et_simul puts it: 12.33 mm behind the corneal apex for the default 7.98 mm corneal radius. The
``et_simul`` eye model keeps this fixed pivot so that it reproduces the 2008 MATLAB
implementation it is validated against.

Under the ``"apex"`` convention the origin is the corneal apex, and the eye pivots about the
center of its globe, half the axial length behind the apex (12.375 mm for the default axial
length). The apex then moves as the eye turns, as it does with a gaze-dependent center.

Gaze-Dependent Center
^^^^^^^^^^^^^^^^^^^^^

``RotationCenter`` has a separate horizontal (azimuth) and vertical (elevation) center. Each
is a corneal-apex-to-pivot depth plus a lateral displacement off the optical axis. The defaults
are the values Fry and Hill measured for azimuth [5] and for elevation [6]:

.. list-table::
   :widths: 40 30 30
   :header-rows: 1

   * - Center
     - Depth behind the apex
     - Lateral displacement
   * - Azimuth (horizontal gaze)
     - 14.8 mm
     - 0.79 mm nasal
   * - Elevation (vertical gaze)
     - 12.2 mm
     - 0.33 mm superior

The two centers are blended by the horizontal share of the gaze eccentricity. With the target
expressed in the eye's rest frame (:math:`x` right, :math:`y` up, :math:`-z` forward),

.. math::

   f = \frac{x^2}{x^2 + y^2}

so :math:`f = 1` for a purely horizontal target and :math:`f = 0` for a purely vertical one. The
depth and the lateral offset follow:

.. math::

   d(f) = d_v + (d_h - d_v)\, f, \qquad
   (l_x,\, l_y) = \bigl(n f,\; s\,(1 - f)\bigr)

where :math:`d_h` and :math:`d_v` are the horizontal and vertical depths, :math:`n` is the nasal
displacement of the azimuth center, signed by eye side, and :math:`s` is the superior
displacement of the elevation center. Purely horizontal gaze then pivots about the azimuth
center and purely vertical gaze about the elevation center.

The vertical depth can differ between up-gaze and down-gaze through ``vertical_up_depth_mm``
and ``vertical_down_depth_mm``. Left unset, both directions use ``vertical_depth_mm``.

Setting both depths to the model's geometric apex-to-center distance, with zero lateral
magnitudes, reproduces the fixed-center behavior exactly.

Re-pivoting the Eye
-------------------

Once the pivot is not the eye-local origin, the eye has to translate as it turns. Requiring the
pivot point to stay put in world coordinates gives the new position directly:

.. math::

   \mathbf{p} = \mathbf{p}_0 + (R_r - R)\, \mathbf{o}

where :math:`\mathbf{p}_0` is the commanded placement, :math:`R_r` is the rest orientation,
:math:`R` is the new orientation, and :math:`\mathbf{o}` is the pivot in eye-local coordinates:

.. math::

   \mathbf{o} = \bigl(l_x,\; l_y,\; d - a\bigr)

Here :math:`a` is the distance from the eye-local origin to the corneal apex, which makes the
same expression correct under either placement convention. It is zero when the origin is the
apex, and roughly half the axial length when the origin is the eyeball center.

Orientation and position depend on each other, since the aim direction is measured from the
translated origin while the translation needs the orientation that aiming produces. The two are
solved together as a fixed point, until no entry of the orientation matrix changes by more than
:math:`10^{-13}`. Each step shrinks the error by about the ratio of the pivot depth to the target
distance, so a target at a viewing distance settles in under ten steps. A target about as near to
the eye as its rotation center (within about 20 mm of the default eye) does not settle, and
``look_at`` raises ``ValueError`` for it.

Placement versus Position
^^^^^^^^^^^^^^^^^^^^^^^^^

``placement`` is the position the eye was commanded to and the point it re-pivots about.
``position`` is the eye-local origin in world coordinates after the re-pivot, so it moves as the
eye turns to off-axis targets. ``rotation_center`` reports the azimuth center in world
coordinates.

Placing an Eye That Looks at a Target
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The pose of an eye follows from three things: its placement, its rest orientation, and the target
it looks at. Three calls change the first two: assigning ``position``, ``set_rest_orientation``
and ``set_rest_orientation_at_target``. When one of them is made on an eye that looks at a
target, the eye turns to that target again from its new placement or rest orientation, with the
``look_at`` method of its last ``look_at``. The calls therefore give the same pose in any order:

.. code-block:: python

   eye.look_at(target)
   eye.position = Position3D(40.0, 60.0, 700.0)  # the eye still looks at the target

``Eye(hold_fixation=False)`` switches this off. Such a call then returns the eye to its rest pose
and clears ``current_target_point``, and the eye stays at rest until the next ``look_at``. In both
modes an eye that has not looked at a target takes its rest pose at the new placement.

``set_rest_orientation_at_target`` builds the rest pose for the eye at its placement, so the eye
has to be placed first.

Fick Centers
------------

With ``fick=True`` the azimuth and elevation rotations are applied about their own centers in
sequence instead of being blended into a single on-axis pivot [3]. The angles are read off the
aimed optical axis :math:`\mathbf{f}`, expressed in the rest frame:

.. math::

   \varepsilon = \arcsin(f_y), \qquad
   \alpha = \operatorname{atan2}(-f_x,\, -f_z)

Elevation is applied about the elevation center :math:`\mathbf{c}_\varepsilon` first and azimuth
about the azimuth center :math:`\mathbf{c}_\alpha` second, which gives the eye-local
translation:

.. math::

   \mathbf{t} = R_\alpha (I - R_\varepsilon)\, \mathbf{c}_\varepsilon
              + (I - R_\alpha)\, \mathbf{c}_\alpha

The orientation is still the Listing rotation described above, and only the translation
changes. With both centers equal, this reduces to the single-pivot expression exactly.

What the Rotation Leaves Alone
------------------------------

The cornea, the pupil, and every optical surface keep their eye-local geometry through any
rotation. The eyelid keeps its own transform, anchored to the rest placement and the rest
orientation, because it is fixed to the face rather than to the globe. Its two lid margins move
up and down with the pupil when the eye looks up or down, as described under Eyelid Occlusion.

The translation still changes what the camera records. Because the camera views the pupil
obliquely, moving the globe shifts the imaged pupil ellipse and the corneal reflection, which
are the features a gaze estimation algorithm works from.

Defaults by Eye Model
---------------------

.. list-table::
   :widths: 25 37 38
   :header-rows: 1

   * - Eye model
     - Gaze construction
     - Rotation center
   * - PyEtSimul default
     - ``visual_axis``
     - Fick centers at 14.8 mm and 12.2 mm
   * - ``et_simul``
     - ``optical_then_kappa``
     - Fixed center at the eyeball center
   * - ``gkaModelEye``
     - ``optical_axis_target_direction``
     - Fick centers at 14.7 mm and 12.0 mm, as that model sets them

----

| [1] Haustein, W. (1989). Considerations on Listing's law and the primary position by means of a matrix description of eye position control. *Biological Cybernetics*, 60(6), 411-420.
| [2] Bohme, M., Dorr, M., Graw, M., Martinetz, T., & Barth, E. (2008). A software framework for simulating eye trackers. In *Proceedings of ETRA '08*, pp. 251-258. ACM.
| [3] Aguirre, G. K. (2021). A model of the appearance of the moving human eye. bioRxiv preprint. `DOI: 10.1101/2021.02.02.429411 <https://doi.org/10.1101/2021.02.02.429411>`_
| [4] Atchison, D. A., & Smith, G. (2023). *Optics of the Human Eye* (2nd ed.), Section 1.7. CRC Press.
| [5] Fry, G. A., & Hill, W. W. (1962). The center of rotation of the eye. *Optometry and Vision Science*, 39(11), 581-595.
| [6] Fry, G. A., & Hill, W. W. (1963). The mechanics of elevating the eye. *Optometry and Vision Science*, 40(12), 707-716.
| [7] Abass, A., Vinciguerra, R., Lopes, B. T., Bao, F., Vinciguerra, P., Ambrósio, R., & Elsheikh, A. (2018). Positions of ocular geometrical and visual axes in Brazilian, Chinese and Italian populations. *Current Eye Research*, 43(11), 1404-1414.
| [8] Yang, Y., Thompson, K., & Burns, S. A. (2002). Pupil location under mesopic, photopic, and pharmacologically dilated conditions. *Investigative Ophthalmology & Visual Science*, 43(7), 2508-2512.
