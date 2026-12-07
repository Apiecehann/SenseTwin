"""The tactile tier's own numbers and names: the entity prefix, the renderer table, the cast table and the cadence.

Every other file of the tier states a sensor against these — the name a pad's scene entity is built from, the one
renderer this tier carries, the two surfaces its rays may be cast at, and :data:`PAD_UPDATE_PERIOD`, the schedule a lazy
read is given — so they live here rather than in whichever module reads them first, and
:class:`sensetwin.sensors.tactile.TactileSensorCfg` states one of them as a field's default.
"""

from __future__ import annotations


TACTILE_ENTITY_PREFIX: str = "tactile_"
"""What a pad's scene entity is named with [-]; see :func:`tactile_entity_name`."""

TACTILE_RENDERER_VBTS: str = "vbts"
"""The renderer a pad is drawn by [-]: Taccel's pipeline (`sensetwin.sensors.vbts`)."""

TACTILE_RENDERERS: tuple[str, ...] = (TACTILE_RENDERER_VBTS,)
"""Every renderer a tactile entry may name [-], in the order a report lists them.

The pad's half of :data:`sensetwin.sensors.renderers.RENDERER_TYPES` and not a member of it: a camera's backend draws a
*prim* and the two are selected by the same word (`renderer`) for the same reason — the implementation is a name a file
states and never a branch in a caller. What differs is the input: a backend is handed rays, a pad renderer is handed a
deformed coat.
"""

PAD_CAST_COAT: str = "coat"
"""What a pad's rays are cast at unless an entry says otherwise [-]: the pad's own **coat**.

The contact face of the elastomer, refitted to the solver's vertices every frame. It is the surface every number in
``docs/sensors_and_calibration.md`` was measured with, the one Taccel's own renderer reads, and the only one a pad that states
nothing has.
"""

PAD_CAST_SHAPES: str = "shapes"
"""The other surface a pad's rays may be cast at [-]: the **model's own shapes**.

Which is what a camera standing inside the gel sees past its own elastomer. Its resolution is the grid's and the
object's mesh rather than the coat's 43 vertices, and what it reads is the object's own intrusion rather than the
gel's deformation — the two are the same number only where the gel is stiff enough to stop the object, which on this
tier's material it is not (``docs/sensors_and_calibration.md``).
"""

PAD_CASTS: tuple[str, ...] = (PAD_CAST_COAT, PAD_CAST_SHAPES)
"""Every surface a tactile entry may name for ``cast_at`` [-], in the order the tier offers them.

The vocabulary a config may use and the set this tier can cast at are deliberately the same tuple, the way
:data:`TACTILE_RENDERERS` and :data:`sensetwin.sensors.renderers.RENDERER_TYPES` are: every name here has an
implementation behind it, so a name outside it is a typo. A *renderer* says how a pad is drawn and this says what the
rays meet, which is why they are two fields rather than two renderers.
"""

PAD_UPDATE_PERIOD: float = 0.0
"""How often a pad's read is taken [s] — **on no schedule at all**, which is the only cadence a lazy read can have.

Deliberately ``0.0``, and deliberately not the run's cadence, which is what this was. A period is not free here even
though it looks free: the sensor is read once per control step and its update is a *gather*
(``TactileSensor._update_buffers_impl`` is one ``index_select`` and a copy; the ray cast that costs anything is on the
read path, :func:`pad_depth`), so a period buys nothing and can cost the read itself. Upstream keeps the schedule by
comparing a **float32** clock against the period (`isaaclab.sensors.kernels.update_timestamp_kernel`, with a **1e-6**
epsilon), and this scene advances that clock with the run's *physics* step: measured, **40** calls of **1/600 s** per
control step. The window at a read is therefore the run's own **1/30 s**, computed as the difference of two float32
absolute timestamps that are already **~4 s** into the run — where the ulp is **4.8e-7 s**, so the drift of the twenty
additions behind one window is **~5 ulps = 2.4e-6 s**, past the epsilon. Measured on the shipped cube sheet: from
control step **121** every other read lands short of the period (`0.033331` against `0.0333333`) and `_is_outdated` stays
false, so **60 of 240** reads hand back the *previous* step's snapshot. What a run then draws is the gel of one control
step ago beside the arm of this one — up to **9.325 mm** apart on a fast move, and invisible to the pad's own panel, which
reads the gel against the frame that came out of the same snapshot
(``tests/integration/test_tactile_pad.py``, ``tests/hardware/test_tactile.py``).

So a pad is outdated at every step and a read is of the state it is taken in. An entry may still state a period of its
own — a file is allowed to ask for a slower read — but the *run's* cadence is a statement about what the run reads, not
about when a sensor draws, and a camera answers the same clock the same way
(:data:`sensetwin.sensors.camera.CAMERA_UPDATE_PERIOD`).
"""

PAD_PICTURE_SCALE_M: float = 1.0e-3
"""The indentation a painted pad picture reads at full brightness [m] — **the shipped millimetre**.

:func:`sensetwin.sensors.tactile.pad_paint` paints a depth plane on this and a run records the result, which is why it is
a tier constant and not a tool's default. It is the number the panels were read against before any run recorded one: the
grid's own ``depth_clip`` is neither end of what a working pad measures — a pad nothing is touching casts **0.0003 mm**
and the benchmark cube's carry peaks at **0.5733 / 0.5958 mm** on this read — so a millimetre paints that grip at
**146 / 151 of 255** and makes saturation mean "deeper than that", which is a statement rather than a shade. A caller
that wants another scale states one (:func:`pad_paint`'s ``scale``); ``tools/render_video.py`` states it per run with
``--pad-scale-mm``.
"""

PAD_DEPTH_COLOUR: tuple[int, int, int] = (255, 236, 180)
"""The colour a pad's depth plane is painted in [-], scaled by the indentation on the picture's own scale."""

PAD_MARKER_COLOUR: tuple[int, int, int] = (46, 78, 112)
"""The colour a marker dot is drawn in [-]: dark against the depth ramp, so a dot reads at every indentation."""

PAD_MARKER_SPAN: float = 80.0
"""How wide a marker dot is against the picture it is drawn on [-]: its radius is the picture's width over this.

Taccel's own proportion, and the only number a picture was ever checked against: it draws ``cv2.circle(..., 5, ...)`` on
its 400 px frame, which is one eightieth of the width. The 64 fabricated dots stand **33.6 px** apart at that grid (the
2.66 mm of an 8 x 8 lattice over ``+/-13.3 mm`` at 79.375 um/px), so the dot is a tenth of the gap and reads without
joining its neighbour. A picture at the 64 px plane grid is 8 x coarser, where this proportion gives a one-pixel dot —
which is why a *panel* draws its dots at the size it pastes the picture at instead
(``tools/render_video_pads.pad_panel``).
"""
