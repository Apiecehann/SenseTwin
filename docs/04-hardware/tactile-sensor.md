# 04 Hardware — the tactile sensor a task declares: its entry, its reads and its panel

This is the tactile family's **§14.6**: the entry a task declares, the pictures its sensor reads, and the panel those
pictures make in a video. The run those pads need is §14.5, in [tactile-run.md](tactile-run.md) — each section is in one
file because the family reached its line limit, and a section number is stated by the module's README
([README.md](README.md)) and does not move. The family `§14` itself, its numbering and the sections `14.1` to `14.4`, is
stated by `tactile.md`.

## The entry, the sensor and what a read is

`kind: tactile` is a registry row (`hardware.sensors.tactile`), and it is the first kind whose sensor is **this
framework's own class** rather than an upstream one: a pad is not a USD sensor, so `TactileSensorCfg.class_type` names
`TactileSensor`, and the entity's `prim_path` is the **body** the pad is glued to — which is what gives it its
environment count and its per-environment read. Its fields are the vocabulary §14.1 already states: `bind` and `pad`, the
placement `pos`/`rot` in that body's frame, the pixel grid `width`/`height`, the optics
`pixel_size`/`ray_start_level`/`depth_clip`, the renderer that draws it and the cadence. The grid falls back on
`PadGrid`'s own, the way a camera's lens falls back on the run-wide statement, so an entry that states only an asset and
a body is a complete sensor. **The one field that is neither a placement nor an optic is `gel_viscosity`** [Pa s]: the
viscosity the pad's gel is built with, left out for the material's own, and stated by a scene whose reading is a press
that has to have arrived (§14.2).

**`renderer` is a word the camera and the pad share, and that is the vocabulary rather than a collision.** A backend is
handed the mount's rays; a pad renderer is handed a deformed coat, and the two are named by the same field because both
are "the implementation this sensor is drawn by" (§10). The pad's table is `TACTILE_RENDERERS`, it carries `vbts` today,
and a name it does not carry is refused by it — with the camera backends named as what they are, because a pad is drawn
by a ray cast this tier owns and not by a backend handed the model's shape BVH. **What those rays are cast at is a second
field, `cast_at`** (§14.9): the pad's own coat, which is the tier's own and what every number in §14.1 to §14.8 was
measured with, or the model's shapes, which is the object a camera standing inside the gel would see.

**One thing a `bind` cannot be shared with a camera.** Both kinds state it and they mean different things by it: a
camera's is a prim path to a scene entity, which the binder resolves *before* a scene exists, and a pad's is a body name,
which only the built model has. `hardware.sensors.kinds.SensorKind.bind_frame` is the kind answering which it is, so the
binder resolves one only where the answer is yes.

**A read is the solver's output and not the renderer's.** `TactileSensor.data` holds `coat_points` — the body's vertices
in the world, ``(num_instances, 98, 3)`` — and the pad's frame, filled when something asks for it, on the camera's own
lazy rule. It is deliberately **not** the depth plane or the colour: those are the renderer's output, and storing them
would freeze the renderer into the archive (`docs/11-recording` §9).

**And the picture is a second read, on top of the same value.** `TactileSensor.depth` is one ray per pixel at the
deformed coat, in metres — the sensor's own output and the number a study reads (§14.4) — and `TactileSensor.rgb` adds
the network. The colour read is **refused by name** where a sensor states no `mlp`/`reference`, rather than drawn:
neither file is in this repository, and a frame nothing fitted is a plausible picture of nothing. The grid a plane is
cast at is the entry's and not the asset's, so the same pad at 400 x 400 and at 64 x 64 is two sensors — **and the two
have to be told the same field of view**, because a count without a pixel size is a window and not a resolution (§14.4).
Measured on the shipped sheet: a pad **nothing is pressing** reads under **0.1 mm** of its plane with the arm at its
fastest and nothing at all once the arm is still (`tests/integration/test_tactile_pad.py` — the gel is carried by the
frame it is glued to, §14.5), and the recording's close reaches a real press by its last frame, where each pad's mean
indentation is **0.2196 mm** and **0.2117 mm** over **71.87 %** and **71.61 %** of its pixels, against a mean of
**0.0094 mm** and **0.0016 mm** on the same panels' first frame (`examples/render-video-tactile/run.sh` — the panel is the
plane painted on the stated scale, so its red channel *is* the indentation over 255, and both frames are read back that
way). The pad panel is where the two ends are told apart: an approach that moved the panels is the arm being read, and a
press that does not is a sensor that cannot read one.

**A third read, and the one that makes the picture a picture: the markers' motion.** `pad_markers` says where each of the
pad's 64 fabricated dots *is*, and at this tier's grid a press moves one by a **fraction of a pixel** — so
`TactileSensor`'s dots alone are a fixed lattice over a changing colour, which is what "the markers never change" is a
report of. `pad_flow` says how far each has moved, in pixels, and the panel **states that read rather than drawing it**:
the caption carries the furthest dot's displacement. A printed dot deforms with the gel it is printed on, so a sensor's
photograph shows a dot and nothing beside it — a dot, a second dot where it had been and a line joining them is a *plot*
of this read, and a panel carrying one is an instrument's output wearing a photograph's clothes. Measured
on the recording's own cycle: the furthest marker of the pair has moved **0.6669 mm** on the elastomer and the
median one **0.1832-0.5402 mm**, against at most **0.0031 mm** over the free-space window
(`tests/integration/test_tactile_pad.py`).

**And the motion is the gel's, not the arm's — which is a subtraction, not a bound, in both reads that have it.** A glued
pad is carried once per **sub-step** and read after that step's sub-steps, so in the frame it is drawn in the gel stands
**0.0463 mm** behind at 0.2775 m/s (§14.5): a **rigid** offset of the whole body and a deformation of none of it. It is
measured off the vertices that are **glued**, which nothing integrates and which therefore stand still in the pad's own
frame except for that lag — their mean is the pad's rigid motion and none of the elastomer's. `pad_flow` takes it off the
markers, where the *lateral* part is **0.074 px** and larger than the press that follows. `VbtsRenderer._cast` takes it
off the depth plane, where the part the rays read is the ``z`` one: left in, it is the arm, and because a plane is an
*indentation* while the two jaws' normals are mirrors, one jaw of a symmetric pair showed it and the other clipped it
away (§14.4). Taccel's `gen_marker_flow` makes the same subtraction, in `x` and `y` because its projection is a plane;
this tier's is a camera's and takes it in all three. **The lag is a tenth of what it was**: a carry written once per
physics step moved the gel once for a step whose ten sub-steps each re-snapshot it (§14.7).

**A pad's panel is therefore the one panel in a video that is a sensor's own output, and it is a picture rather than a
plane.** `tools/render_video.py` draws its camera panels with its own software rasteriser — it says so, every time
(`docs/07-visualization` §2) — and takes the pad panels from the sensor's own reads: `pad_depth`, the plane the ray cast
at the deformed coat makes; `pad_colour`, the frame `VbtsRenderer.render` makes of that plane when the sheet named the two
files a network needs and ``None`` when it did not; `pad_markers`, the pad's **64 fabricated dots** interpolated on that
same coat and projected into the grid by `PadGrid.pixel_of`; and `pad_flow`, how far each has moved. The panel paints
whichever of the two the sensor has, and they need no caption to tell apart because one is metres and the other is three
channels: a colour frame is pasted as the network drew it, and a depth plane is painted on `--pad-scale-mm` rather than on
the grid's ``depth_clip`` — which is the whole difference between a picture and a black rectangle, since a 2 mm push
indents this gel **0.0540 mm** at its deepest against a 3 mm clip, so a plane painted on the clip puts a working press at
4 of 255. **The painting is the tier's** (`pad_picture`: the plane painted on the shipped millimetre with the pad's own
markers, or the frame pasted as it comes) so the panel a person watches and the frame a run records are one painting
rather than two readings of one — a panel adds the letterbox, the caption and the dots at the size it pastes the picture
at, and not a pixel of the picture itself (`tools/render_video_pads.pad_panel`). **And a run records it** — one picture
per pad per control step — because a pad's frame
is its own renderer's and not a camera's: the runner resolves a view to its entity and to its read through the *kind's*
own row (`hardware.sensors.kinds`), so a collect carries the pads' pictures whatever its cameras are drawn by. An
`ovrtx` run records them exactly as a tracer run does, and no camera backend can make a tactile sensor disappear from a
recording; `--no-camera` is the one flag that leaves them out, because it means no pictures at all. What a recording does
*not* hold is the gel itself, which is why a drawing pass leaves a pad's frames alone: a rebuilt pad stands at rest, and
a picture of one would be of a press that is not there (`docs/11-recording` §10).

**And what a panel reads is the gel's own deformation, which is not the intruder's overlap into it.** A camera panel
drawn from the same instant shows the object's own mesh, so an object sunk deeper into the gel than the plane beside it
reads is showing the *contact's* compliance and not a dead sensor: the cube's close reads **0.7501 / 0.7591 mm** of press
against **0.3061 mm** of deepest overlap, a particle's centre on the shape and clamped at its own **0.5 mm** radius, so the
face is drawn **1.07 mm** into a **5.93 mm** gel where the plane reads **0.4838 mm** (`tests/integration/test_tactile_pad.py`).

**A colour frame is a picture of the gel's *tilt*, which is the one thing about it a reader has to know.** The checkpoint
takes the surface's normal and the pixel's own index and **no depth at all** (``in_len`` 9, ``input_depth`` False, read off
its own weights), so what it paints is where the gel *bends* — and a flat face pressed into the gel makes a **plateau**:
the depth is the print, filled, while the surface inside it is at exactly the normal the pad has at rest. A frame
therefore shows the print's **rim** and not the print. Measured on the shipped pad at the tier's own grid for a 0.5 mm
half-press: the answer correlates with the depth's slope at **r = +0.639** and with the depth at **r = -0.046**, and the
band between 5 % and 95 % of the peak is **20.87 %** of the view carrying **89.93 %** of the plane's slope
(`tests/hardware/test_vbts.py`). Even where nothing bends a frame is not the reference photograph it is drawn on: the
shipped weights answer **4.61 of 255** on average at rest, **29.7** at worst. **So a plane and a picture of one contact
say different things** — the plane is the print and the picture is its edge — and a study that wants the print reads the
plane (`docs/07-visualization` §8 has what a panel of both looks like).

**Two sheets ship, because the two pictures need different grids and a grid is a sensor.** A colour frame is a residual
added to a photograph pixel for pixel, so a pad that carries the network is photographed at the **400 x 400 at
79.375 um/px** that the weights and the picture were both made at — the tier's own grid, and the asset's, whose field of
view is the pad's central **31.67 mm** (`examples/configs/tactile-pads-rgb.yml`). The grid that shows the *whole 40 mm
gel* is 64 x 64 at 0.625 mm/px, and a colour frame cannot be rendered there at all: the pair of files is refused rather
than resampled (§14.4). So the depth-plane sheet and the colour sheet are two sensors rather than one sheet with a flag,
and each names its own two grid fields rather than leaning on the tier's defaults.

**And the panel says what it is, because a tactile panel is the one place a viewer cannot check the picture against the
scene.** The caption carries the grid's own field of view, the deepest pixel, the **lens's standoff** — the number the
markers' motion is a function of — the fraction of pixels off the rest plane, the **furthest marker's displacement**,
which is the read that would otherwise be a fraction of a pixel and therefore invisible, and, for a depth plane, the scale
a saturated pixel means. A reader who has to guess the scale cannot tell a soft imprint from a dead sensor, and one who
has to guess the lens cannot tell a moved marker from a still one. The dot is drawn at a **radius of a picture's
eightieth**, which is Taccel's own proportion (its `cv2.circle(..., 5, ...)` on a 400 px frame): a third of a *panel*
pixel is what this drew before, and at the 400 x 400 grid a colour frame is pasted at that is a dot of one panel pixel,
which is a marker a reader cannot find and "the markers never change" all over again.
