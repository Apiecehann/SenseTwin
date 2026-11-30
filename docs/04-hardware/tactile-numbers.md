# 04 Hardware — the tactile tier's numbers: what a frame costs, and what a grid is chosen against

This is `tactile.md`'s **§14.4**, in its own file because that document reached its line limit; a section number is
stated by one file and the family `§14` is stated by the other.

Measured by `tools/diag_tactile.py` on this box (a 2 mm press, one pad, 400 x 400, the shipped checkpoint):

| | value | against |
|---|---|---|
| the ray cast, 160,000 rays, with the coat's normals in it | **0.736 ms** | the tracer's **0.6-0.7 ms** per camera per environment per step (§4), and 392 coat triangles rather than 59 |
| one colour frame | **13.591 ms**, of which **12.525 ms** is the network | 20 x a camera frame |
| the picture a press draws | mean **6.43 of 255**, at most **56 of 255**, on a 0.0540 mm plane | the reference photograph |
| the depth plane's own answer, on a **2 mm** push | max **0.0552 mm**, **28.48 %** of pixels off the rest plane | the coat's **0.0562 mm** of travel |

The last two rows are the **network's** and are read through a Taccel checkout's `n2rgb.pth` and `6k_ref.png`, which this
repository does not ship (`examples/diag-tactile/run.sh` leaves `--mlp` and `--reference` empty for that reason); the
first and fourth are the sensor's own and `tools/diag_tactile.py` prints them with no checkpoint at all. The **network**
half of a colour frame is a function of the weights and not of the gel, so it does not move with the pad's resolution —
what moves is which normals it is handed, which is the paragraph below.

**The normal is the coat's own, and the depth plane's own reading is what it is measured against.** A ray lands on one
flat triangle of a 392-triangle coat whose median facet edge is **2.857 mm** across a **31.671 mm** picture, so a normal
read off the plane is one value over the whole facet and steps where two meet — a picture drawn from it is a mosaic with
one colour per facet. The renderer blends the normals at the hit triangle's three vertices instead, and one smooth 0.5 mm
press separates the two: on the shipped press the coat's own normals step **0.00022** of a unit normal between neighbours
where the plane's step **0.01292**, 59 times as much, for a gather over **225** coated vertices — and the cast is the
**0.736 ms** row above. `tests/hardware/test_vbts.py` makes the same statement on a synthetic press, where the largest
step between neighbouring pixels' normals falls from **0.01876** of a unit normal to **0.00031** and the picture's pixels
whose colour steps by more than 4 of 255 from **0.286 %** to **0.021 %**. The blend and the extra write cost the cast
about **0.12 ms**, which is the difference between the first row here and the tracer's budget.

**And the plane keeps its own reading, for a caller that has a plane and no mesh.** A pad's grid is chosen against its
mesh, not against a camera's resolution, and the *plane's* normal is a property of the *surface* and not of the grid: a
1 mm half-press tilts it by **0.178527** at the shipped 400 x 400 grid, **0.182727** at 64 x 64, **0.175843** at 32 x 32
and **0.162036** at 16 x 16 — one slope, four samplings, within twelve percent of each other
(`tests/hardware/test_vbts.py`). The depth's difference per *pixel* is that slope times the pixel's size, and on the same
four grids it is **1.4171e-5**, **1.1420e-4**, **1.7584e-4** and **3.2407e-4** — a spread of twenty-three times, reading
*steeper* the coarser the grid gets. So a grid decides the field of view and the plane's resolution; it does not decide
the normal, and the same gel at another grid is the same normal.

**Which of the two the weights read is not a matter of taste, and the measurement is the network's own answer.** Taccel's
checkpoint, handed the difference per pixel, answers **0.039 of 255** between a 0.2 mm press and a 2.0 mm one and **0.044**
between rest and that press — the same frame for every press, which is a picture of the reference photograph. Handed the
slope, the same two pairs move it by **130.945** and **89.112 of 255** (`tests/hardware/test_vbts.py`). A 0.2 mm
half-press makes a tilt of 0.037 and the weights read it; the same press makes a tilt of 3e-6 per pixel and they do not.
That is why `depth_to_normal` takes the grid's `pixel_size` where a caller reads a plane, and why Taccel's own renderer —
which derives its normal that way and does not — draws a still picture of a moving pad.

**And a normal's first two components are a *second* pairing, which the two ports do differently.** Taccel's array layout
is the transpose of this tier's — its rows are `x` — so the normal its own `depth_to_normal` makes of its array is this
tier's normal with the first two components **swapped**, while the *coordinate* fed beside it is the same one. Emulated on
one physical deformation, a 1 mm Gaussian dimple, the two frames differ at the same point by up to **136.56 of 255**, a
mean of **7.04**, with **25.99 %** of pixels moving by more than 8 (`tests/hardware/test_vbts.py`). This tier sends the
consistent pair: its coordinate is `(column, row)` and its first normal component is the slope along the columns, and the
panel's rays, its markers and its picture all come from that one grid, so the other pairing would turn the shading a
quarter turn away from the press a reader can see. Taccel's renderer pairs its normal with the other axis, which is an
inconsistency of its own rather than a measurement.

**And a grid is a field of view, which is a number two of its fields make and neither of them states.** `extent` is
`(width - 1) * pixel_size` — the span of the pixel *centres* — so a sheet that cuts the count and leaves the pixel size at
the asset's own does not coarsen its picture, it **narrows** it. The asset's own 400 x 400 at **79.375 um/px** spans
**31.67 mm** of a 40 mm pad to begin with, and the shipped tactile sheet's first grid — 64 px with `pixel_size` unstated —
was a **5.001 mm** window on that 40 mm gel, a sixty-fourth of its face. That is not a small picture of a pad, it is a
picture of the middle of one, and it reads as a *black* panel rather than as a narrow one, because a ray that hits
nothing comes back as a pad at rest (§14.5). The sheet states **0.625 mm/px** now, whose 64 pixel *footprints* tile the
pad's 40 mm face exactly (`tests/hardware/test_tactile.py`).

**What a grid that is not the asset's own costs is the reference photograph, and only that.** The network's answer is
added to the picture pixel for pixel and its positional encoding divides the pixel's index by the image's own size, so the
grid a colour frame is rendered at **is** the photograph's shape: `read_reference` and `VbtsRenderer` both refuse a pair
that does not match rather than resampling one to the other (`hardware/sensors/vbts.py`, §14.6). A sheet that states a
grid of its own therefore reads the depth plane, and one that states the grid the two files were made at reads the colour.

**A panel is painted on a chosen scale and not on that clip**, and the difference is a picture against a black rectangle:
the clip is 3 mm, the deepest indentation a 2 mm push produces is **0.0552 mm**, and a pad nothing is touching reads
**0.0003 mm** even at a jaw speed of 0.2775 m/s (`tests/integration/test_tactile_pad.py`) — so a panel painted on the clip
shows a working press at **4 of 255**, and one painted on a millimetre shows the same press at **13 of 255** and reserves
saturation for the deformations no press produces. **A grasp is the scale's other end**: the shipped cube sheet's carry
casts a plane **0.573 / 0.596 mm** deep at its deepest pixel, which the millimetre paints at **146 / 151 of 255** and a
5 mm scale at **29 / 30** — while the *vertex* read of the same carry is **0.778 / 0.781 mm**, a third deeper, so the scale
is stated against the picture a panel paints rather than against a press (§14.6, `tools/render_video.py`).

**And that near-zero is a subtraction rather than a quiet pad, and it is a *pair* of pads that shows the difference.** A
pad is carried once per **sub-step** and read after that step's sub-steps, so the whole gel stands one sub-step of its
frame's own travel behind the frame its rays are stated in: a **rigid** offset of every vertex and a deformation of none.
It is measured off the vertices that are glued — nothing integrates them, so their mean is the pad's rigid motion and
none of the elastomer's — and `VbtsRenderer._cast` takes it off the plane, which is what `pad_flow` already does for the
markers (`hardware.sensors.vbts`). Left in it is the arm, and measured over `tests/integration/test_tactile_pad.py`'s own
approach, whose fastest control step moves the jaw **9.26 mm**, the transport spans **-0.0694 .. +0.0087 mm** on one pad
and **-0.0687 .. +0.0000 mm** on the other: one rigid motion, seen by two mirrors whose normals point opposite ways. A
plane is an *indentation*, so the negative half was silently clipped and the pair read **0.0983 mm and 0.0000 mm** with
nothing touching either of them — a symmetric grasp drawn as two different pictures. **It is one sub-step and it used to
be one physics step**: a single write per physics step moved the gel once for a step whose ten sub-steps each re-snapshot
it, which is ten times these spans and is what moving the carry into the sub-step changed (§14.7).

**The lens is the number a *marker* is chosen against, and it is the one grid field that is not a resolution.** A pad's
markers are drawn where the camera sees them, so a dot that rises `z` off the contact face moves in the picture by the
parallax `(x, y) * (camera_level / (camera_level - z) - 1)` and by nothing otherwise. On the shipped 64 px sheet at the
tier's **27.5 mm** lens, a marker **13.3 mm** off the pad's axis moves **2.128 px** when it rises **2.5 mm** and
**0.803 px** when it rises 1.0 mm (`tests/hardware/test_pad_asset.py`), while a point on the axis does not move at all —
the parallax is radial.

**And that is the difference between this tier and the port it came from.** Taccel's own VBTS casts every ray along
`-z` and projects its markers as `(x, y) / pixel_size`, with `# TODO: Generate this via camera intrinsics` beside the
ray builder; the reference implementation's gel is photographed by a pinhole and its markers by `cv2.projectPoints` at
`camera_to_surface`. The size of what a parallel grid cannot draw, measured on this tier's own cycle: the furthest a
marker moves by the press is **2.25-2.37 mm** — **3.6-3.8 px** on the recording's own **0.625 mm/px** grid, against the
**0.0023 mm** it moves over the approach's own steps with nothing touching either pad — where the component an
orthographic projection draws as nothing is the lens's own parallax
(`tests/integration/test_tactile_pad.py`). At a **2.5 mm** lift the parallax alone is **2.128 px**, which is why the
reference is built this way.
Where 27.5 mm comes from: Taccel's sensor states a **60-degree** field of view over its own `400 x 79.375 um` image,
whose focal length is `0.5 * 400 * 79.375 um / tan(30 deg)` = **27.496 mm**, rounded; the reference's GelSight Mini
states **28.3 mm** for the same class of sensor. The default is a *field of the grid*, so a sheet that wants another lens
states it, and a grid whose rays would start behind its own lens is refused rather than cast.

**A pad reads a press and not an imprint.** The benchmark's object is a **60 mm** cube (`tasks.kit.CUBE_SIDE`) and a pad is
**40 mm**, whose picture spans **31.67 mm**: the cube's face covers the gel completely, so the plane at the deepest
reachable press is the gel's own squeeze, and no edge, corner or silhouette of the cube is in it. That is why the
benchmark's cube stays 60 mm however much a tactile picture would like a smaller object.

**What a plane carries is a press's extent and never its boundary, and the simplest press this sensor can be given says
so.** `tools/diag_tactile.py` presses one pinned pad with a flat **16 mm** square indenter, square on the coat, so its own
edge is the only boundary in the plane: **8 mm** either side of the axis, between columns 300 and 301 of the 400 px grid. At
the shipped 2 mm push the plane's peak is **0.0552 mm**, and across the indenter's own edge it steps **0.0015 mm** — the
same as the **0.0015 mm** it steps anywhere, so an object's boundary is not where the field is steepest, let alone a step
in it. Its *extent* is **20.74 %** of pixels read above half the peak for an indenter that is **25.52 %** of the picture.
So a plane is a soft print of the object's own size, blurred by the coat's **392** triangles (median **2.857 mm** across)
and by the gel's 5.93 mm of thickness; a sharper edge would be a finer coat or a harder gel, which are re-fits of the
sensor and not a choice of object (`tests/tools/test_diag_tactile.py`).

**A tactile image *of* an object needs a narrower one, and that is a second named object rather than a smaller cube.**
`tasks.kit.DIE_SIDE` is **25 mm** and `tasks.kit.BAR_SIZE` is **25 x 25 x 60 mm**, and `cup_spawn_mode: bar` is what both
tactile sheets state (`examples/configs/tactile-pads.yml`). The die's bounds are the picture's and the face's — inside the
picture's **31.67 mm** by **3.34 mm** a side, and around the pads' **17.56 mm** face by **7.45 mm** — and they are
necessary and not sufficient, which the measurement above is: what a narrower object buys is a smaller *print*, not an
edge. The bar is those bounds plus a height: an object *shorter* than the picture puts its lower edge below the pad's own
lower edge, and a 40 mm pad whose picture is 31.67 mm cannot have both clear the table (the gap is the **4.16 mm** between
their half-extents, at any grasp height), while a bar taller than the picture has no lower edge in frame and its top edge
lands **3.79 mm** inside it. Each grasp height is its own: the pads' flat face is a fixed window **36.17-53.73 mm** below the
tool point, the benchmark cube's height puts that window's lower edge on its own middle, and a box the picture can hold
cannot take that reading — the window is 70 % of a die's face, so putting it wholly above the mass leaves its lower
**5.0 mm** below the object, and a die loaded above its own middle tilts between the two pads instead of being pressed
flat. So a die and a bar are grasped with the window's midpoint (**44.95 mm**) on their own
middles, and a side grasp of a die is **refused**, because a side grasp's palm hangs 32 mm below the tool point and no
height both clears the table and reaches a 25 mm object (`tests/tasks/test_move_cup_mode_geometry.py`).

**And the press such an object gets is short, because what ends the run is the contact and not the close.** What a panel
carries when the pads *have* arrived is the contact's own extent rather than the object's shape — a **25 mm** face is a
quarter of the gel's own, and a plane is a soft print of the pressing surface blurred by the coat's **392** triangles and
by the gel's **5.93 mm** of thickness. The asset's stick mask pins the pad's back plane **and** a mid-layer — **450** of
its **675** vertices (`hardware.sensors.pad.PadFabrication.stick`) — so all 40 mm of the face is held, and the network's
own grid is a separate wall: `n2rgb.pth` reads 400 x 400 at **79.375 um/px**, which *is* the 31.67 mm. An object's band in
this plane needs a press deep and square enough to dominate the gel's own flow *and* a finer coat, and neither is a size.

**And the two pads of one grab are each other's mirror, because a lattice has a mirror and a mesher has none.** The two
mounts are one asset placed half a turn apart, which is a reflection in the pad's own face plane; Taccel's
tetrahedralisation is not symmetric under it — the nearest particle to a particle's mirror image is **1.9519 mm** at the
median, and only **17 of the 98** have a partner within **0.05 mm** (`tests/hardware/test_pad_asset.py`) — while the
lattice's every particle is its own mirror to **3.5e-18 m** (`tests/hardware/test_pad_lattice.py`). So a symmetric grab's
two panels are two pictures of *one* gel at two contacts, and no difference between them is the mesh's.

**And a narrow object is met by the *pads* long before that, so what ends its cycle is the meeting and not the ramp.** The
scripted close gives up **0.5 mm** of width per step while its jaws are clear and **0.05 mm** once they are within a
millimetre of the object (`control.scripted.GRIPPER_APPROACH_STEP`, `GRIPPER_PRESS_STEP`), and its gate — where the crawl
begins — is ``closed + press + margin``, which in the object's own terms is **its surface plus that margin however large
the press is**. A pad's contact face stands **6.93 mm** inside its jaw, so a jaw meets an object of half-width ``R`` at
``R + 6.93 mm``: the benchmark's **60 mm** cube is met **25** steps into a ramp of **65**, and a **25 mm** object **60**
into one of **100** (`tests/integration/test_close_reach.py`). **What that arithmetic leaves out is the gel.** A particle
contacts a shape from its own radius plus the pipeline's margin — **0.5 mm** and **0.25 mm**
(`hardware.sensors.gel.GEL_PARTICLE_RADIUS`, `deps.newton_pad.PAD_SOFT_CONTACT_MARGIN`) — so a pad's surface reaches
**0.75 mm** past the face it is stated at, fifteen control steps of the crawl, and a 25 mm object is met at control step
**136-138**: some twenty steps before its *faces* would arrive, and before the close has spent two thirds of its ramp. The
press then grows for **four to twelve** steps — the runs measured end at 140-150 — and what the end leaves in the picture
is a function of where it lands: over the runs this was written on, with the gel carried by a **teleport**, the deepest
either panel read over a whole run is **0.0940 mm** on the run that ended at 142, **0.1346 / 0.1360 mm** on one that ended
at 143, **0.1685 / 0.1624 mm** at 144, **0.3296 / 0.3119 mm** at 149 and **0.5152 mm** at 147, over **6.2 %** to **25.4 %**
of a panel on the sheet's own 64 px grid — the object's **25 mm** footprint inside a **39.375 mm** picture, and therefore
the object's own shape; on one run the object was thrown on the step the pads arrived and the deepest reading never even
reached the **0.05 mm** this tier bounds a carried pad at. Three things end it, and all three are the contact: the whole
model leaving the representable range at once, with the joints quiet (**|velocity| under 0.02 rad/s**) right up to it; the
*object's* own state exploding — measured **245 km** off the table at control step 140 with every particle still finite;
or the object being squeezed gently out, the **25 mm** die's plane dropping to exactly **0.0000 mm** at step 143 with the
joints at **1.32 rad/s**. So the numerical death the earlier reading took for the object being *unmet* is the
**contact's**. **The benchmark object's own cycle is no longer one of those deaths, and no longer left on the table
either**: its close *ends* — the criterion reads the pads rather than a jaw sensor a pad blinds
(`control.scripted.PAD_GRASP_PRESS`) — the cycle runs all eight phases, and the tool brings the cube with it: the object
rises **+135.9 mm** of the **150 mm** the lift climbs, against the **0.009-0.155 mm** the same measurement read while the
gel's rigid motion was a position write (§14.7). A **narrow** object is still thrown by the meeting — a 25 mm face is a
quarter of the gel's own — and the same press puts **0.0016 N** on the finger's spring: the gel's reaction reaches *it* by
a **position write**, not a constraint. Its pinned layer is not the cause of the ends above — a 25 mm object reaches
**3.01 mm** into it against **2.69 mm** on another run, and clearing those particles out of the contact set still ends the
cycle at **146** and **182** against the **140-150** it ends at untouched.

**And the object's cross-section is not a lever either, which is what `cup_spawn_mode: rod` was added to ask.** A rod is a
**25 mm cylinder** — the one object a pad meets along a **line** rather than a face, on the reasoning that a curve gives
the gel's overhang nothing to wedge against where a box's corner does. It ends at control step **141**, against the bar's
**140-150** and the die's **143**: the same grip, the same step, and a different cross-section, so a curve buys nothing a
box's corner does not — what a 25 mm object runs short of is a jaw that can hold it (`tasks.move_cup.assets.ROD_RADIUS`).

