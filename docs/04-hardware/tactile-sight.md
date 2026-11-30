# 04 Hardware — what a pad's rays are cast at: its own coat, or the scene's shapes

This is the tactile family's **§14.9**: the entry field that decides which surface a pad photographs, and what the two
answers are. The entry itself, its reads and its panel are §14.6, in [tactile-sensor.md](tactile-sensor.md); the grid and
the cast the tier has always had are §14.1 to §14.4, in [tactile.md](tactile.md).

## The field

A `kind: tactile` entry may state **`cast_at`**, one of `hardware.sensors.tactile_constants.PAD_CASTS`:

* **`coat`** — the tier's own and the default: the pad's **own coat**, the elastomer's contact face, refitted to the
  solver's vertices every frame and raycast with the mesh in `hardware.sensors.vbts_cast`. Every number in §14.1 to
  §14.8 was measured this way, it is what Taccel's own renderer reads, and a pad that states nothing has it.
* **`shapes`** — the **model's own shapes**: the object the gel is pressed against, cast with
  `newton.intersect_ray` in `hardware.sensors.vbts_scene`. It is the arrangement ViTaForge's own tactile sensor has —
  TacEx's `GelSightSensor` reads the depth of its own RGB-D camera (`resolution=(320, 240)`,
  `clipping_range=(0.024, 0.034)`) and never the elastomer's mesh.

A *renderer* says how a pad is drawn and this says what its rays meet, which is why they are two fields rather than two
renderers: the grid, the lens, the network, the markers and the picture are one sensor's either way. A name outside the
two is refused where the entry is read (`hardware.sensors.tactile.tactile_cast`), the way a renderer's is.

**Why a second surface exists is a resolution, and it is the coat's.** The pad this repository ships is an asset: 43
cast vertices, 59 triangles, a **7.967 mm** median edge across a **31.67 mm** picture (§14.1). A plane taken from it is
a mosaic of the gel's own facets and nothing finer, and a colour frame made from it is a picture of *the gel*, because
what bends between those vertices is what the network is handed. A shape has no such limit — it is the object's own mesh
— so `cast_at: shapes` is the same sensor reading the object instead of the elastomer that is wrapped around it.

## Where the rays begin

**The grid's own rays begin inside the body the gel is glued to, and a cast at the shapes has to start elsewhere.**
`PadGrid.rays` puts every origin where the ray crosses `z = ray_start_level` — 10 mm, which on the shipped pad is
**4.075 mm past the mounting face** (`PadMesh.thickness`, 5.9253 mm) and therefore inside the finger the gel is glued
to. Measured on a box stood there: **more than 90 %** of the grid's rays meet it, and on a coat cast that does not matter
— the coat is nearer than the finger and is what they hit — while a cast at the shapes reads the finger as though it were
the object. `tests/hardware/test_vbts_scene.py` is the committed case.

So `ShapesSight.heights` starts each ray **one grid pixel in front of the mounting face**, and neither number is
arbitrary: the mounting face is the deepest point of the sensor's own volume, and one pixel past it clears a **gel glued
flush to a body**, which puts that body's surface *exactly* on the mounting face where a ray that starts on a face meets
it at distance zero. Measured on a box stood on the mounting face: the whole picture comes back at the depth clip; one
pixel in front of it, none of it does. What the margin costs is the sliver of gel between it and the mounting face —
**0.0794 mm** of a 5.9253 mm pad, a sixteenth of the 3 mm `depth_clip` — and a hit's height does not depend on where on
its own line a ray started, so the margin is a *visibility* choice and not a measurement one
(`CAST_CLEARANCE_PIXELS`).

## What a plane reads, and what a picture is made of

Both casts answer the **height in the pad's own frame above the contact face**, in metres, on the same grid, clipped to
`[0, depth_clip]`; zero means the same thing on both — nothing has come inside the gel here. What differs is what is in
them.

**The normal is where the two casts part company.** The coat's own normal is the mesh's, blended across the triangle a
ray hit, and that is what makes a coarse coat photograph smoothly at all (§14.3). A cast at the shapes has no mesh of
this renderer's to blend at, so the plane's own reading is the normal a picture is handed
(`hardware.sensors.vbts_cast.depth_to_normal`, which is Taccel's own route), and the slope it reads is the *object's*,
magnified by the pad's own lens: a pixel's side on the elastomer at rest is `pixel_size`, and the object's face stands
above the contact face where the fan is narrower. Measured on a box face turned 10 degrees from the pad's at 1.5 mm
above the contact face, the plane's own slope is **0.1633** against the object's **0.1763** — the 0.079375 mm pixel
seen through a 27.5 mm lens (`tests/hardware/test_vbts_scene.py`).

**And that slope is what fills a print, where the gel's own plane cannot.** Measured with
`python tools/diag_tactile.py --cast-at shapes --push-mm 3.0`, on the 16 mm flat indenter that tool presses with, one
millimetre of it inside the gel: the **shapes** plane peaks at **1.0000 mm** and is off the rest plane over **27.56 %** of
the picture, and the plane's step **at the indenter's own edge column** is **0.0000 mm** against the **1.0000 mm** it
steps anywhere — the object's edge is a *step*, because the object's face is a plane and the ramp happens elsewhere. The
**coat** plane of the same instant reads a peak of **0.0811 mm** over **43.38 %** of the picture, and the two planes
differ by **0.2632 mm** on average. The same tool's own committed numbers are §14.4's; this is the pair beside them.

What that is worth to a *picture* is the committed case: over the object's own footprint — **14.84 %** of the picture —
the colour frame made from the shapes moves **30.76** of 255 from the reference photograph, where the frame made from
the coat (the pad at rest beside it) moves **8.61** (`tests/hardware/test_vbts_scene.py`). So a face with a slope in it
is *filled* on this cast and is its own rim on the other, which is §14.6's plateau seen from the other side.

## The markers are the gel's, whichever cast the RGB is

**`cast_at` selects what a pad's colour frame and depth plane are *of*, and nothing about its dots.** A pad's 64 markers
are printed on its coat, and `VbtsRenderer.markers` interpolates each one on the coat mesh the *solver* deformed — the
same body `markers()` and `pad_flow` read on a coat cast, reached before either cast path and independent of it. So a
`shapes` pad draws its picture of the **object** with its dots from the **elastomer** over it, which is what a real
sensor's photograph is: a membrane with a printed pattern, printed on the membrane.

The two reads being independent is a committed case rather than a claim: one deformed state handed to both casts gives
two different depth planes and **the same marker points**, and a half-millimetre dome on the coat moves them
(`tests/hardware/test_vbts_scene.py`).

## What it costs

**7.0x a coat cast, measured by the same tool.** `python tools/diag_tactile.py --push-mm 3.0` reports **4.847 ms** per
cast at the model's shapes against **0.693 ms** per cast at the coat, on a 400 x 400 grid, one pad, one environment —
where the same pair was **19.786 ms** and **0.723 ms** (**27x**) before the cast was put in the shape the coat's has
always had. Two things were on that path that are not a cast:

- **The grid was read again every frame.** `PadGrid.rays` is 160,000 rays built out of `pixel_axes`, and a grid is asset
  state: the same rays for every frame of a run. It is uploaded once per grid now, and **10.5 ms** of the 19.8 was that
  read. `tests/hardware/test_vbts_scene.py` counts it — five casts of one grid read it once.
- **The transform was a host matrix multiply.** `newton.intersect_ray` is handed world-space rays, and turning 160,000 of
  them with a `(160000, 3) @ (3, 3)` on the host is **3.7 ms**; the same multiply in
  `hardware.sensors.vbts_scene.pad_rays_to_world_kernel` is **0.05 ms**, which is the arrangement §14.3 already states
  for the coat. The same file pins the *pose* that kernel applies: a half turn about the pad's own axis has to mirror
  the picture across the columns exactly, and that is the half of a cast no cost can check.

**What is left is newton's, and it is not the query.** `intersect_ray` builds its kernel on every call — the decorated
kernel is cached by warp, but the module hash behind it is recomputed, and that is Python per call — and **the cost does
not depend on the cast at all**: the tool times the query on its own and reports **4.101 ms** for 160,000 rays against
**4.002 ms** for **one**. A caller cannot reach the kernel object through the public API, so this is the cast's floor; a
run with two pads on this cast pays about **9.7 ms a control step**, against the 0.6-0.7 ms a camera frame costs (§4).
It is a reading to ask for rather than a default, and it is no longer 40 ms of one.

**And what it reads is the object's intrusion, not the elastomer's deformation.** The two agree only where the gel is
stiff enough to stop the object, which on this tier's material it is not: a press that indents the coat **0.0811 mm**
leaves the indenter **1.0000 mm** inside the gel, and the shipped cube's own close reads **0.7501 / 0.7591 mm** of coat
against **0.3061 mm** of deepest overlap (§14.6). So a `shapes` plane is the object's own position and the coat's plane
is the gel's own answer, and neither is the other's correction. A picture drawn from the first is the object's shape at
the grid's resolution; a picture drawn from the second is the elastomer's bend at the asset's.
