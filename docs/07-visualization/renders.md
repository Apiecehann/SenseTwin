# 07 Visualization — what a run's frames and states become

This is the module's **§8**, in its own file because `media.md` reached its line limit; a section number is
stated by the module's README ([README.md](README.md)) and does not move. §7 and §9 are `media.md`'s.

## 8. What a run's frames and states become

Two recorders write a picture here, and they answer different questions. The **camera video** is what the task's own
sensors saw, which is what a model consumes and what "what did it see when it failed" means; the **state-drawn frame**
is a schematic of the *physics* drawn from state, which is what a grasp is diagnosed with. Neither replaces the other,
and the second works on a run recorded before any camera existed.

**The camera video** — `visualization/video.py`, driven by `tools/video_from_recording.py`:

- **A run writes no video.** The frames go into the run's recording (`docs/11-recording`) and the video is derived
  from it on demand, because two artefacts holding the same frames are two artefacts that can disagree, and a
  collection of 64 environments does not need a video written to be useful. `python tools/video_from_recording.py
  runs/<task>/<run>` writes `<run>/video/<view>.mp4`, `panel.mp4` and `video.json` — one frame per view per recorded
  step, at the recording's own control rate, so a video of N steps plays at the speed the run ran.
- Each command reads the source recording once. Its output summary uses the written video metadata,
  so reporting row and environment counts does not load another copy of the recording.
- The tool needs no simulator and no GPU: reading a recording and encoding a frame is numpy, Pillow and a codec, which
  is why the whole path is tested with no scene at all (`tests/tools/test_video_from_recording.py`).
- The views are the **task config's own** (`tasks.cfg.SensorsCfg.views`, the camera entries' names), carried in the
  recording's schema, so a video draws exactly the cameras its task declared and a task with no camera has no frames to
  draw.
- `panel.mp4` is the views concatenated on the image's second axis, in the declared order, **at one height** — the
  tallest view's. A shorter view is drawn at the largest **whole number** of panel pixels per frame pixel that fits and
  centred on the background rather than stretched, which is what lets one panel hold views that are not one size: a run
  that records two 480x270 cameras and two 64x64 pads (`docs/04-hardware` §14.6) writes a **1472x270** panel with each
  pad's picture at 4 panel pixels per frame pixel, letterboxed by 7 rows top and bottom. A whole factor because a frame
  is a grid of samples and a fractional one moves every pixel off it — the rule a pad's own panel and
  `visualization.software.side_by_side` already follow. Views of one size are drawn as they come, so a camera-only
  recording's panel is the concatenation it has always been. One view is not a panel, and a recording that has one says
  so in `note` (`tests/visualization/test_video.py`).
- RGB only: a video is a picture, and depth is a value per pixel that a codec destroys. The recording can carry depth
  and the reader hands it back in metres (`Recording.depth`). The one depth *picture* in the repository is the camera
  diagnostic's, per view and on the range that view measured, and it is a diagnostic rather than this path
  (`docs/04-hardware` §6).
- It **reads** a frame; it does not render. The sensors are built by the task and updated by the scene, and reading one
  is what makes the ray tracer run (`docs/04-hardware` §4), so what a run pays for is the *read*: every world in a
  vectorised scene is rendered whether or not it is written, and `--video-env N` chooses which world's frames are kept,
  not the work they cost. The read happens **outside** the CUDA-graph-captured step, because a graph cannot capture a
  kernel that traces rays.
- `--video-env all` keeps **every** world's frames, one entity each, which is what a dataset needs (every episode of a
  wave gets a video) and costs an encode per world per step — `docs/11-recording` §4. The tool takes `--env N` to
  write a video of one of them.
- **The recorded frames can be viewed through another lens**, which is how a *recording* made with one camera is shown
  as another. The recording states the lens it drew them through (`docs/11-recording` §2), so
  `tools/video_from_recording.py --projection fisheye_equidistant --fov 170` re-projects each frame — per output pixel,
  its ray is computed and sampled in the source frame — with no simulator and no second render. The flags are the ones
  above, from `tools/lens_options.py`, which both tools share; a recording that does not state its lens is **refused by
  name**, because a projection cannot be recovered from a picture. Both lenses are written into `video.json` and the one
  viewed through is printed. Measured on a 660-step collect run, a wrist frame re-projected into a 170-degree fisheye
  and back returns with a mean error of **1.31** of 255, and every pixel outside the pinhole's own **81.42-degree**
  diagonal field of view is exactly the fill — nothing is stretched outwards.
  `visualization/reproject.py` refuses an orthographic lens on either side: its rays are parallel, so a 2-D frame
  carries neither the depth a ray needs nor the lateral extent a target needs.
- **This is the weaker of the two ways to a wide frame**: a run whose mount names the projection draws one with a ray
  for every pixel, where this path has no sample at all outside the recorded lens' field of view
  (`docs/04-hardware` §4 has that measurement: **0.363** of 255 agreement inside the pinhole's cone, fill on
  **1.0000** of the pixels outside it against geometry on **0.5326**). A target pixel's ray is taken through its
  **centre** (`LensModel.pixel_centres`), which is the grid the ray tracer draws from; measured, taking it from the
  pixel's corner instead — a half-pixel shift of the whole target frame, invisible in an identity — left the same
  comparison at **0.658**.
- Frames are **appended, not held**: a writer is opened by the first frame and the recording never keeps more than one
  frame per file, against **256 MB** of raw rgb for 660 frames at 480x270. The codec is what makes keeping every frame
  affordable: **0.40 MB** on disk for 660 frames of both views (wrist 0.25, scene 0.15, panel 0.37).
- Refusals, from the tool, exit **3**: a path with no recording in it, a recording with no colour frames, and a view it
  does not have. The run's own refusals are `docs/11-recording` §4 — an explicit `--video` on a task whose
  `sensors.entries` hold no camera, and a `--video-env` outside the run's width, both before a scene is built.
- `run.json` says what the recording will hold (views, encoding, environment), for the reason the export block exists: a
  directory that contains a recording should say so without a reader listing the tree.
- **A collection or an evaluation is not one video but a hundred trials**, so the tool also writes them per trial:
  `--per-episode` writes one video per episode, named by **the trial's seed and its outcome** —
  `seed-001043-failed-panel.mp4` — plus `gallery.html` and `gallery.json`, a page that groups the trials by outcome
  (successes first, then the errors of an episode that ended early, then the misses) and captions each one with its
  seed, its length and its world. The three words are the episode's own flags (`visualization.gallery.outcome_of`):
  `success` for a latched predicate, `failed` for an episode that ran its horizon out, and `error` for one a
  termination term ended early — here the cube leaving the workspace. **The name identifies the layout and not the run**
  a video was found in: a trial *is* its seed (`docs/08-runtime` §6), so an evaluation's gallery opens beside the
  collection it was trained on, seed by seed.
- Both halves measured on real runs, 6 trials each, `--video-env all`: a cube-in-plate collection at seed 1000 gives six
  successes in **one wave**, one video per trial of 274-354 rows, named `seed-001000-success-panel.mp4` through
  `seed-001005-success-panel.mp4`, on a page reading **6 success, 0 failed, 0 error**; the ACT checkpoint evaluated at
  seed 2000 gives **0 success, 0 failed, 6 error** over **4 waves** — every one of those six episodes ended by a
  termination term rather than by the 660-step horizon, which is a mechanically recorded fact and not an inference from
  the returns.
- A trial's name needs the recording to say which trial it was: the closing line carries `seed` and `trial`
  (`docs/11-recording` §5). A recording written before that is named by episode number instead
  (`episode-000007-failed`) and the page says so; a trial whose world the recording did not keep frames for is reported
  in the same note rather than invented, because a recording holds one world's frames unless it was asked for every one
  (`--video-env all` is what gives every trial a video). A recording whose closing lines carry no termination flag gets
  the same treatment: an episode that ended early cannot be told from one that used its horizon, so everything that did
  not succeed reads as `failed` and the note says which of the two words the file could not earn.
- What keeping the frames costs the *run*: the same 4-environment collect command at seed 5 with both views, two runs
  each way, takes **110.6 ms** per control step with the frames in the recording and **102.8 ms** without them — **3.9 ms
  per camera per step** for reading, encoding and logging one, against **0.6 ms** for the read alone
  (`docs/04-hardware` §4). What keeping the bytes costs is `docs/11-recording` §4.
- What the files hold, measured on two real runs: the collection's 301 frames decode to
  300 frames that differ at all, **7.07 %** of the wrist panel changing per step against **2.53 %** of the scene panel,
  with the object's paint present in all 301 frames; the evaluation's 660 frames are the same two panels at **8.18 %**
  and **1.17 %**, and the object covers at most **2.4 %** of a frame — the model never brings it near the hand, which is
  what its 0 successes look like.

**The state-drawn frame** — `visualization/software.py`, driven by `tools/render_video.py`:

- It draws the **collision** meshes the physics resolves, at live poses, in pure numpy — no GPU renderer, no camera
  sensor, no scene prims — so it works on a run recorded before any camera existed and it shows the geometry the solver
  actually collided rather than the visual meshes. **Each pad's gel too, the one soft body here**, as that body's closed
  surface from the sensor's own world vertices: a pad is a soft body whose contact with the object is a particle
  interaction no contact sensor reports (`docs/04-hardware` §14.5), so rigid meshes alone show the fingers pressing with
  bare metal where the gel's 6.9 mm is. The *coat* will not do — it is the contact face of that body, a disc edge-on to a
  camera that looks across the closing axis. It is a painter's algorithm with no z-buffer, and therefore a
  *schematic*: the camera tier's depth buffer (`docs/04-hardware` §4) is what a metric on a picture should be read
  from. Culling uses `normal · (eye − centroid)`, or the view direction for the orthographic mode, and triangles are
  subdivided to `MAX_EDGE` first.
- **It is the one renderer here that draws from state rather than from rays.** A panel projects through a `LensModel`
  (`docs/04-hardware` §4), so all eight projection modes and both distortion models come out of it. It walks the
  collision meshes instead of tracing them, and `tools/render_video.py` takes the tier's own lens flags:
  `--projection NAME`, `--fov DEG` (the focal length is solved for), `--scale PX_PER_M` for the orthographic mode's own
  unit, and `--distortion k1,k2[,k3]`, `--tangential p1,p2`, `--polynomial k1..k4`. The panel caption names the
  projection it was drawn at, and an orthographic panel states its extent in metres.
- Three things a polygon rasteriser needs that a projection does not provide, and each is a property of the lens: the
  **cull direction** (a parallel projection asks the normal against the view direction, since the converging test keeps
  a face with no area under it), the **sort key** (`LensModel.project` returns the forward distance for the modes that
  look along the axis and the distance from the eye for the wide ones, where the forward distance is not monotone along
  a ray), and the **discontinuity** — a triangle with a vertex on each side of a panorama's longitude wrap, or of a
  radial map's branch point behind the camera, projects to a polygon that has nothing to do with the surface it came
  from. The guard drops a triangle covering more than a quarter of a panel (measured: a legitimate 20 mm triangle spans
  12.8 x 5.6 px at the wrist lens and 20.1 x 8.8 px at 960x540, against a 120/240 px threshold); the pinhole and
  orthographic modes carry no guard because their maps are injective.
- Traps, each of which drew a plausible wrong picture: `/cup` in the cached layer (default prim `cup_yellow`) resolved
  to nothing, so the fallback proxy cylinder hung 43 mm of a 92.5 mm cup below the top — use the `/cup` wrapper (1152
  triangles); the table's top face is one triangle 1.2 m across, at 1.87 m against the cup's 1.96 m, so it painted the
  cup's lower **18 pixel rows** away, fixed by `subdivide()` to `MAX_EDGE = 20 mm`; and `cylinder_mesh` had **0 of 96**
  faces pointing outward, so culling drew **48 of 48** inside faces while the silhouette moved 48 rows against 49 and
  **1150 of ~1259** pixels changed. Rule: read the prim the simulator spawns, print the number the picture implies, and
  subdivide before sorting. The simulator was right: the cup settles **1.85 mm** into the table, steady to step 399.
- Driver `tools/render_video.py`: `--cup-spawn-mode` defaults to the task config's object, `--horizon` to unbounded,
  and `--views` to the task config's own view list. `--views wrist|scene|wrist,scene` draws one panel per named view,
  in the order given, from **one** placement list, so two panels cannot be two different states; the shipped task
  carries both, so the default recording is two panels — wrist left, scene right, a 4 px seam. Each panel is drawn at
  the video's panel size through that mount's own optics: `focal_px * width / mount.width` keeps the mount's field of
  view, so a panel is not an upscaled sensor image — 73.74 deg for the wrist mount, 58.11 for the scene one. Every
  panel carries a caption read off its own mount, and the full instrument block goes on the first **world-fixed** view,
  or on the first panel when there is none. An unknown view name, and a task that declares no views with no `--views`
  override, are errors with a reason: this tool draws through the task's mounts, so a task that carries no camera has no
  mount to draw a panel through — watching a state-only run is what §3's backends are for. **Neither the block's
  `sensors.renderer` nor a camera entry's own reaches any part of this tool.** The panel is `visualization/software.py`
  whatever the sheet states, so a sheet written to select another backend is drawn by neither that backend nor the
  tracer, and nothing in the frame says so: a video made that way was read as that backend's own render. The tool
  therefore prints the backend it is *not* (`renderer_notice`) and names the route that draws one — a run records a
  backend's own frames and `tools/video_from_recording.py` writes them (§8).
- **A pad panel is the one panel here a sensor drew.** `--pads pad_left,pad_right` appends one panel per named
  `kind: tactile` entry, resolved from the same sheet the views are and refused the same way; the order names the order,
  so a four-panel frame is `wrist | scene | pad_left | pad_right` at 4 x the panel width. The panel paints whichever of
  the sensor's two pictures it has — the **depth plane** on `--pad-scale-mm`, which is not the grid's `depth_clip` because
  a 2 mm push indents this gel **0.0552 mm** against a 3 mm clip, or the **colour frame** the network makes of that plane
  — with the pad's 64 fabricated dots over either and each dot's motion drawn beside it at four times its size
  (`docs/04-hardware` §14.6 is what the two pictures are and which sheet can carry which). What that panel shows is
  **read back frame by frame off the recording**, and the numbers are the recording's: the last frame's two pads are
  indented over most of their pixels, at means an order of magnitude above the same panels' first frame, and the two
  panels hold thousands of distinct colours against the wrist view's hundreds — the pads' own dots and the press between
  them are what makes a panel a sensor's picture rather than a second camera's. The **tier's own 400 x 400** sheets
  (`examples/render-video-tactile-rgb/run.sh`) are drawn by the network instead of painted, so their panels are the
  network's own shading and move with the press by a mean of several of 255. **A colour panel is a picture of the gel's
  tilt and not of its depth**, so the edge of a flat print is what shows in one and the print itself only in a depth
  panel — `docs/04-hardware` §14.6 has the measurement, and it is the reason the two sheets' panels of one press look
  like different events. So four panels of one frame are four different pictures, and two of them are one gel.
- `--physics-preset {precise,approximate}` applies `runtime.cfg.InstanceCfg` and checks the task's requirement
  (`docs/08-runtime.md` §2), so a recording cannot hold an arm the task refuses and the banner cannot mislabel it.
- The writer is given `macro_block_size=1`: its default takes the frames up to a multiple of 16 and **resamples** them,
  which wrote a 960x540 render as 960x544 and moved a two-panel recording's seam from column 777 to 782.
- Measured, recording the same three frames three ways: scene-only and wrist-only write 960 × 540 frames with **1025**
  and **619** distinct colours (not blank), and both writes **1924 × 540**. In the composite the right panel is
  byte-identical to the scene-only recording and the left panel is identical to the wrist-only one below row 200 — the
  only difference is the annotation band at rows 39-175, which is the shorter block a close-up panel is drawn with.
- Recorded that way, one registered episode at each preset: 310 frames each (10.33 s at 30 fps) at 1924x540 px, and all
  **twelve** runs (six per preset) end the 311-step episode the same way, terminated by success. An extremum *inside*
  the grip is not a preset comparison, though: the blocked wedge reads 2.16-3.11 deg at `precise` against 1.62-4.29 at
  `approximate` over six runs each — a spread that swallows the difference between the arms — while the outcome is
  reproducible. Hand-checked rather than eyeballed, because a frame cannot be quoted: the object holds **57 %** of the
  wrist panel at the grasp and **57 %** again mid-carry, against 4.5 % while the hand is still on its way down to it.

