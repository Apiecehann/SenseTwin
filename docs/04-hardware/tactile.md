# 04 Hardware — the tactile tier: a gel pad, its solver and its renderer

## 14. A gel pad is an asset, a soft body, and a ray cast of its own

A visuotactile sensor photographs a piece of elastomer. That is three things this tier had no home for, and this section
is where they live: an **asset** (`hardware/sensors/pad.py`) — the tetrahedral body, the mask of the vertices glued to
the finger, the mask of the ones the camera sees and the marker dots printed on those; a **body**
(`hardware/sensors/gel.py`, which states what a run says and the one call that adds it, over the three files beside it —
`gel_material.py` for the elastomer and the numbers a contact reads of it, `gel_attachment.py` for the placement
arithmetic and the five kernels that write a pad into a state, `gel_body.py` for the handle those writes are made
through) — the asset added to a Newton model as a soft body VBD integrates; and a **renderer**
(`hardware/sensors/vbts.py`) — a ray cast at the deformed coat and a small network that colours the depth plane it gets.
The three meet at one value, `PadState`: a pad's pose and its vertices, which is what the physics publishes and the only
thing a renderer reads.

**Why the renderer casts its own rays, which is the whole reason this is a tier and not a camera.** Every camera this
framework draws is drawn by the Warp tracer, which is handed a shape BVH — `newton.geometry.build_bvh_shape` walks
`model.shape_count` (`docs/04-hardware` §4). A gel pad is not a shape: its surface is a function of an integrated particle
state, so no camera of this tier can photograph one at any resolution. So the pad's renderer owns a `wp.Mesh` over the
pad's **coat**, one ray per pixel, and the same arithmetic the tracer does for a rigid body — except that the mesh is
rebuilt from the solver's own vertices rather than refit from a prim's transform.

**The entry a task declares is §14.6**, in [tactile-sensor.md](tactile-sensor.md), and the run it declares is §14.5, in
[tactile-run.md](tactile-run.md); §14.7, what carries an object out of a coupled step, is in
[tactile-coupling.md](tactile-coupling.md), and §14.4's numbers are in [tactile-numbers.md](tactile-numbers.md). What
this file states is the three parts under them — a pad that loads, a pad that simulates and a pad that draws — each with
a test that fails if it stops being true.

### 14.1 The asset: one tet mesh, three index sets, and one index space

**A pad is one rig from one of two sources**, and `read_pad` reads both: a *fabricated* body, which is data, and a
*lattice*, which is a cell size and a count. The sheets run the lattice, `assets/pads/franka_pad_lattice.json` —
Taccel's Franka pad's own three sizes, a 40 x 40 mm face 5.9253 mm thick with a 2.9713 mm shoulder and a 33.9134 mm
mounting face — cut into **14 x 14 x 2** cells of **2.8571 mm**: eight numbers that build **675 particles, 1,960
tets, 392 coat triangles and 64 markers**. Taccel's own fabricated asset (`franka_pad_1e-05.json`, **15,872 bytes**,
98 vertices and 232 tets, by `tools/pad_asset.py`) is still tracked: its median tet edge is **7.7269 mm** on a pad
5.9253 mm thick, coarser than the pad is thick, which is the resolution this tier needed. Both are text and both are
tracked, and `tools/pad_lattice.py` writes the one a sheet names (`examples/pad-lattice`).

**The count across the pad is not a free parameter, and how fine it should be is a measurement.** A cubic cell needs
``cells`` across the 40 mm face and ``cells / 13.46`` through the thickness, so the candidates are 13 (3.0769 mm), 14
(2.8571 mm), 27 (1.4815 mm) and 40 (1.0000 mm), all four cubic to 4.00 % or better. **14 ships**, and the reason is a
count that is a property of the body: with the glued face pinned and one stated tangential load, the **27-cell** body's
coat reads **0.3949 mm** at the tier's iteration count against the **0.1184 mm** it converges to at eighty, where the
shipped body reads **0.1226** against **0.1201 mm** — and at the **material's own** viscosity, where the same window is a
flow rather than a fixed point, the 27-cell body has **1,034 of its 14,580 tets inverted** at the tier's count where the
shipped body has **none** (`tests/hardware/test_gel_shear.py`, §14.4). **The step is the other half of that count**: VBD
builds its damping penalty as `k_damp / dt`, so at the **1/6000 s** a play cycle integrates at — `sim.dt` 1/600 s over
`num_substeps` 10, five times the rigs' own 1/1200 s — the tier's count leaves the 27-cell coat **multiplying** (**8.7 mm**
thirty sub-steps past a carry's stop, **27.6 m** by the end of the window) where the shipped body settles at **11.4 um**
and the finer one does too at **60** sweeps (`tests/hardware/test_gel_coast.py`). That is what a run pays for the count a
finer body is not converged at, and it is the NaN a padded play cycle dies of. On the shipped play cycle the finer body
completes the close and lift at the gel a carrying sheet states with nothing inverted; the counts this section used to
quote for it — a worst tet **-1.75**, a coat driven **6.0-7.5 mm** — predate the gel being written onto both halves of its
contact pair. What the finer body costs is resolution and not correctness: the coat is still sampled **2.8571 mm** against
Taccel's own **5.8067 mm**, twice as finely, and the cell is a quarter of that mesh's median tet edge
(`hardware.sensors.pad.PAD_LATTICE_CELLS`).

**What either file states is the same three things**: the body, the `stick` mask that is glued to the finger (the
lattice's two layers from the shoulder up, **450 of 675**; Taccel's 55 of 98 above `z = 2.9 mm`), the `coat` mask
the camera sees (**225** of 675; 43 of 98 at `z = 0`), and the **64** markers, **8 x 8** over `+/-13.3 mm` and stored
as a weight on a coat triangle rather than as a point.

**The pad's own frame is the one convention in the file**: `z = 0` is the contact face and `+z` runs into the finger, so
the mounting face is at `z = 5.9253 mm`. Every mask and marker is stated in it.

**One index space, and that is the format's whole reason for existing.** Taccel's fabricator writes three: `coat_mask`
over the body's vertices, `coat_mask_surf` over the *surface* mesh's, and `vtkOriginalPointIds` as the bridge — so the same
word means a different vertex depending on which array it is read with, and on Taccel's pad the two coats even have the
same length (43). Applying the wrong one produces a plausible picture rather than an error. This format states every set
over the **body**, and the coat's triangles — 392 on the lattice, 59 on Taccel's mesh — are *computed* from the tets
and the mask, so a file cannot name a triangle its own body does not have. `tests/hardware/test_pad_lattice.py` and
`tests/hardware/test_pad_asset.py` pin it on both: the boundary is closed (every edge in exactly two triangles, V - E +
F = 2), the markers reconstruct the fabricated grid to **3.5e-18 m**, and a write and a read is the same rig to the bit.

**The grid is the sensor's and not the asset's.** `PadGrid` is `width`, `height`, `pixel_size` [m/px], `ray_start_level`
[m], `depth_clip` [m] and `camera_level` [m] — the pad tier's analogue of a camera's lens and mount, so the same asset at
two grids is two sensors. The shipped 400 x 400 at **79.375 um/px** covers the pad's central **31.67 mm** of its 40 mm,
which is Taccel's own field of view. The pixel convention is stated once, in `PadGrid.pixel_axes`: **columns run along
the pad's `x`, rows along `y`**, both centred on the grid's midpoint. **The rays are one camera's** — each crosses
`ray_start_level` and passes through its own pixel's point on the contact face, so the footprint at rest is that field
and a deformation is seen with a lens's parallax; §14.4 has the numbers and why a parallel grid cannot show a marker move.

### 14.2 The solver: the body is ours to build and Newton's to integrate

**It is its own file**: [tactile-solver.md](tactile-solver.md) — what `add_gel_pad` writes, the material it converts, the
press a pinned pad reads, and the one constant the declared Newton changed the unit of.

### 14.3 The renderer: one ray per pixel, and a residual against a photograph

`VbtsRenderer` is the pipeline Taccel established, in its own order, because the network was trained on its output: a ray
per pixel from the grid's own lens; the hit's **drop** along the pad's `-z` becomes a depth clipped to `depth_clip`, which
is the signal a study reads; the same hit carries the **normal** of the coat it landed on, blended across that triangle
from its three vertices; and a small MLP takes that normal and a positional encoding of the pixel's own index and answers
a **residual** in `[-1, 1]` added to a reference photograph of the pad at rest — it does not draw a tactile image, it says
how this pad's appearance *differs* from the one picture of it that was ever taken.

Two properties of the port that a picture cannot show, and each is a test:

- **a ray that hits nothing reads as a pad at rest**, because the kernel writes the miss sentinel — a *drop*, like a hit,
  so it has to outlast `ray_start_level + depth_clip`, which is asserted rather than commented. Taccel's own kernel writes
  a depth only on a hit, so a miss keeps the previous frame's value and a hole in a picture becomes a stale plate.
- **the normal is the coat's own and not the depth plane's**, which is the one place this pipeline is not the port's. A
  triangle of the plane is flat, so a normal read off it is one value over the whole facet and a 392-triangle coat paints
  a **mosaic with one colour per facet**; the coat's vertices carry the surface's normals and a hit blends the three, which
  is measured against the plane's own reading in §14.4. The output is `clip(reference + residual, 0, 1)` as `uint8`: a
  float frame is the same class of error as a facet mosaic — an input the weights were not fitted to, with a symptom.

**The axis convention is stated rather than inherited, and Taccel's two halves agree about it.** Its ray grid builds
`(row, col)` and so does its positional encoding, so the port's *pictures* are the transpose of Taccel's for an asymmetric
deformation — and the pad is square with a symmetric rest state, which is exactly why nothing in Taccel's own results
distinguishes the two (`tests/hardware/test_vbts_cast.py` presses one half of the coat at a time and asserts which axis tilts;
§14.4 has the one place the transposition is not a relabelling).

### 14.4 The numbers, and what a grid is chosen against

**They are their own file**: [tactile-numbers.md](tactile-numbers.md) — what a frame costs, what a press draws, and the
one number two grid fields make between them and neither of them states.
