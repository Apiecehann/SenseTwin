# Tactile Tier (`sensetwin.sensors.tactile`)

One-sentence responsibility: publish one optical tactile image per pad per physics step from a simulated gel, plus the contact forces a controller reads, and never a value the hardware cannot produce.

The tier carries two kinds. `kind: tactile` is the gel pad a sheet declares, drawn by the tier's own renderer. `kind: contact` is the net force on each body an entry names — the jaws and the palm — which is the controller's grip check and is therefore built whenever it is declared, with no role a study can decline.

```mermaid
flowchart TD
  S["pad asset: particles + coat + material"] --> G["soft body, pinned or glued to a frame"]
  G --> C["deformed coat mesh"]
  C --> R["one ray per pixel from the grid camera"]
  R --> D["depth plane — drop along the pad's -z, clipped"]
  R --> N["coat normal, blended across the triangle"]
  D --> F["TactileFrame RGB"]
  N --> F
  P["reference photograph of the pad at rest"] --> F
  F --> O["pad observation"]
  D --> X["depth, marker flow, metrics"]
  N --> X
  X --> Y["TactileDiagnostics — simulation only"]
```

## Source ownership

| Concern | Files |
|---|---|
| The pad asset, its grid, its mesh and topology | `pad.py`, `pad_mesh.py`, `pad_lattice.py`, `pad_topology.py`, `pad_constants.py` |
| The gel as a soft body, its material and its attachment | `gel.py`, `gel_body.py`, `gel_material.py`, `gel_attachment.py` |
| Optical evaluation: rays, normals, the residual network, the picture | `vbts.py`, `vbts_cast.py`, `vbts_render.py`, `vbts_mlp.py`, `vbts_scene.py`, `vbts_shapes.py` |
| Calibrated Taxim optics, fixed-mask rendering and persistent device scratch | `taxim_optical.py`, `taxim_render.py`, `taxim_workspace.py`, `taxim_batch.py` |
| The sensor entry, its read and its frame | `tactile.py`, `tactile_config.py`, `tactile_reads.py`, `tactile_frame.py`, `tactile_constants.py`, `tactile_viz.py` |
| Contact forces | `contact.py` |
| Newton coupling for pads, and the deformable specimen used by the audio-coupled tasks (`newton_audio*`) | `backends/` |

## Contracts

**`TactileFrame` is the hardware boundary.** It is one final `(H, W, 3)` RGB image per pad, because GelSight Mini and XenseWS expose an optical image to the host and nothing else. Real sensors fill it from a camera, simulation fills it from the calibrated optical render, and every consumer downstream — observations, datasets, policies — sees the same object either way.

**Diagnostics are simulation-only, and they come from the same snapshot.** Depth, marker flow and measured metrics are derived from the one captured pad state whose image was just drawn; they are never reconstructed by a second read, and they are never synthesized on hardware. One cached read therefore serves the colour frame and every diagnostic of a physics step, which is what makes the picture and the numbers attributable to the same instant.

```mermaid
flowchart LR
  S[simulation pad and object state] --> R[one SimTactileRead]
  R --> F[TactileFrame RGB]
  R --> D[depth, marker flow and metrics]
  I[real tactile image] --> F
  F --> O[tactile pad observations]
  D --> X[tactile depth and diagnostics]
  O --> T[datasets and policies]
```

**A pad is a soft body, not a shape, so it casts its own rays.** No camera of the vision tier can photograph a gel: its surface is a function of an integrated particle state rather than a prim transform. The tier's renderer owns a mesh over the pad's **coat**, casts one ray per pixel through it, takes the hit's drop along the pad's own `-z` as depth, clips that to the grid's depth range, and reads the normal off the mesh rather than off the depth plane — a plane's normal is one value per facet and paints a mosaic instead of a smooth elastomer.

**The network answers a residual, not a picture.** A small network takes the coat normal and a positional encoding of the pixel index and returns a residual in `[-1, 1]` that is added to one reference photograph of the pad at rest. What is reconstructed is therefore this pad's appearance *difference*, which is why the reference and the network weights are calibration files rather than training state.

**Rays hit the coat, or the model's shapes, and the entry says which.** `cast_at` selects the gel's coat — the tier's own, and what every measured number was taken with — or the model's own shapes, which is what a camera standing inside the gel would see past its elastomer.

**The grid is the sensor's, not the asset's.** Width, height, pixel size and the two depth numbers are entry fields that fall back on the pad grid's own, so the same pad photographed at `400 x 400` and at `32 x 32` is two sensors and the sheet states which one a run carries.

**The read is lazy, and a lazy read states no cadence.** Nothing renders on a schedule; the sensor is built at a fixed period rather than at the run's update period, because a cadence is a clock that can miss a read. The one thing that is *not* lazy is the glue: the gel's mounting face is pinned to the frame by the physics step itself, because a gel's shape must not depend on whether anything read it.

**The two shipped pads are calibrated data, not parameters.** GelSight Mini is `640 x 480` with left and right zero-load photographs, tricolor LED azimuths and a `7 x 9` marker grid under `assets/tactile/gelsight_mini/`. XenseWS is `400 x 700` with a polynomial LUT per unit (`OG000846` left, `OG001512` right), a dome thickness map and a `20 x 11` FOTS wedge marker grid under `assets/tactile/xense_ws/`. The tier reads those files; it does not regenerate them.

**Batched recording groups by marker-flow shape.** Under the Taxim optical backend, environments are grouped by the shape of their marker flow and each compatible group is submitted to one batch render, with results restored to environment order before the frame adapter runs. A single-environment read keeps its single-render path. RGB, depth, marker flow and metrics keep their single-environment contracts across the batch.

**ShapesSight casts one fused device pass per pad.** The pad ray grid is uploaded once. Each read transforms a ray into the selected world, queries the refitted shape BVH, converts the nearest hit to pad-frame height and clips it inside one Warp launch. The only device-to-host read is the final height plane; world transforms, distances and direction components stay on device. The launch plane retains its one-pixel mounting-face clearance, robot-link exclusions remain fixed, and a miss retains its sentinel through the epilogue before becoming a rest-state zero. Poses and the selected environment/world order are unchanged.

**Taxim keeps contact decisions on device.** The optical model uses fixed-size masks and `where` selections instead of host-observing contact reductions or boolean-indexed gradients. Shape-specific workspaces persist across reads for indentation, deformed surfaces, images, gradients and marker intermediates, so repeated frames reuse their large device buffers. CUDA, calibration and rendering failures propagate; pseudo-RGB remains an explicit reference/test mode. Non-pre-deformed FEM marker flow retains the `1.85` shear factor and lateral bulge, while pre-deformed VBD flow remains a pass-through.

```mermaid
flowchart LR
  G["cached pad rays + pose + world"] --> K["one ShapesSight kernel"]
  B["refitted shape BVH"] --> K
  K --> H["host height plane only"]
  D["batched indentation + FEM flow"] --> M["Taxim fixed masks"]
  M --> W["persistent shape workspace"]
  W --> O["RGB / optional deformed / marker flow"]
```

**A control step owns one contact-force snapshot.** Rigid jaw forces and both soft-pad reactions are read together once after physics advances. Tactile pad metrics, audio ingestion and dataset force export consume that snapshot; reset and the next environment step invalidate it. The cache belongs to the environment, never to a sensor, and readers receive values that cannot mutate the cached snapshot.

**A declared force source must answer.** Missing declared contact or pad entities, unavailable force buffers, failed device-to-host conversions and incompatible force shapes are hard failures with the failing source named. An undeclared contact source that is absent contributes zero force; that is the only nullable-force case. CUDA allocation failures and out-of-memory errors propagate rather than becoming zero force or host-side substitutes.

**Taxim may omit its unused deformed-indent download.** The optical renderer's optional return control defaults to returning that diagnostic, preserving the standalone API. Collection explicitly declines it because the recording contract keeps native depth, RGB and marker flow; the renderer still uses the deformed surface on device to produce those outputs. Pad world poses come from the pad frame alone, so asking for a pose does not download pad vertices.

**Taxim calibration and device selection are explicit.** A missing or malformed calibration raises a calibration error naming the file and pad directory; a requested CUDA device is never replaced by CPU. Optical rendering requires the calibrated model. The depth-derived pseudo-RGB path exists only as an explicitly selected reference/test mode and is never a production substitute for missing calibration.

**A declared tactile read carries its pad pose.** The sensed adapter requires the pad's world-pose source and refuses a missing pose or an incompatible pose shape instead of publishing an identity pose.

## Connections

**Incoming.** `envs` states the entry — the pad, its grid, its renderer, its cast target — and the body it is glued to; `assets` supplies the calibration LUTs, the reference photograph and the network weights; `sim` supplies the Newton model the gel becomes part of.

**Outgoing.** Both coupled managers forward the preserved rigid input and solved output to [simulation contact capture](../../sim/README.md) at each substep. The tier publishes frames and the environment-scoped contact-force snapshot to `envs` for observation, audio and recording, and contact forces to the controller. The `backends/newton_audio*` modules are the deformable specimen used by the audio-coupled manipulation tasks; they are not a pad's acoustic interface, and a pad has no such interface here.

## Extending

A new pad is an asset plus an entry that states its grid and its calibration files; the tier's geometry is parametric, so a different pad size or marker pitch does not need a code path.

A new optical backend is a name in the tier's renderer registry with its own read; `vbts` is the only name registered today, and `optical_backend` selects the batched Taxim recording path beside it.

A new attachment is a state of the gel attachment, not a flag on the sensor, because the attachment decides how the gel's shape is maintained by physics and therefore what any read of it means.

## Failure modes

A pad entry that states no body to glue to is refused when its spec is resolved; a `bind` that names a body the model does not carry is refused at the pads' `MODEL_INIT`, after the scene is built. A grid that disagrees with the calibration files is refused rather than resampled. Depth clipped at the grid's range is a saturated depth, and a study that reads it as a contact depth is reading the clip. A pad that a renderer cannot draw is reported by the renderer registry's own name check instead of producing a black frame. Contact force without a declared body is refused by name — the entry names the bodies it may read. Declared force sources, Taxim calibration files and pad poses fail loudly when their reads, conversions or shapes are invalid.
