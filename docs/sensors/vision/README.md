# Vision Tier (`sensetwin.sensors.vision`)

One-sentence responsibility: turn a `kind: camera` entry — a mount, a lens and a renderer — into one RGB-D frame per environment, with the pose and acquisition time that frame was drawn with.

The tier carries no camera of its own. The two mounts this project ships (`scene`, world-fixed, and `wrist`, eye-in-hand) are measured numbers in the sheet that states them, so a camera is a task's statement rather than a calibration it inherits.

```mermaid
flowchart LR
  E["entry: kind camera"] --> M["mount — rigid transform on a body, or in the world"]
  E --> L["lens — projection, focal length, principal point, distortion"]
  E --> B["renderer name"]
  M --> G["ray grid — one origin, one direction per pixel"]
  L --> G
  G --> R["backend render"]
  B --> R
  R --> F["colour frame + metric depth"]
  M --> O["products — frame, pose, acquisition time, lens"]
  F --> O
```

## Source ownership

| Concern | Files |
|---|---|
| Entry, mount, name resolution | `camera.py`, `camera_mount.py`, `camera_resolve.py`, `camera_config.py` |
| Lens and its optics | `lens.py`, `lens_modes.py`, `lens_model.py`, `lens_projection.py`, `lens_distortion.py`, `lens_cover.py`, `lens_constructors.py` |
| Rays and lens installation | `rays.py`, `camera_install.py` |
| Backend identities | `renderers.py` |
| Products, sampling, level, metadata, frames | `camera_products.py`, `camera_sample.py`, `camera_sample_state.py`, `camera_depth_profile.py`, `camera_level.py`, `camera_metadata.py`, `camera_frames.py` |
| Appearance written into a backend | `appearance*.py`, `stage_appearance*.py` |
| Image-signal path and stage rebuild | `isp.py`, `stage_reload.py` |
| Depth realism | `realsense_depth.py` |
| Metric depth traced through the scene BVH | `bvh_depth.py`, `bvh_ray_cache.py` |

## Contracts

**A lens is a whole lens.** The tier describes the projection mode, the focal length over the sensor width, the principal point and the distortion, and implements all eight projection modes in closed form — `perspective`, `fisheye_equidistant`, `fisheye_equisolid`, `fisheye_stereographic`, `fisheye_orthographic`, `panoramic`, `cylindrical`, `orthographic` — with Brown-Conrady and Kannala-Brandt radial terms where a mode has a radius to bend. The field of view is derived from the focal length rather than stored beside it, so the two cannot disagree.

**A lens reaches a backend by one of three routes, and the backend says which.** A tracer is handed one origin and one direction per pixel, so any of the eight projections renders natively. A prim-reading backend renders through the camera prim, which states a pinhole only, so a re-lensed mount is delivered as pixels: the prim is authored with a covering pinhole and the frame is resampled into the mount's lens. A third route draws neither — `isaac_rtx` fills its own depth plane beside the colour, and a stated lens beside it is refused rather than drawn and ignored.

**A backend states what it can carry.** Each name in the renderer table declares its lens route, which appearance it draws (the tracer's arrays or the USD stage's own materials and lights), and which output kinds it produces. Three names are registered: `newton_warp` (the default), `ovrtx` and `isaac_rtx`. Callers read the row for capability; a few seams still inspect `renderer_type` directly — native OVRTX batch selection, ray installation and the stage-reload path — because those are the points where the backend's implementation is chosen. A rig, a paint or a sky stated beside a backend that draws no appearance is refused rather than silently replaced by the asset's own look.

**Pixels a projection has no direction for are masked where the frame lives.** A fisheye whose image circle is smaller than the sensor has pixels that are not directions at all; their colour is zero and their depth is the miss sentinel `0.0 m`, never an interpolated surface. A backend that delivers no depth — none of the three registered today — falls back to the scene BVH, clipped to the lens' near and far planes, optionally through the RealSense depth profiles; `ovrtx` supplies native depth beside colour.

**One snapshot, one frame.** Pose, acquisition time and the pixels stay tied to the same render; a reader that selects a subset of environments changes what crosses into host memory, not what was drawn.

**Depth sampling validates pixels without reconstructing geometry.** Reading a depth value publishes finite positive in-domain depth and its validity mask; it does not unproject the frame on the CPU. The point-cloud product still performs the metric reconstruction and owns any range clipping. This distinction keeps depth-only observations free of float64 point buffers without connecting a potentially misaligned non-pinhole depth frame to fused geometry.

**Pinhole BVH depth keeps camera rays on the Device.** Camera-space origins, directions, axial clipping terms, pixel validity and environment ownership stay resident between casts. A cast patches only the environment poses, generates world rays in one GPU kernel, traces them through the visibility-filtered scene BVH, and applies the near/far/inside depth epilogue in a second GPU kernel. The returned host frame is copied after the current Torch/Warp stream completes; depth clipping and masking do not run on the CPU. CUDA Graph capture therefore owns only the stable Device work, while the host copy and reshape remain outside capture.

```mermaid
flowchart LR
  P["per-step environment poses"] -->|small H2D patch| G["GPU world-ray kernel"]
  T["resident o_cam / d_cam / cos / t_near / inside / world"] --> G
  G --> B["visibility-filtered scene BVH"]
  B --> E["GPU near/far/inside epilogue"]
  E -->|graph-external D2H| D["float32 depth frame"]
  I["lens / resolution / distortion / clipping / env count / USD stage / visibility"] -->|invalidate| T
```

The cache follows the singleton lifetime and the existing `invalidate_bvh_depth` boundary: dynamic-only invalidation retains ray templates, while full invalidation releases them together with visibility and static-scene resources. A key change also rebuilds the cache before the next launch. Non-pinhole BVH casting explicitly selects the legacy CPU ray-assembly path and records that selection, so their projection and depth semantics are unchanged. Callers that explicitly need the pinhole CPU reference may opt out of Device rays with `use_device_rays=False`; this is the only supported CPU-kernel reference boundary.

The pinhole Device path is strict. It requires an accelerator Device, a live USD stage when USD visuals are enabled, and complete visibility/static-scene arrays. A CPU device, unavailable CUDA, missing USD/stage data, allocation failure (including OOM), cache construction, stream acquisition, kernel launch, trace or host readback failure raises with context; it never returns absent depth and never retries through the legacy path. Disabling BVH depth with `allow_bvh_depth=False` remains an explicit absent-measurement choice.

**Embellishments are opt-in.** The image-signal pipeline (exposure, per-channel vignetting, responsivity, a camera response curve) is off unless an entry or an entry's USD discovery asks for it, so existing datasets keep their path. `record_hdr` retains the pre-ISP radiance as a diagnostic and is excluded from training datasets. Segmentation, albedo, normals and motion vectors are renderer intermediates, not default camera signals.

**A backend that snapshots the stage rebuilds its cameras.** An authored mesh, a repainted material or a moved light reaches a frame only after the stage is exported again; the renderer owns the export count and the machine-wide transition window, and the tier owns the camera half of that rebuild.

## Connections

**Incoming.** `envs` states the entry, the run-wide lens statement and the update period; `sim` provides the backend lifecycle the tier's renderers are built from.

**Outgoing.** The tier publishes the RGB-D pair, the pose and the acquisition time as values to `envs`, which is where they become observations and recorded views. `geometry` consumes the same RGB-D pair and the lens, never the live sensor object.

## Extending

A new projection mode is a row in the mode vocabulary plus its forward map and inverse; a mode that is not radial says so, because the distortion polynomial has no radius to act on there.

A new backend is one row in the renderer table, its declaration in `docs/installation.md`, and nothing else — a tool that needed an `if` for it was the thing the table exists to prevent.

A new depth-realism profile is a row beside the ones that model the shipped hardware (`d435` at a `50 mm` baseline, `d455` at `95 mm`, `d405` at `18 mm`, and their hole-completed variants).

## Failure modes

A lens a backend cannot carry is refused, or resampled through a containing pinhole when the backend is delivered pixels instead of optics — never drawn and ignored. A mount the tier cannot resolve is refused by name before a scene is built. A stage edit on a snapshotting backend leaves frames stale until the rebuild runs, which is why the rebuild is a call a caller makes rather than a schedule. Depth read with the wrong shape for its lens is refused by `geometry` rather than resampled. Non-pinhole RGB/depth alignment remains a point-cloud integration gate: a valid depth mask alone is not evidence that its pixels may be fused. When BVH depth is allowed, a failed cast aborts acquisition with its original cause and Device context; it is not published as `depth=None` or a zero-filled frame. Only explicit `allow_bvh_depth=False` disables that measurement.
