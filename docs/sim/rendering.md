# OVRTX Rendering

SenseTwin uses IsaacLab 3.0.0's native camera and OVRTX renderers for independent scene and wrist views. Camera products, pose bindings, output buffers, and batched submission belong to the upstream renderer. The SenseTwin backend is a lifecycle adapter around it.

```mermaid
flowchart LR
    CAMERAS["Scene + wrist cameras<br/>docs/sensors/vision/README.md"] --> BATCH["IsaacLab camera batch<br/>SensorBase.update_batch"]
    BATCH --> CONTEXT["IsaacLab RenderContext<br/>groups by renderer instance"]
    CONTEXT --> NATIVE["OVRTXRenderer.render_batch<br/>one native step"]
    NATIVE --> DATA["per-camera RenderData<br/>independent output buffers"]
    ADAPTER["SenseTwin lifecycle adapter<br/>docs/sim/rendering.md"] -. device guard + bounded step .-> NATIVE
    ADAPTER -. guards native backend close .-> BACKEND["OVRTXBackend"]
    NATIVE --> BACKEND
    OBSERVER["Observer reference layer<br/>/SenseTwinObserver/*"] --> NATIVE
    NATIVE --> OBSREAD["Observer read<br/>step + LdrColor"]
    CFG["Per-camera ISP config"] --> PPISP["Optional PPISP"]
    NATIVE --> PPISP
    PPISP --> LDR["LDR RGB sensor signal"]
    PPISP -. record_hdr=True .-> HDR["float32 HDR RRD diagnostic"]
```

## Native Multi-View Contract

One renderer may own several cameras. Each camera has its own render product, transform binding, output buffers, and delayed-capture state. OVRTX 0.6 produces the camera tier's RGB-D pair natively. `render_batch()` submits every registered product in one native renderer step and reads back only the cameras requested by the caller.

SenseTwin delegates render-product creation, camera routing, and batched submission to IsaacLab. The adapter below adds only cross-process transition safety and a bounded synchronous step.

## Rendering Optimization Equivalence

Compare two schedules for one synchronous preview capture with the same exported scene, object poses, cameras and product settings. Hold the scene fixed through the last observer iteration. The equivalence concerns the camera model, requested work and output routing.

### Camera model

For view $v$, let $B_v$ be its actual parent and $T_{AB}$ map coordinates from $B$ to $A$. The camera pose is $T_{WC_v}(t)=T_{WB_v}(t)T_{B_vC_v}$. The parent transform is the identity for a world mount and follows the body for an eye-in-hand mount. Both schedules use the same published pose, including the mount offset. A world point $X$ therefore has the same camera coordinates $q=T_{WC_v}(t)^{-1}X$ in either schedule.

For each product $p$ targeting that camera, the projection $\pi_p(q)$ uses its own unchanged lens and pixel grid. In forward-positive optical coordinates a pinhole gives $(f_x q_x/q_z+c_x,\ f_y q_y/q_z+c_y)$. Conversely, an unchanged pixel ray and scene give the same ideal first visible hit. Its axial depth is $q_z$ and its range is $\lVert q\rVert_2$. IsaacLab retains the requested depth convention and the sensor retains its lens conversion. The comparison is per product across schedules. A preview at another resolution need not share the sensor's pixels.

### Submissions and readback

Let $D$ contain all registered IsaacLab sensor product paths and $O$ the distinct observer paths, disjoint from $D$. For positive samples per pixel $s$ and samples per iteration $i$, the observer requests $K=\lceil s/\min(s,i)\rceil=\lceil s/i\rceil$ iterations.

```mermaid
flowchart LR
    S["Separate"] --> D["D once"] --> O["O × K"]
    J["Joint"] --> U["D ∪ O once"]
    U --> R["O × (K − 1)"]
    U --> C["Sensor buffers by D path"]
    R --> P["Copy final LDR by O path and view"]
```

Ignoring publication retries, every sensor product appears once and every observer product appears $1+(K-1)=K$ times. Both schedules request $|D|+K|O|$ product iterations in total. The joint schedule takes $K$ native submissions instead of $1+K$. At $K=1$ the joint result supplies both reads. Disjoint paths preserve the association of each requested sensor with its buffers and each preview view with its observer colour regardless of result order. This counts requests, without assuming a speedup or how the renderer handles a partial last iteration.

### Limits of the comparison

The separate schedule advances the renderer by 1/60 s for sensors, resets the shared renderer clock to zero when requested, then advances by 1/30 s per observer iteration. The joint schedule drops that global reset and advances by 1/30 s on each of its $K$ submissions. Sensor-only operation retains its 1/60 s step. These are renderer clock increments, independent of the simulated pose held for capture.

OVRTX discards history for products omitted from a step. The separate schedule omits observers on the sensor step and sensors on every observer step. The joint schedule includes both initially and only drops sensors when extra observer steps occur. Even with temporal accumulation disabled, renderer history, random samples and internal sample weights are opaque. Equal request counts establish neither identical estimators nor identical pixels. The derivation assumes the existing IsaacLab and OVRTX contracts and requires no change to either dependency.

## Observer RenderProduct

An observer product is a RenderProduct on the same native renderer, not a second renderer. A preview builds a reference layer with one product per camera, targeting a camera prim the scene already built, and attaches that layer under `/SenseTwinObserver` once the renderer has loaded the scene. It writes each product's camera relationship through the renderer's public attribute API, the same binding the dataset product uses. The products therefore share the renderer's loaded stage, object poses and camera transform bindings, so a scene that changes a body or a wrist camera does not need a second transform path.

The product authors its own render mode, samples per pixel, samples per iteration, denoising and temporal switches. It does not author a bounce limit. The preview steps the native renderer for the observer products after the camera batch has updated their poses, then maps the LDR color to the host. The layer, the camera relationship write and the read are the observer-specific code; scene ownership, stage export, pose publication and the multi-view step stay with IsaacLab and the lifecycle adapter.

The dataset path keeps its own product and its fast render mode. The observer product is a presentation surface: its frames do not enter `Episode`, HDF5, Zarr or LeRobot.

## Lifecycle Guard

`MultiViewOVRTXRenderer` is selected through IsaacLab's `RendererCfg.class_type`. Its behavior is limited to two concerns:

- A machine-wide directory lock covers native backend creation, stage load, the first frame, and native backend destruction. It prevents concurrent processes from corrupting the shared RTX runtime during those transitions.
- A bounded wrapper replaces the synchronous native `step()`. It polls the operation and reports a stalled camera, its counters, and the runtime log after `STEP_BUDGET_S` rather than waiting indefinitely.

The native backend owns products, transforms, RGB-D output mapping, async state, and cleanup. No scalar or depth output is synthesized by this adapter.

## Scene Reload

An OVRTX scene is a snapshot. `prepare_stage` exports the live USD stage to a string, the native renderer opens it, and the string is freed, so a later USD write — a deformable mesh an environment authored, a repainted material, a moved light, a new map, a changed sky — reaches no frame on its own. The adapter therefore remembers the stage it exported and counts its exports (`export_epoch`), and `sensetwin.sensors.vision.stage_reload.refresh_stage_views(env)` is the one statement a caller makes after an edit: it closes each loaded scene, lets the camera sensors rebuild on the new export, and rebinds the geometry that owns its own point buffers.

```mermaid
sequenceDiagram
    participant E as Environment
    participant R as stage_reload
    participant A as MultiViewOVRTXRenderer
    participant C as Camera sensors
    participant N as ovrtx native
    E->>E: write prims or attributes on the live stage
    E->>R: refresh_stage_views(env)
    R->>A: open the RTX transition window
    R->>C: invalidate the cameras that were initialized
    R->>A: close the scene, keep the native backend
    R->>R: reset the context's prepare flag
    R->>C: initialize those cameras again
    C->>A: prepare_stage exports the stage, epoch + 1
    A->>N: open_usd_from_string (new export)
    C->>N: create products and camera bindings
    R->>C: render and discard one frame per camera
    Note over A: the window closes at the next render_batch
```

A refresh is a no-op unless a scene is loaded and a camera was initialized, so scenery installed before the first frame, a tracer-only run, and a reset whose draw wrote nothing all pay nothing. A draw that did write something pays one export and one scene load; the deformable visuals then notice the new `export_epoch` and rebind their point buffers on the next update.

A second export of the same stage also has to drop the scene-partition tokens the first one authored: v3's preprocessing creates them and refuses an existing spec, so the adapter removes them before re-exporting and the same pass authors them again for the new export.

The transition window is the same machine-wide lock a creation holds: a reload is a native stage load, so it must not run beside another process's context creation or first frame. It is released by the rebuilt renderer's next `render_batch`, exactly as creation's is, and by `close()` if no frame follows.

## PPISP And HDR

An RGB camera's sensor-facing output is the LDR image after the camera response, not the scene-linear HDR radiance from which that image was formed. IsaacLab PPISP applies exposure, responsivity, vignetting and the camera response curve to an HDR AOV produced by the renderer. PPISP is disabled unless a camera explicitly asks for USD discovery or supplies a concrete configuration.

`rgb_hdr` is an optional diagnostic product. It uses the same camera pose and lens grid as `rgb`, remains float32, and is written only to RRD when that camera sets `record_hdr`. It is not a training observation and does not enter `Episode`, HDF5, Zarr or LeRobot. The normalization of `rgb` stays with the renderer and PPISP; SenseTwin does not inline an identity ISP into the default path.

## Support Boundary

Synchronous RGB-D rendering with optional PPISP is the supported multi-view path. IsaacLab's OVRTX renderer can also author normals, motion vectors, and segmentation; this release does not collect those AOVs. Semantic and instance images are simulator labels rather than default camera signals. Albedo, normals and motion vectors are renderer intermediates. A future recording feature may expose them explicitly as diagnostics or labels, but they are not sensor observations and do not belong in the current training dataset.

The runtime bridge provides `get_renderer()` as a config-to-renderer lookup without changing the vendored checkout. IsaacLab v3 keeps registered renderers in a private table, while a scene reload needs to find the renderer behind a camera. Transform freshness stays with IsaacLab: v3 refreshes transforms from producer versions on every render, so no caller clears a cadence.

The same bridge keeps asset localization kitless: a missing local reference such as an MDL module is reported as absent instead of asking `omni.client` for a remote fingerprint. This prevents optional USD dependencies from entering `omni` during a `newton_warp` or OVRTX run.

The observer RenderProduct is built from a caller's camera prims and attached, with its camera relationship, to the loaded native renderer through public ovrtx calls. It needs no change to the vendored IsaacLab checkout, and it does not add a second scene, pose or camera-binding owner.

`async_rendering` remains upstream functionality and is not enabled by SenseTwin configuration. The OVStage ownership mode remains opt-in through IsaacLab's own environment switch; it is installed and importable but is not SenseTwin's default path.
