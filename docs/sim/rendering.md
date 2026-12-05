# OVRTX Rendering

SenseTwin uses IsaacLab 3.0.0's native camera and OVRTX renderers for independent scene and wrist views. Camera products, pose bindings, output buffers, and batched submission belong to the upstream renderer. The SenseTwin backend is a lifecycle adapter around it.

```mermaid
flowchart LR
    CAMERAS["Scene + wrist cameras<br/>docs/sensors_and_calibration.md"] --> BATCH["IsaacLab camera batch<br/>SensorBase.update_batch"]
    BATCH --> CONTEXT["IsaacLab RenderContext<br/>groups by renderer instance"]
    CONTEXT --> NATIVE["OVRTXRenderer.render_batch<br/>one native step"]
    NATIVE --> DATA["per-camera RenderData<br/>independent output buffers"]
    ADAPTER["SenseTwin lifecycle adapter<br/>docs/sim/rendering.md"] -. device guard + bounded step .-> NATIVE
    ADAPTER -. guards native backend close .-> BACKEND["OVRTXBackend"]
    NATIVE --> BACKEND
    CFG["Per-camera ISP config"] --> PPISP["Optional PPISP"]
    NATIVE --> PPISP
    PPISP --> LDR["LDR RGB sensor signal"]
    PPISP -. record_hdr=True .-> HDR["float32 HDR RRD diagnostic"]
```

## Native Multi-View Contract

One renderer may own several cameras. Each camera has its own render product, transform binding, output buffers, and delayed-capture state. OVRTX 0.6 produces the camera tier's RGB-D pair natively. `render_batch()` submits every registered product in one native renderer step and reads back only the cameras requested by the caller.

SenseTwin does not create a mirror render-product scope, swap private camera fields around vendored calls, or require one renderer per view. Those behaviors duplicated upstream work and were removed after IsaacLab 3.0.0 exposed the native multi-camera lifecycle.

## Lifecycle Guard

`MultiViewOVRTXRenderer` keeps the historical class name and is selected through IsaacLab's `RendererCfg.class_type`. Its behavior is limited to two concerns:

- A machine-wide directory lock covers native backend creation, stage load, the first frame, and native backend destruction. This serializes the transitions that previously corrupted the shared RTX runtime across processes.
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

The OVRTX RGB-D capability is part of the v3 compatibility bridge. The bridge restores the renderer lookup IsaacLab v3 removed, `get_renderer()`, without changing the vendored checkout: v3 keeps registered renderers in a private table and exposes no public config-to-renderer lookup, and a scene reload needs that lookup to find the renderer behind a camera. Transform freshness is not bridged — v3 refreshes transforms from producer versions on every render, so no caller clears a cadence.

The same bridge keeps asset localization kitless: a missing local reference such as an MDL module is reported as absent instead of asking `omni.client` for a remote fingerprint. This prevents optional USD dependencies from entering `omni` during a `newton_warp` or OVRTX run.

`async_rendering` remains upstream functionality and is not enabled by SenseTwin configuration. The OVStage ownership mode remains opt-in through IsaacLab's own environment switch; it is installed and importable but is not SenseTwin's default path.
