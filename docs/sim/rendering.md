# OVRTX Rendering

IsaacLab 3.0.0 owns camera preparation, transform publication and sensor readback. The SenseTwin adapter coordinates synchronous OVRTX submissions for preview captures on that same renderer.

```mermaid
sequenceDiagram
    participant B as Bench preview
    participant A as Simulation adapter
    participant C as IsaacLab camera batch
    participant N as Native OVRTX
    B->>A: Request observer views for this capture
    B->>C: Read sensors normally
    C->>C: Publish scene and camera poses
    C->>A: Submit registered sensor products
    A->>N: Step sensors and requested observers together
    N-->>A: Products by path
    A-->>C: Sensor results for native readback
    opt More iterations or missing observer colour
        A->>N: Step observers alone
        N-->>A: Observer products by path
    end
    A-->>B: Copied observer colours by view
```

## Native Multi-View Contract

One renderer may own several cameras. Each camera has its own render product, transform binding, output buffers, and delayed-capture state. OVRTX 0.6 produces the camera tier's RGB-D pair natively. `render_batch()` submits every registered product in one native renderer step and reads back only the cameras requested by the caller.

Without a preview request, the adapter delegates the normal sensor batch unchanged. The [simulation interface](README.md#incoming-connections) scopes a preview request to one sensor read.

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

Bench authors a reference layer under `/SenseTwinObserver` with one product per preview view. The reference attaches to the loaded scene and each camera relationship targets the existing camera prim. A reload invalidates the old attachment and any pending output. The new export needs its own attachment and camera bindings before the next joint step.

Observer products carry their own resolution, render mode, sampling and denoising settings and leave the bounce limit to OVRTX. The adapter uses the last observer iteration's LDR colour. If colour is missing, bounded retries submit only observer products and report failure if publication never succeeds. Mapping ends after the host copy, so Bench can retain the settled ready frame while later captures reuse native buffers. The sensor path keeps its own RGB-D products and optional PPISP. Observer frames stay out of training observations and dataset recordings.

In OVStage mode, the reference and camera relationships must be published before the write floor closes for the joint ordinal. Each native submission, including every extra iteration and retry, requires a completed write-floor advance and consumes one ordinal. Reloads that retain the same stage preserve ordinal progression. The legacy renderer uses the native reference and relationship APIs and steps without ordinals.

## Lifecycle Guard

`MultiViewOVRTXRenderer` is selected through IsaacLab's `RendererCfg.class_type`. Two guards cover native transitions and submissions.

- A machine-wide directory lock covers native backend creation, stage load, the first frame, and native backend destruction. It prevents concurrent processes from corrupting the shared RTX runtime during those transitions.
- A bounded wrapper replaces the synchronous native `step()`. It polls the operation and reports a stalled camera, its counters, and the runtime log after `STEP_BUDGET_S` rather than waiting indefinitely.

IsaacLab and OVRTX retain ownership of sensor resources, transforms, RGB-D output mapping, async state and cleanup. No scalar or depth output is synthesized by this adapter.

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
    opt Reload with an attached OVStage
        A->>N: detach after camera and query cleanup
        Note over A: keep the retained stage's next ordinal
    end
    R->>R: reset the context's prepare flag
    R->>C: initialize those cameras again
    C->>A: prepare_stage exports the stage, epoch + 1
    A->>N: open the new export and reattach OVStage when used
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

The adapter uses the existing IsaacLab camera batch and public OVRTX or OVStage operations for preview rendering. Both vendored dependencies retain their original contracts.

`async_rendering` remains upstream functionality and is not enabled by SenseTwin configuration. The OVStage ownership mode remains opt-in through IsaacLab's own environment switch; it is installed and importable but is not SenseTwin's default path.
