# OVRTX Rendering

SenseTwin uses IsaacLab 3.0.0's native OVRTX renderer for independent scene and wrist views. Camera products, pose bindings, output buffers, and batched submission belong to the upstream renderer. The SenseTwin backend is a lifecycle adapter around it.

```mermaid
flowchart LR
    CAMERAS["Scene + wrist cameras<br/>docs/sensors_and_calibration.md"] --> BATCH["IsaacLab camera batch<br/>SensorBase.update_batch"]
    BATCH --> CONTEXT["IsaacLab RenderContext<br/>groups by renderer instance"]
    CONTEXT --> NATIVE["OVRTXRenderer.render_batch<br/>one native step"]
    NATIVE --> DATA["per-camera RenderData<br/>independent output buffers"]
    ADAPTER["SenseTwin lifecycle adapter<br/>docs/sim/rendering.md"] -. device guard + bounded step .-> NATIVE
    ADAPTER -. guards native backend close .-> BACKEND["OVRTXBackend"]
    NATIVE --> BACKEND
```

## Native Multi-View Contract

One renderer may own several cameras. Each camera has its own render product, transform binding, output buffers, and delayed-capture state. `render_batch()` submits every registered product in one native renderer step and reads back only the cameras requested by the caller.

SenseTwin does not create a mirror render-product scope, swap private camera fields around vendored calls, or require one renderer per view. Those behaviors duplicated upstream work and were removed after IsaacLab 3.0.0 exposed the native multi-camera lifecycle.

## Lifecycle Guard

`MultiViewOVRTXRenderer` keeps the historical class name and is selected through IsaacLab's `RendererCfg.class_type`. Its behavior is limited to two concerns:

- A machine-wide directory lock covers native backend creation, stage load, the first frame, and native backend destruction. This serializes the transitions that previously corrupted the shared RTX runtime across processes.
- A bounded wrapper replaces the synchronous native `step()`. It polls the operation and reports a stalled camera, its counters, and the runtime log after `STEP_BUDGET_S` rather than waiting indefinitely.

The native backend owns products, transforms, output mapping, async state, and cleanup. No scalar or depth output is synthesized by this adapter.

## Support Boundary

Synchronous colour rendering is the supported multi-view path. IsaacLab's OVRTX renderer can also author depth, normals, motion vectors, and segmentation; enabling those in SenseTwin remains a follow-up until their calibration and dataset contracts are tested. `async_rendering` remains upstream functionality and is not enabled by SenseTwin configuration. The OVStage ownership mode remains opt-in through IsaacLab's own environment switch; it is installed and importable but is not SenseTwin's default path.
