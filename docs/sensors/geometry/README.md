# Geometry Tier (`sensetwin.sensors.geometry`)

One-sentence responsibility: turn per-camera depth and pose into a metric point cloud and voxel grid in a stated frame, with a validity mask instead of an invented surface.

This tier holds no sensor and no simulator. It is a pure function layer over the RGB-D pair the vision tier publishes, which is why `envs` can call it inside a worker pool without a stage being built, and why a test can exercise it on arrays alone.

```mermaid
flowchart LR
  V["environment-ordered views: depth + pose + lens"] --> K["static key — rays, intrinsics, crop"]
  K --> R["device-resident rays + crop"]
  V --> D["one packed dynamic depth + RGB + pose patch"]
  R --> U["batched unproject — ray distance or z"]
  D --> U
  U --> M["validity + range + workspace mask"]
  M --> F["world transform + crop"]
  F --> P["environment-ordered XYZ + RGB + source IDs"]
  P --> V["GPU voxel mean — static grid, dynamic keys"]
  V --> S["device-resident FPS to a fixed point budget"]
  V --> X["CPU voxel grid — sparse and dense"]
  S --> C["bounded layout-keyed FPS CUDA Graph LRU — 8 entries"]
  C --> B["one FPS graph replay, up to 64 clouds"]
  V --> H["D2H only final XYZRGB + source IDs"]
  S --> H
  H --> W["PLY / NPZ writers"]
```

## Source ownership

| Concern | Files |
|---|---|
| Unprojection and explicit CPU reference | `pointcloud.py` |
| Batched fusion dispatch and explicit CPU reference | `pointcloud_batch.py` |
| CUDA fusion kernels and static/dynamic device packing | `pointcloud_batch_cuda.py` |
| CPU voxel-mean reference and internal counts | `pointcloud_voxel.py` |
| Device voxel mean and device FPS hand-off | `pointcloud_pipeline_cuda.py` |
| Fixed-shape FPS CUDA Graph capture and replay | `fps_cuda_graph.py` |
| Public fusion orchestration, voxelization, exports, studio renders | `geometry_3d.py` |
| Batched FPS across environments | `fps_batch.py` |

## Contracts

**Depth is in metres, in OpenGL camera coordinates, and its convention is stated.** A sample is either a ray distance or an axial `z`, and the caller says which; the lens' grid is what turns a pixel into a direction. Mixing the two conventions would place a cloud at the wrong scale in every view, so the convention is an argument rather than a default nobody reads.

**No pixel is resampled and no invalid sample becomes an apparent surface.** An invalid sample is dropped and counted by the mask; a range limit is a positive finite distance or it is refused. A depth array whose shape disagrees with its lens is refused rather than reshaped.

**Fusion needs extrinsics, and they are tracked data.** The camera-to-world transforms come from the hand-eye calibration under `assets/`, so the scene and wrist views land in one world frame. Each view is cropped to the workspace box before it is fused, and the fused cloud is then down-sampled with a voxel leaf, so point density is a property of the leaf rather than of how many views happened to hit a surface.

**Fusion is batched across views and environments.** A caller supplies environment-ordered groups of calibrated views. Rays, lens-domain masks, depth conventions, range limits and the workspace crop are static for a layout and stay on the selected CUDA device; depth, RGB and poses are packed into one host buffer and copied centrally on each call. GPU unprojection, quaternion world transformation and inclusive workspace cropping happen before any selected point returns to the host. Flattening is view-major within each environment, and outputs restore environment and view order. Public coordinates remain float32 metres, colours and source IDs remain uint8, and the source-name tuple and bounds are preserved. CUDA float32 arithmetic is compared with the explicit CPU float64 reference by tolerance rather than bit equality. CPU voxel keys snap coordinates within the float32 rounding bound of a cell boundary to that boundary, so equivalent points do not cross cells solely because of CUDA arithmetic order.

**Voxel mean stays on the selected device until final output.** The CPU reference uses stable lexicographic XYZ cell keys, inclusive float32 boundary snapping, float32 XYZ accumulation, round-half-to-even uint8 colour means, and the first source ID in input order within each cell. Stable ordering makes equal-key source selection independent of the backend's sort implementation. The CUDA path uses the same cell partition and ordering with static grid parameters cached on the device and dynamic selected coordinates, colours, source IDs and integer keys patched per call. Per-cell counts remain an internal validation result; the public cloud and dataset schemas are unchanged. When fixed-budget sampling follows voxel mean, FPS consumes the device voxel cloud directly through the existing batched FPS kernel. Only final required XYZRGB and source IDs cross device-to-host, never an intermediate voxel cloud followed by a host-to-device copy. Dense voxel-mean clouds are copied only when a caller retains diagnostics or requests the separate metric voxel grid.

**The GPU backend is explicit about failure.** Fusion, voxel mean and fixed-budget sampling default to `backend='cuda'`; torch import failure, unavailable CUDA, probe failure, device allocation, out-of-memory and kernel/launch failure raise a contextual `RuntimeError`. `backend='reference'` is the only CPU path and reproduces the legacy per-view float64 calculation and output ordering. No GPU exception selects the reference path automatically.

**The FPS CUDA Graph cache has bounded ownership and layout-safe reuse.** A graph is reusable only when the point tensor and validity tensor have the same devices, shapes and dtypes, and the requested sample count matches; validity is never broadcast into another layout's static buffer. The cache keeps the eight most recently used entries, covering a small working set of fixed layouts without retaining every shape seen over a process lifetime. Lookups, capture, replay, eviction and clearing share one lock. After a successful capture, insertion into a full cache releases the least recently used graph and all of its static input/output buffers, and clearing releases every remaining entry. Cache lookup counters remain available, while workloads cycling through more than eight layouts recapture evicted graphs rather than growing device memory without bound.

**Two representations, one cloud.** The point cloud is the source of truth; the voxel grid is a metric quantisation of it that keeps occupancy and mean colour per cell. A grid is sparse `(indices, colour)` plus the origin and edge length that place those indices in the world, and the dense form is a conversion, never a second measurement. Height is implicit in the z index; it is not stored as a separate feature (the studio `blue_height` style only paints it).

**Sampling to a fixed budget is seeded, deterministic and batched.** A stated number of points is drawn from a stated seed — farthest-point sampling when even coverage matters, uniform sampling when it does not — and up to 64 padded clouds cross the GPU in one pass; results are restored to environment order before a caller sees them, so a batched call and a per-environment call answer the same points. Batched FPS defaults to `backend='cuda'` and sends every nonempty cloud through the cached, parallel TorchScript launch, including small clouds and point counts below 128; prepool applies only when its size and count thresholds are met, so smaller selections run FPS over the full cloud. A cloud with no more points than the requested budget preserves the reference index contract: all input indices appear first, followed by seeded random padding. Empty clouds return empty indices. The device pipeline captures that fixed-shape FPS chain as a CUDA Graph, warms it on a side stream, and caches the graph and its static input/output buffers by device, padded batch shape, point count and dtype. Each call patches dynamic points and validity into those buffers, replays on the current stream and returns an independent output clone; prepool mapping and host transfer stay outside the graph. It preserves the reference initial-point choice, squared-distance minimum updates and lowest-index argmax tie rule; selected indices remain the public result rather than an approximate coverage score. `backend='reference'` explicitly selects the CPU implementation; CUDA execution never substitutes it automatically.

**Exports are plain files.** PLY and NPZ writers ship here, so a cloud or a grid can leave the process without a simulator attached. What a run then does with it — an observation, a diagnostic, an artefact — is the run's decision, not a format this tier invents.

## Connections

**Incoming.** `envs` supplies the camera views — depth, pose, lens — and the workspace crop. Its bounded worker pool captures views concurrently and restores environment order; the calling thread then submits all environments to batched fusion. `vision` supplies the lens grid the unprojection uses.

**Outgoing.** The tier returns clouds and grids to `envs`, which decides whether they are observations, diagnostics or neither. Nothing here imports a recorder, a run or a policy.

## Extending

A new representation is a new function over the same cloud plus its writer, not a new branch inside fusion. A new fusion policy — a different leaf, a different crop, a different per-view weight — is an argument with a default, because two call sites that need different densities must not fork the tier.

## Failure modes

A depth convention stated wrongly is a silently wrong scale, which is why it is a required argument. A cloud fused without extrinsics is a cloud in the wrong frame, which is why the transforms are read from the calibration rather than assumed identity. A workspace box that excludes the object yields an empty cloud rather than a padded one, and the caller — `envs` — is what decides whether an empty observation is an error for its task. Batched fusion and FPS raise a contextual `RuntimeError`, chained to the original cause, when torch cannot be imported, CUDA is unavailable or its probe fails, or GPU execution fails, including out-of-memory errors. CUDA Graph capture, replay, warm-up, buffer-copy and output-copy failures are hard failures under the same contract. CPU sampling requires the caller to opt into `backend='reference'` explicitly. `envs` treats the scene's environment origins as declared capture input: a missing, unreadable, wrongly shaped or non-finite origin raises instead of substituting a zero origin, which would place the cloud in the wrong frame.
