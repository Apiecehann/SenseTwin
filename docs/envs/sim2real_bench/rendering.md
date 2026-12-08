# Bench Rendering

The Bench render configuration is the one source of camera resolution and observer render quality for the native Sim2Real Bench environment. It keeps the dataset channel and the observer channel separate: the dataset channel writes the HDF5 observations, and the observer channel writes the human-facing montage.

```mermaid
flowchart LR
  CFG["BenchmarkRenderCfg<br/>dataset width/height<br/>presentation width/height<br/>render mode, spp"] --> COLLECT["collector<br/>dataset cameras"]
  CFG --> PREVIEW["preview run<br/>observer cameras"]
  COLLECT --> H5[("HDF5 observation images")]
  PREVIEW --> OBS["observer reference layer<br/>/SenseTwinObserver/*"]
  OBS --> NATIVE["Shared native OVRTX renderer<br/>same stage, poses, camera bindings"]
  NATIVE --> READ["reader<br/>step + LdrColor"]
  READ --> MONTAGE["montage<br/>cameras and tactile"]
  MONTAGE --> MP4["video_silent.mp4"]
```

## One Configuration

`BenchmarkRenderCfg` states the dataset resolution, the presentation resolution, the observer render mode, the samples per pixel, the samples per iteration, and whether the observer frame is denoised. It is part of `BenchmarkEnvCfg`, so one invocation builds one environment from one statement.

The collector builds its cameras at the dataset resolution. The preview run builds its cameras at the presentation resolution. Neither channel rewrites a camera's width or height after the environment is built, and neither channel resizes a dataset frame to reach the observer grid. A camera frame in the montage is the observer product's own 640x480 output.

The dataset default is 320x240 and the presentation default is 640x480. A run that states neither keeps the dataset images exactly as they were and gives the observer montage the separate grid.

## Dataset Channel

The HDF5 observation images are written at the dataset resolution. The record accompanies them with a `render` metadata block that names the dataset camera sizes, the renderer, and the presentation statement; the policy manifest and the episode groups keep their existing keys.

The dataset renderer remains the fast path. The observer render quality does not change the dataset images, the action space, the observation group or the manifest layout.

## Observer Product

The observer channel uses OVRTX PathTracing without a second renderer. Before the first frame, the preview builds a reference layer with one RenderProduct per camera, each targeting a camera prim the scene already built. Once the native renderer has loaded the scene, the preview attaches that layer under `/SenseTwinObserver` and writes each product's camera relationship through the native renderer's public attribute API. The products then share the scene, the per-frame object poses and the camera transform bindings with the dataset products.

The observer product authors its render mode, samples, denoising and temporal switches. It does not author a bounce limit, so the OVRTX default stands. The preview reads the observer products after the camera batch has updated their poses and maps their LDR color on the host.

This is a product on the existing renderer rather than a second renderer, which keeps the scene, pose and camera-binding logic in one place. The layer, the camera relationship write and the read are the only observer-specific code.

## Montage

The observer frame holds one row of camera tiles and, when the task has tactile pads, one row of tactile tiles. The camera row uses the product's native presentation grid. The tactile row keeps each pad's aspect and pads it to the tile; it is a layout step and not a camera resize.

The general layout has as many columns as the larger of the camera count and the pad count. Franka tasks with two cameras and two pads produce 1280x960. ALOHA tasks with three cameras and four pads produce 2560x960 with one blank camera tile and four pad tiles.

The montage is written to `video_silent.mp4` beside a `presentation.json` that states the dimensions, layout, views, tactile names and render statement.

## Performance And Failure Modes

The observer product is a PathTracing product. Measured in the credit-card preview at 640x480, four samples per pixel took about 0.9 seconds per frame, and the 225-frame preview completed in about 3.3 minutes including scene construction and montage writing. The dataset collector stays on its fast path.

The observer channel requires the OVRTX backend. A machine without it refuses the preview through the existing dependency error. A scene that cannot produce an observer frame reports the product path instead of writing a black frame. A task without tactile pads produces a one-row montage. A task whose cameras do not use OVRTX refuses the observer channel rather than silently drawing with another backend.

The observer product is a snapshot of the render statement, not a second source of camera parameters. A change to the dataset resolution and a change to the observer resolution are decisions made in `BenchmarkRenderCfg` before the environment is built.
