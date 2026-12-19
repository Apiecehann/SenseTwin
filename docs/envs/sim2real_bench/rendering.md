# Bench Rendering

Bench builds cameras once at the resolution selected for the run. The collector defaults to 320×240 pixels per view. A rendered preview defaults to 640×480 pixels per view and uses that grid for both its sensor and observer products. The montage uses observer pixels directly.

## Capture Order

```mermaid
sequenceDiagram
    participant B as Bench preview
    participant S as Simulation
    participant V as Vision
    Note over B: Settled ready pose if requested, then each control pose
    B->>S: Declare observer products and sampling request
    B->>V: Read sensed RGB-D views
    V->>S: Submit camera batch
    S-->>V: Native sensor outputs
    V-->>B: RGB-D views for diagnostics
    B->>S: Consume this capture
    S-->>B: Copied observer colors for every view
    B->>B: Compose montage and write camera streams
```

Bench authors one observer RenderProduct for each existing camera. The reference layer and camera relationships attach once per stage export. A new export needs a new attachment even when the renderer instance survives. The first control capture uses the same sequence whether or not a ready pose was captured.

The [Simulation scheduler](../../sim/rendering.md) shares the first of the requested K observer iterations with the single sensor step. Only observer products run for the remaining K − 1 iterations. With four samples per pixel and four per iteration, one combined submission suffices. Eight samples at the same iteration size add one observer-only submission. Coordinated preview never resets the renderer between frames.

## Timing and Layout

Each completed control step contributes one frame to each video at 30 frames per second. Extra sampling iterations do not advance the control clock. The montage in `video_silent.mp4` always pairs the current observer views with the current tactile tiles.

| Starting pose | Camera streams and `multiview_preview.mp4` | Start keyframe |
| --- | --- | --- |
| Settled ready pose available | Write the saved ready views on the first control step, then the preceding step's views. Leave the last buffered set unwritten to preserve the driver duration. | Settled observer view |
| No ready pose | Write the current views starting at the first control step. | First sensed scene image |

The camera strip shows scene and wrist for a dual-view run, or left wrist, scene and right wrist for a triple-view run. The montage uses the larger of the camera and pad counts for its column count. Pads retain their aspect ratio inside padded tiles. At the default resolution, two cameras and two pads fill 1280×960 pixels. Three cameras and four pads fill 2560×960 pixels with one blank camera tile. Tasks without pads use only the camera row. `presentation.json` records the layout, views, products, frame count and render settings.

## Data and Failure Boundaries

Normal collection uses the sensor products alone. Observer quality settings leave HDF5 images, the policy observation group and the dataset manifest unchanged. Headless previews skip cameras, observer requests and video writers while retaining the scripted run and metrics.

Rendered previews require OVRTX and a complete set of [fresh observer frames](README.md#incoming-connections). A failed capture cannot substitute a previous frame or a sensor image. RGB-D comparisons against sensor-only rendering belong to [Simulation verification](../../sim/rendering.md). Preview runs do not compare pixel or depth values against a reference run.
