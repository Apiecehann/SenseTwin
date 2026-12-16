# Multisensory Physics & Real-to-Sim Calibration

A SenseTwin sensor is a statement in a task sheet, resolved against measured hardware: two RealSense models with different stereo baselines, two optical tactile pads with their own calibration LUTs, eight closed-form lens projections, a causal Log-Mel acoustic observation, and an offline `48 kHz` physical engine for benchmark rendering. All four families are driven by the same physics step and published through one observation contract, which is what lets a policy be trained on any subset of them.

| Modality | Physical counterpart | Calibrated against | Published as |
|---|---|---|---|
| Vision | Franka-mounted scene and wrist cameras | two measured mounts, eight projections, Brown-Conrady and Kannala-Brandt distortion | RGB-D frame, pose, acquisition time |
| Geometry | Intel RealSense D435i (`50 mm` baseline) and D405 (`18 mm` baseline) | tracked hand-eye extrinsics, workspace crop | coloured point cloud, `10 mm` / `8 mm` voxel grid |
| Touch | GelSight Mini (`640×480`) and XenseWS (`400×700`) | zero-load illumination, LED azimuths, marker displacement, `85 kPa` silicone in the lab preset | one `(H, W, 3)` optical image per pad |
| Audio | contact microphone at `48 kHz` | SI material priors and measured friction strips | `64`-bin Log-Mel patch per control step |

## 1. 2D Multi-Lens Cameras

Cameras carry both extrinsics — world-fixed studio mounts and eye-in-hand wrist brackets — and a whole lens: the projection mode, the focal length over the sensor width, the principal point and the distortion. All eight modes are closed-form (`perspective`, four fisheyes, `panoramic`, `cylindrical`, `orthographic`), so a fisheye is rendered by its own projection rather than approximated by a pinhole, and a lens with no direction for a pixel leaves that pixel black rather than filling it.

![2D Multi-Lens Camera Optics](media/demos/capability_2d_lenses.gif)

RGB and metric depth describe the same instant, whichever backend draws them, so a camera's pose, its colour and its depth are one snapshot. An optional image-signal pipeline turns renderer radiance into the LDR signal a camera provides; it is off unless a run asks for it, so existing datasets and calibrations keep their path.

Further reading: [vision tier](sensors/vision/README.md).

## 2. Calibrated 3D Geometry

Tracked hand-eye extrinsics fuse the third-person and wrist depth streams into workspace-cropped coloured point clouds (`XYZ+RGB`) and into `10 mm` and `8 mm` volumetric grids. Fusion, farthest-point sampling to a fixed point budget and voxelisation are pure functions over the RGB-D pair, so a cloud can be reproduced from a recording without a simulator attached.

![3D Multi-Representation Geometry Exports](media/demos/capability_3d_exports.gif)

Further reading: [geometry tier](sensors/geometry/README.md).

## 3. Optical Visuo-Tactile Calibration

Each finger pad is coupled to physical contact mechanics — an `85 kPa` silicone elastomer in the shipped lab preset, with a `500 kPa` tier default — and rendered into hardware-aligned optical RGB streams from calibration LUTs shipped with the assets:

- **GelSight Mini** (`assets/tactile/gelsight_mini/calibs/640x480/`): left and right zero-load illumination (`0_clean.png`, `0_clean_right.png`), tricolor LED azimuths, and a `7×9` black marker displacement.
- **XenseWS** (`assets/tactile/xense_ws/{OG000846,OG001512}/calibs/400x700/`): a polynomial LUT per unit (`OG000846` left, `OG001512` right), a dome thickness map, and a `20×11` FOTS wedge marker shear.

![Franka Visuo-Tactile RGB](media/demos/tactile_franka_scarlett.gif)

![ALOHA 2 Visuo-Tactile RGB](media/demos/tactile_aloha2_bottle_cap.gif)

| GelSight Mini Real-vs-Sim Calibration (`640×480`) | XenseWS Optical RGB & Marker Shear (`400×700`) |
| :---: | :---: |
| ![GelSight Calibration](media/figures/calib_gelsight_real_vs_sim.png) | ![XenseWS Calibration](media/figures/calib_xense_rgb_and_shear.png) |

`TactileFrame` is the boundary both sides meet at: one RGB image per pad, because that is all either sensor exposes. Simulation derives depth, marker flow and contact metrics from the same captured state as that image, so a diagnostic is always attributable to the frame beside it; the real path produces the image and no diagnostics.

Further reading: [tactile tier](sensors/tactile/README.md).

## 4. Real-Time Physics-Driven Contact Audio

Net contact force and end-effector speed stream from the physics step into a causal `64`-bin Log-Mel patch at under `0.4 ms` of CPU per control step. The offline physical engine takes contact/listener telemetry and renders `48 kHz` pressure for SenseTwin-SonicBench and WorldSonus conditioning. Sonic Collide declares ordered world-frame `left` and `right` PBR microphones as ordinary `kind: audio` entries; `collect.py --audio-renderer pbr` captures the same-run acoustic observation and automatic contacts, then renders `audio/rendered.wav` and `video_pbr.mp4` after environment close. Those files are sidecars, while dataset/HDF5 audio remains Log-Mel. No sound is drawn from a task label: the engine has no task identifiers and no per-variant branches, so the same robot on the same material sounds the same in any task.

Replay and collection report the encoded WAV's peak, RMS, 25 ms gated RMS (`-60 dBFS` gate), gated duration and event timing, plus captured friction work, the renderer's resampled allowance and actual signed modal work/radiation/loss/vibration/residual. Ordinary silence remains legal. The separate Sonic Collide schema-v6 benchmark reports loudness and active-friction RMS/peak as diagnostics rather than calibration claims; its hard gates cover finite non-clipping output, positive source energy, active-friction continuity and bounded digital silence, physical impact evidence, funding and provenance. The historical `[-36, -1] dBFS` peak and `[-50, -18] dBFS` gated-RMS ranges are not current acceptance gates.

![Real-Time Physics-Driven Audio Streaming](media/demos/capability_audio_streaming.gif)

Further reading: [audio tier](sensors/audio/README.md#audio-renderer-strategies), the [PBR collection CLI](runtime/cli.md#audio-renderer-selection) and the [acoustic engine](sensors/audio/pbr_engine/README.md).

## 5. Provenance

Collection snapshots the sensor block it actually resolved — after task defaults, CLI overrides, renderer selection and role assignment — into the dataset manifest under `source.sensor_config`, and evaluation restores that block before building the environment. The policy loader then refuses a checkpoint whose recorded `spec_hash` differs from the rebuilt environment's. A checkpoint therefore carries the cameras, pads, audio policy and roles it was trained under, and a reconstruction that describes a different observation contract is refused rather than silently applied. The snapshot holds statements only, never rendered samples, and does not change the HDF5, Zarr or LeRobot schema.

Further reading: [sensors module](sensors/README.md).
