# Multisensory Physics & Real-to-Sim Calibration

## 0. Resolved Sensor-Block Provenance

Collection snapshots the effective sensor block after task defaults, CLI overrides, renderer selection, entry construction, and modality roles have been resolved. The snapshot is stored under `source.sensor_config` in the dataset manifest and travels into the checkpoint's dataset provenance. Evaluation restores that block before building the environment, then uses the task `spec_hash` to verify that the reconstruction describes the same observation contract.

Snapshots contain sensor entries and the block-level recording settings; they do not contain rendered samples. Empty optional settings are omitted so the typed config builder restores their declared defaults. This keeps camera resolution, mounts, tactile pads, audio policy, and observation roles attached to the checkpoint without changing HDF5, Zarr, LeRobot, `Episode`, or `Row` schemas.

## 1. 2D Multi-Lens Camera Optics (`sensetwin.sensors.vision`)

SenseTwin models both camera extrinsics (world-fixed studio mounts and eye-in-hand wrist brackets) and full closed-form lens projections (`perspective`, `fisheye_equidistant`, `fisheye_equisolid`, `fisheye_stereographic`, `fisheye_orthographic`, `panoramic`, `cylindrical`, and `orthographic`) with Brown-Conrady and Kannala-Brandt radial distortion coefficients:

![2D Multi-Lens Camera Optics](media/demos/capability_2d_lenses.gif)

Consumers that need selected environments can request them before the device-to-host copy. RGB-D pixels, acquisition timing and camera pose stay tied to the same rendered snapshot; only the number of environments crossing into host memory changes.

RGB cameras support an optional physically plausible image-signal pipeline through IsaacLab PPISP. It converts renderer HDR radiance into the LDR RGB signal a camera provides by applying exposure, responsivity, per-channel vignetting and a camera response curve. A camera entry enables it explicitly with `auto_camera` or `auto_any` USD discovery, or with a concrete `PpispCfg`. PPISP is off by default so existing RGB calibration and datasets retain their current path.

The OVRTX backend requests metric depth directly with RGB from the same render product. The Warp and OVRTX paths therefore both publish the camera tier's RGB-D pair without a separate depth reconstruction inside a normal recording.

A camera on a backend that snapshots the USD stage is rebuilt on that backend's new export after a stage edit; the reload protocol, and which cameras it rebuilds, belong to `docs/sim/rendering.md` and `sensetwin.sensors.vision.stage_reload`.

`record_hdr=True` retains the pre-ISP float32 radiance for that camera as an RRD diagnostic. This is useful for diagnosis and future camera calibration, but it is not a real camera observation and is excluded from training datasets. The lens used for HDR is the same one used for RGB, including prim-renderer resampling and pixels outside a ray grid.

semantic and instance segmentation are ground-truth labels, not default camera signals. albedo, normals and motion vectors are renderer intermediates. None is collected by the current sensor ingestion path.

---

## 2. Calibrated 3D Geometry: RealSense Stereo Depth, Point Clouds & Voxels (`sensetwin.sensors.geometry`)

Tracked hand-eye extrinsics (`assets/franka_fr3/handeye/`) fuse third-person **RealSense D435i** (`50 mm` stereo baseline) and wrist **RealSense D405** (`18 mm` stereo baseline) depth streams into workspace-cropped colored **3D Point Clouds** (`XYZ+RGB`, `.ply` / `.npz` / HDF5) and **`10 mm` / `8 mm` 3D Volumetric Voxel Grids**:

![3D Multi-Representation Geometry Exports](media/demos/capability_3d_exports.gif)

Collection and live policy observation build environment point clouds through a bounded worker pool, then restore environment order before returning the batch. FPS groups up to 64 padded clouds into one GPU pass and returns all selected indices together. The camera snapshot, fusion parameters, FPS seed and output coordinate frame remain unchanged.

---

## 3. Optical Visuo-Tactile Calibration: `GelSight Mini` & `XenseWS` (`sensetwin.sensors.tactile`)

Each tactile finger pad is coupled to physical contact mechanics (`85 kPa` silicone elastomer) and rendered into pure hardware-aligned optical **Visuo-Tactile RGB** streams using physical calibration LUTs under `assets/tactile/`:

- **GelSight Mini (`assets/tactile/gelsight_mini/calibs/640x480/`)**: Calibrated against physical Franka recordings, matching Left (`0_clean.png`) and Right (`0_clean_right.png`) zero-load illumination, tricolor LED azimuths, and `7×9` black marker displacement.
- **XenseWS (`assets/tactile/xense_ws/{OG000846,OG001512}/calibs/400x700/`)**: Dual-sensor polynomial LUTs (`OG000846` Left, `OG001512` Right) with dome thickness maps (`gelmap.npy`) and `20×11` FOTS wedge marker shear.

![Franka Visuo-Tactile RGB](media/demos/tactile_franka_scarlett.gif)

![ALOHA 2 Visuo-Tactile RGB](media/demos/tactile_aloha2_bottle_cap.gif)

| GelSight Mini Real-vs-Sim Calibration (`640×480`) | XenseWS Optical RGB & Marker Shear (`400×700`) |
| :---: | :---: |
| ![GelSight Calibration](media/figures/calib_gelsight_real_vs_sim.png) | ![XenseWS Calibration](media/figures/calib_xense_rgb_and_shear.png) |

---

`TactileFrame` is the common image boundary: real sensors return one RGB image per pad because the hardware exposes no independent depth or marker channel. Simulation additionally returns `TactileDiagnostics` from the same captured pad state and optical evaluation. Those diagnostics may contain depth, marker flow, and measured metrics, but they are not real-sensor observations and are not synthesized on hardware.

One cached `SimTactileRead` serves all RGB, depth, marker, and metric consumers in a physics step. This keeps the final image and every diagnostic value attributable to one state snapshot and avoids repeating the calibrated optical render.

Taxim frame recording groups environments by marker-flow shape and submits each compatible group to one `render_batch` call. Results are restored to environment order before the existing `TactileFrame` adapter runs, so RGB, depth, marker flow, and metrics keep their single-environment contracts.

## 4. Real-Time Physics-Driven Contact Audio (`sensetwin.sensors.audio`)

Normal forces, tangential slip velocities, discrete contact impulses, granular collisions, and fluid fill levels stream directly from the physics step into causal `48 kHz` acoustic synthesis and `64-bin` Log-Mel spectrograms:

![Real-Time Physics-Driven Audio Streaming](media/demos/capability_audio_streaming.gif)
