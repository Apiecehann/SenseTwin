# Multisensory Physics & Real-to-Sim Calibration

## 1. Two-Way Coupled Soft-Body Tactile Mechanics (`sensetwin.sim.deps.newton_reaction`)

Each tactile finger pad is modeled as an `85 kPa` Neo-Hookean tetrahedral finite-element mesh in **Newton 1.6 VBD** (`pad_grid=(6, 6, 2)`, `mu=1.0`, `substeps=8`). Rigid-soft contact penalty forces are accumulated bidirectionally (`two_way=True`) onto articulated finger links and rigid workpieces, yielding realistic millimeter-scale silicone indentation and tangential shear without rigid interpenetration.

## 2. Optical Tactile Calibration: GelSight Mini & OpenViTac XenseWS

Real-hardware calibration LUTs live in `assets/tactile/`:

- **GelSight Mini (`assets/tactile/gelsight_mini/calibs/640x480/`)**: Aligned against physical Franka recordings (`insert_usb_real`), matching Left (`0_clean.png`) and Right (`0_clean_right.png`) zero-load illumination, tricolor LED directional azimuths, and `7x9` black ink dot geometry.
- **OpenViTac XenseWS (`assets/tactile/xense_ws/{OG000846,OG001512}/calibs/400x700/`)**: Dual-sensor polynomial LUTs (`OG000846` Left, `OG001512` Right) with dome thickness maps (`gelmap.npy`) and coupled FOTS marker displacement.

| GelSight Mini Calibration (`640x480`) | OpenViTac XenseWS RGB + Shear (`400x700`) |
| :---: | :---: |
| ![GelSight Calibration](media/figures/calib_gelsight_real_vs_sim.png) | ![XenseWS Calibration](media/figures/calib_xense_rgb_and_shear.png) |

## 3. Hand-Eye Vision, 3D Geometry & Contact Audio

Tracked hand-eye extrinsics (`assets/franka_fr3/handeye/`) fuse third-person **RealSense D435i** and wrist **RealSense D405** depth into workspace-cropped 3D point clouds and `10 mm` / `8 mm` voxel grids alongside 6D jaw wrenches and 64-bin Log-Mel contact spectrograms:

| Multi-View RGB-D + Fused 3D PointCloud & Voxel Rollout | 6D Contact Wrench & 64-Bin Log-Mel Audio |
| :---: | :---: |
| ![3D Rollout](media/demos/multimodal_3d_rollout.gif) | ![Contact Audio](media/figures/contact_force_audio_mel.png) |
