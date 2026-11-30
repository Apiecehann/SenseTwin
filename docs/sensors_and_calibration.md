# Multisensory Simulation & Hardware Calibration

## 1. Two-Way Coupled Soft-Body Tactile Mechanics (`sensetwin.sim.deps.newton_reaction`)
- Each tactile finger pad is simulated as an `85 kPa` Neo-Hookean tetrahedral mesh in Newton 1.6 VBD (`pad_grid=(6, 6, 2)`, `mu=1.0`, `substeps=8`).
- Rigid-soft contact penalty forces are accumulated onto articulated finger links and rigid workpieces (`two_way=True`), producing realistic millimeter-scale silicone indentation and tangential shear without rigid interpenetration.

## 2. Calibrated GPU-Taxim Optical Tactile (`sensetwin.sensors.tactile.taxim_optical`)
- **GelSight Mini (`assets/tactile/gelsight_mini/calibs/640x480/`)**: Calibrated against physical Franka recordings with separate Left (`0_clean.png`) and Right (`0_clean_right.png`) resting backgrounds, aligned tricolor LED azimuths, and `7x9` black ink dot arrays (`dot_radius_rel=0.0175`).
- **OpenViTac XenseWS (`assets/tactile/xense_ws/{OG000846,OG001512}/calibs/400x700/`)**: Dual-sensor polynomial LUTs (`OG000846` Left, `OG001512` Right) with dome thickness maps (`gelmap.npy`) and FOTS elastic marker displacement.

## 3. Hand-Eye Calibrated Vision & 3D Geometry (`sensetwin.sensors.vision`, `sensetwin.sensors.geometry`)
- **Scene Camera**: Intel RealSense D435i (`f_x = 606.59` px at `640x480`), extrinsic matrix in `assets/franka_fr3/handeye/hand_eye_fixed.npy`.
- **Wrist Camera**: Eye-in-hand Intel RealSense D405 (`84 deg` horizontal FOV) mounted on the gripper base (`hand_eye_wrist.npy`).
- **3D Point Clouds & Voxels**: Metric ray-depth unprojection fused across views into workspace-cropped FPS point clouds `(T, N, 6)` and `10 mm` / `8 mm` voxel grids.
