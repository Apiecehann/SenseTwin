# 18 Lab-Real2Sim Robots, Cameras, and Calibrated Optical Tactile

Code: `hardware/robots/profiles.py`, `hardware/robots/tactile_grippers.py`, `hardware/sensors/presets.py`, `hardware/sensors/taxim_optical.py`, `deps/newton_reaction.py`

## 18.1 Calibrated Robot Profiles

`hardware/robots/profiles.py` registers six ready-to-run embodied manipulator profiles on `Lab-Real2Sim`:

| Profile Name | Arm + Gripper | Optical Tactile Pads | Derived USD Cache (`assets/robot_composites.py`) |
| :--- | :--- | :--- | :--- |
| `franka_panda` | Franka Emika Panda + Hand | Optional standard gel | `assets/franka_panda/` (fetched) |
| `franka_robotiq` | Franka FR3 + Robotiq 2F-85 | Rigid / optional pad | `assets/models/robot-composites/fr3-robotiq-v1.usdc` |
| `franka_robotiq_gelsight` | Franka FR3 + Robotiq 2F-85 | Dual GelSight Mini (`640x480`) | `assets/models/robot-composites/fr3-robotiq-gelsight-v1.usdc` |
| `franka_robotiq_xense` | Franka FR3 + Robotiq 2F-85 | Dual XenseWS (`400x700`) | `assets/models/robot-composites/fr3-robotiq-xense-v1.usdc` |
| `aloha_vx300s` | ViperX-300S (ALOHA 2 CAD) | Standard fingers | `assets/models/robot-composites/aloha-vx300s-v7.usdc` |
| `aloha_vx300s_gelsight` | ViperX-300S (ALOHA 2 CAD) | Dual GelSight Mini (`640x480`) | `assets/models/robot-composites/aloha-vx300s-gelsight-v1.usdc` |

Derived `.usdc` composites under `assets/models/` are ignored by Git and automatically assembled on first use from `assets/franka_fr3/`, `assets/menagerie_robotiq/`, and `assets/tactile/`.

## 18.2 Unified Multimodal Sensor Preset (`lab_real2sim_entries`)

`hardware/sensors/presets.py` provides `lab_real2sim_entries(...)`, mounting calibrated vision, tactile, and contact-audio sensors in a single call:

1. **RGB-D Vision**:
   - `scene` (and optional `scene_side`): Intel RealSense D435i (`f_x = 606.59` px at `640x480`, scaled proportionally to `(width, height)`).
   - `wrist`: Eye-in-hand Intel RealSense D405 (`84 deg` horizontal FOV) rigidly attached to the gripper base (`ee_link`).
2. **2-Way Coupled Soft-Body Elastomer (`deps/newton_reaction.py`)**:
   - Each tactile finger pad is simulated as an `85 kPa` Neo-Hookean tetrahedral finite-element mesh in Newton 1.6 VBD (`pad_grid=(6, 6, 2)`, `mu=1.0`, `substeps=8`).
   - Two-way penalty reaction coupling (`two_way=True`) feeds rigid-soft contact forces back into the Featherstone rigid/articulated body solver while clamping numerical spikes cleanly.
3. **GPU-Taxim Photometric Stereo (`hardware/sensors/taxim_optical.py`)**:
   - **GelSight Mini** (`assets/tactile/gelsight_mini/calibs/640x480/`): Left (`0_clean.png`) and Right (`0_clean_right.png`) real zero-load backgrounds, calibrated tricolor LED azimuths aligned to real Franka recordings, and `7x9` black ink marker dots (`dot_radius_rel=0.0175`).
   - **OpenViTac XenseWS** (`assets/tactile/xense_ws/{OG000846,OG001512}/calibs/400x700/`): Left (`OG000846`) and Right (`OG001512`) real calibration packs with dome elastomer contact lighting and FOTS elastic shear flow.
4. **Causal Contact Audio (`hardware/sensors/audio_sensor.py`)**:
   - Online 30 Hz causal 64-bin Log-Mel spectrogram plus optional offline 48 kHz neural audio dubbing via `tools/worldsonus_dub.py`.
