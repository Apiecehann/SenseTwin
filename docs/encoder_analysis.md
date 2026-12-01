# Multimodal Encoder & Representation Analysis

SenseTwin pairs synchronized **2D Vision**, **3D Point Cloud / Voxel**, **Visuo-Tactile (`GelSight Mini` & `XenseWS`)**, and **Contact Audio** streams with exact simulator ground truth (3D pose, contact indentation, 6D jaw force, and impulse energy), enabling systematic representation probing across pretrained foundation encoders.

---

## 1. Spatiotemporal Vision & Visuo-Tactile Encoder Dynamics

- **2D Vision (`DINOv3` vs. `SigLIP2`)**: Dense self-supervised `DINOv3` features isolate the moving manipulator and contact target with low static-background flicker, whereas semantic VLM patch tokens exhibit spatial-information-token (`SIT`) background noise.
- **Visuo-Tactile (`Sparsh-DINO` / `Sparsh-MAE` / `AnyTouch` vs. `DINOv3` / `SigLIP2`)**: Across both **GelSight Mini** (`7×9` markers) and **XenseWS** (`20×11` FOTS markers), tactile-native SSL (`Sparsh-DINO`) localizes the active contact ridge cleanly with minimal unpressed-elastomer leakage.

![2D Vision Encoder Dynamics](media/demos/encoder_vision_dynamics.gif)

![Visuo-Tactile Encoder Dynamics](media/demos/encoder_tactile_dynamics.gif)

---

## 2. 3D, Acoustic & Cross-Modal Subspace Scaling

- **3D Point Cloud Encoders (`Point-MAE`, `Uni3D-S` vs. Ray-Lifted 2D Vision)**: Native 3D encoders achieve `R² = 0.97` on held-out Euclidean 3D geometry and height probes.
- **Contact Audio Encoders (`AST`, `Whisper` vs. 2D Spectrogram Vision)**: Audio-native `AST` and `1D` `Whisper` encoders capture transient high-frequency contact impacts (`R² = 0.95`) that 2D vision backbones smooth out.
- **Cross-Sensor Convergence & Modality Orthogonality**: `GelSight Mini` and `XenseWS` converge to a shared topological neighborhood (`CKA > 0.94`, Mutual $k$-NN `> 0.88`) under tactile SSL, while `RGB`, `3D`, `Touch`, and `Audio` contribute orthogonal subspaces under AJIVE decomposition—monotonically expanding effective rank and physical grounding across `1. RGB → 2. +3D PC → 3. +Tactile → 4. +Audio`.

![Multimodal Encoder Subspace & Scaling Law](media/figures/encoder_multimodal_subspace.png)
