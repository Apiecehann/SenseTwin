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

---

## 3. Reproducible Observation Scaling Law Suite (`sensetwin.learning.scaling`)

All single-modality subspace probes, cross-modal alignment metrics, and cumulative modality scaling operators are implemented in `sensetwin/learning/scaling/` and exposed via `scripts/eval_scaling.py`:

- **Mathematical Operators (`sensetwin.learning.scaling.metrics`)**:
  - `effective_rank(X)` & `subspace_svd(X, k)`: Roy & Vetterli spectral-entropy effective rank and mean-centered SVD projections.
  - `linear_cka(X, Y)` & `mutual_knn(X, Y, k)`: Centered Frobenius HSIC Linear CKA and Platonic Representation Hypothesis Mutual $k$-NN overlap.
  - `ridge_probe_r2(X, Y, split_idx)` & `cross_modal_probe_r2(X, Y, split_idx)`: Held-out regularized physical grounding and asymmetric cross-modal predictability.
  - `cca_shared_unique(X, Y)` & `ajive_decomposition(blocks)`: Regularized Canonical Correlation Analysis and Angle-based Joint and Individual Variation Explained ($X_m = J_m + A_m,\; J_m \perp A_m$).
  - `evaluate_scaling_ladder(blocks, gt_targets, split_idx)` & `spatiotemporal_leakage_ratio(tokens, fg_mask)`: Cumulative `1..M` modality scaling law and static-background flicker ratio.
- **Foundation Encoder Wrappers (`sensetwin.learning.scaling.encoders`)**:
  - `SparshViTBase` (`6`-channel tactile `Sparsh-DINO` / `Sparsh-MAE`), `AnyTouchViT` (sensor-prompted `AnyTouch`), `TimmViTGrid` (`DINOv3`, `SigLIP2`), and `analyze_embedding_archive`.

```bash
# Run on a collected SenseTwin HDF5 dataset or run deterministic 4-modality scaling self-test
.venv/bin/python scripts/eval_scaling.py --dataset outputs/cubeplate_gelsight/dataset/franka_robotiq_gelsight.h5 --out outputs/scaling_report
.venv/bin/python scripts/eval_scaling.py --self-test --out outputs/scaling_selftest
```
