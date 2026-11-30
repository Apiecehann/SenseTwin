# Paper Experiments & Scaling-Law Analysis Scripts

Standalone analysis, scaling-law probing, and calibration audit scripts used in our research experiments.
Unlike [`tools/`](../tools/) (which holds reusable CLI entry points for task execution, collection, training, evaluation, and video rendering), scripts in `experiments/` reproduce specific paper figures, representation probes, or diagnostic sweeps.

Run any script from the repository root with `PYTHONPATH=.`:

```bash
PYTHONPATH=. .venv/bin/python experiments/<script>.py
```

## Script Index

### 1. Observation Scaling Law Probes (Part 1 & Part 2)
- `osl_part1_single_modality.py` — Single-modality representation scaling probes (vision, 3D geometry, optical tactile, contact audio; ViT / Sparsh / AnyTouch / DP3 encoders).
- `osl_part2_multimodal_complementarity.py` — Cross-modal complementarity, redundancy, and fusion scaling experiments.
- `run_temporal_dynamics_sic.py` — Temporal dynamics & state-information-content (SIC) scaling analysis.
- `audit_scale_invariant_auroc.py` — Scale-invariant contact/slip AUROC audit across tactile backbones.
- `run_rgb_tactile_svd.py`, `run_audio_only_svd.py`, `run_audio_pc_and_summary.py` — Singular-value spectrum & effective-rank analyses across modalities.
- `run_all_tonight.sh` — Batch launcher for the Part 1 + Part 2 + SVD experiment suite.

### 2. Calibrated Optical Tactile (GPU-Taxim) Audits
- `test_new_taxim_both.py` — Side-by-side contact & marker displacement check for GelSight Mini (`640x480`) and XenseWS (`400x700`).
- `run_full_taxim_gelsight_xense_suite.py` — Full tactile representation evaluation across GelSight Mini and XenseWS calibration profiles.
- `upgrade_h5_new_gelsight_xense.py` — Offline HDF5 tactile stream re-rendering utility for updated Taxim calibration packs.

### 3. Policy Attribution & 3D Intention Visualization
- `run_fm_velocity_attribution.py`, `run_v6_vs_v7_diagnosis.py`, `inspect_fm_h5.py` — Flow-matching / ODE action-head velocity attribution and trajectory diagnostics.
- `run_future_intention_viz.py`, `run_diffusion_style_3d.py` — 3D future end-effector intention rollout and diffusion trajectory rendering.
- `merge_charger_experts60.py` — Dataset shard merger and trajectory audit helper.

### 4. Omni01 Audio & Figure Utilities
- `collect_omni01_scarlett_xlr_h5.py`, `run_omni01_pipeline.sh` — Synchronized 30 Hz + 48 kHz Scarlett XLR contact-audio HDF5 collection pipeline.
- `patch_omni01_fig7.py`, `replot_fig7_fast.py` — Paper figure layout & plotting scripts.
