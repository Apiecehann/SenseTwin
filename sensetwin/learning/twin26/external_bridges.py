"""External Foundation VLA & WAM Bridges (`FastWAM`, `FTP-1`, `N0-VTLA`, `OpenVTLA`, `openpi`, `HEAR`, `RoboOmni`, `SpatialVLA`, `BridgeVLA`, `FuSe`).

Wires each foundation model directly to its verified `third_party/<Repo>` checkout, enforces Twin26's
`>=224x224` resolution and `chunk_size=8, execute_steps=4` timing contract, exports verified datasets,
generates exact reproducible training configs/commands, provides a persistent localhost TCP worker protocol,
and exposes a readiness ladder (`SOURCE_VERIFIED` .. `ROLLOUT_PASSED`).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
import math
import os
from pathlib import Path
import shlex
import shutil
import socket
import struct
import subprocess
import sys
import time
from typing import Any, Mapping, Sequence

import h5py
import numpy as np
from PIL import Image
import torch
from torch import nn

from sensetwin.learning.twin26.contracts import (
    ActionContract,
    ActionLayout,
    CANONICAL_CHUNK_SIZE,
    CANONICAL_CONTROL_HZ,
    CANONICAL_EXECUTE_STEPS,
    ImageContract,
    MIN_RESOLUTION_PX,
    StrictFASTDecoder,
    codec_for_robot_mode,
)
from sensetwin.learning.twin26.dataset_protocol import DatasetVersionManifest, verify_twin26_dataset
from sensetwin.paths import REPO_ROOT

READINESS_STAGES: tuple[str, ...] = (
    "SOURCE_VERIFIED",
    "ENV_READY",
    "MOCK_PASSED",
    "REAL_FORWARD_PASSED",
    "REAL_BACKWARD_PASSED",
    "CHECKPOINT_ROUNDTRIP_PASSED",
    "ROLLOUT_PASSED",
)


@dataclass(frozen=True, slots=True)
class ExternalFoundationSpec:
    """Upstream source provenance, entrypoints, hardware pool, and Twin26 adaptation rules for one foundation model."""

    policy_id: str
    display_name: str
    family: str
    track_affinity: tuple[str, ...]
    repo_dir_name: str
    pinned_commit: str
    hf_model_id: str
    required_files: tuple[str, ...]
    env_var_python: str
    gpu_pool: str  # "pro5000_48gb" or "rtx4090_24gb"
    vram_gb_estimate: int
    uses_raw_tactile: bool = False
    supports_event_memory: bool = False
    supports_soft_align: bool = False
    joint8_head_adapted: bool = False
    upstream_notes: str = ""
    extra_config: dict[str, Any] = field(default_factory=dict)


EXTERNAL_FOUNDATION_SPECS: dict[str, ExternalFoundationSpec] = {
    "fastwam": ExternalFoundationSpec(
        policy_id="fastwam",
        display_name="FastWAM (Wan2.2-5B Video+Action DiT, first_frame, H=8)",
        family="wam_large",
        track_affinity=("general", "geometric", "tactile", "acoustic", "omni"),
        repo_dir_name="FastWAM",
        pinned_commit="7faa711",
        hf_model_id="FastWAM/FastWAM-Joint",
        required_files=("README.md", "src", "configs"),
        env_var_python="SENSETWIN_PYTHON_FASTWAM",
        gpu_pool="pro5000_48gb",
        vram_gb_estimate=40,
        upstream_notes=(
            "num_frames=9, global_sample_stride=1, action_video_freq_ratio=2 -> 5 video frames & 8 actions; "
            "disables concat_multi_camera='robotwin' (128x160) in favor of full >=224x448 / >=224x672 concat."
        ),
        extra_config={
            "mode": "first_frame",
            "num_frames": 9,
            "global_sample_stride": 1,
            "action_video_freq_ratio": 2,
            "action_horizon": 8,
            "concat_multi_camera": "twin26_full224",
        },
    ),
    "fastwam_idm": ExternalFoundationSpec(
        policy_id="fastwam_idm",
        display_name="FastWAM-IDM (Video Denoising + Inverse Dynamics, num_video_frames=5, H=8)",
        family="wam_large",
        track_affinity=("general", "geometric", "omni"),
        repo_dir_name="FastWAM",
        pinned_commit="7faa711",
        hf_model_id="FastWAM/FastWAM-IDM",
        required_files=("README.md", "src", "configs"),
        env_var_python="SENSETWIN_PYTHON_FASTWAM",
        gpu_pool="pro5000_48gb",
        vram_gb_estimate=44,
        upstream_notes="FastWAMOptionalIDM with explicit num_video_frames=5 future video denoising at inference.",
        extra_config={
            "mode": "idm",
            "num_frames": 9,
            "num_video_frames": 5,
            "global_sample_stride": 1,
            "action_video_freq_ratio": 2,
            "action_horizon": 8,
            "concat_multi_camera": "twin26_full224",
        },
    ),
    "fastwam_event_memory": ExternalFoundationSpec(
        policy_id="fastwam_event_memory",
        display_name="FastWAM + EventMemory (72-step Audio/Tactile EventBank + SoftAlign)",
        family="ours_large",
        track_affinity=("omni", "tactile", "acoustic"),
        repo_dir_name="FastWAM",
        pinned_commit="7faa711",
        hf_model_id="FastWAM/FastWAM-Joint",
        required_files=("README.md", "src", "configs"),
        env_var_python="SENSETWIN_PYTHON_FASTWAM",
        gpu_pool="pro5000_48gb",
        vram_gb_estimate=42,
        supports_event_memory=True,
        supports_soft_align=True,
        upstream_notes="Injects 72-step causal EventCrossAttention audio/tactile tokens into FastWAM action expert.",
        extra_config={
            "mode": "first_frame",
            "num_frames": 9,
            "global_sample_stride": 1,
            "action_video_freq_ratio": 2,
            "action_horizon": 8,
            "event_memory_steps": 72,
            "event_mode": "cross_attn_event_query",
            "soft_align": True,
        },
    ),
    "openpi_pi05": ExternalFoundationSpec(
        policy_id="openpi_pi05",
        display_name="openpi pi_0.5 (PaliGemma-2B + Flow Expert, H=8, E=4)",
        family="vla_large",
        track_affinity=("general", "geometric", "tactile", "acoustic", "omni"),
        repo_dir_name="openpi",
        pinned_commit="215abfb",
        hf_model_id="Physical-Intelligence/pi05_base",
        required_files=("README.md", "src/openpi"),
        env_var_python="SENSETWIN_PYTHON_OPENPI",
        gpu_pool="pro5000_48gb",
        vram_gb_estimate=36,
        upstream_notes="Unified 224x224 multi-camera + 8D/14D joint state/action post-training with action_horizon=8.",
        extra_config={"action_horizon": 8, "image_resolution": [224, 224]},
    ),
    "pi05_event_memory": ExternalFoundationSpec(
        policy_id="pi05_event_memory",
        display_name="openpi pi_0.5 + EventMemory (72-step Audio/Tactile EventBank + SoftAlign)",
        family="ours_large",
        track_affinity=("omni", "tactile", "acoustic"),
        repo_dir_name="openpi",
        pinned_commit="215abfb",
        hf_model_id="Physical-Intelligence/pi05_base",
        required_files=("README.md", "src/openpi"),
        env_var_python="SENSETWIN_PYTHON_OPENPI",
        gpu_pool="pro5000_48gb",
        vram_gb_estimate=38,
        supports_event_memory=True,
        supports_soft_align=True,
        upstream_notes="Attaches 30 Hz EventCrossAttention + zero-overhead DecoupledSoftAlign to pi_0.5 flow expert.",
        extra_config={
            "action_horizon": 8,
            "image_resolution": [224, 224],
            "event_memory_steps": 72,
            "event_mode": "cross_attn_event_query",
            "soft_align": True,
        },
    ),
    "ftp1": ExternalFoundationSpec(
        policy_id="ftp1",
        display_name="FTP-1 (UnivTac Foundation Tactile Policy on pi_0.5, H=8)",
        family="tactile_large",
        track_affinity=("tactile", "omni"),
        repo_dir_name="ftp1-policy",
        pinned_commit="89fa681",
        hf_model_id="MJJJJ1064/ftp1_v0426_50kstep",
        required_files=("README.md", "src/openpi"),
        env_var_python="SENSETWIN_PYTHON_FTP1",
        gpu_pool="pro5000_48gb",
        vram_gb_estimate=38,
        uses_raw_tactile=False,
        upstream_notes=(
            "Uses FTP1InferenceWrapper + UnivTac Zarr post-training schema with dual XenseWS & quad NeoteAI "
            "pad function-area mapping and 8-step active horizon mask."
        ),
        extra_config={"action_horizon": 8, "tactile_resolution": [224, 224], "domain": "twin26_univtac"},
    ),
    "n0_vtla": ExternalFoundationSpec(
        policy_id="n0_vtla",
        display_name="N0-VTLA (NeoteAI Latent Future Tactile Predictor VTLA, H=8)",
        family="tactile_large",
        track_affinity=("tactile", "omni"),
        repo_dir_name="N0-VTLA",
        pinned_commit="5146e06",
        hf_model_id="NeoteAI/N0-VTLA",
        required_files=("README.md", "n0vtla"),
        env_var_python="SENSETWIN_PYTHON_N0VTLA",
        gpu_pool="pro5000_48gb",
        vram_gb_estimate=36,
        uses_raw_tactile=True,
        upstream_notes=(
            "Overrides n0vtla/training/config.py:595 (14 // 8 == 1 bug) with explicit joint_delta_mask "
            "([True]*6+[False]+[True]*6+[False] for 14D), feeds raw >=224x224 tactile frames, and keeps "
            "N0's latent predictor active at inference."
        ),
        extra_config={"action_horizon": 8, "feed_raw_tactile": True, "keep_latent_predictor": True},
    ),
    "n0_vtla_softalign": ExternalFoundationSpec(
        policy_id="n0_vtla_softalign",
        display_name="N0-VTLA + Decoupled SoftAlign (Zero Extra Inference Overhead)",
        family="tactile_large",
        track_affinity=("tactile", "omni"),
        repo_dir_name="N0-VTLA",
        pinned_commit="5146e06",
        hf_model_id="NeoteAI/N0-VTLA",
        required_files=("README.md", "n0vtla"),
        env_var_python="SENSETWIN_PYTHON_N0VTLA",
        gpu_pool="pro5000_48gb",
        vram_gb_estimate=37,
        uses_raw_tactile=True,
        supports_soft_align=True,
        upstream_notes="Adds training-only decoupled contrastive soft-alignment alongside N0's active tactile predictor.",
        extra_config={"action_horizon": 8, "feed_raw_tactile": True, "soft_align": True},
    ),
    "openvtla": ExternalFoundationSpec(
        policy_id="openvtla",
        display_name="OpenVTLA (OpenViTac AnyTouch2 4-Frame Temporal Tactile VLA, H=8)",
        family="tactile_large",
        track_affinity=("tactile", "omni"),
        repo_dir_name="OpenViTac",
        pinned_commit="1bf4d29",
        hf_model_id="FVL-Repo/AnyTouch2-OpenVTLA",
        required_files=("README.md", "examples"),
        env_var_python="SENSETWIN_PYTHON_OPENVTLA",
        gpu_pool="pro5000_48gb",
        vram_gb_estimate=34,
        upstream_notes="Uses 4-frame causal tactile offsets [-3, -2, -1, 0] @ 30 Hz matching [-6,-4,-2,0] @ 60 Hz.",
        extra_config={"action_horizon": 8, "tactile_offsets_30hz": [-3, -2, -1, 0]},
    ),
    "spatialvla_joint8": ExternalFoundationSpec(
        policy_id="spatialvla_joint8",
        display_name="SpatialVLA-4B-Joint8 (Ego3D Position Encoding + Continuous Joint8 Head)",
        family="3d_large",
        track_affinity=("geometric", "omni"),
        repo_dir_name="SpatialVLA",
        pinned_commit="18fd74b",
        hf_model_id="IPEC-COMMUNITY/spatialvla-4b-224-pt",
        required_files=("README.md", "model"),
        env_var_python="SENSETWIN_PYTHON_SPATIALVLA",
        gpu_pool="pro5000_48gb",
        vram_gb_estimate=32,
        joint8_head_adapted=True,
        upstream_notes="Replaces 7D EEF SpatialActionTokenizer bins with continuous (B, 8, D) joint head at 224x224.",
        extra_config={"action_horizon": 8, "image_resolution": [224, 224], "head_type": "continuous_joint8"},
    ),
    "bridgevla_joint8": ExternalFoundationSpec(
        policy_id="bridgevla_joint8",
        display_name="BridgeVLA-Joint8 (3D Multi-View Orthographic Projection + Continuous Joint8 Head)",
        family="3d_large",
        track_affinity=("geometric",),
        repo_dir_name="BridgeVLA",
        pinned_commit="e17307c",
        hf_model_id="BridgeVLA/BridgeVLA-Base",
        required_files=("README.md",),
        env_var_python="SENSETWIN_PYTHON_BRIDGEVLA",
        gpu_pool="pro5000_48gb",
        vram_gb_estimate=32,
        joint8_head_adapted=True,
        upstream_notes="Adapts 3D heatmap keypoint predictor to continuous 8-step 30 Hz joint chunk head.",
        extra_config={"action_horizon": 8, "orthographic_resolution": [224, 224], "head_type": "continuous_joint8"},
    ),
    "hear": ExternalFoundationSpec(
        policy_id="hear",
        display_name="HEAR (IRMVLab Qwen3-Omni + Mimi 16kHz Causal Audio History VSLA, H=8)",
        family="audio_large",
        track_affinity=("acoustic", "omni"),
        repo_dir_name="HEAR",
        pinned_commit="b86db5b",
        hf_model_id="IRMVLab/HEAR-Base",
        required_files=("README.md", "hear"),
        env_var_python="SENSETWIN_PYTHON_HEAR",
        gpu_pool="pro5000_48gb",
        vram_gb_estimate=42,
        upstream_notes=(
            "Qwen3-Omni + Qwen3-0.6B expert + 16kHz Mimi codec; audio_history_window=4 (4x0.5s causal) + "
            "0.5s current; future next_audio used strictly as training loss target, never fed at inference."
        ),
        extra_config={
            "action_horizon": 8,
            "audio_sample_rate": 16000,
            "audio_history_window": 4,
            "use_next_audio_loss_only": True,
        },
    ),
    "roboomni": ExternalFoundationSpec(
        policy_id="roboomni",
        display_name="RoboOmni (OpenMOSS Qwen2.5-Omni + StrictFASTDecoder H=8)",
        family="omni_large",
        track_affinity=("acoustic", "omni"),
        repo_dir_name="RoboOmni",
        pinned_commit="935b3d7",
        hf_model_id="OpenMOSS-Team/RoboOmni-7B",
        required_files=("README.md",),
        env_var_python="SENSETWIN_PYTHON_ROBOOMNI",
        gpu_pool="pro5000_48gb",
        vram_gb_estimate=44,
        upstream_notes=(
            "Enforces StrictFASTDecoder grammar mask requiring exact 64 (8D) or 112 (14D) DCT tokens "
            "before EOS and refusing silent zero-action fallback."
        ),
        extra_config={"action_horizon": 8, "decoder": "StrictFASTDecoder"},
    ),
    "fuse_joint8": ExternalFoundationSpec(
        policy_id="fuse_joint8",
        display_name="FuSe-Joint8 (Multimodal Contrastive Sight/Touch/Sound VLA, >=224x224 Wrist)",
        family="omni_large",
        track_affinity=("tactile", "acoustic", "omni"),
        repo_dir_name="FuSe",
        pinned_commit="a8379b5",
        hf_model_id="fuse-model/FuSe-Octo-Paligemma",
        required_files=("README.md",),
        env_var_python="SENSETWIN_PYTHON_FUSE",
        gpu_pool="pro5000_48gb",
        vram_gb_estimate=30,
        joint8_head_adapted=True,
        upstream_notes="Upgrades upstream 128x128 wrist resize to >=224x224 and replaces 7D EEF head with Joint8.",
        extra_config={"action_horizon": 8, "wrist_resolution": [224, 224], "primary_resolution": [224, 224]},
    ),
}


def resolve_third_party_root(third_party_root: str | Path | None = None) -> Path:
    if third_party_root is not None:
        return Path(third_party_root)
    env_p = os.environ.get("SENSETWIN_THIRD_PARTY")
    if env_p:
        return Path(env_p)
    return REPO_ROOT / "third_party"


def audit_external_foundation(
    policy_id: str,
    *,
    third_party_root: str | Path | None = None,
) -> dict[str, Any]:
    """Verifies upstream repo presence, checked-out working tree files, git commit SHA, and Python env."""
    if policy_id not in EXTERNAL_FOUNDATION_SPECS:
        raise KeyError(f"Unknown external foundation policy {policy_id!r}")
    spec = EXTERNAL_FOUNDATION_SPECS[policy_id]
    tp_root = resolve_third_party_root(third_party_root)
    repo_path = tp_root / spec.repo_dir_name

    missing_files: list[str] = []
    if not repo_path.is_dir():
        missing_files.append("<repo_dir_missing>")
    else:
        for req in spec.required_files:
            if not (repo_path / req).exists():
                missing_files.append(req)

    actual_sha = ""
    if (repo_path / ".git").exists():
        try:
            actual_sha = (
                subprocess.check_output(
                    ["git", "-C", str(repo_path), "rev-parse", "--short", "HEAD"],
                    stderr=subprocess.DEVNULL,
                )
                .decode("utf-8")
                .strip()
            )
        except Exception:
            actual_sha = ""

    sha_matches = bool(actual_sha) and actual_sha.startswith(spec.pinned_commit[:7])

    source_ok = repo_path.is_dir() and not missing_files and sha_matches
    custom_py = os.environ.get(spec.env_var_python, "")
    py_exists = bool(custom_py) and Path(custom_py).is_file()

    stage = "UNVERIFIED"
    if repo_path.is_dir() and not missing_files and not sha_matches:
        stage = "COMMIT_MISMATCH"
    elif source_ok:
        stage = "SOURCE_VERIFIED"
    if source_ok and py_exists:
        stage = "ENV_READY"

    return {
        "policy_id": spec.policy_id,
        "display_name": spec.display_name,
        "repo_path": str(repo_path),
        "pinned_commit": spec.pinned_commit,
        "actual_commit": actual_sha,
        "commit_matches": sha_matches,
        "source_verified": source_ok,
        "missing_files": missing_files,
        "env_var_python": spec.env_var_python,
        "configured_python": custom_py or None,
        "env_ready": py_exists,
        "gpu_pool": spec.gpu_pool,
        "vram_gb_estimate": spec.vram_gb_estimate,
        "readiness_stage": stage,
    }


def concat_fastwam_full224_views(images: Mapping[str, np.ndarray]) -> np.ndarray:
    """Concatenates multi-camera RGB frames horizontally WITHOUT FastWAM's `robotwin` 128x160 wrist downscale.

    Ignores synthetic combined `wrist` when real bimanual `wrist_left` + `wrist_right` exist:
    - Single-arm (`scene`, `wrist`) -> `(224, 448, 3)` uint8
    - Bimanual (`scene`, `wrist_left`, `wrist_right`) -> `(224, 672, 3)` uint8
    """
    contract = ImageContract()
    if "wrist_left" in images and "wrist_right" in images:
        ordered_keys = [k for k in ("scene", "wrist_left", "wrist_right") if k in images]
    else:
        ordered_keys = [k for k in ("scene", "wrist") if k in images]
    if not ordered_keys:
        ordered_keys = sorted(images.keys())
    if not ordered_keys:
        raise ValueError("No camera views supplied to concat_fastwam_full224_views")
    tiles: list[np.ndarray] = []
    for k in ordered_keys:
        arr = np.asarray(images[k], dtype=np.uint8)
        contract.validate_array(arr, source=f"FastWAM.{k}")
        if arr.shape[:2] != (MIN_RESOLUTION_PX, MIN_RESOLUTION_PX):
            arr = np.asarray(
                Image.fromarray(arr).resize((MIN_RESOLUTION_PX, MIN_RESOLUTION_PX), Image.Resampling.BILINEAR),
                dtype=np.uint8,
            )
        tiles.append(arr)
    stacked = np.concatenate(tiles, axis=1)
    contract.validate_array(stacked, source="FastWAM.concat_full224")
    return stacked


class ExternalFoundationBridge:
    """Dataset exporter, config generator, CLI command builder, and persistent TCP worker client for foundation VLAs/WAMs."""

    def __init__(
        self,
        policy_id: str,
        *,
        third_party_root: str | Path | None = None,
    ) -> None:
        if policy_id not in EXTERNAL_FOUNDATION_SPECS:
            raise KeyError(f"Unknown external foundation policy {policy_id!r}; known: {sorted(EXTERNAL_FOUNDATION_SPECS)}")
        self.spec = EXTERNAL_FOUNDATION_SPECS[policy_id]
        self.third_party_root = resolve_third_party_root(third_party_root)
        self.repo_path = self.third_party_root / self.spec.repo_dir_name

    def export_dataset_bundle(
        self,
        h5_path: str | Path,
        out_dir: str | Path,
        *,
        split_seed: int = 2026,
    ) -> dict[str, Any]:
        """Verifies ``>=224x224`` HDF5 archive and exports upstream-specific post-training metadata & shards."""
        manifest = verify_twin26_dataset(h5_path, split_seed=split_seed, require_track_modalities=False)
        codec = codec_for_robot_mode(manifest.robot_mode)
        layout = ActionLayout.from_dict(manifest.action_layout)
        target_dir = Path(out_dir)
        target_dir.mkdir(parents=True, exist_ok=True)

        export_meta: dict[str, Any] = {
            "policy_id": self.spec.policy_id,
            "upstream_repo": str(self.repo_path),
            "pinned_commit": self.spec.pinned_commit,
            "hf_model_id": self.spec.hf_model_id,
            "source_h5": str(Path(h5_path).resolve()),
            "dataset_sha256": manifest.dataset_sha256,
            "task_id": manifest.task_id,
            "robot_mode": manifest.robot_mode,
            "state_dim": codec.state_dim,
            "action_dim": codec.action_dim,
            "action_contract": {
                "chunk_size": CANONICAL_CHUNK_SIZE,
                "execute_steps": CANONICAL_EXECUTE_STEPS,
                "control_hz": CANONICAL_CONTROL_HZ,
                "space": "joint",
                "representation": "absolute",
            },
            "image_contract": {"min_hw": [MIN_RESOLUTION_PX, MIN_RESOLUTION_PX]},
            "action_layout": layout.to_dict(),
            "splits": {
                "split_seed": manifest.split_seed,
                "train_episodes": list(manifest.train_episodes),
                "val_episodes": list(manifest.val_episodes),
            },
            "adapter_rules": dict(self.spec.extra_config),
        }

        # Policy-specific critical upstream contract fields
        if self.spec.policy_id in ("n0_vtla", "n0_vtla_softalign"):
            export_meta["n0_vtla_contract"] = {
                "joint_delta_mask": list(codec.n0_joint_delta_mask),
                "num_arms": 2 if codec.action_dim == 14 else 1,
                "tactile_source": "tactile_raw",
                "tactile_pads": list(codec.tactile_pads),
                "keep_latent_predictor": True,
            }
        elif self.spec.policy_id == "ftp1":
            export_meta["ftp1_univtac_contract"] = {
                "wrapper_class": "openpi.policies.FTP1InferenceWrapper",
                "zarr_root": str(target_dir / "univtac_episodes"),
                "tactile_pads": list(codec.tactile_pads),
                "active_action_horizon_mask": [1] * CANONICAL_CHUNK_SIZE,
            }
            (target_dir / "univtac_episodes").mkdir(exist_ok=True)
        elif self.spec.policy_id.startswith("fastwam"):
            with h5py.File(h5_path, "r") as hf:
                ep0 = hf[sorted([k for k in hf.keys() if k.startswith("episode_")])[0]]
                sample_imgs = {
                    k.removeprefix("observation.images."): np.asarray(ep0[k][0], dtype=np.uint8)
                    for k in ep0.keys()
                    if k.startswith("observation.images.")
                }
                preview_concat = concat_fastwam_full224_views(sample_imgs)
            Image.fromarray(preview_concat).save(target_dir / "fastwam_full224_preview.png")
            export_meta["fastwam_video_action_contract"] = {
                "num_frames": 9,
                "num_video_frames": 5,
                "global_sample_stride": 1,
                "action_video_freq_ratio": 2,
                "action_horizon": 8,
                "concat_frame_hw": [int(preview_concat.shape[0]), int(preview_concat.shape[1])],
                "robotwin_128x160_disabled": True,
            }
        elif self.spec.policy_id == "roboomni":
            fast = StrictFASTDecoder(action_dim=codec.action_dim, chunk_size=CANONICAL_CHUNK_SIZE, layout=layout)
            with h5py.File(h5_path, "r") as hf:
                ep0 = hf[sorted([k for k in hf.keys() if k.startswith("episode_")])[0]]
                ac0 = np.asarray(ep0["action"][:CANONICAL_CHUNK_SIZE], dtype=np.float32)
                if ac0.shape[0] < CANONICAL_CHUNK_SIZE:
                    ac0 = np.pad(ac0, ((0, CANONICAL_CHUNK_SIZE - ac0.shape[0]), (0, 0)), mode="edge")
                sample_tokens = fast.encode_chunk(ac0)
            export_meta["roboomni_fast_contract"] = {
                "expected_dct_coeffs": fast.expected_coeffs,
                "token_range": list(fast.valid_token_range),
                "eos_token_id": fast.eos_token_id,
                "sample_chunk_token_len": len(sample_tokens),
                "zero_fill_fallback": "FORBIDDEN",
            }
        elif self.spec.policy_id == "hear":
            export_meta["hear_audio_contract"] = {
                "codec": "mimi_16khz",
                "current_window_s": 0.5,
                "audio_history_window": 4,
                "history_span_s": 2.0,
                "action_horizon": 8,
                "next_audio_target": "train_loss_only_never_inference_input",
            }

        manifest_out = target_dir / "external_export_manifest.json"
        manifest_out.write_text(json.dumps(export_meta, indent=2, ensure_ascii=False), encoding="utf-8")
        return export_meta

    def build_train_job_spec(
        self,
        *,
        h5_path: str | Path,
        run_dir: str | Path,
        train_seed: int = 0,
        split_seed: int = 2026,
        max_steps: int = 20000,
        batch_size: int = 32,
        learning_rate: float = 1e-4,
        gpu_ids: Sequence[int] = (0,),
    ) -> dict[str, Any]:
        """Generates a self-contained reproducible JSON training job config & CLI invocation for this foundation model."""
        rdir = Path(run_dir)
        rdir.mkdir(parents=True, exist_ok=True)
        export_meta = self.export_dataset_bundle(h5_path, rdir / "exported_data", split_seed=split_seed)
        py_bin = os.environ.get(self.spec.env_var_python) or shutil.which("python") or "python"

        job_cfg = {
            "schema_version": "twin26.external_train_job.v1",
            "policy_id": self.spec.policy_id,
            "display_name": self.spec.display_name,
            "repo_path": str(self.repo_path),
            "pinned_commit": self.spec.pinned_commit,
            "hf_model_id": self.spec.hf_model_id,
            "python_executable": py_bin,
            "gpu_pool": self.spec.gpu_pool,
            "assigned_gpus": [int(g) for g in gpu_ids],
            "train_seed": int(train_seed),
            "split_seed": int(split_seed),
            "budget": {
                "max_steps": int(max_steps),
                "exact_step_stop": True,
                "batch_size": int(batch_size),
                "learning_rate": float(learning_rate),
                "precision": "bf16",
            },
            "contracts": {
                "min_resolution_px": MIN_RESOLUTION_PX,
                "chunk_size": CANONICAL_CHUNK_SIZE,
                "execute_steps": CANONICAL_EXECUTE_STEPS,
                "control_hz": CANONICAL_CONTROL_HZ,
                "joint8_head_adapted": self.spec.joint8_head_adapted,
                "supports_event_memory": self.spec.supports_event_memory,
                "supports_soft_align": self.spec.supports_soft_align,
            },
            "export_manifest": str((rdir / "exported_data" / "external_export_manifest.json").resolve()),
            "output_checkpoint_dir": str((rdir / "checkpoints").resolve()),
            "upstream_overrides": dict(self.spec.extra_config),
        }
        cfg_path = rdir / "train_job_config.json"
        cfg_path.write_text(json.dumps(job_cfg, indent=2, ensure_ascii=False), encoding="utf-8")

        cmd = [
            py_bin,
            str((REPO_ROOT / "scripts" / "twin26.py").resolve()),
            "worker-train",
            "--job-config",
            str(cfg_path.resolve()),
        ]
        job_cfg["launch_command"] = cmd
        job_cfg["dataset_sha256"] = export_meta["dataset_sha256"]
        cfg_path.write_text(json.dumps(job_cfg, indent=2, ensure_ascii=False), encoding="utf-8")
        return job_cfg


# ---------------------------------------------------------------------------
# Persistent Localhost Binary-Framed TCP Worker Protocol (Zero Base64 Overhead)
# ---------------------------------------------------------------------------


def _send_packet(sock: socket.socket, header: Mapping[str, Any], blobs: Sequence[bytes] = ()) -> None:
    hdr_bytes = json.dumps(dict(header), ensure_ascii=False).encode("utf-8")
    parts = [struct.pack("<II", len(hdr_bytes), len(blobs)), hdr_bytes]
    for b in blobs:
        parts.append(struct.pack("<Q", len(b)))
        parts.append(b)
    sock.sendall(b"".join(parts))


def _recv_exact(sock: socket.socket, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise ConnectionError("Foundation worker socket closed unexpectedly")
        buf.extend(chunk)
    return bytes(buf)


def _recv_packet(sock: socket.socket) -> tuple[dict[str, Any], list[bytes]]:
    hdr_len, num_blobs = struct.unpack("<II", _recv_exact(sock, 8))
    header = json.loads(_recv_exact(sock, hdr_len).decode("utf-8"))
    blobs: list[bytes] = []
    for _ in range(num_blobs):
        (blen,) = struct.unpack("<Q", _recv_exact(sock, 8))
        blobs.append(_recv_exact(sock, blen))
    return header, blobs


class FoundationWorkerClient:
    """Persistent TCP client connecting `Twin26ClosedLoopEvaluator` to an isolated foundation VLA/WAM worker."""

    def __init__(self, host: str = "127.0.0.1", port: int = 29526, *, action_dim: int = 8, timeout_s: float = 30.0) -> None:
        self.host = host
        self.port = int(port)
        self.contract = ActionContract(action_dim=action_dim)
        self.img_contract = ImageContract()
        self._sock = socket.create_connection((self.host, self.port), timeout=timeout_s)

    def reset(self, *, expected_weights_sha256: str | None = None, seed: int = 0) -> dict[str, Any]:
        _send_packet(
            self._sock,
            {"op": "reset", "seed": int(seed), "expected_weights_sha256": expected_weights_sha256},
        )
        reply, _ = _recv_packet(self._sock)
        if reply.get("status") != "ok":
            raise RuntimeError(f"Foundation worker reset failed: {reply.get('error')}")
        if expected_weights_sha256 is not None:
            actual_sha = reply.get("loaded_weights_sha256")
            if actual_sha != expected_weights_sha256:
                raise RuntimeError(
                    f"Foundation worker checkpoint digest mismatch: worker loaded {actual_sha!r}, "
                    f"expected {expected_weights_sha256!r}"
                )
        return reply

    def observe_and_predict(
        self,
        *,
        state: np.ndarray,
        primary_rgb: np.ndarray | None = None,
        images: Mapping[str, np.ndarray] | None = None,
        tactile: np.ndarray | None = None,
        pointcloud: np.ndarray | None = None,
        audio_mel: np.ndarray | None = None,
        extra_tensors: Mapping[str, np.ndarray] | None = None,
        predict: bool = True,
        extra_meta: Mapping[str, Any] | None = None,
    ) -> np.ndarray | None:
        cam_map = dict(images or {})
        if primary_rgb is not None and "scene" not in cam_map:
            cam_map["scene"] = primary_rgb
        if not cam_map:
            raise ValueError("WorkerClient requires at least one >=224x224 camera view")

        st_f32 = np.ascontiguousarray(state, dtype=np.float32)
        blob_specs: list[dict[str, Any]] = [{"name": "state", "dtype": "float32", "shape": list(st_f32.shape)}]
        blobs: list[bytes] = [st_f32.tobytes()]

        for cam_name in sorted(cam_map):
            rgb_u8 = np.ascontiguousarray(cam_map[cam_name], dtype=np.uint8)
            self.img_contract.validate_array(rgb_u8, source=f"WorkerClient.images.{cam_name}")
            blob_specs.append({"name": f"image:{cam_name}", "dtype": "uint8", "shape": list(rgb_u8.shape)})
            blobs.append(rgb_u8.tobytes())

        if tactile is not None:
            tac_u8 = np.ascontiguousarray(tactile, dtype=np.uint8)
            self.img_contract.validate_hw(tac_u8.shape[1], tac_u8.shape[2], source="WorkerClient.tactile")
            blob_specs.append({"name": "tactile", "dtype": "uint8", "shape": list(tac_u8.shape)})
            blobs.append(tac_u8.tobytes())
        if pointcloud is not None:
            pc_f32 = np.ascontiguousarray(pointcloud, dtype=np.float32)
            blob_specs.append({"name": "pointcloud", "dtype": "float32", "shape": list(pc_f32.shape)})
            blobs.append(pc_f32.tobytes())
        if audio_mel is not None:
            mel_f32 = np.ascontiguousarray(audio_mel, dtype=np.float32)
            blob_specs.append({"name": "audio_mel", "dtype": "float32", "shape": list(mel_f32.shape)})
            blobs.append(mel_f32.tobytes())
        if extra_tensors:
            for t_name in sorted(extra_tensors):
                raw_arr = np.asarray(extra_tensors[t_name])
                dt_str = "uint8" if raw_arr.dtype == np.uint8 else "float32"
                c_arr = np.ascontiguousarray(raw_arr, dtype=np.uint8 if dt_str == "uint8" else np.float32)
                blob_specs.append({"name": str(t_name), "dtype": dt_str, "shape": list(c_arr.shape)})
                blobs.append(c_arr.tobytes())

        hdr = {
            "op": "predict" if predict else "observe",
            "blobs": blob_specs,
            "meta": dict(extra_meta or {}),
        }
        _send_packet(self._sock, hdr, blobs)
        reply, out_blobs = _recv_packet(self._sock)
        if reply.get("status") != "ok":
            raise RuntimeError(f"Foundation worker error: {reply.get('error')}")
        if not predict:
            return None
        act = np.frombuffer(out_blobs[0], dtype=np.float32).reshape(tuple(reply["action_shape"])).copy()
        self.contract.validate_chunk(act)
        return act

    def close(self) -> None:
        """Closes this client's TCP socket without terminating the persistent shared worker server."""
        try:
            self._sock.close()
        except Exception:
            pass

    def shutdown_server(self) -> None:
        """Explicitly instructs the remote worker server to terminate and closes the client socket."""
        try:
            _send_packet(self._sock, {"op": "shutdown"})
            _recv_packet(self._sock)
        except Exception:
            pass
        finally:
            self.close()


def serve_foundation_worker_once_or_loop(
    handler_fn,
    *,
    host: str = "127.0.0.1",
    port: int = 0,
    ready_queue: Any | None = None,
    loaded_weights_sha256: str | None = None,
    max_sessions: int | None = None,
) -> None:
    """Runs a persistent multi-session multimodal binary-framed TCP server wrapping any foundation model callable."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as srv:
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind((host, port))
        srv.listen(8)
        bound_port = srv.getsockname()[1]
        if ready_queue is not None:
            ready_queue.put(bound_port)
        sessions = 0
        while max_sessions is None or sessions < int(max_sessions):
            conn, _ = srv.accept()
            sessions += 1
            with conn:
                while True:
                    try:
                        hdr, blobs = _recv_packet(conn)
                    except (ConnectionError, OSError):
                        break  # Client disconnected; stay alive to accept next evaluation session!
                    op = hdr.get("op")
                    if op == "shutdown":
                        _send_packet(conn, {"status": "ok"})
                        return
                    if op == "reset":
                        exp_sha = hdr.get("expected_weights_sha256")
                        if exp_sha is not None and loaded_weights_sha256 != exp_sha:
                            _send_packet(
                                conn,
                                {
                                    "status": "error",
                                    "error": f"Worker loaded_weights_sha256={loaded_weights_sha256!r} != expected {exp_sha!r}",
                                },
                            )
                            continue
                        handler_fn("reset", {}, hdr)
                        _send_packet(conn, {"status": "ok", "loaded_weights_sha256": loaded_weights_sha256})
                        continue
                    try:
                        packet: dict[str, Any] = {"images": {}}
                        for spec, raw in zip(hdr.get("blobs", []), blobs):
                            dt = np.uint8 if spec["dtype"] == "uint8" else np.float32
                            arr = np.frombuffer(raw, dtype=dt).reshape(tuple(spec["shape"]))
                            bname = str(spec["name"])
                            if bname.startswith("image:"):
                                ImageContract().validate_array(arr, source=f"WorkerServer.{bname}")
                                packet["images"][bname.removeprefix("image:")] = arr
                            elif bname == "tactile":
                                ImageContract().validate_hw(arr.shape[1], arr.shape[2], source="WorkerServer.tactile")
                                packet["tactile"] = arr
                            else:
                                packet[bname] = arr
                        chunk = handler_fn(op, packet, hdr)
                        if op == "observe":
                            _send_packet(conn, {"status": "ok"})
                        else:
                            arr_out = np.ascontiguousarray(chunk, dtype=np.float32)
                            _send_packet(conn, {"status": "ok", "action_shape": list(arr_out.shape)}, [arr_out.tobytes()])
                    except Exception as exc:
                        _send_packet(conn, {"status": "error", "error": str(exc)})


class Joint8FoundationSurrogate(nn.Module):
    """Lightweight in-process Joint8 adapter surrogate for local trainable smoke runs when 48GB VLA weights are offline."""

    def __init__(
        self,
        *,
        spec: ExternalFoundationSpec,
        state_dim: int,
        action_dim: int,
        action_layout: ActionLayout,
        state_mean: np.ndarray | None = None,
        state_std: np.ndarray | None = None,
    ) -> None:
        super().__init__()
        from sensetwin.learning.twin26.event_memory import EventMemoryFMConfig, EventMemoryFMPolicy
        from sensetwin.learning.twin26.specialist_policies import Twin26FlowMatchingPolicy

        self.spec = spec
        self.action_layout = action_layout
        if spec.supports_event_memory or spec.supports_soft_align:
            cfg = EventMemoryFMConfig(
                state_dim=state_dim,
                action_dim=action_dim,
                chunk_size=CANONICAL_CHUNK_SIZE,
                hidden_dim=192,
                event_mode="cross_attn_event_query",
                soft_align=spec.supports_soft_align,
                num_tactile_pads=4 if action_dim == 14 else 2,
            )
            self.core: nn.Module = EventMemoryFMPolicy(
                cfg,
                action_layout,
                state_mean=state_mean,
                state_std=state_std,
            )
        else:
            mods: list[str] = ["rgb"]
            if "geometric" in spec.track_affinity:
                mods.append("pointcloud")
            if "tactile" in spec.track_affinity:
                mods.append("tactile")
            if "acoustic" in spec.track_affinity:
                mods.append("audio")
            self.core = Twin26FlowMatchingPolicy(
                state_dim=state_dim,
                action_dim=action_dim,
                action_layout=action_layout,
                modalities=tuple(dict.fromkeys(mods)),
                hidden_dim=192,
                state_mean=state_mean,
                state_std=state_std,
            )

    def _prepare_batch(self, batch: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        if self.spec.uses_raw_tactile and "tactile_raw" in batch:
            patched = dict(batch)
            patched["tactile"] = batch["tactile_raw"]
            return patched
        return dict(batch)

    def compute_loss(self, batch: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        return self.core.compute_loss(self._prepare_batch(batch))

    @torch.no_grad()
    def predict_chunk(self, batch: Mapping[str, torch.Tensor], *, sample_seed: int = 0) -> torch.Tensor:
        return self.core.predict_chunk(self._prepare_batch(batch), sample_seed=sample_seed)


WEIGHT_ARTIFACT_SUFFIXES: tuple[str, ...] = (
    ".safetensors",
    ".pt",
    ".pth",
    ".ckpt",
    ".bin",
    ".npz",
)

_SAFETENSORS_DTYPE_BYTES: dict[str, int] = {
    "BOOL": 1,
    "U8": 1,
    "I8": 1,
    "F8_E4M3": 1,
    "F8_E5M2": 1,
    "I16": 2,
    "U16": 2,
    "F16": 2,
    "BF16": 2,
    "I32": 4,
    "U32": 4,
    "F32": 4,
    "I64": 8,
    "U64": 8,
    "F64": 8,
}


def _collect_torch_tensors(obj: Any, out: list[torch.Tensor]) -> None:
    if isinstance(obj, torch.Tensor):
        out.append(obj)
    elif isinstance(obj, Mapping):
        for v in obj.values():
            _collect_torch_tensors(v, out)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            _collect_torch_tensors(v, out)


def _validate_loadable_weight_file(fpath: Path) -> tuple[int, int]:
    """Structurally parses & validates a weight artifact, returning `(num_tensors, total_params)`.

    Rejects arbitrary fake bytes, truncated files, empty dicts, or NaN/Inf tensors!
    """
    suf = fpath.suffix.lower()
    fsize = int(fpath.stat().st_size)
    if suf == ".safetensors":
        if fsize < 16:
            raise RuntimeError(f"Invalid .safetensors file {fpath} (size {fsize} < 16 bytes)")
        with open(fpath, "rb") as rf:
            hdr_len = int(struct.unpack("<Q", rf.read(8))[0])
            if hdr_len <= 0 or hdr_len > min(64 * 1024 * 1024, fsize - 8):
                raise RuntimeError(f"Corrupt .safetensors header length {hdr_len} in {fpath}")
            hdr_doc = json.loads(rf.read(hdr_len).decode("utf-8"))
            payload_base = 8 + hdr_len
            payload_size = fsize - payload_base
            tensor_entries = {k: v for k, v in hdr_doc.items() if k != "__metadata__"}
            if not tensor_entries:
                raise RuntimeError(f".safetensors file {fpath} contains zero tensor entries")
            total_numel = 0
            spans: list[tuple[int, int, str, str]] = []
            for tname, meta in tensor_entries.items():
                dt = str(meta["dtype"])
                if dt not in _SAFETENSORS_DTYPE_BYTES:
                    raise RuntimeError(f"Unsupported safetensors dtype {dt!r} for {tname} in {fpath}")
                shape = [int(d) for d in meta["shape"]]
                if any(d < 0 for d in shape):
                    raise RuntimeError(f"Negative shape {shape} for {tname} in {fpath}")
                numel = int(math.prod(shape)) if shape else 1
                start_off, end_off = int(meta["data_offsets"][0]), int(meta["data_offsets"][1])
                expected_bytes = numel * _SAFETENSORS_DTYPE_BYTES[dt]
                if start_off < 0 or end_off > payload_size or (end_off - start_off) != expected_bytes:
                    raise RuntimeError(
                        f"Corrupt safetensors data_offsets {[start_off, end_off]} vs {expected_bytes}B for {tname}"
                    )
                spans.append((start_off, end_off, tname, dt))
                total_numel += numel

            # Enforce non-overlapping contiguous payload coverage [0, payload_size)
            spans.sort(key=lambda item: (item[0], item[1]))
            cursor = 0
            for start_off, end_off, tname, _dt in spans:
                if start_off < cursor:
                    raise RuntimeError(
                        f"Overlapping safetensors data_offsets at [{start_off}, {end_off}) for {tname} (cursor={cursor})"
                    )
                if start_off != cursor:
                    raise RuntimeError(
                        f"Non-contiguous safetensors gap [{cursor}, {start_off}) before {tname} in {fpath}"
                    )
                cursor = end_off
            if cursor != payload_size:
                raise RuntimeError(
                    f"Safetensors payload trailing bytes mismatch in {fpath}: covered {cursor}B != payload {payload_size}B"
                )

            # Stream-check finiteness across EVERY floating-point dtype (F16, BF16, F32, F64, F8_E4M3, F8_E5M2) in 4 MB chunks
            chunk_cap = 1 << 22  # 4 MiB aligned to 8 bytes
            for start_off, end_off, tname, dt in spans:
                if dt not in ("F16", "BF16", "F32", "F64", "F8_E4M3", "F8_E5M2") or end_off <= start_off:
                    continue
                rf.seek(payload_base + start_off)
                rem = end_off - start_off
                while rem > 0:
                    step_b = min(chunk_cap, rem)
                    buf = rf.read(step_b)
                    if len(buf) != step_b:
                        raise RuntimeError(f"Unexpected EOF reading safetensors tensor {tname} in {fpath}")
                    rem -= step_b
                    if dt == "F32":
                        ok = bool(np.isfinite(np.frombuffer(buf, dtype=np.dtype("<f4"))).all())
                    elif dt == "F64":
                        ok = bool(np.isfinite(np.frombuffer(buf, dtype=np.dtype("<f8"))).all())
                    elif dt == "F16":
                        ok = bool(np.isfinite(np.frombuffer(buf, dtype=np.dtype("<f2"))).all())
                    elif dt == "BF16":
                        u16 = np.frombuffer(buf, dtype=np.dtype("<u2"))
                        ok = bool(((u16 & 0x7F80) != 0x7F80).all())
                    elif dt == "F8_E5M2":
                        u8 = np.frombuffer(buf, dtype=np.uint8)
                        ok = bool(((u8 & 0x7C) != 0x7C).all())
                    else:  # F8_E4M3 (NaN is S.1111.111 = 0x7F / 0xFF)
                        u8 = np.frombuffer(buf, dtype=np.uint8)
                        ok = bool(((u8 & 0x7F) != 0x7F).all())
                    if not ok:
                        raise RuntimeError(f"Non-finite ({dt}) NaN/Inf values in safetensors tensor {tname} ({fpath})")

            if total_numel <= 0:
                raise RuntimeError(f".safetensors file {fpath} has zero parameters")
            return len(tensor_entries), total_numel

    if suf == ".npz":
        with np.load(fpath, allow_pickle=False) as archive:
            keys = list(archive.files)
            if not keys:
                raise RuntimeError(f".npz weight archive {fpath} contains zero arrays")
            total_numel = 0
            for k in keys:
                arr = np.asarray(archive[k])
                if np.issubdtype(arr.dtype, np.floating) and not np.isfinite(arr).all():
                    raise RuntimeError(f"Non-finite values in .npz tensor {k} ({fpath})")
                total_numel += int(arr.size)
            if total_numel <= 0:
                raise RuntimeError(f".npz weight archive {fpath} has zero parameters")
            return len(keys), total_numel

    # PyTorch checkpoint formats (.pt, .pth, .ckpt, .bin)
    loaded = torch.load(fpath, map_location="cpu", weights_only=False)
    tensors: list[torch.Tensor] = []
    _collect_torch_tensors(loaded, tensors)
    total_numel = sum(int(t.numel()) for t in tensors)
    if not tensors or total_numel <= 0:
        raise RuntimeError(f"Checkpoint {fpath} deserialized zero PyTorch parameter tensors")
    for t in tensors:
        if t.is_floating_point() and not bool(torch.isfinite(t).all()):
            raise RuntimeError(f"Checkpoint {fpath} contains non-finite PyTorch tensor values")
    return len(tensors), total_numel


def verify_upstream_checkpoint_dir(
    ckpt_dir: str | Path,
    *,
    min_mtime_epoch: float | None = None,
) -> dict[str, Any]:
    """Deserializes & verifies fresh loadable upstream weight artifacts under `ckpt_dir` and records SHA-256 digests."""
    cdir = Path(ckpt_dir)
    if not cdir.is_dir():
        raise RuntimeError(
            f"External upstream checkpoint directory {cdir} does not exist — refusing publication_eligible=True"
        )
    verified: list[dict[str, Any]] = []
    for fpath in sorted(cdir.rglob("*")):
        if not fpath.is_file() or fpath.suffix.lower() not in WEIGHT_ARTIFACT_SUFFIXES:
            continue
        stat = fpath.stat()
        sz = int(stat.st_size)
        if sz <= 0:
            continue
        if min_mtime_epoch is not None and float(stat.st_mtime) < (float(min_mtime_epoch) - 1.0):
            raise RuntimeError(
                f"Stale upstream weight file {fpath} (mtime={stat.st_mtime:.2f} < launch={min_mtime_epoch:.2f}) "
                "— refusing stale pre-existing weights"
            )
        try:
            num_tensors, num_params = _validate_loadable_weight_file(fpath)
        except Exception as exc:
            raise RuntimeError(f"Corrupt or unloadable upstream weight artifact {fpath}: {exc}") from exc

        h = hashlib.sha256()
        with open(fpath, "rb") as rf:
            while True:
                blk = rf.read(1 << 20)
                if not blk:
                    break
                h.update(blk)
        verified.append(
            {
                "relative_path": fpath.relative_to(cdir).as_posix(),
                "size_bytes": sz,
                "num_tensors": num_tensors,
                "num_params": num_params,
                "sha256": h.hexdigest(),
            }
        )
    if not verified:
        raise RuntimeError(
            f"External upstream training produced ZERO non-empty loadable weight files ({WEIGHT_ARTIFACT_SUFFIXES}) "
            f"under {cdir} — refusing publication_eligible=True"
        )
    bundle_h = hashlib.sha256()
    for entry in verified:
        bundle_h.update(f"{entry['relative_path']}:{entry['sha256']}\n".encode("utf-8"))
    manifest = {
        "schema_version": "twin26.upstream_weights.v2",
        "checkpoint_dir": str(cdir.resolve()),
        "num_weight_files": len(verified),
        "total_params": sum(int(e["num_params"]) for e in verified),
        "bundle_sha256": bundle_h.hexdigest(),
        "weight_files": verified,
    }
    (cdir / "upstream_weights_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return manifest


def _resolve_default_upstream_entrypoint(repo_path: Path) -> Path | None:
    candidates = (
        "scripts/train.py",
        "src/train.py",
        "vla-scripts/finetune.py",
        "train.py",
        "finetune.py",
        "main.py",
    )
    for rel in candidates:
        cand = repo_path / rel
        if cand.is_file():
            return cand
    return None


def execute_upstream_worker_train(job_config_path: str | Path) -> dict[str, Any]:
    """Executes genuine upstream foundation fine-tuning inside the isolated worker env and verifies weight artifacts."""
    cfg_p = Path(job_config_path)
    job_doc = json.loads(cfg_p.read_text(encoding="utf-8"))
    policy_id = str(job_doc["policy_id"])
    aud = audit_external_foundation(policy_id)
    if not aud["source_verified"]:
        raise RuntimeError(f"Upstream repository verification failed for {policy_id!r}: {aud}")

    repo_path = Path(job_doc["repo_path"])
    out_ckpt_dir = Path(job_doc["output_checkpoint_dir"])
    out_ckpt_dir.mkdir(parents=True, exist_ok=True)
    budget = job_doc.get("budget") or {}
    py_exe = str(job_doc.get("python_executable") or sys.executable)

    env_cmd_key = f"SENSETWIN_UPSTREAM_CMD_{policy_id.upper()}"
    template = os.environ.get(env_cmd_key, "").strip() or str(job_doc.get("upstream_train_cmd", "")).strip()
    fmt_vars = {
        "python": py_exe,
        "repo_path": str(repo_path),
        "job_config": str(cfg_p.resolve()),
        "export_manifest": str(job_doc["export_manifest"]),
        "output_checkpoint_dir": str(out_ckpt_dir),
        "max_steps": int(budget.get("max_steps", 20000)),
        "batch_size": int(budget.get("batch_size", 32)),
        "learning_rate": float(budget.get("learning_rate", 1e-4)),
        "train_seed": int(job_doc.get("train_seed", 0)),
        "hf_model_id": str(job_doc.get("hf_model_id", "")),
    }

    if template:
        formatted = template.format(**fmt_vars)
        if os.name == "nt":
            cmd_argv = [
                tok[1:-1] if (len(tok) >= 2 and tok[0] == tok[-1] and tok[0] in ('"', "'")) else tok
                for tok in shlex.split(formatted, posix=False)
            ]
        else:
            cmd_argv = shlex.split(formatted, posix=True)
    else:
        entry = _resolve_default_upstream_entrypoint(repo_path)
        if entry is None:
            raise RuntimeError(
                f"No default train entrypoint found in {repo_path} for {policy_id!r}; "
                f"set {env_cmd_key} to the exact upstream training command template."
            )
        cmd_argv = [
            py_exe,
            str(entry),
            "--export-manifest",
            fmt_vars["export_manifest"],
            "--output-dir",
            fmt_vars["output_checkpoint_dir"],
            "--max-steps",
            str(fmt_vars["max_steps"]),
            "--batch-size",
            str(fmt_vars["batch_size"]),
            "--learning-rate",
            str(fmt_vars["learning_rate"]),
            "--seed",
            str(fmt_vars["train_seed"]),
        ]

    launch_epoch = time.time()
    proc = subprocess.run(cmd_argv, cwd=str(repo_path), capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(
            f"Upstream training command {cmd_argv} failed for {policy_id!r} (rc={proc.returncode}):\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )

    weights_manifest = verify_upstream_checkpoint_dir(out_ckpt_dir, min_mtime_epoch=launch_epoch)
    return {
        "status": "upstream_worker_train_completed",
        "policy_id": policy_id,
        "command": cmd_argv,
        "weights_manifest": weights_manifest,
    }


class RemoteWorkerPolicyModule(nn.Module):
    """Bridges an `external_real` checkpoint to a live persistent `FoundationWorkerClient` TCP process.

    Verifies exact `expected_weights_sha256` handshake on startup and every episode reset, streams every
    30 Hz intervened observation tick (`observe_worker_tick`), and transmits full 72-step `EventMemory` tensors.
    """

    def __init__(
        self,
        client: FoundationWorkerClient,
        *,
        uses_raw_tactile: bool = False,
        expected_weights_sha256: str | None = None,
    ) -> None:
        super().__init__()
        self.client = client
        self.uses_raw_tactile = bool(uses_raw_tactile)
        self.expected_weights_sha256 = expected_weights_sha256
        self.client.reset(expected_weights_sha256=self.expected_weights_sha256, seed=0)

    def reset_worker(self, *, seed: int = 0) -> None:
        self.client.reset(expected_weights_sha256=self.expected_weights_sha256, seed=int(seed))

    def _pack_batch_for_worker(self, batch: Mapping[str, Any]) -> tuple[np.ndarray, dict[str, np.ndarray], np.ndarray | None, np.ndarray | None, np.ndarray | None, dict[str, np.ndarray]]:
        st_np = batch["state"][0].detach().cpu().numpy().astype(np.float32)
        imgs_np: dict[str, np.ndarray] = {}
        for cam_name, cam_t in (batch.get("images") or {}).items():
            imgs_np[str(cam_name)] = np.clip(
                np.rint(cam_t[0].permute(1, 2, 0).detach().cpu().numpy() * 255.0),
                0.0,
                255.0,
            ).astype(np.uint8)

        tac_key = "tactile_raw" if (self.uses_raw_tactile and "tactile_raw" in batch) else "tactile"
        tac_np = None
        if tac_key in batch:
            tac_np = np.clip(
                np.rint(batch[tac_key][0].permute(0, 2, 3, 1).detach().cpu().numpy() * 255.0),
                0.0,
                255.0,
            ).astype(np.uint8)

        pc_np = batch["pointcloud"][0].detach().cpu().numpy().astype(np.float32) if "pointcloud" in batch else None
        mel_np = None
        if "audio_mel" in batch:
            mel_np = batch["audio_mel"][0].detach().cpu().numpy().astype(np.float32).reshape(64, 16, 1)

        extra: dict[str, np.ndarray] = {}
        for hist_key in (
            "event_audio_seq",
            "event_tactile_seq",
            "event_valid_mask",
            "audio_mel_pibe57",
            "audio_mel_ast200",
            "tactile_hist4",
        ):
            if hist_key in batch:
                extra[hist_key] = batch[hist_key][0].detach().cpu().numpy().astype(np.float32)
        return st_np, imgs_np, tac_np, pc_np, mel_np, extra

    @torch.no_grad()
    def observe_worker_tick(self, batch: Mapping[str, Any]) -> None:
        st_np, imgs_np, tac_np, pc_np, mel_np, extra = self._pack_batch_for_worker(batch)
        self.client.observe_and_predict(
            state=st_np,
            images=imgs_np,
            tactile=tac_np,
            pointcloud=pc_np,
            audio_mel=mel_np,
            extra_tensors=extra,
            predict=False,
        )

    @torch.no_grad()
    def predict_chunk(self, batch: Mapping[str, Any], *, sample_seed: int = 0) -> torch.Tensor:
        dev = batch["state"].device
        st_np, imgs_np, tac_np, pc_np, mel_np, extra = self._pack_batch_for_worker(batch)
        pred = self.client.observe_and_predict(
            state=st_np,
            images=imgs_np,
            tactile=tac_np,
            pointcloud=pc_np,
            audio_mel=mel_np,
            extra_tensors=extra,
            predict=True,
            extra_meta={"sample_seed": int(sample_seed)},
        )
        if pred is None:
            raise RuntimeError("FoundationWorkerClient returned None for predict=True")
        return torch.as_tensor(pred, dtype=torch.float32, device=dev).unsqueeze(0)
