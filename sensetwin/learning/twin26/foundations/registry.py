"""External model specifications and local source checks."""

from __future__ import annotations

import os
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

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
