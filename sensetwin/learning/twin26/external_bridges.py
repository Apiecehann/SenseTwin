"""Prepare upstream datasets, training jobs and model adapters."""

from __future__ import annotations

import json
import os
import shlex
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import h5py
import numpy as np
import torch
from PIL import Image
from torch import nn

from sensetwin.learning.twin26.contracts import (
    CANONICAL_CHUNK_SIZE,
    CANONICAL_CONTROL_HZ,
    CANONICAL_EXECUTE_STEPS,
    MIN_RESOLUTION_PX,
    ActionLayout,
    ImageContract,
    StrictFASTDecoder,
    codec_for_robot_mode,
)
from sensetwin.learning.twin26.dataset_protocol import (
    verify_twin26_dataset,
)
from sensetwin.learning.twin26.foundations.registry import (
    EXTERNAL_FOUNDATION_SPECS as EXTERNAL_FOUNDATION_SPECS,
    READINESS_STAGES as READINESS_STAGES,
    ExternalFoundationSpec as ExternalFoundationSpec,
    audit_external_foundation as audit_external_foundation,
    resolve_third_party_root as resolve_third_party_root,
)
from sensetwin.learning.twin26.foundations.weights import (
    WEIGHT_ARTIFACT_SUFFIXES as WEIGHT_ARTIFACT_SUFFIXES,
    _validate_loadable_weight_file as _validate_loadable_weight_file,
    verify_upstream_checkpoint_dir as verify_upstream_checkpoint_dir,
)
from sensetwin.learning.twin26.foundations.worker import (
    FoundationWorkerClient as FoundationWorkerClient,
    RemoteWorkerPolicyModule as RemoteWorkerPolicyModule,
    serve_foundation_worker_once_or_loop as serve_foundation_worker_once_or_loop,
)
from sensetwin.learning.twin26.official import MODES, lock_digest, policy_lock, require_official, verified_evidence
from sensetwin.paths import REPO_ROOT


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
        if manifest.track == "geometric":
            from .registry import TWIN26_POLICIES

            if not TWIN26_POLICIES[self.spec.policy_id].supports_geometry_only:
                raise ValueError("This method requires sensors outside the 3D series")
            if not manifest.has_pointcloud or manifest.has_tactile or manifest.has_audio:
                raise ValueError("Export a geometry-only D-series dataset")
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
            "splits": manifest.to_dict()["splits"],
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
        experiment_mode: str = "official",
    ) -> dict[str, Any]:
        """Generates a self-contained reproducible JSON training job config & CLI invocation for this foundation model."""
        rdir = Path(run_dir)
        rdir.mkdir(parents=True, exist_ok=True)
        export_meta = self.export_dataset_bundle(h5_path, rdir / "exported_data", split_seed=split_seed)
        py_bin = os.environ.get(self.spec.env_var_python) or shutil.which("python") or "python"

        job_cfg = {
            "schema_version": "twin26.external_train_job.v1",
            "experiment_mode": experiment_mode,
            "lock_sha256": lock_digest(self.spec.policy_id),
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
        from sensetwin.learning.twin26.event_memory import (
            EventMemoryFMConfig,
            EventMemoryFMPolicy,
        )
        from sensetwin.learning.twin26.specialist_policies import (
            Twin26FlowMatchingPolicy,
        )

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
    mode = job_doc.get("experiment_mode")
    if mode not in MODES:
        raise RuntimeError("Missing or invalid experiment_mode. Rebuild this job explicitly.")
    official = mode == "official"
    if official:
        audit = require_official(policy_id, expected_lock=job_doc["lock_sha256"])
        if Path(audit["repo_path"]) != Path(job_doc["repo_path"]).resolve() or job_doc.get("upstream_train_cmd"):
            raise RuntimeError("Official experiments reject alternate repositories and training commands")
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

    if official:
        lock = policy_lock(policy_id)
        recipe = lock["recipe"]
        export = json.loads(Path(job_doc["export_manifest"]).read_text(encoding="utf-8"))
        if str(export["action_dim"]) not in recipe["checkpoint_numel"]:
            raise RuntimeError(f"Unapproved action dimension for {policy_id}")
        fmt_vars["official_weights"] = audit["official_weights"]
        # Never substitute arbitrary commands or use entrypoint discovery for a formal run.
        cmd_argv = [sys.executable, str(repo_path / recipe["entrypoint"])]
        cmd_argv.extend(arg.format(**fmt_vars) for arg in recipe["args"])
    elif template:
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
    evidence = None
    if official:
        evidence = {
            "policy_id": policy_id,
            "commit": lock["source"]["commit"],
            "lock_sha256": audit["lock_sha256"],
            "release": lock["release"],
            "model_class": recipe["model_class"],
            "inference_params": recipe["inference_params"][str(export["action_dim"])],
            "checkpoint_numel": weights_manifest["total_params"],
            "bundle_sha256": weights_manifest["bundle_sha256"],
            "action_dim": export["action_dim"],
            "task_id": export["task_id"],
            "train_seed": job_doc["train_seed"],
            "dataset_sha256": export["dataset_sha256"],
        }
        if not verified_evidence(policy_id, evidence):
            raise RuntimeError("Unexpected upstream checkpoint size or official model provenance")
    return {
        "experiment_mode": mode,
        "official_evidence": evidence,
        "status": "upstream_worker_train_completed",
        "policy_id": policy_id,
        "command": cmd_argv,
        "weights_manifest": weights_manifest,
    }
