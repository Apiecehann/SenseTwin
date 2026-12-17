"""Train Twin26 policies for a fixed step budget and export the final EMA weights."""

from __future__ import annotations

import json
import math
import random
import subprocess
import time
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path
from typing import Any, Iterator, Mapping

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from sensetwin.learning.twin26.adapter import (
    TWIN26_POLICIES,
    build_twin26_torch_model,
)
from sensetwin.learning.twin26.checkpoints import (
    load_twin26_checkpoint as load_twin26_checkpoint,
    save_twin26_checkpoint as save_twin26_checkpoint,
)
from sensetwin.learning.twin26.contracts import (
    CANONICAL_CHUNK_SIZE,
    CANONICAL_CONTROL_HZ,
    CANONICAL_EXECUTE_STEPS,
    MIN_RESOLUTION_PX,
)
from sensetwin.learning.twin26.dataset_protocol import (
    Twin26WindowDataset,
    verify_twin26_dataset,
)
from sensetwin.learning.twin26.external_bridges import (
    ExternalFoundationBridge,
    verify_upstream_checkpoint_dir,
)
from sensetwin.learning.twin26.official import require_official, verified_evidence
from sensetwin.learning.twin26.pretrained_encoders import (
    collect_pretrained_encoder_manifest,
)
from sensetwin.learning.twin26.training_config import (
    Twin26TrainConfig as Twin26TrainConfig,
)


def seed_all_generators(seed: int) -> None:
    s = int(seed) & 0x7FFFFFFF
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)


def collate_twin26_batch(items: list[dict[str, Any]]) -> dict[str, Any]:
    first = items[0]
    out: dict[str, Any] = {}
    for k, v in first.items():
        if isinstance(v, torch.Tensor):
            out[k] = torch.stack([it[k] for it in items], dim=0)
        elif isinstance(v, Mapping):
            out[k] = {
                sub_k: torch.stack([it[k][sub_k] for it in items], dim=0)
                for sub_k in v.keys()
            }
        else:
            out[k] = [it[k] for it in items]
    return out


def _move_batch_to_device(batch: Mapping[str, Any], device: torch.device) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in batch.items():
        if isinstance(v, torch.Tensor):
            out[k] = v.to(device, non_blocking=True)
        elif isinstance(v, Mapping):
            out[k] = {sk: sv.to(device, non_blocking=True) for sk, sv in v.items()}
        else:
            out[k] = v
    return out


class _ModelEMA:
    """Exponential Moving Average over trainable floating-point parameters with EDM warmup."""

    def __init__(self, model: nn.Module, decay: float = 0.995) -> None:
        self.decay = float(decay)
        self.num_updates: int = 0
        self.shadow: dict[str, torch.Tensor] = {
            k: v.detach().clone()
            for k, v in model.state_dict().items()
            if torch.is_floating_point(v)
        }

    def update(self, model: nn.Module) -> None:
        if self.decay <= 0.0:
            self.shadow = {
                k: v.detach().clone()
                for k, v in model.state_dict().items()
                if torch.is_floating_point(v)
            }
            return
        self.num_updates += 1
        eff_decay = min(self.decay, (1.0 + float(self.num_updates)) / (10.0 + float(self.num_updates)))
        one_minus = 1.0 - eff_decay
        with torch.no_grad():
            for k, v in model.state_dict().items():
                if not torch.is_floating_point(v):
                    continue
                if k in self.shadow and self.shadow[k].shape == v.shape:
                    self.shadow[k].mul_(eff_decay).add_(v.detach(), alpha=one_minus)
                else:
                    self.shadow[k] = v.detach().clone()

    @contextmanager
    def average_parameters(self, model: nn.Module) -> Iterator[None]:
        if self.decay <= 0.0 or not self.shadow:
            yield
            return
        backup: dict[str, torch.Tensor] = {}
        with torch.no_grad():
            for name, param in model.named_parameters():
                if name in self.shadow:
                    backup[name] = param.detach().clone()
                    param.copy_(self.shadow[name])
            for name, buf in model.named_buffers():
                if name in self.shadow and torch.is_floating_point(buf):
                    backup[name] = buf.detach().clone()
                    buf.copy_(self.shadow[name])
        try:
            yield
        finally:
            with torch.no_grad():
                for name, param in model.named_parameters():
                    if name in backup:
                        param.copy_(backup[name])
                for name, buf in model.named_buffers():
                    if name in backup:
                        buf.copy_(backup[name])


def train_twin26_policy(cfg: Twin26TrainConfig) -> dict[str, Any]:
    """Trains a Twin26 policy for exact `max_steps` with strict real/surrogate separation & final EMA deployment export."""
    if cfg.policy_id not in TWIN26_POLICIES:
        raise KeyError(f"Unknown Twin26 policy {cfg.policy_id!r}")
    if cfg.max_steps < 1:
        raise ValueError(f"max_steps must be >= 1, got {cfg.max_steps}")
    if cfg.external_mode not in ("real", "prepare_only", "smoke_surrogate"):
        raise ValueError(f"external_mode must be 'real', 'prepare_only', or 'smoke_surrogate'; got {cfg.external_mode!r}")

    desc = TWIN26_POLICIES[cfg.policy_id]
    official = cfg.experiment_mode == "official"
    if official:
        require_official(cfg.policy_id, expected_lock=cfg.expected_lock)
        from .data_manifest import require_current_dataset

        require_current_dataset(Path(cfg.dataset_path))
    out_dir = Path(cfg.out_dir)
    summary_path = out_dir / "train_summary.json"
    if summary_path.exists():
        previous_mode = json.loads(summary_path.read_text(encoding="utf-8")).get("experiment_mode")
        if previous_mode != cfg.experiment_mode:
            raise RuntimeError("Use a separate output directory for legacy, official and debug experiments")
    out_dir.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()

    external_job_info: dict[str, Any] | None = None
    execution_backend = "in_process"

    if desc.external_spec_id is not None:
        bridge = ExternalFoundationBridge(desc.external_spec_id)
        external_job_info = bridge.build_train_job_spec(
            h5_path=cfg.dataset_path,
            run_dir=out_dir / "external_foundation_job",
            train_seed=cfg.train_seed,
            split_seed=cfg.split_seed,
            max_steps=cfg.max_steps,
            batch_size=cfg.batch_size,
            learning_rate=cfg.learning_rate,
            experiment_mode=cfg.experiment_mode,
        )
        if cfg.external_mode == "prepare_only":
            summary = {
                "status": "external_job_prepared",
                "policy_id": cfg.policy_id,
                "execution_backend": "external_prepared",
                "experiment_mode": cfg.experiment_mode,
                "publication_eligible": False,
                "train_seed": cfg.train_seed,
                "split_seed": cfg.split_seed,
                "external_job": external_job_info,
                "elapsed_s": round(time.monotonic() - started, 3),
            }
            summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
            return summary

        if cfg.external_mode == "real":
            import os

            env_py = os.environ.get(bridge.spec.env_var_python, "")
            if not env_py or not Path(env_py).is_file():
                raise RuntimeError(
                    f"External foundation model {cfg.policy_id!r} requires dedicated Python environment "
                    f"variable {bridge.spec.env_var_python} pointing to a valid interpreter with {bridge.spec.hf_model_id} "
                    "dependencies installed (refusing silent surrogate fallback in 'real' mode)."
                )
            launch_epoch = time.time()
            proc = subprocess.run(external_job_info["launch_command"], capture_output=True, text=True, check=False)
            if proc.returncode != 0:
                raise RuntimeError(
                    f"External worker training failed for {cfg.policy_id} (rc={proc.returncode}):\n"
                    f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
                )
            # Strict artifact verification: refuse completion unless fresh, loadable upstream weight tensors exist!
            weights_manifest = verify_upstream_checkpoint_dir(
                external_job_info["output_checkpoint_dir"],
                min_mtime_epoch=launch_epoch,
            )
            ds_manifest_dict = verify_twin26_dataset(
                cfg.dataset_path,
                split_seed=cfg.split_seed,
                require_track_modalities=cfg.require_track_modalities,
            ).to_dict()
            evidence = None
            if official:
                evidence = json.loads(proc.stdout).get("official_evidence")
                if (not verified_evidence(cfg.policy_id, evidence)
                        or evidence["bundle_sha256"] != weights_manifest["bundle_sha256"]
                        or evidence["checkpoint_numel"] != weights_manifest["total_params"]
                        or evidence["task_id"] != ds_manifest_dict["task_id"]
                        or evidence["train_seed"] != cfg.train_seed
                        or evidence["dataset_sha256"] != ds_manifest_dict["dataset_sha256"]
                        or evidence["action_dim"] != ds_manifest_dict["action_dim"]):
                    raise RuntimeError("Upstream receipt does not match the official lock, dataset or checkpoint")
            execution_backend = "external_real"
            deploy_ckpt = out_dir / "deploy_zero_overhead.pt"
            ext_payload = {
                "schema_version": "twin26.checkpoint.v2",
                "policy_id": cfg.policy_id,
                "step": int(cfg.max_steps),
                "stripped_aux_heads": True,
                "execution_backend": execution_backend,
                "training_stage": None,
                "experiment_mode": cfg.experiment_mode,
                "official_evidence": evidence,
                "pretrained_weights_loaded": official,
                "publication_eligible": official,
                "contracts": {
                    "min_resolution_px": MIN_RESOLUTION_PX,
                    "chunk_size": CANONICAL_CHUNK_SIZE,
                    "execute_steps": CANONICAL_EXECUTE_STEPS,
                    "control_hz": CANONICAL_CONTROL_HZ,
                },
                "dataset_manifest": ds_manifest_dict,
                "train_config": asdict(cfg),
                "external_job": external_job_info,
                "upstream_weights_manifest": weights_manifest,
                "model_state_dict": {},
            }
            torch.save(ext_payload, deploy_ckpt)
            summary = {
                "status": "completed_external_real",
                "policy_id": cfg.policy_id,
                "execution_backend": execution_backend,
                "experiment_mode": cfg.experiment_mode,
                "official_evidence": evidence,
                "pretrained_weights_loaded": official,
                "publication_eligible": official,
                "train_seed": cfg.train_seed,
                "split_seed": cfg.split_seed,
                "checkpoints": {"deploy_zero_overhead": str(deploy_ckpt.resolve())},
                "upstream_weights_manifest": weights_manifest,
                "external_job": external_job_info,
                "elapsed_s": round(time.monotonic() - started, 3),
            }
            summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
            return summary

        execution_backend = "surrogate"

    tactile_mode = "raw" if (desc.external_spec_id in ("n0_vtla", "n0_vtla_softalign")) else "diff"
    train_ds = Twin26WindowDataset(
        cfg.dataset_path,
        split="train",
        split_seed=cfg.split_seed,
        require_track_modalities=cfg.require_track_modalities,
        tactile_mode=tactile_mode,
    )

    if train_ds.manifest.track == "geometric":
        if not desc.supports_geometry_only or not train_ds.geometry_only:
            raise ValueError("D-series training requires geometry-only data and a compatible method")
        if execution_backend == "surrogate" and {"audio", "tactile"}.intersection(desc.modalities):
            raise ValueError("This debug surrogate requires audio or touch. Use the geometric upstream path.")

    seed_all_generators(cfg.train_seed)
    device = torch.device(cfg.device)
    model = build_twin26_torch_model(
        cfg.policy_id,
        state_dim=train_ds.codec.state_dim,
        action_dim=train_ds.codec.action_dim,
        action_layout=train_ds.action_layout,
        hidden_dim=cfg.hidden_dim,
        state_mean=train_ds.state_mean,
        state_std=train_ds.state_std,
        allow_external_surrogate=(execution_backend == "surrogate"),
        pretrained_lift3d_ckpt=cfg.pretrained_lift3d_ckpt,
    ).to(device)

    pretrained_encoders = collect_pretrained_encoder_manifest(model)
    if cfg.policy_id == "lift3d_fm":
        pretrained_loaded = bool(getattr(getattr(model, "lift3d", None), "official_lift3d_loaded", False))
    else:
        pretrained_loaded = bool(pretrained_encoders) or bool(cfg.pretrained_lift3d_ckpt)

    if hasattr(model, "set_training_stage"):
        model.set_training_stage("stage1_ae")

    ema = _ModelEMA(model, decay=cfg.ema_decay)

    gen = torch.Generator()
    gen.manual_seed(int(cfg.train_seed) & 0x7FFFFFFF)
    train_loader = DataLoader(
        train_ds,
        batch_size=min(cfg.batch_size, max(1, len(train_ds))),
        shuffle=True,
        generator=gen,
        num_workers=cfg.num_workers,
        collate_fn=collate_twin26_batch,
        drop_last=False,
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
    warmup = max(1, min(100, cfg.max_steps // 10))
    rdp_switch_step = max(1, cfg.max_steps // 2)

    def lr_lambda(step_idx: int) -> float:
        if step_idx < warmup:
            return float(step_idx + 1) / float(warmup)
        if cfg.max_steps <= warmup:
            return 1.0
        prog = float(step_idx - warmup) / float(max(1, cfg.max_steps - warmup))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    ds_manifest_dict = train_ds.manifest.to_dict()
    step = 0
    history: list[dict[str, float]] = []

    model.train()
    while step < cfg.max_steps:
        for raw_batch in train_loader:
            if step >= cfg.max_steps:
                break
            if hasattr(model, "set_training_stage") and step == rdp_switch_step:
                # Commit smoothed Stage-1 AE weights into model before freezing AE and starting Stage-2 LDM
                with ema.average_parameters(model):
                    stage1_ema_sd = {k: v.detach().clone() for k, v in model.state_dict().items()}
                model.load_state_dict(stage1_ema_sd, strict=True)
                model.set_training_stage("stage2_ldm")
                ema = _ModelEMA(model, decay=cfg.ema_decay)

            batch = _move_batch_to_device(raw_batch, device)
            optimizer.zero_grad(set_to_none=True)
            loss_dict = model.compute_loss(batch)
            loss = loss_dict["loss"]
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite training loss at step {step + 1} for {cfg.policy_id}: {loss.item()}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            ema.update(model)
            scheduler.step()
            step += 1

            if step == cfg.max_steps or (cfg.log_every_steps > 0 and step % cfg.log_every_steps == 0):
                history.append({
                    "step": step,
                    "train_loss": float(loss.detach().item()),
                    "lr": float(scheduler.get_last_lr()[0]),
                })

    last_ckpt = save_twin26_checkpoint(
        out_dir / "last.pt",
        policy_id=cfg.policy_id,
        model=model,
        dataset_manifest=ds_manifest_dict,
        train_config=cfg,
        step=step,
        strip_soft_align_heads=False,
        execution_backend=execution_backend,
        pretrained_weights_loaded=pretrained_loaded,
        pretrained_encoders=pretrained_encoders,
    )

    # Deploy the last EMA weights at the fixed step budget. Test outcomes never select a checkpoint.
    with ema.average_parameters(model):
        deploy_ckpt = save_twin26_checkpoint(
            out_dir / "deploy_zero_overhead.pt",
            policy_id=cfg.policy_id,
            model=model,
            dataset_manifest=ds_manifest_dict,
            train_config=cfg,
            step=step,
            strip_soft_align_heads=True,
            execution_backend=execution_backend,
            pretrained_weights_loaded=pretrained_loaded,
            pretrained_encoders=pretrained_encoders,
        )

    total_params = sum(p.numel() for p in model.parameters())
    deploy_payload = torch.load(deploy_ckpt, map_location="cpu", weights_only=False)
    deploy_params = sum(p.numel() for name, p in model.named_parameters() if name in deploy_payload["model_state_dict"])

    summary = {
        "status": "completed",
        "experiment_mode": cfg.experiment_mode,
        "policy_id": cfg.policy_id,
        "display_name": desc.display_name,
        "execution_tier": desc.execution_tier,
        "execution_backend": execution_backend,
        "pretrained_weights_loaded": pretrained_loaded,
        "pretrained_encoders": pretrained_encoders,
        "publication_eligible": bool(deploy_payload["publication_eligible"]),
        "task_id": train_ds.manifest.task_id,
        "dataset_sha256": train_ds.manifest.dataset_sha256,
        "split_seed": cfg.split_seed,
        "train_seed": cfg.train_seed,
        "train_episodes": list(train_ds.manifest.train_episodes),
        "val_episodes": list(train_ds.manifest.val_episodes),
        "exact_steps_completed": step,
        "checkpoint_selection": "final_ema",
        "train_params": int(total_params),
        "deploy_inference_params": int(deploy_params),
        "stripped_aux_params": int(total_params - deploy_params),
        "checkpoints": {
            "last": str(last_ckpt.resolve()),
            "deploy_zero_overhead": str(deploy_ckpt.resolve()),
        },
        "external_job": external_job_info,
        "history": history,
        "elapsed_s": round(time.monotonic() - started, 3),
    }
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary
