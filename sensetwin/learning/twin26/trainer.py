"""Unified Twin26 Training Engine: decoupled `split_seed`, exact `max_steps`, RDP 2-stage schedule & strict backend gating."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import random
import subprocess
import time
from typing import Any, Mapping

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from sensetwin.learning.twin26.adapter import (
    TWIN26_POLICIES,
    UnifiedTwin26PolicyAdapter,
    build_twin26_torch_model,
)
from sensetwin.learning.twin26.contracts import (
    ActionLayout,
    CANONICAL_CHUNK_SIZE,
    CANONICAL_CONTROL_HZ,
    CANONICAL_EXECUTE_STEPS,
    MIN_RESOLUTION_PX,
)
from sensetwin.learning.twin26.dataset_protocol import Twin26WindowDataset, verify_twin26_dataset
from sensetwin.learning.twin26.external_bridges import (
    EXTERNAL_FOUNDATION_SPECS,
    ExternalFoundationBridge,
    FoundationWorkerClient,
    RemoteWorkerPolicyModule,
    verify_upstream_checkpoint_dir,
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


@dataclass(frozen=True, slots=True)
class Twin26TrainConfig:
    """Self-contained Twin26 training configuration enforcing `>=224x224` and `(8, 4, 30)` contracts."""

    policy_id: str
    dataset_path: str
    out_dir: str
    train_seed: int = 0
    split_seed: int = 2026
    val_fraction: float = 0.2
    max_steps: int = 20000
    batch_size: int = 32
    learning_rate: float = 1e-4
    weight_decay: float = 1e-4
    hidden_dim: int = 256
    val_every_steps: int = 1000
    device: str = "cuda:0" if torch.cuda.is_available() else "cpu"
    num_workers: int = 0
    require_track_modalities: bool = True
    external_mode: str = "real"  # "real" | "prepare_only" | "smoke_surrogate"
    pretrained_lift3d_ckpt: str | None = None


def save_twin26_checkpoint(
    path: str | Path,
    *,
    policy_id: str,
    model: nn.Module,
    dataset_manifest: dict[str, Any],
    train_config: Twin26TrainConfig,
    step: int,
    val_loss: float,
    strip_soft_align_heads: bool = False,
    execution_backend: str = "in_process",
    pretrained_weights_loaded: bool = False,
) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    if strip_soft_align_heads and hasattr(model, "export_inference_state_dict"):
        state_dict = model.export_inference_state_dict()
    elif strip_soft_align_heads and hasattr(model, "core") and hasattr(model.core, "export_inference_state_dict"):
        state_dict = {f"core.{k}": v for k, v in model.core.export_inference_state_dict().items()}
    else:
        state_dict = {
            k: v
            for k, v in model.state_dict().items()
            if not (strip_soft_align_heads and "soft_align_heads." in k)
        }

    pub_eligible = execution_backend in ("in_process", "external_real")
    if policy_id == "lift3d_fm" and not pretrained_weights_loaded:
        pub_eligible = False

    payload = {
        "schema_version": "twin26.checkpoint.v2",
        "policy_id": policy_id,
        "step": int(step),
        "val_loss": float(val_loss),
        "stripped_aux_heads": bool(strip_soft_align_heads),
        "execution_backend": execution_backend,
        "training_stage": getattr(model, "training_stage", None),
        "pretrained_weights_loaded": bool(pretrained_weights_loaded),
        "publication_eligible": bool(pub_eligible),
        "hidden_dim": int(train_config.hidden_dim),
        "contracts": {
            "min_resolution_px": MIN_RESOLUTION_PX,
            "chunk_size": CANONICAL_CHUNK_SIZE,
            "execute_steps": CANONICAL_EXECUTE_STEPS,
            "control_hz": CANONICAL_CONTROL_HZ,
        },
        "dataset_manifest": dataset_manifest,
        "train_config": asdict(train_config),
        "model_state_dict": {k: v.detach().cpu() for k, v in state_dict.items()},
    }
    torch.save(payload, target)
    return target


def load_twin26_checkpoint(
    path: str | Path,
    *,
    device: str | torch.device = "cpu",
    intervention: str = "clean",
    seed: int = 0,
    for_inference: bool = True,
    allow_external_surrogate: bool = False,
) -> tuple[UnifiedTwin26PolicyAdapter, dict[str, Any]]:
    payload = torch.load(Path(path), map_location="cpu", weights_only=False)
    policy_id = str(payload["policy_id"])
    backend = str(payload.get("execution_backend", "in_process"))
    if backend == "surrogate" and not allow_external_surrogate:
        raise RuntimeError(
            f"Checkpoint {path} was trained with smoke surrogate backend (`publication_eligible=False`). "
            "Pass allow_external_surrogate=True ONLY for offline smoke debugging."
        )

    ds_man = payload["dataset_manifest"]
    if backend == "external_real":
        import os

        ext_job = payload.get("external_job") or {}
        ckpt_dir = ext_job.get("output_checkpoint_dir")
        if not ckpt_dir:
            raise RuntimeError(f"External real checkpoint {path} is missing external_job.output_checkpoint_dir")
        disk_manifest = verify_upstream_checkpoint_dir(ckpt_dir)
        expected_sha = str((payload.get("upstream_weights_manifest") or {}).get("bundle_sha256", "")).strip()
        if not expected_sha or disk_manifest["bundle_sha256"] != expected_sha:
            raise RuntimeError(
                f"External real checkpoint {path} bundle_sha256 mismatch against disk {ckpt_dir}: "
                f"recorded={expected_sha!r}, disk={disk_manifest['bundle_sha256']!r}"
            )
        ep_var = f"SENSETWIN_WORKER_ENDPOINT_{policy_id.upper()}"
        ep_val = os.environ.get(ep_var, "").strip()
        if not ep_val or ":" not in ep_val:
            raise RuntimeError(
                f"External real checkpoint {path} ({policy_id}) verified upstream weights under {ckpt_dir}, "
                f"but requires live FoundationWorker TCP server endpoint in {ep_var}='host:port' for evaluation."
            )
        host_str, port_str = ep_val.rsplit(":", 1)
        client = FoundationWorkerClient(host_str, int(port_str), action_dim=int(ds_man["action_dim"]))
        ext_spec = EXTERNAL_FOUNDATION_SPECS[policy_id]
        try:
            model: nn.Module = RemoteWorkerPolicyModule(
                client,
                uses_raw_tactile=ext_spec.uses_raw_tactile,
                expected_weights_sha256=expected_sha,
            )
        except Exception:
            client.close()
            raise
        adapter = UnifiedTwin26PolicyAdapter(
            policy_id,
            model,
            robot_mode=str(ds_man["robot_mode"]),
            device=device,
            execute_steps=CANONICAL_EXECUTE_STEPS,
            intervention=intervention,
            seed=seed,
        )
        return adapter, payload

    layout = ActionLayout.from_dict(ds_man["action_layout"])
    hidden_dim = int(payload.get("hidden_dim", 256))

    model = build_twin26_torch_model(
        policy_id,
        state_dim=int(ds_man["state_dim"]),
        action_dim=int(ds_man["action_dim"]),
        action_layout=layout,
        hidden_dim=hidden_dim,
        allow_external_surrogate=(backend == "surrogate" and allow_external_surrogate),
    )

    was_stripped_on_save = bool(payload.get("stripped_aux_heads", False))
    if was_stripped_on_save:
        if hasattr(model, "strip_soft_align_heads"):
            model.strip_soft_align_heads()
        elif hasattr(model, "core") and hasattr(model.core, "strip_soft_align_heads"):
            model.core.strip_soft_align_heads()
        model.load_state_dict(payload["model_state_dict"], strict=True)
    else:
        # Load full state_dict FIRST (so best.pt / last.pt load strictly), THEN strip aux heads for zero-overhead inference!
        model.load_state_dict(payload["model_state_dict"], strict=True)
        if for_inference:
            if hasattr(model, "strip_soft_align_heads"):
                model.strip_soft_align_heads()
            elif hasattr(model, "core") and hasattr(model.core, "strip_soft_align_heads"):
                model.core.strip_soft_align_heads()

    if payload.get("training_stage") and hasattr(model, "set_training_stage"):
        model.set_training_stage(str(payload["training_stage"]))

    adapter = UnifiedTwin26PolicyAdapter(
        policy_id,
        model,
        robot_mode=str(ds_man["robot_mode"]),
        device=device,
        execute_steps=CANONICAL_EXECUTE_STEPS,
        intervention=intervention,
        seed=seed,
    )
    return adapter, payload


def _evaluate_val_loss(model: nn.Module, val_loader: DataLoader, device: torch.device, max_batches: int = 8) -> float:
    was_training = model.training
    model.eval()
    losses: list[float] = []
    try:
        with torch.no_grad():
            for idx, raw_b in enumerate(val_loader):
                if idx >= max_batches:
                    break
                b = _move_batch_to_device(raw_b, device)
                out = model.compute_loss(b)
                losses.append(float(out["loss"].item()))
    finally:
        model.train(was_training)
    return float(np.mean(losses)) if losses else 0.0


def train_twin26_policy(cfg: Twin26TrainConfig) -> dict[str, Any]:
    """Trains a Twin26 policy for exact `max_steps` with strict real/surrogate separation & best-weight deployment export."""
    if cfg.policy_id not in TWIN26_POLICIES:
        raise KeyError(f"Unknown Twin26 policy {cfg.policy_id!r}")
    if cfg.max_steps < 1:
        raise ValueError(f"max_steps must be >= 1, got {cfg.max_steps}")
    if cfg.external_mode not in ("real", "prepare_only", "smoke_surrogate"):
        raise ValueError(f"external_mode must be 'real', 'prepare_only', or 'smoke_surrogate'; got {cfg.external_mode!r}")

    desc = TWIN26_POLICIES[cfg.policy_id]
    out_dir = Path(cfg.out_dir)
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
        )
        if cfg.external_mode == "prepare_only":
            summary = {
                "status": "external_job_prepared",
                "policy_id": cfg.policy_id,
                "execution_backend": "external_prepared",
                "publication_eligible": False,
                "train_seed": cfg.train_seed,
                "split_seed": cfg.split_seed,
                "external_job": external_job_info,
                "elapsed_s": round(time.monotonic() - started, 3),
            }
            (out_dir / "train_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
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
                val_fraction=cfg.val_fraction,
                require_track_modalities=cfg.require_track_modalities,
            ).to_dict()
            execution_backend = "external_real"
            deploy_ckpt = out_dir / "deploy_zero_overhead.pt"
            ext_payload = {
                "schema_version": "twin26.checkpoint.v2",
                "policy_id": cfg.policy_id,
                "step": int(cfg.max_steps),
                "val_loss": 0.0,
                "stripped_aux_heads": True,
                "execution_backend": execution_backend,
                "training_stage": None,
                "pretrained_weights_loaded": True,
                "publication_eligible": True,
                "hidden_dim": int(cfg.hidden_dim),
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
                "publication_eligible": True,
                "train_seed": cfg.train_seed,
                "split_seed": cfg.split_seed,
                "checkpoints": {"deploy_zero_overhead": str(deploy_ckpt.resolve())},
                "upstream_weights_manifest": weights_manifest,
                "external_job": external_job_info,
                "elapsed_s": round(time.monotonic() - started, 3),
            }
            (out_dir / "train_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
            return summary

        execution_backend = "surrogate"

    tactile_mode = "raw" if (desc.external_spec_id in ("n0_vtla", "n0_vtla_softalign")) else "diff"
    train_ds = Twin26WindowDataset(
        cfg.dataset_path,
        split="train",
        split_seed=cfg.split_seed,
        val_fraction=cfg.val_fraction,
        require_track_modalities=cfg.require_track_modalities,
        tactile_mode=tactile_mode,
    )
    val_ds = Twin26WindowDataset(
        cfg.dataset_path,
        split="val",
        split_seed=cfg.split_seed,
        val_fraction=cfg.val_fraction,
        require_track_modalities=cfg.require_track_modalities,
        tactile_mode=tactile_mode,
    )

    seed_all_generators(cfg.train_seed)
    device = torch.device(cfg.device)
    pretrained_loaded = bool(cfg.pretrained_lift3d_ckpt)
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

    if hasattr(model, "set_training_stage"):
        model.set_training_stage("stage1_ae")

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
    val_loader = DataLoader(
        val_ds,
        batch_size=min(cfg.batch_size, max(1, len(val_ds))),
        shuffle=False,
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
    best_val = float("inf")
    best_step = 0
    best_state_snapshot: dict[str, torch.Tensor] | None = None
    step = 0
    history: list[dict[str, float]] = []

    model.train()
    while step < cfg.max_steps:
        for raw_batch in train_loader:
            if step >= cfg.max_steps:
                break
            if hasattr(model, "set_training_stage") and step == rdp_switch_step:
                model.set_training_stage("stage2_ldm")
                # Reset best_val when entering Stage 2 LDM so best.pt reflects trained latent denoiser
                best_val = float("inf")

            batch = _move_batch_to_device(raw_batch, device)
            optimizer.zero_grad(set_to_none=True)
            loss_dict = model.compute_loss(batch)
            loss = loss_dict["loss"]
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite training loss at step {step + 1} for {cfg.policy_id}: {loss.item()}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()
            step += 1

            should_val = (step == cfg.max_steps) or (cfg.val_every_steps > 0 and step % cfg.val_every_steps == 0)
            if should_val:
                v_loss = _evaluate_val_loss(model, val_loader, device)
                history.append(
                    {
                        "step": float(step),
                        "train_loss": float(loss.detach().item()),
                        "val_loss": float(v_loss),
                        "lr": float(scheduler.get_last_lr()[0]),
                    }
                )
                if v_loss <= best_val:
                    best_val = v_loss
                    best_step = step
                    best_state_snapshot = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                    save_twin26_checkpoint(
                        out_dir / "best.pt",
                        policy_id=cfg.policy_id,
                        model=model,
                        dataset_manifest=ds_manifest_dict,
                        train_config=cfg,
                        step=step,
                        val_loss=v_loss,
                        strip_soft_align_heads=False,
                        execution_backend=execution_backend,
                        pretrained_weights_loaded=pretrained_loaded,
                    )

    final_val = history[-1]["val_loss"] if history else _evaluate_val_loss(model, val_loader, device)
    last_ckpt = save_twin26_checkpoint(
        out_dir / "last.pt",
        policy_id=cfg.policy_id,
        model=model,
        dataset_manifest=ds_manifest_dict,
        train_config=cfg,
        step=step,
        val_loss=final_val,
        strip_soft_align_heads=False,
        execution_backend=execution_backend,
        pretrained_weights_loaded=pretrained_loaded,
    )

    # Restore best_state_snapshot before writing deploy_zero_overhead.pt so weights, best_step & best_val_loss match 100%!
    if best_state_snapshot is not None:
        model.load_state_dict(best_state_snapshot, strict=True)
        deploy_step, deploy_val = best_step, best_val
    else:
        deploy_step, deploy_val = step, final_val

    deploy_ckpt = save_twin26_checkpoint(
        out_dir / "deploy_zero_overhead.pt",
        policy_id=cfg.policy_id,
        model=model,
        dataset_manifest=ds_manifest_dict,
        train_config=cfg,
        step=deploy_step,
        val_loss=deploy_val,
        strip_soft_align_heads=True,
        execution_backend=execution_backend,
        pretrained_weights_loaded=pretrained_loaded,
    )

    total_params = sum(p.numel() for p in model.parameters())
    deploy_payload = torch.load(deploy_ckpt, map_location="cpu", weights_only=False)
    deploy_params = sum(t.numel() for t in deploy_payload["model_state_dict"].values())

    summary = {
        "status": "completed",
        "policy_id": cfg.policy_id,
        "display_name": desc.display_name,
        "execution_tier": desc.execution_tier,
        "execution_backend": execution_backend,
        "pretrained_weights_loaded": pretrained_loaded,
        "publication_eligible": bool(deploy_payload["publication_eligible"]),
        "task_id": train_ds.manifest.task_id,
        "dataset_sha256": train_ds.manifest.dataset_sha256,
        "split_seed": cfg.split_seed,
        "train_seed": cfg.train_seed,
        "train_episodes": list(train_ds.manifest.train_episodes),
        "val_episodes": list(train_ds.manifest.val_episodes),
        "exact_steps_completed": step,
        "best_step": best_step,
        "best_val_loss": round(best_val, 6),
        "final_val_loss": round(final_val, 6),
        "train_params": int(total_params),
        "deploy_inference_params": int(deploy_params),
        "stripped_aux_params": int(total_params - deploy_params),
        "checkpoints": {
            "best": str((out_dir / "best.pt").resolve()),
            "last": str(last_ckpt.resolve()),
            "deploy_zero_overhead": str(deploy_ckpt.resolve()),
        },
        "external_job": external_job_info,
        "history": history,
        "elapsed_s": round(time.monotonic() - started, 3),
    }
    (out_dir / "train_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary
