"""Save and load Twin26 training and inference checkpoints."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Any, Mapping

import torch
from torch import nn

from sensetwin.learning.twin26.adapter import (
    UnifiedTwin26PolicyAdapter,
    build_twin26_torch_model,
)
from sensetwin.learning.twin26.contracts import (
    CANONICAL_CHUNK_SIZE,
    CANONICAL_CONTROL_HZ,
    CANONICAL_EXECUTE_STEPS,
    MIN_RESOLUTION_PX,
    ActionLayout,
)
from sensetwin.learning.twin26.external_bridges import (
    EXTERNAL_FOUNDATION_SPECS,
    FoundationWorkerClient,
    RemoteWorkerPolicyModule,
    verify_upstream_checkpoint_dir,
)
from sensetwin.learning.twin26.official import verified_evidence
from sensetwin.learning.twin26.pretrained_encoders import (
    collect_pretrained_encoder_manifest,
)
from sensetwin.learning.twin26.training_config import Twin26TrainConfig


def save_twin26_checkpoint(
    path: str | Path,
    *,
    policy_id: str,
    model: nn.Module,
    dataset_manifest: dict[str, Any],
    train_config: Twin26TrainConfig,
    step: int,
    strip_soft_align_heads: bool = False,
    execution_backend: str = "in_process",
    pretrained_weights_loaded: bool = False,
    pretrained_encoders: Mapping[str, str] | None = None,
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

    enc_manifest = (
        dict(pretrained_encoders)
        if pretrained_encoders is not None
        else collect_pretrained_encoder_manifest(model)
    )

    payload = {
        "schema_version": "twin26.checkpoint.v2",
        "policy_id": policy_id,
        "step": int(step),
        "stripped_aux_heads": bool(strip_soft_align_heads),
        "execution_backend": execution_backend,
        "training_stage": getattr(model, "training_stage", None),
        "pretrained_weights_loaded": bool(pretrained_weights_loaded),
        "pretrained_encoders": enc_manifest,
        "experiment_mode": "debug",
        "publication_eligible": False,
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
    require_official: bool = False,
) -> tuple[UnifiedTwin26PolicyAdapter, dict[str, Any]]:
    payload = torch.load(Path(path), map_location="cpu", weights_only=False)
    policy_id = str(payload["policy_id"])
    backend = str(payload.get("execution_backend", "in_process"))
    evidence = payload.get("official_evidence")
    official = (
        backend == "external_real" and payload.get("experiment_mode") == "official"
        and payload.get("publication_eligible") is True
        and (payload.get("train_config") or {}).get("experiment_mode") == "official"
        and verified_evidence(policy_id, evidence)
        and evidence["train_seed"] == payload["train_config"]["train_seed"]
        and evidence["task_id"] == payload["dataset_manifest"]["task_id"]
        and evidence["dataset_sha256"] == payload["dataset_manifest"]["dataset_sha256"]
        and evidence["action_dim"] == payload["dataset_manifest"]["action_dim"]
        and evidence["bundle_sha256"] == payload["upstream_weights_manifest"]["bundle_sha256"]
    )
    if require_official and not official:
        raise RuntimeError("Unverified or legacy checkpoint. Use --experiment-mode debug for inspection only.")
    payload["publication_eligible"] = official
    payload["experiment_mode"] = "official" if official else "debug"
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
        if official and evidence["checkpoint_numel"] != disk_manifest["total_params"]:
            raise RuntimeError("Official checkpoint tensor count mismatch")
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
                expected_lock=evidence["lock_sha256"] if official else None,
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
        adapter.official_evidence = evidence if official else None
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
        # Load full state_dict FIRST (so full checkpoints load strictly), THEN strip aux heads for zero-overhead inference!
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
