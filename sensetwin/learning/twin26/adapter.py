"""Unified Twin26 Policy Registry (`TWIN26_POLICIES`) & 30 Hz Streaming / 7.5 Hz Chunking Adapter (`H=8, E=4`)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch
from torch import nn

from sensetwin.envs.sim2real_bench.collector_audio_mel import MEL_BINS, MEL_SILENCE_LOG10
from sensetwin.learning.policies.chunk_execution import ActionPrefixExecutor
from sensetwin.learning.twin26.contracts import (
    ActionContract,
    ActionLayout,
    CANONICAL_CHUNK_SIZE,
    CANONICAL_CONTROL_HZ,
    CANONICAL_EXECUTE_STEPS,
    ImageContract,
    MIN_RESOLUTION_PX,
    codec_for_robot_mode,
)
from sensetwin.learning.twin26.dataset_protocol import (
    HISTORY_STEPS_72,
    reconstruct_causal_2s_ast200,
    reconstruct_causal_mel_columns,
    transform_points_to_egocentric,
)
from sensetwin.learning.twin26.event_memory import (
    EventMemoryFMConfig,
    EventMemoryFMPolicy,
    StreamingEventBank,
    intervene_raw_sensor_window,
)
from sensetwin.learning.twin26.external_bridges import (
    EXTERNAL_FOUNDATION_SPECS,
    Joint8FoundationSurrogate,
)
from sensetwin.learning.twin26.specialist_policies import (
    Twin26ACTPolicy,
    Twin26DiffusionPolicy,
    Twin26DualRateWAMPolicy,
    Twin26FlowMatchingPolicy,
    Twin26iDP3Policy,
    Twin26Lift3DFMPolicy,
    Twin26ManiWAVPolicy,
    Twin26PlayItByEarPolicy,
    Twin26RDPPolicy,
    Twin26TempTac4FMPolicy,
)


@dataclass(frozen=True, slots=True)
class PolicyDescriptor:
    """Metadata & capability declaration for every policy in the Twin26 benchmark matrix."""

    policy_id: str
    display_name: str
    category: str          # "general_small" | "general_large" | "3d_small" | "3d_large" | "tactile_small" | ...
    scale: str             # "small" | "large"
    execution_tier: str    # "in_process" | "external_worker"
    modalities: tuple[str, ...]
    tracks: tuple[str, ...]
    gpu_pool: str          # "rtx4090_24gb" | "pro5000_48gb"
    event_mode: str | None = None
    soft_align: bool = False
    external_spec_id: str | None = None


def _build_registry() -> dict[str, PolicyDescriptor]:
    specs: list[PolicyDescriptor] = [
        # --- Generalist Small & Large ---
        PolicyDescriptor("act", "ACT (CVAE Transformer, >=224x224, H=8)", "general_small", "small", "in_process", ("rgb",), ("general", "geometric", "tactile", "acoustic", "omni"), "rtx4090_24gb"),
        PolicyDescriptor("dp_unet", "Diffusion Policy (1D U-Net DDIM, >=224x224, H=8)", "general_small", "small", "in_process", ("rgb",), ("general", "geometric", "tactile", "acoustic", "omni"), "rtx4090_24gb"),
        PolicyDescriptor("dp_vit", "Diffusion Policy (Horizon ViT DDIM, >=224x224, H=8)", "general_small", "small", "in_process", ("rgb",), ("general", "omni"), "rtx4090_24gb"),
        PolicyDescriptor("scratch_fm", "Scratch-FM (Conditional Flow-Matching ODE, >=224x224, H=8)", "general_small", "small", "in_process", ("rgb",), ("general", "geometric", "tactile", "acoustic", "omni"), "rtx4090_24gb"),
        PolicyDescriptor("vla_wam", "Dual-Rate Multisensory WAM (Flamingo Gated FM, H=8)", "general_small", "small", "in_process", ("rgb", "pointcloud", "tactile", "audio"), ("omni",), "rtx4090_24gb"),
        # --- 3D Geometric Small & Ported Large ---
        PolicyDescriptor("dp3", "DP3 (3D Diffusion Policy PointNet + U-Net, H=8)", "3d_small", "small", "in_process", ("pointcloud",), ("geometric", "omni"), "rtx4090_24gb"),
        PolicyDescriptor("idp3", "iDP3 (Improved 3D DP, MultiStagePointNet Ego To=2, H=16->[1:9])", "3d_small", "small", "in_process", ("pointcloud",), ("geometric", "omni"), "rtx4090_24gb"),
        PolicyDescriptor("point_fm", "Point-FM (3D PointNet + RGB Flow-Matching, H=8)", "3d_small", "small", "in_process", ("rgb", "pointcloud"), ("geometric", "omni"), "rtx4090_24gb"),
        PolicyDescriptor("lift3d_fm", "Lift3D-FM (Lift3dCLIP Point-Patch ViT-B/32 + FM Joint8)", "3d_large", "large", "in_process", ("rgb", "pointcloud"), ("geometric", "omni"), "rtx4090_24gb"),
        # --- Tactile Small ---
        PolicyDescriptor("vt_act", "VT-ACT (Visuo-Tactile ACT, >=224x224 Pads, H=8)", "tactile_small", "small", "in_process", ("rgb", "tactile"), ("tactile", "omni"), "rtx4090_24gb"),
        PolicyDescriptor("vt_dp", "VT-DP (Visuo-Tactile Diffusion Policy, >=224x224 Pads, H=8)", "tactile_small", "small", "in_process", ("rgb", "tactile"), ("tactile", "omni"), "rtx4090_24gb"),
        PolicyDescriptor("rdp_joint8", "RDP-Joint8 (Reactive Diffusion Policy, Asymmetric VAE + Latent DP, H=8/E=4)", "tactile_small", "small", "in_process", ("rgb", "tactile"), ("tactile", "omni"), "rtx4090_24gb"),
        PolicyDescriptor("temp_tac4_fm", "TempTac4-FM (4-Frame [-3,-2,-1,0] @ 30Hz Visuo-Tactile FM, H=8)", "tactile_small", "small", "in_process", ("rgb", "tactile"), ("tactile", "omni"), "rtx4090_24gb"),
        # --- Audio Small ---
        PolicyDescriptor("pibe_joint8", "PlayItByEar-Joint8 (9-ch 3-Frame ResNet + 57-col Conv1d + LSTM, H=8)", "audio_small", "small", "in_process", ("rgb", "audio"), ("acoustic", "omni"), "rtx4090_24gb"),
        PolicyDescriptor("maniwav_joint8", "ManiWAV-Joint8 (224 ViT + 2.0s AST + 1D U-Net + ConstantJawGuard, H=8)", "audio_small", "small", "in_process", ("rgb", "audio"), ("acoustic", "omni"), "rtx4090_24gb"),
        # --- Omni Small ---
        PolicyDescriptor("full_act", "Full-ACT (Vision + 3D + Tactile + Audio ACT, H=8)", "omni_small", "small", "in_process", ("rgb", "pointcloud", "tactile", "audio"), ("omni",), "rtx4090_24gb"),
        PolicyDescriptor("full_dp", "Full-DP (Vision + 3D + Tactile + Audio Diffusion Policy, H=8)", "omni_small", "small", "in_process", ("rgb", "pointcloud", "tactile", "audio"), ("omni",), "rtx4090_24gb"),
        PolicyDescriptor("full_fm", "Full-FM (Vision + 3D + Tactile + Audio Flow-Matching, H=8)", "omni_small", "small", "in_process", ("rgb", "pointcloud", "tactile", "audio"), ("omni",), "rtx4090_24gb"),
        # --- Proposed EventMemory + Decoupled SoftAlign (4 Event Modes x {False, True} = 8 variants + canonical alias) ---
        PolicyDescriptor("event_memory_fm", "Ours: EventMemory-FM + Decoupled SoftAlign (72-step EventQuery, H=8)", "ours_small", "small", "in_process", ("rgb", "pointcloud", "tactile", "audio"), ("omni", "tactile", "acoustic"), "rtx4090_24gb", event_mode="cross_attn_event_query", soft_align=True),
        PolicyDescriptor("ours_short_67ms", "Ours Ablation: EventMemory (short_67ms, no SoftAlign)", "ours_ablation", "small", "in_process", ("rgb", "pointcloud", "tactile", "audio"), ("omni",), "rtx4090_24gb", event_mode="short_67ms", soft_align=False),
        PolicyDescriptor("ours_short_67ms_sa", "Ours Ablation: EventMemory (short_67ms + Decoupled SoftAlign)", "ours_ablation", "small", "in_process", ("rgb", "pointcloud", "tactile", "audio"), ("omni",), "rtx4090_24gb", event_mode="short_67ms", soft_align=True),
        PolicyDescriptor("ours_full_pool", "Ours Ablation: EventMemory (full_pool 2.4s, no SoftAlign)", "ours_ablation", "small", "in_process", ("rgb", "pointcloud", "tactile", "audio"), ("omni",), "rtx4090_24gb", event_mode="full_pool", soft_align=False),
        PolicyDescriptor("ours_full_pool_sa", "Ours Ablation: EventMemory (full_pool 2.4s + Decoupled SoftAlign)", "ours_ablation", "small", "in_process", ("rgb", "pointcloud", "tactile", "audio"), ("omni",), "rtx4090_24gb", event_mode="full_pool", soft_align=True),
        PolicyDescriptor("ours_energy_peak", "Ours Ablation: EventMemory (energy_peak 2.4s, no SoftAlign)", "ours_ablation", "small", "in_process", ("rgb", "pointcloud", "tactile", "audio"), ("omni",), "rtx4090_24gb", event_mode="energy_peak", soft_align=False),
        PolicyDescriptor("ours_energy_peak_sa", "Ours Ablation: EventMemory (energy_peak 2.4s + Decoupled SoftAlign)", "ours_ablation", "small", "in_process", ("rgb", "pointcloud", "tactile", "audio"), ("omni",), "rtx4090_24gb", event_mode="energy_peak", soft_align=True),
        PolicyDescriptor("ours_event_query", "Ours Ablation: EventMemory (cross_attn_event_query, no SoftAlign)", "ours_ablation", "small", "in_process", ("rgb", "pointcloud", "tactile", "audio"), ("omni",), "rtx4090_24gb", event_mode="cross_attn_event_query", soft_align=False),
        PolicyDescriptor("ours_event_query_sa", "Ours Main (Scratch-FM): EventMemory (cross_attn_event_query + SoftAlign)", "ours_small", "small", "in_process", ("rgb", "pointcloud", "tactile", "audio"), ("omni", "tactile", "acoustic"), "rtx4090_24gb", event_mode="cross_attn_event_query", soft_align=True),
    ]
    # Append all 14 External Foundation VLA/WAM entries
    for ext_id, ext_spec in EXTERNAL_FOUNDATION_SPECS.items():
        mods: list[str] = ["rgb"]
        if "geometric" in ext_spec.track_affinity:
            mods.append("pointcloud")
        if "tactile" in ext_spec.track_affinity:
            mods.append("tactile")
        if "acoustic" in ext_spec.track_affinity:
            mods.append("audio")
        specs.append(
            PolicyDescriptor(
                policy_id=ext_id,
                display_name=ext_spec.display_name,
                category=ext_spec.family,
                scale="large",
                execution_tier="external_worker",
                modalities=tuple(dict.fromkeys(mods)),
                tracks=ext_spec.track_affinity,
                gpu_pool=ext_spec.gpu_pool,
                event_mode="cross_attn_event_query" if ext_spec.supports_event_memory else None,
                soft_align=ext_spec.supports_soft_align,
                external_spec_id=ext_id,
            )
        )
    return {s.policy_id: s for s in specs}


TWIN26_POLICIES: dict[str, PolicyDescriptor] = _build_registry()


def build_twin26_torch_model(
    policy_id: str,
    *,
    state_dim: int,
    action_dim: int,
    action_layout: ActionLayout,
    hidden_dim: int = 256,
    state_mean: np.ndarray | None = None,
    state_std: np.ndarray | None = None,
    allow_external_surrogate: bool = False,
    pretrained_lift3d_ckpt: str | Path | None = None,
) -> nn.Module:
    """Instantiates any registered Twin26 PyTorch policy (`chunk_size=8`, `>=224x224` validated)."""
    if policy_id not in TWIN26_POLICIES:
        raise KeyError(f"Unknown Twin26 policy {policy_id!r}; available ({len(TWIN26_POLICIES)}): {sorted(TWIN26_POLICIES)}")
    desc = TWIN26_POLICIES[policy_id]
    common = dict(
        state_dim=state_dim,
        action_dim=action_dim,
        action_layout=action_layout,
        hidden_dim=hidden_dim,
        state_mean=state_mean,
        state_std=state_std,
    )
    if policy_id in ("act", "vt_act", "full_act"):
        return Twin26ACTPolicy(modalities=desc.modalities, **common)
    if policy_id in ("dp_unet", "vt_dp", "full_dp", "dp3"):
        return Twin26DiffusionPolicy(modalities=desc.modalities, denoiser_type="unet", **common)
    if policy_id == "dp_vit":
        return Twin26DiffusionPolicy(modalities=desc.modalities, denoiser_type="vit", **common)
    if policy_id in ("scratch_fm", "point_fm", "full_fm"):
        return Twin26FlowMatchingPolicy(modalities=desc.modalities, **common)
    if policy_id == "vla_wam":
        return Twin26DualRateWAMPolicy(**common)
    if policy_id == "idp3":
        return Twin26iDP3Policy(**common)
    if policy_id == "lift3d_fm":
        m = Twin26Lift3DFMPolicy(**common)
        if pretrained_lift3d_ckpt is not None:
            m.lift3d.load_official_lift3d_checkpoint(pretrained_lift3d_ckpt)
        return m
    if policy_id == "rdp_joint8":
        return Twin26RDPPolicy(**common)
    if policy_id == "temp_tac4_fm":
        return Twin26TempTac4FMPolicy(**common)
    if policy_id == "pibe_joint8":
        return Twin26PlayItByEarPolicy(**common)
    if policy_id == "maniwav_joint8":
        return Twin26ManiWAVPolicy(**common)
    if desc.event_mode is not None and desc.execution_tier == "in_process":
        cfg = EventMemoryFMConfig(
            state_dim=state_dim,
            action_dim=action_dim,
            chunk_size=CANONICAL_CHUNK_SIZE,
            hidden_dim=hidden_dim,
            event_mode=desc.event_mode,
            soft_align=desc.soft_align,
            num_tactile_pads=4 if action_dim == 14 else 2,
        )
        return EventMemoryFMPolicy(cfg, action_layout, state_mean=state_mean, state_std=state_std)
    if desc.external_spec_id is not None:
        if not allow_external_surrogate:
            raise RuntimeError(
                f"Policy {policy_id!r} is an isolated external foundation model; launch via FoundationWorkerClient"
            )
        return Joint8FoundationSurrogate(
            spec=EXTERNAL_FOUNDATION_SPECS[desc.external_spec_id],
            state_dim=state_dim,
            action_dim=action_dim,
            action_layout=action_layout,
            state_mean=state_mean,
            state_std=state_std,
        )
    raise ValueError(f"Unhandled Twin26 policy_id {policy_id!r}")


class UnifiedTwin26PolicyAdapter:
    """Closed-loop Twin26 execution adapter enforcing 30 Hz observation streaming & 7.5 Hz (`8/4`) action chunking."""

    def __init__(
        self,
        policy_id: str,
        model: nn.Module,
        *,
        robot_mode: str,
        device: str | torch.device = "cpu",
        execute_steps: int = CANONICAL_EXECUTE_STEPS,
        intervention: str = "clean",
        seed: int = 0,
    ) -> None:
        self.descriptor = TWIN26_POLICIES[policy_id]
        self.codec = codec_for_robot_mode(robot_mode)
        self.image_contract = ImageContract()
        self.action_contract = ActionContract(
            action_dim=self.codec.action_dim,
            chunk_size=CANONICAL_CHUNK_SIZE,
            execute_steps=execute_steps,
            control_hz=CANONICAL_CONTROL_HZ,
        )
        self.device = torch.device(device)
        self.model = model.to(self.device)
        self.model.eval()
        self.executor = ActionPrefixExecutor(execute_steps=execute_steps)
        self.event_bank = StreamingEventBank(
            history_steps=HISTORY_STEPS_72,
            num_tactile_pads=len(self.codec.tactile_pads),
            intervention=intervention,
            seed=seed,
        )
        self.intervention = intervention
        self._state_ring: list[np.ndarray] = []
        self._rgb_ring: list[np.ndarray] = []
        self._pc_ring: list[np.ndarray] = []
        self._tac_ring: list[np.ndarray] = []
        self._tac_raw_ring: list[np.ndarray] = []
        self._mel_ring: list[np.ndarray] = []
        self._donor_mel_ring: list[np.ndarray] | None = None
        self._donor_tac_ring: list[np.ndarray] | None = None
        self._donor_tac_raw_ring: list[np.ndarray] | None = None
        self._latest_images: dict[str, np.ndarray] = {}
        self._base_seed: int = int(seed)
        self.replan_count: int = 0

    @property
    def policy_id(self) -> str:
        return self.descriptor.policy_id

    def reset(self, *, keep_event_bank: StreamingEventBank | None = None, seed: int | None = None) -> None:
        self.executor.clear()
        self._state_ring.clear()
        self._rgb_ring.clear()
        self._pc_ring.clear()
        self._tac_ring.clear()
        self._tac_raw_ring.clear()
        self._mel_ring.clear()
        self._donor_mel_ring = None
        self._donor_tac_ring = None
        self._donor_tac_raw_ring = None
        self._latest_images.clear()
        self.replan_count = 0
        if seed is not None:
            self._base_seed = int(seed)
        if keep_event_bank is not None:
            self.event_bank = keep_event_bank
        else:
            self.event_bank.reset(seed=self._base_seed)
        if hasattr(self.model, "reset_worker"):
            self.model.reset_worker(seed=self._base_seed)

    def attach_raw_swap_donors(
        self,
        donor_mel_seq: list[np.ndarray] | None,
        donor_tac_frames: list[np.ndarray] | None = None,
        donor_tac_descs: list[np.ndarray] | None = None,
        *,
        donor_tac_raw_frames: list[np.ndarray] | None = None,
    ) -> None:
        self._donor_mel_ring = [np.asarray(m, dtype=np.float32).reshape(MEL_BINS, 16, 1).copy() for m in (donor_mel_seq or [])] or None
        self._donor_tac_ring = [np.asarray(tf, dtype=np.uint8).copy() for tf in (donor_tac_frames or [])] or None
        self._donor_tac_raw_ring = [np.asarray(tr, dtype=np.uint8).copy() for tr in (donor_tac_raw_frames or [])] or None
        if donor_mel_seq is not None:
            self.event_bank.attach_swap_donor([m.reshape(MEL_BINS, 16) for m in donor_mel_seq], donor_tac_descs)

    def observe_tick(
        self,
        obs: Mapping[str, Any],
        *,
        update_event_bank: bool = True,
        notify_worker: bool = True,
    ) -> None:
        """Called at **every 30 Hz control step** so transient clicks/slips inside the 4-step chunk are never missed."""
        raw_state = np.asarray(obs["state"], dtype=np.float32).reshape(-1)
        st = np.asarray(self.codec.sim_state_to_policy_state(raw_state), dtype=np.float32)

        imgs: dict[str, np.ndarray] = {}
        for k, v in (obs.get("images") or {}).items():
            arr = np.asarray(v, dtype=np.uint8)
            self.image_contract.validate_array(arr, source=f"observe_tick.images.{k}")
            imgs[k] = arr
        if not imgs and "primary_rgb" in obs:
            arr = np.asarray(obs["primary_rgb"], dtype=np.uint8)
            self.image_contract.validate_array(arr, source="observe_tick.primary_rgb")
            imgs["scene"] = arr
        if not imgs:
            raise ValueError("observe_tick requires at least one >=224x224 camera frame")

        primary_u8 = imgs.get("scene", next(iter(imgs.values())))
        img_h, img_w = int(primary_u8.shape[0]), int(primary_u8.shape[1])

        pc = np.asarray(obs.get("pointcloud", np.zeros((512, 6), dtype=np.float32)), dtype=np.float32)
        n_pads = len(self.codec.tactile_pads)
        tac_u8 = obs.get("tactile")
        if tac_u8 is None:
            tac_arr = np.full((n_pads, img_h, img_w, 3), 128, dtype=np.uint8)
        else:
            tac_arr = np.asarray(tac_u8, dtype=np.uint8)
            self.image_contract.validate_hw(tac_arr.shape[1], tac_arr.shape[2], source="observe_tick.tactile")

        tac_raw_u8 = obs.get("tactile_raw")
        tac_raw_arr = tac_arr if tac_raw_u8 is None else np.asarray(tac_raw_u8, dtype=np.uint8)
        self.image_contract.validate_hw(tac_raw_arr.shape[1], tac_raw_arr.shape[2], source="observe_tick.tactile_raw")

        mel = obs.get("audio_mel")
        if mel is None:
            mel_arr = np.full((MEL_BINS, 16, 1), MEL_SILENCE_LOG10, dtype=np.float32)
        else:
            m = np.asarray(mel, dtype=np.float32)
            mel_arr = m[..., None] if m.ndim == 2 else m.reshape(MEL_BINS, 16, 1)

        self._latest_images = imgs
        self._state_ring.append(st)
        self._rgb_ring.append(primary_u8)
        self._pc_ring.append(pc)
        self._tac_ring.append(tac_arr)
        self._tac_raw_ring.append(tac_raw_arr)
        self._mel_ring.append(mel_arr)
        if update_event_bank:
            self.event_bank.push_tick(mel_arr[:, :, 0], tac_arr)
        if notify_worker and hasattr(self.model, "observe_worker_tick"):
            self.model.observe_worker_tick(self._assemble_live_batch())

    def _assemble_live_batch(self) -> dict[str, torch.Tensor]:
        if not self._state_ring:
            raise RuntimeError("observe_tick() must be called before predict_chunk()")
        dev = self.device
        t = len(self._state_ring) - 1
        t1 = max(0, t - 1)
        t2 = max(0, t - 2)

        st_cur = self._state_ring[t]
        st_prev = self._state_ring[t1]

        cam_tensors = {
            k: (torch.from_numpy(v).permute(2, 0, 1).unsqueeze(0).to(dev, torch.float32) / 255.0)
            for k, v in self._latest_images.items()
        }
        primary_t = cam_tensors.get("scene", next(iter(cam_tensors.values())))
        rgb3 = np.concatenate([self._rgb_ring[t2], self._rgb_ring[t1], self._rgb_ring[t]], axis=-1)
        rgb3_t = torch.from_numpy(rgb3).permute(2, 0, 1).unsqueeze(0).to(dev, torch.float32) / 255.0

        pc_cur = self._pc_ring[t]
        pc_prev = self._pc_ring[t1]
        pc_ego2 = np.stack(
            [
                transform_points_to_egocentric(pc_prev, st_prev),
                transform_points_to_egocentric(pc_cur, st_cur),
            ],
            axis=0,
        )

        # Intervene on raw 72-step audio & tactile frame streams ONCE, deriving ALL model inputs from the intervened series!
        ev_win = self.event_bank.export_window(device=dev)
        rng = np.random.default_rng((self._base_seed * 131 + len(self._mel_ring)) & 0xFFFFFFFF)
        intv_mel_list, intv_tac_list = intervene_raw_sensor_window(
            self._mel_ring,
            self._tac_ring,
            intervention=self.event_bank.intervention,
            window_limit=HISTORY_STEPS_72,
            tactile_neutral_fn=lambda ref: np.full_like(ref, 128),
            rng=rng,
            donor_audio=self._donor_mel_ring,
            donor_tactile=self._donor_tac_ring,
        )
        _, intv_tac_raw_list = intervene_raw_sensor_window(
            self._mel_ring,
            self._tac_raw_ring,
            intervention=self.event_bank.intervention,
            window_limit=HISTORY_STEPS_72,
            tactile_neutral_fn=lambda ref: np.full_like(ref, 128),
            rng=np.random.default_rng((self._base_seed * 131 + len(self._mel_ring)) & 0xFFFFFFFF),
            donor_audio=self._donor_mel_ring,
            donor_tactile=(
                self._donor_tac_raw_ring if self._donor_tac_raw_ring is not None else self._donor_tac_ring
            ),
        )

        tw_len = len(intv_tac_list)
        tac_idx4 = [max(0, tw_len - 4), max(0, tw_len - 3), max(0, tw_len - 2), tw_len - 1]
        tac_cur = torch.from_numpy(intv_tac_list[-1]).permute(0, 3, 1, 2).unsqueeze(0).to(dev, torch.float32) / 255.0
        tac_raw = torch.from_numpy(intv_tac_raw_list[-1]).permute(0, 3, 1, 2).unsqueeze(0).to(dev, torch.float32) / 255.0
        tac4 = (
            torch.from_numpy(np.stack([intv_tac_list[i] for i in tac_idx4], axis=0))
            .permute(0, 1, 4, 2, 3)
            .unsqueeze(0)
            .to(dev, torch.float32)
            / 255.0
        )

        mel_stack = np.stack(intv_mel_list, axis=0)  # (<=72, 64, 16, 1)
        mw_last = mel_stack.shape[0] - 1
        latest_intervened_mel = torch.from_numpy(mel_stack[mw_last, :, :, 0]).unsqueeze(0).to(dev)
        mel57 = torch.from_numpy(reconstruct_causal_mel_columns(mel_stack, mw_last, 57)).unsqueeze(0).to(dev)
        mel200 = torch.from_numpy(reconstruct_causal_2s_ast200(mel_stack, mw_last)).unsqueeze(0).to(dev)

        pibe_offsets = [45, 30, 15, 0]
        pibe_rgb_seq, pibe_mel_seq, pibe_st_seq = [], [], []
        for off in pibe_offsets:
            ps_ring = max(0, t - off)
            ps1, ps2 = max(0, ps_ring - 1), max(0, ps_ring - 2)
            r9 = np.concatenate([self._rgb_ring[ps2], self._rgb_ring[ps1], self._rgb_ring[ps_ring]], axis=-1)
            pibe_rgb_seq.append(torch.from_numpy(r9).permute(2, 0, 1).to(dev, torch.float32) / 255.0)
            ps_mel = max(0, mw_last - off)
            pibe_mel_seq.append(torch.from_numpy(reconstruct_causal_mel_columns(mel_stack, ps_mel, 57)).to(dev))
            pibe_st_seq.append(torch.from_numpy(self._state_ring[ps_ring]).to(dev))

        batch: dict[str, torch.Tensor] = {
            "state": torch.from_numpy(st_cur).unsqueeze(0).to(dev),
            "state_hist2": torch.from_numpy(np.stack([st_prev, st_cur], axis=0)).unsqueeze(0).to(dev),
            "images": cam_tensors,
            "primary_rgb": primary_t,
            "rgb_hist3": rgb3_t,
            "pibe_rgb_seq4": torch.stack(pibe_rgb_seq, dim=0).unsqueeze(0),
            "pibe_mel_seq4": torch.stack(pibe_mel_seq, dim=0).unsqueeze(0),
            "pibe_state_seq4": torch.stack(pibe_st_seq, dim=0).unsqueeze(0),
            "pointcloud": torch.from_numpy(pc_cur).unsqueeze(0).to(dev),
            "pointcloud_hist2": torch.from_numpy(np.stack([pc_prev, pc_cur], axis=0)).unsqueeze(0).to(dev),
            "pointcloud_ego_hist2": torch.from_numpy(pc_ego2).unsqueeze(0).to(dev),
            "tactile": tac_cur,
            "tactile_raw": tac_raw,
            "tactile_hist4": tac4,
            "audio_mel": latest_intervened_mel.unsqueeze(1),
            "audio_mel_pibe57": mel57,
            "audio_mel_ast200": mel200,
            **ev_win,
        }
        return batch

    @torch.no_grad()
    def predict_chunk(self, *, sample_seed: int = 0) -> torch.Tensor:
        """Predicts an ``(1, 8, D)`` policy-space joint action chunk and validates it against `ActionContract`."""
        batch = self._assemble_live_batch()
        chunk = self.model.predict_chunk(batch, sample_seed=sample_seed)
        self.action_contract.validate_chunk(chunk, batch_size=1)
        return chunk

    def act_step(self, *, sample_seed: int = 0, return_sim_target: bool = False) -> np.ndarray:
        """Executes 4-step prefix replay (`ActionPrefixExecutor`), replanning 8 steps only when stale (7.5 Hz)."""
        stale = self.executor.stale_rows(1, self.device)
        if bool(stale.any()):
            chunk = self.predict_chunk(sample_seed=sample_seed + self.replan_count)
            self.executor.install(chunk, rows=stale)
            self.replan_count += 1
        policy_act = self.executor.action(1)[0].detach().cpu().numpy()
        if return_sim_target:
            return np.asarray(self.codec.policy_action_to_sim_target(policy_act), dtype=np.float32)
        return policy_act.astype(np.float32)

    def close(self) -> None:
        """Releases any per-session client socket without shutting down shared foundation worker servers."""
        client = getattr(self.model, "client", None)
        if client is not None and hasattr(client, "close"):
            client.close()
