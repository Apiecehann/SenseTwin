"""Construct policies and adapt online observations to their inputs."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch
from torch import nn

from sensetwin.envs.sim2real_bench.collector_audio_mel import (
    MEL_BINS,
    MEL_SILENCE_LOG10,
)
from sensetwin.learning.policies.chunk_execution import ActionPrefixExecutor
from sensetwin.learning.twin26.contracts import (
    CANONICAL_CHUNK_SIZE,
    CANONICAL_CONTROL_HZ,
    CANONICAL_EXECUTE_STEPS,
    ActionContract,
    ActionLayout,
    ImageContract,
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
from sensetwin.learning.twin26.registry import (
    TWIN26_POLICIES as TWIN26_POLICIES,
    PolicyDescriptor as PolicyDescriptor,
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
        self.geometry_only = False
        self.codec = codec_for_robot_mode(robot_mode)
        self.image_contract = ImageContract()
        self.action_contract = ActionContract(
            action_dim=self.codec.action_dim,
            chunk_size=CANONICAL_CHUNK_SIZE,
            execute_steps=execute_steps,
            control_hz=CANONICAL_CONTROL_HZ,
        )
        self.device = torch.device(device)
        self.official_evidence: dict[str, Any] | None = None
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

    def reset(
        self, *, keep_event_bank: StreamingEventBank | None = None, seed: int | None = None,
        geometry_only: bool = False,
    ) -> None:
        if geometry_only and not self.descriptor.supports_geometry_only:
            raise ValueError("This method requires sensors outside the 3D series")
        self.geometry_only = geometry_only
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
        if "wrist_left" in imgs and "wrist_right" in imgs and "wrist" in imgs:
            del imgs["wrist"]
        if not imgs and "primary_rgb" in obs:
            arr = np.asarray(obs["primary_rgb"], dtype=np.uint8)
            self.image_contract.validate_array(arr, source="observe_tick.primary_rgb")
            imgs["scene"] = arr
        if not imgs:
            raise ValueError("observe_tick requires at least one >=224x224 camera frame")

        primary_u8 = imgs.get("scene", next(iter(imgs.values())))
        img_h, img_w = int(primary_u8.shape[0]), int(primary_u8.shape[1])

        pc = np.asarray(obs.get("pointcloud", np.zeros((512, 6), dtype=np.float32)), dtype=np.float32)
        if self.geometry_only:
            if "pointcloud" not in obs or pc.ndim != 2 or pc.shape[1] < 3 or not len(pc) or not np.isfinite(pc).all():
                raise ValueError("Missing or invalid 3D observation")
            self._latest_images = imgs
            self._state_ring.append(st)
            self._rgb_ring.append(primary_u8)
            self._pc_ring.append(pc)
            if notify_worker and hasattr(self.model, "observe_worker_tick"):
                self.model.observe_worker_tick(self._assemble_live_batch())
            return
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

        batch: dict[str, Any] = {
            "state": torch.from_numpy(st_cur).unsqueeze(0).to(dev),
            "state_hist2": torch.from_numpy(np.stack([st_prev, st_cur], axis=0)).unsqueeze(0).to(dev),
            "images": cam_tensors,
            "primary_rgb": primary_t,
            "rgb_hist3": rgb3_t,
            "pointcloud": torch.from_numpy(pc_cur).unsqueeze(0).to(dev),
            "pointcloud_hist2": torch.from_numpy(np.stack([pc_prev, pc_cur], axis=0)).unsqueeze(0).to(dev),
            "pointcloud_ego_hist2": torch.from_numpy(pc_ego2).unsqueeze(0).to(dev),
        }
        if self.geometry_only:
            return batch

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

        batch.update({
            "pibe_rgb_seq4": torch.stack(pibe_rgb_seq, dim=0).unsqueeze(0),
            "pibe_mel_seq4": torch.stack(pibe_mel_seq, dim=0).unsqueeze(0),
            "pibe_state_seq4": torch.stack(pibe_st_seq, dim=0).unsqueeze(0),
            "tactile": tac_cur,
            "tactile_raw": tac_raw,
            "tactile_hist4": tac4,
            "audio_mel": latest_intervened_mel.unsqueeze(1),
            "audio_mel_pibe57": mel57,
            "audio_mel_ast200": mel200,
            **ev_win,
        })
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
