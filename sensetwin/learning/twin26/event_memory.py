"""Event retrieval and the flow-matching policy that consumes it."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from sensetwin.envs.sim2real_bench.collector_audio_mel import (
    MEL_BINS,
    MEL_SILENCE_LOG10,
)
from sensetwin.learning.twin26.alignment import (
    DecoupledSoftAlignHeads as DecoupledSoftAlignHeads,
)
from sensetwin.learning.twin26.contracts import (
    CANONICAL_CHUNK_SIZE,
    MIN_RESOLUTION_PX,
    ActionLayout,
)
from sensetwin.learning.twin26.policies.common import (
    _CAM_SLOT_MAP,
    _canonical_camera_list,
)
from sensetwin.learning.twin26.pretrained_encoders import (
    PretrainedPointCloud3DEncoder,
    PretrainedSpatial2DEncoder,
    PretrainedSpectrogram2DEncoder,
)
from sensetwin.learning.twin26.sensor_history import (
    CAUSAL_INTERVENTIONS as CAUSAL_INTERVENTIONS,
    StreamingEventBank as StreamingEventBank,
    apply_batch_intervention as apply_batch_intervention,
    intervene_raw_sensor_window as intervene_raw_sensor_window,
    summarize_tactile_pads_to_descriptor as summarize_tactile_pads_to_descriptor,
)

EVENT_MODES: tuple[str, ...] = (
    "short_67ms",
    "full_pool",
    "energy_peak",
    "cross_attn_event_query",
)


class EventMemoryAggregator(nn.Module):
    """Pluggable causal 72-step audio/tactile EventMemory module supporting all 4 aggregation modes."""

    def __init__(
        self,
        *,
        hidden_dim: int = 256,
        tactile_desc_dim: int = 16,
        event_mode: str = "cross_attn_event_query",
        nheads: int = 4,
        num_queries: int = 4,
    ) -> None:
        super().__init__()
        if event_mode not in EVENT_MODES:
            raise ValueError(f"event_mode must be one of {EVENT_MODES}; got {event_mode!r}")
        self.hidden_dim = int(hidden_dim)
        self.tactile_desc_dim = int(tactile_desc_dim)
        self.event_mode = event_mode
        self.num_queries = int(num_queries)

        half = self.hidden_dim // 2
        self.audio_tick_net = PretrainedSpectrogram2DEncoder(
            half,
            label="EventMemory.audio_tick",
            num_keypoints=16,
            input_already_normalized=True,
            compact_tick_mode=True,
        )
        self.tactile_tick_net = nn.Sequential(
            nn.Linear(self.tactile_desc_dim, half),
            nn.LayerNorm(half),
            nn.SiLU(),
            nn.Linear(half, half),
            nn.LayerNorm(half),
        )
        self.age_proj = nn.Sequential(
            nn.Linear(2, self.hidden_dim),
            nn.SiLU(),
            nn.Linear(self.hidden_dim, self.hidden_dim),
        )
        self.fuse_tick = nn.Sequential(
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.LayerNorm(self.hidden_dim),
        )

        if self.event_mode == "cross_attn_event_query":
            self.learned_queries = nn.Parameter(torch.randn(1, self.num_queries, self.hidden_dim) * 0.02)
            self.query_cond = nn.Linear(self.hidden_dim, self.hidden_dim)
            self.cross_attn = nn.MultiheadAttention(self.hidden_dim, nheads, batch_first=True)
            self.gate = nn.Parameter(torch.tensor(0.1))
            self.out_norm = nn.LayerNorm(self.hidden_dim)
        else:
            self.pool_proj = nn.Sequential(
                nn.Linear(self.hidden_dim * 2, self.hidden_dim),
                nn.LayerNorm(self.hidden_dim),
                nn.SiLU(),
            )

    def forward(
        self,
        *,
        event_audio_seq: torch.Tensor,
        event_tactile_seq: torch.Tensor,
        event_valid_mask: torch.Tensor,
        event_rel_age: torch.Tensor,
        visual_proprio_query: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        B, H = int(event_audio_seq.shape[0]), int(event_audio_seq.shape[1])
        if int(event_tactile_seq.shape[-1]) != self.tactile_desc_dim:
            raise ValueError(
                f"EventMemoryAggregator expected tactile_desc_dim={self.tactile_desc_dim} "
                f"(refusing silent pad mismatch), got {int(event_tactile_seq.shape[-1])}"
            )

        aud_in = event_audio_seq
        if self.event_mode == "short_67ms" and H >= 2:
            # Strict 66.7 ms (16 Mel columns = 2 x 8 cols) acoustic horizon: zero out older half of tick -2!
            aud_in = event_audio_seq.clone()
            aud_in[:, :-1, :, :8] = MEL_SILENCE_LOG10

        aud_norm = (aud_in.reshape(B * H, 1, MEL_BINS, 16) + 4.0) / 4.0
        aud_tok = self.audio_tick_net(aud_norm).reshape(B, H, -1)
        tac_tok = self.tactile_tick_net(event_tactile_seq)

        aud_energy = ((aud_in - MEL_SILENCE_LOG10).clamp_min(0.0)).mean(dim=(-2, -1))
        tac_energy = event_tactile_seq.abs().mean(dim=-1) * 8.0
        joint_energy = (aud_energy + tac_energy) * event_valid_mask.to(aud_energy.dtype)

        age_feat = torch.stack([event_rel_age, joint_energy], dim=-1)
        ticks = self.fuse_tick(torch.cat([aud_tok, tac_tok], dim=-1) + self.age_proj(age_feat))
        valid_f = event_valid_mask.unsqueeze(-1).to(ticks.dtype)
        ticks = ticks * valid_f

        if self.event_mode == "short_67ms":
            # Acoustic comes solely from tick -1 (exact 16 Mel cols = 66.7 ms); tactile averages last 2 ticks (66.7 ms)
            short_tac_only = torch.cat([aud_tok[:, -1], 0.5 * (tac_tok[:, -2] + tac_tok[:, -1])], dim=-1)
            pooled = self.pool_proj(torch.cat([short_tac_only, ticks[:, -1]], dim=-1)).unsqueeze(1)
        elif self.event_mode == "full_pool":
            denom = valid_f.sum(dim=1).clamp_min(1.0)
            mean_p = ticks.sum(dim=1) / denom
            max_p = ticks.masked_fill(~event_valid_mask.unsqueeze(-1), -1e4).amax(dim=1)
            max_p = torch.where(event_valid_mask.any(dim=1, keepdim=True), max_p, torch.zeros_like(max_p))
            pooled = self.pool_proj(torch.cat([mean_p, max_p], dim=-1)).unsqueeze(1)
        elif self.event_mode == "energy_peak":
            masked_e = joint_energy.masked_fill(~event_valid_mask, -1e9)
            peak_idx = masked_e.argmax(dim=1)
            rows = torch.arange(B, device=ticks.device)
            prev_idx = (peak_idx - 1).clamp_min(0)
            peak_win = 0.5 * (ticks[rows, peak_idx] + ticks[rows, prev_idx])
            pooled = self.pool_proj(torch.cat([peak_win, ticks[:, -1]], dim=-1)).unsqueeze(1)
        else:
            q = self.learned_queries.expand(B, -1, -1)
            if visual_proprio_query is not None:
                q = q + self.query_cond(visual_proprio_query).unsqueeze(1)
            safe_invalid = ~event_valid_mask.clone()
            all_invalid = safe_invalid.all(dim=1)
            if bool(all_invalid.any()):
                safe_invalid[all_invalid, -1] = False
            attn_out, attn_weights = self.cross_attn(
                q,
                ticks,
                ticks,
                key_padding_mask=safe_invalid,
                need_weights=True,
            )
            pooled = self.out_norm(q + torch.tanh(self.gate) * attn_out)
            return pooled, {
                "aud_last": aud_tok[:, -1],
                "tac_last": tac_tok[:, -1],
                "event_summary": pooled.mean(dim=1),
                "attn_weights": attn_weights,
            }

        return pooled, {
            "aud_last": aud_tok[:, -1],
            "tac_last": tac_tok[:, -1],
            "event_summary": pooled.squeeze(1),
        }


@dataclass(frozen=True, slots=True)
class EventMemoryFMConfig:
    """Configuration for `EventMemory + Decoupled SoftAlign` Flow-Matching policy (`chunk_size=8`)."""

    state_dim: int
    action_dim: int
    chunk_size: int = CANONICAL_CHUNK_SIZE
    hidden_dim: int = 256
    nheads: int = 4
    ode_steps: int = 10
    event_mode: str = "cross_attn_event_query"
    soft_align: bool = True
    num_tactile_pads: int = 2
    state_dropout_p: float = 0.15
    min_resolution_px: int = MIN_RESOLUTION_PX


class EventMemoryFMPolicy(nn.Module):
    """Proposed Twin26 Omni-Modal Policy: Pretrained >=224x224 Multi-View Vision & Bilateral Tactile + 3D + 72-step EventMemory + Pre-Fusion Stage-Gated SoftAlign FM."""

    def __init__(
        self,
        config: EventMemoryFMConfig,
        action_layout: ActionLayout,
        *,
        state_mean: np.ndarray | None = None,
        state_std: np.ndarray | None = None,
    ) -> None:
        super().__init__()
        if config.chunk_size != CANONICAL_CHUNK_SIZE:
            raise ValueError(f"EventMemoryFMPolicy requires chunk_size={CANONICAL_CHUNK_SIZE}, got {config.chunk_size}")
        self.config = config
        self.action_layout = action_layout
        d = int(config.hidden_dim)
        P = int(config.num_tactile_pads)

        s_mean = torch.zeros(config.state_dim) if state_mean is None else torch.as_tensor(state_mean, dtype=torch.float32)
        s_std = torch.ones(config.state_dim) if state_std is None else torch.as_tensor(state_std, dtype=torch.float32)
        self.register_buffer("state_mean", s_mean)
        self.register_buffer("state_std", s_std.clamp_min(1e-2))

        # Proprioception includes [q_t, dq_t] velocity from state_hist2
        self.state_mlp = nn.Sequential(
            nn.Linear(config.state_dim * 2, d),
            nn.LayerNorm(d),
            nn.SiLU(),
        )
        # Pretrained multi-camera RGB stem + distinct view slot embeddings (scene, wrist, wrist_left, wrist_right, extra)
        self.rgb_stem = PretrainedSpatial2DEncoder(3, d, label="EventMemoryFM.rgb", modality="rgb")
        self.cam_view_embed = nn.Embedding(5, d)
        self.rgb_view_attn = nn.Linear(d, 1)

        # Pretrained optical tactile stem + distinct per-pad embeddings (no left/right symmetric mean collapse!)
        self.tactile_stem = PretrainedSpatial2DEncoder(3, d, label="EventMemoryFM.tactile", modality="tactile")
        self.pad_id_embed = nn.Parameter(torch.randn(1, P, d) * 0.02)
        self.tac_bilateral_proj = nn.Sequential(
            nn.Linear(P * d, d),
            nn.LayerNorm(d),
            nn.SiLU(),
        )

        # Pretrained-initialized 3D pointcloud encoder
        self.pc_encoder = PretrainedPointCloud3DEncoder(d, num_tokens=2, label="EventMemoryFM.pointcloud")

        # Pre-fusion geometric projection (RGB + 3D strictly prior to tactile/audio fusion)
        self.vis_geom_proj = nn.Sequential(
            nn.Linear(d * 2, d),
            nn.LayerNorm(d),
            nn.SiLU(),
        )
        self.vis_state_fuse = nn.Sequential(
            nn.Linear(d * 4, d),
            nn.LayerNorm(d),
            nn.SiLU(),
        )
        self.event_memory = EventMemoryAggregator(
            hidden_dim=d,
            tactile_desc_dim=P * 8,
            event_mode=config.event_mode,
            nheads=config.nheads,
        )

        self.time_mlp = nn.Sequential(nn.Linear(1, d), nn.SiLU(), nn.Linear(d, d))
        self.act_in = nn.Linear(config.action_dim, d)
        self.act_pos = nn.Parameter(torch.randn(1, config.chunk_size, d) * 0.02)
        dec_layer = nn.TransformerDecoderLayer(
            d_model=d,
            nhead=config.nheads,
            dim_feedforward=d * 4,
            dropout=0.05,
            activation="gelu",
            batch_first=True,
        )
        self.decoder = nn.TransformerDecoder(dec_layer, num_layers=2)
        self.act_out = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, config.action_dim))

        self.soft_align_heads: DecoupledSoftAlignHeads | None = (
            DecoupledSoftAlignHeads(
                hidden_dim=d,
                tactile_desc_dim=P * 8,
                state_dim=config.state_dim,
            )
            if config.soft_align
            else None
        )

    def strip_soft_align_heads(self) -> None:
        self.soft_align_heads = None

    def export_inference_state_dict(self) -> dict[str, torch.Tensor]:
        return {k: v for k, v in self.state_dict().items() if not k.startswith("soft_align_heads.")}

    def _encode_cameras(self, batch: Mapping[str, Any]) -> tuple[torch.Tensor, torch.Tensor]:
        names, frames = _canonical_camera_list(batch)
        batch_size = frames[0].shape[0]
        images = torch.stack(frames, dim=1).flatten(0, 1)
        features = self.rgb_stem(images).reshape(batch_size, len(frames), -1)
        slots = torch.tensor(
            [_CAM_SLOT_MAP.get(name, 4) for name in names], device=features.device, dtype=torch.long
        )
        view_toks = features + self.cam_view_embed(slots).unsqueeze(0)
        view_w = F.softmax(self.rgb_view_attn(view_toks), dim=1)
        rgb_summary = (view_w * view_toks).sum(dim=1)
        return view_toks, rgb_summary

    def _encode_context(
        self, batch: Mapping[str, Any]
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        st_cur = (batch["state"] - self.state_mean) / self.state_std
        if "state_hist2" in batch:
            st_h2 = batch["state_hist2"]
            st_vel = (st_h2[:, 1] - st_h2[:, 0]) / self.state_std
        else:
            st_vel = torch.zeros_like(st_cur)
        st_tok = self.state_mlp(torch.cat([st_cur, st_vel], dim=-1))
        if self.training and self.config.state_dropout_p > 0.0:
            p_drop = float(self.config.state_dropout_p)
            keep = (torch.rand((st_tok.shape[0], 1), device=st_tok.device) >= p_drop).to(st_tok.dtype) / max(
                1e-3, 1.0 - p_drop
            )
            st_tok = st_tok * keep

        rgb_view_toks, rgb_summary = self._encode_cameras(batch)

        tac = batch["tactile"]
        B, P = int(tac.shape[0]), int(tac.shape[1])
        if P != self.config.num_tactile_pads:
            raise ValueError(f"Expected {self.config.num_tactile_pads} tactile pads, got {P}")
        tac_pad_feats = self.tactile_stem(tac.reshape(B * P, *tac.shape[2:])).reshape(B, P, -1)
        tac_pad_toks = tac_pad_feats + self.pad_id_embed[:, :P, :]
        tac_summary = self.tac_bilateral_proj(tac_pad_toks.reshape(B, P * tac_pad_toks.shape[-1]))

        pc_toks = self.pc_encoder.forward_tokens(batch["pointcloud"])
        pc_summary = pc_toks.mean(dim=1)

        vis_geom_feat = self.vis_geom_proj(torch.cat([rgb_summary, pc_summary], dim=-1))
        vis_state = self.vis_state_fuse(torch.cat([st_tok, rgb_summary, tac_summary, pc_summary], dim=-1))
        event_tokens, ev_info = self.event_memory(
            event_audio_seq=batch["event_audio_seq"],
            event_tactile_seq=batch["event_tactile_seq"],
            event_valid_mask=batch["event_valid_mask"],
            event_rel_age=batch["event_rel_age"],
            visual_proprio_query=vis_state,
        )
        ev_info = dict(ev_info)
        ev_info["vis_geom_feat"] = vis_geom_feat
        ev_info["tac_feat"] = tac_summary

        memory = torch.cat(
            [
                st_tok.unsqueeze(1),
                rgb_view_toks,
                tac_pad_toks,
                pc_toks,
                vis_state.unsqueeze(1),
                event_tokens,
            ],
            dim=1,
        )
        return memory, vis_state, ev_info

    def _velocity(self, x_tau: torch.Tensor, tau: torch.Tensor, memory: torch.Tensor) -> torch.Tensor:
        t_emb = self.time_mlp(tau.view(-1, 1)).unsqueeze(1)
        tgt = self.act_in(x_tau) + self.act_pos + t_emb
        h = self.decoder(tgt, memory)
        return self.act_out(h)

    def compute_loss(self, batch: Mapping[str, Any]) -> dict[str, torch.Tensor]:
        memory, vis_state, ev_info = self._encode_context(batch)
        actions = batch["actions"]
        is_pad = batch["is_pad"]
        x1 = self.action_layout.normalize_torch(actions)
        x0 = torch.randn_like(x1)
        B = int(x1.shape[0])
        tau = torch.rand((B,), device=x1.device, dtype=x1.dtype)
        tau_b = tau.view(B, 1, 1)
        x_tau = (1.0 - 0.9999 * tau_b) * x0 + tau_b * x1
        target_v = x1 - 0.9999 * x0
        pred_v = self._velocity(x_tau, tau, memory)

        weights = self.action_layout.step_channel_loss_weights(
            is_pad,
            raw_actions=actions,
            dtype=pred_v.dtype,
        )
        denom = weights.sum().clamp_min(1.0)
        fm_loss = (((pred_v - target_v) ** 2) * weights).sum() / denom

        result: dict[str, torch.Tensor] = {"loss": fm_loss, "fm_loss": fm_loss.detach()}
        if self.training and self.soft_align_heads is not None and "aux_next_mel" in batch:
            aux = self.soft_align_heads.compute_loss(
                vis_state_feat=vis_state,
                event_summary=ev_info["event_summary"],
                aud_last=ev_info["aud_last"],
                tac_last=ev_info["tac_last"],
                aux_next_mel=batch["aux_next_mel"],
                aux_next_tac=batch["aux_next_tac"],
                aux_onset=batch["aux_onset"],
                vis_geom_feat=ev_info["vis_geom_feat"],
                tac_feat=ev_info["tac_feat"],
                aux_jaw_force_6d=batch.get("aux_jaw_force_6d"),
                aux_geom_delta=batch.get("aux_geom_delta"),
                aux_gate_tac=batch.get("aux_gate_tac"),
                aux_gate_aud=batch.get("aux_gate_aud"),
            )
            result["loss"] = fm_loss + aux["aux_total"]
            result.update({k: v for k, v in aux.items() if k != "aux_total"})
        return result

    @torch.no_grad()
    def predict_chunk(self, batch: Mapping[str, torch.Tensor], *, sample_seed: int = 0) -> torch.Tensor:
        was_training = self.training
        self.eval()
        try:
            memory, _, _ = self._encode_context(batch)
            B = int(memory.shape[0])
            gen = torch.Generator(device=str(memory.device))
            gen.manual_seed(int(sample_seed))
            x = torch.randn(
                (B, self.config.chunk_size, self.config.action_dim),
                generator=gen,
                device=memory.device,
                dtype=memory.dtype,
            )
            steps = int(self.config.ode_steps)
            dt = 1.0 / float(steps)
            for i in range(steps):
                t0 = torch.full((B,), i * dt, device=memory.device, dtype=memory.dtype)
                t_mid = torch.full((B,), (i + 0.5) * dt, device=memory.device, dtype=memory.dtype)
                k1 = self._velocity(x, t0, memory)
                k2 = self._velocity(x + 0.5 * dt * k1, t_mid, memory)
                x = x + dt * k2
            return self.action_layout.denormalize_torch(x, clamp_range=True, restore_constants=True)
        finally:
            self.train(was_training)
