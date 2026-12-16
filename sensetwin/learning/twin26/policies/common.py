"""Shared losses and camera and sensor encoding for Twin26 policies."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from sensetwin.learning.twin26.contracts import (
    ActionLayout,
)
from sensetwin.learning.twin26.pretrained_encoders import (
    PretrainedPointCloud3DEncoder,
    PretrainedSpatial2DEncoder,
    PretrainedSpectrogram2DEncoder,
)

_CAM_SLOT_MAP: dict[str, int] = {
    "scene": 0,
    "wrist": 1,
    "wrist_left": 2,
    "wrist_right": 3,
}


def _canonical_camera_list(batch: Mapping[str, Any]) -> tuple[list[str], list[torch.Tensor]]:
    imgs = batch.get("images")
    if isinstance(imgs, Mapping) and len(imgs) > 0:
        cam_map = dict(imgs)
        if "wrist_left" in cam_map and "wrist_right" in cam_map and "wrist" in cam_map:
            del cam_map["wrist"]
        names = sorted(cam_map.keys(), key=lambda k: (_CAM_SLOT_MAP.get(k, 4), k))
        return names, [cam_map[k] for k in names]
    return ["scene"], [batch["primary_rgb"]]


def _masked_mse(
    pred: torch.Tensor,
    target: torch.Tensor,
    is_pad: torch.Tensor,
    layout: ActionLayout,
    *,
    raw_actions: torch.Tensor | None = None,
) -> torch.Tensor:
    w = layout.step_channel_loss_weights(is_pad, raw_actions=raw_actions, dtype=pred.dtype)
    return (((pred - target) ** 2) * w).sum() / w.sum().clamp_min(1.0)


def _masked_l1(
    pred: torch.Tensor,
    target: torch.Tensor,
    is_pad: torch.Tensor,
    layout: ActionLayout,
    *,
    raw_actions: torch.Tensor | None = None,
) -> torch.Tensor:
    w = layout.step_channel_loss_weights(is_pad, raw_actions=raw_actions, dtype=pred.dtype)
    return (torch.abs(pred - target) * w).sum() / w.sum().clamp_min(1.0)


class ValidatedConvStem(nn.Module):
    """Pretrained spatial 2D encoder strictly enforcing Twin26 ``>=224x224`` (`ResNet18_Weights.DEFAULT` + `SpatialSoftmax2D`)."""

    def __init__(self, in_chans: int, out_dim: int, *, label: str) -> None:
        super().__init__()
        self.label = label
        modality = "tactile" if "tactile" in str(label).lower() else "rgb"
        self.encoder = PretrainedSpatial2DEncoder(
            in_chans=int(in_chans),
            out_dim=int(out_dim),
            label=str(label),
            modality=modality,
        )
        self.pretrained_source = self.encoder.pretrained_source

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)


class MultimodalTokenConditioner(nn.Module):
    """Shared pretrained modality encoder producing per-view / per-pad token sequences ``(B, K, D)`` & asymmetric pooled ``(B, D)``."""

    def __init__(
        self,
        *,
        state_dim: int,
        hidden_dim: int,
        modalities: Sequence[str],
        state_mean: np.ndarray | None = None,
        state_std: np.ndarray | None = None,
        state_dropout_p: float = 0.15,
    ) -> None:
        super().__init__()
        self.modalities = tuple(modalities)
        self.hidden_dim = int(hidden_dim)
        self.state_dropout_p = float(state_dropout_p)
        s_mean = torch.zeros(state_dim) if state_mean is None else torch.as_tensor(state_mean, dtype=torch.float32)
        s_std = torch.ones(state_dim) if state_std is None else torch.as_tensor(state_std, dtype=torch.float32)
        self.register_buffer("state_mean", s_mean)
        self.register_buffer("state_std", s_std.clamp_min(1e-2))

        # Encode [q_t, dq_t] proprioceptive position + velocity
        self.state_mlp = nn.Sequential(
            nn.Linear(state_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
        )
        if "rgb" in self.modalities:
            self.rgb_stem: ValidatedConvStem | None = ValidatedConvStem(3, hidden_dim, label="Twin26.rgb")
            self.cam_view_embed = nn.Embedding(5, hidden_dim)
            self.rgb_view_attn = nn.Linear(hidden_dim, 1)
        else:
            self.rgb_stem = None

        if "tactile" in self.modalities:
            self.tac_stem: ValidatedConvStem | None = ValidatedConvStem(3, hidden_dim, label="Twin26.tactile")
            self.pad_id_embed = nn.Parameter(torch.randn(1, 4, hidden_dim) * 0.02)
            # Combine pad mean and bilateral difference (pad_L - pad_R) so 1D UNet pooled vector preserves finger asymmetry!
            self.tac_pool_proj = nn.Sequential(
                nn.Linear(hidden_dim * 2, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.SiLU(),
            )
        else:
            self.tac_stem = None

        self.pc_net = (
            PretrainedPointCloud3DEncoder(hidden_dim, num_tokens=2, label="Twin26.pointcloud")
            if "pointcloud" in self.modalities
            else None
        )
        self.audio_net = (
            PretrainedSpectrogram2DEncoder(hidden_dim, label="Twin26.audio")
            if "audio" in self.modalities
            else None
        )
        n_summary_slots = 1 + sum(1 for m in ("rgb", "tactile", "pointcloud", "audio") if m in self.modalities)
        self.pool = nn.Sequential(
            nn.Linear(n_summary_slots * hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
        )

    def forward(self, batch: Mapping[str, Any]) -> tuple[torch.Tensor, torch.Tensor]:
        st_cur = (batch["state"] - self.state_mean) / self.state_std
        if "state_hist2" in batch:
            st_h2 = batch["state_hist2"]
            st_vel = (st_h2[:, 1] - st_h2[:, 0]) / self.state_std
        else:
            st_vel = torch.zeros_like(st_cur)
        st_tok = self.state_mlp(torch.cat([st_cur, st_vel], dim=-1))
        if self.training and self.state_dropout_p > 0.0:
            keep = (torch.rand((st_tok.shape[0], 1), device=st_tok.device) >= self.state_dropout_p).to(
                st_tok.dtype
            ) / max(1e-3, 1.0 - self.state_dropout_p)
            st_tok = st_tok * keep

        seq_parts: list[torch.Tensor] = [st_tok.unsqueeze(1)]
        summary_parts: list[torch.Tensor] = [st_tok]

        if self.rgb_stem is not None:
            cam_names, frames = _canonical_camera_list(batch)
            B = int(frames[0].shape[0])
            V = len(frames)
            stacked = torch.stack(frames, dim=1).reshape(B * V, *frames[0].shape[1:])
            feats = self.rgb_stem(stacked).reshape(B, V, -1)
            slot_ids = torch.tensor(
                [_CAM_SLOT_MAP.get(k, 4) for k in cam_names],
                device=feats.device,
                dtype=torch.long,
            )
            view_toks = feats + self.cam_view_embed(slot_ids).unsqueeze(0)
            seq_parts.append(view_toks)
            view_w = F.softmax(self.rgb_view_attn(view_toks), dim=1)
            summary_parts.append((view_w * view_toks).sum(dim=1))

        if self.tac_stem is not None:
            tac = batch["tactile"]  # (B, P, 3, H, W)
            B, P = int(tac.shape[0]), int(tac.shape[1])
            pad_feats = self.tac_stem(tac.reshape(B * P, *tac.shape[2:])).reshape(B, P, -1)
            pad_toks = pad_feats + self.pad_id_embed[:, :P, :]
            seq_parts.append(pad_toks)
            pad_mean = pad_toks.mean(dim=1)
            pad_diff = (pad_toks[:, 0] - pad_toks[:, 1]) if P >= 2 else torch.zeros_like(pad_mean)
            summary_parts.append(self.tac_pool_proj(torch.cat([pad_mean, pad_diff], dim=-1)))

        if self.pc_net is not None:
            pc_toks = self.pc_net.forward_tokens(batch["pointcloud"])
            seq_parts.append(pc_toks)
            summary_parts.append(pc_toks.mean(dim=1))

        if self.audio_net is not None:
            aud_tok = self.audio_net(batch["audio_mel"])
            seq_parts.append(aud_tok.unsqueeze(1))
            summary_parts.append(aud_tok)

        seq = torch.cat(seq_parts, dim=1)  # (B, K_all, D)
        pooled = self.pool(torch.cat(summary_parts, dim=-1))  # (B, D)
        return seq, pooled
