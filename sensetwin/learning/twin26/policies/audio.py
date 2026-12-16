"""Audio-conditioned policy architectures."""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from sensetwin.learning.twin26.contracts import (
    CANONICAL_CHUNK_SIZE,
    ActionLayout,
)
from sensetwin.learning.twin26.policies.common import (
    _CAM_SLOT_MAP,
    ValidatedConvStem,
    _canonical_camera_list,
    _masked_mse,
)
from sensetwin.learning.twin26.policies.denoising import (
    _CosineDDIMSchedule,
    _HorizonConvUNet1D,
)
from sensetwin.learning.twin26.pretrained_encoders import (
    PretrainedSpatial2DEncoder,
    PretrainedSpectrogram2DEncoder,
)


class Twin26PlayItByEarPolicy(nn.Module):
    """Faithful port of `PlayItByEar` (`pibe_joint8`):
    - 9-channel 3-frame `>=224x224` visual stem (`encoder_type = 'resnet'`)
    - 4-layer unpadded `Conv1d(k=7)` over 57-column causal Mel (`57 -> 33`, `8 * 33 = 264` exact official dim!)
    - Causal LSTM memory + `(B, 8, D)` action head.
    """

    def __init__(
        self,
        *,
        state_dim: int,
        action_dim: int,
        action_layout: ActionLayout,
        hidden_dim: int = 256,
        chunk_size: int = CANONICAL_CHUNK_SIZE,
        state_mean: np.ndarray | None = None,
        state_std: np.ndarray | None = None,
    ) -> None:
        super().__init__()
        self.encoder_type = "resnet"
        self.chunk_size = int(chunk_size)
        self.action_dim = int(action_dim)
        self.action_layout = action_layout
        s_mean = torch.zeros(state_dim) if state_mean is None else torch.as_tensor(state_mean, dtype=torch.float32)
        s_std = torch.ones(state_dim) if state_std is None else torch.as_tensor(state_std, dtype=torch.float32)
        self.register_buffer("state_mean", s_mean)
        self.register_buffer("state_std", s_std.clamp_min(1e-2))

        self.visual_9ch = ValidatedConvStem(9, hidden_dim, label="PlayItByEar.rgb_hist3")
        # Official 4-layer unpadded Conv1d(kernel_size=7): L_out = 57 - 4 * 6 = 33 -> 8 * 33 = 264!
        self.audio_conv1d = nn.Sequential(
            nn.Conv1d(64, 64, kernel_size=7),
            nn.ReLU(),
            nn.Conv1d(64, 32, kernel_size=7),
            nn.ReLU(),
            nn.Conv1d(32, 16, kernel_size=7),
            nn.ReLU(),
            nn.Conv1d(16, 8, kernel_size=7),
            nn.ReLU(),
        )
        self.audio_fc = nn.Sequential(nn.Linear(264, hidden_dim), nn.LayerNorm(hidden_dim), nn.SiLU())
        self.audio_pretrained_2d = PretrainedSpectrogram2DEncoder(
            hidden_dim,
            label="PlayItByEar.mel57_pretrained",
            input_already_normalized=True,
            compact_tick_mode=True,
        )
        self.state_fc = nn.Sequential(nn.Linear(state_dim, hidden_dim // 2), nn.LayerNorm(hidden_dim // 2), nn.SiLU())
        self.lstm = nn.LSTM(
            input_size=hidden_dim * 2 + hidden_dim // 2,
            hidden_size=hidden_dim,
            num_layers=1,
            batch_first=True,
        )
        self.head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, self.chunk_size * action_dim),
        )

    def _forward_chunk_norm(self, batch: Mapping[str, torch.Tensor]) -> torch.Tensor:
        if "pibe_rgb_seq4" in batch and "pibe_mel_seq4" in batch and "pibe_state_seq4" in batch:
            rgb4 = batch["pibe_rgb_seq4"]    # (B, 4, 9, H, W)
            mel4 = batch["pibe_mel_seq4"]    # (B, 4, 64, 57)
            st4 = batch["pibe_state_seq4"]   # (B, 4, D_s)
            B, S = int(rgb4.shape[0]), int(rgb4.shape[1])
            vis = self.visual_9ch(rgb4.reshape(B * S, *rgb4.shape[2:])).reshape(B, S, -1)
            mel_flat = (mel4.reshape(B * S, 64, -1) + 4.0) / 4.0
            if mel_flat.shape[-1] != 57:
                mel_flat = F.interpolate(mel_flat, size=57, mode="linear", align_corners=False)
            aud_1d = self.audio_fc(self.audio_conv1d(mel_flat).flatten(1))
            aud_2d = self.audio_pretrained_2d(mel_flat)
            aud = (0.5 * (aud_1d + aud_2d)).reshape(B, S, -1)
            st = self.state_fc((st4 - self.state_mean) / self.state_std)
            fused_seq = torch.cat([vis, aud, st], dim=-1)  # (B, 4, 2.5*D) -> genuine 4-step LSTM recurrence!
        else:
            vis = self.visual_9ch(batch["rgb_hist3"])
            mel57 = (batch["audio_mel_pibe57"] + 4.0) / 4.0
            if mel57.shape[-1] != 57:
                mel57 = F.interpolate(mel57, size=57, mode="linear", align_corners=False)
            aud_1d = self.audio_fc(self.audio_conv1d(mel57).flatten(1))
            aud_2d = self.audio_pretrained_2d(mel57)
            aud = 0.5 * (aud_1d + aud_2d)
            st = self.state_fc((batch["state"] - self.state_mean) / self.state_std)
            fused_seq = torch.cat([vis, aud, st], dim=-1).unsqueeze(1)
        lstm_out, _ = self.lstm(fused_seq)
        return self.head(lstm_out[:, -1]).reshape(-1, self.chunk_size, self.action_dim)

    def compute_loss(self, batch: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        pred_norm = self._forward_chunk_norm(batch)
        target_norm = self.action_layout.normalize_torch(batch["actions"])
        loss = _masked_mse(pred_norm, target_norm, batch["is_pad"], self.action_layout, raw_actions=batch["actions"])
        return {"loss": loss, "mse": loss.detach()}

    @torch.no_grad()
    def predict_chunk(self, batch: Mapping[str, torch.Tensor], *, sample_seed: int = 0) -> torch.Tensor:
        del sample_seed
        was_training = self.training
        self.eval()
        try:
            pred_norm = self._forward_chunk_norm(batch)
            return self.action_layout.denormalize_torch(pred_norm, clamp_range=True, restore_constants=True)
        finally:
            self.train(was_training)


class _PatchASTEncoder(nn.Module):
    """Pretrained 2D Spectrogram Encoder over 200-column (`2.0 s`) causal Log-Mel (`(B, 64, 200)`)."""

    def __init__(self, out_dim: int = 256) -> None:
        super().__init__()
        self.encoder = PretrainedSpectrogram2DEncoder(
            out_dim,
            label="ManiWAV.ast200",
            num_keypoints=32,
            input_already_normalized=False,
        )
        self.pretrained_source = self.encoder.pretrained_source

    def forward(self, mel200: torch.Tensor) -> torch.Tensor:
        x = mel200.unsqueeze(1) if mel200.ndim == 3 else mel200
        if x.shape[-1] != 200 or x.shape[-2] != 64:
            x = F.interpolate(x, size=(64, 200), mode="bilinear", align_corners=False)
        return self.encoder(x)


class _PatchViT224Encoder(nn.Module):
    """Pretrained `>=224x224` spatial visual encoder with `<224` RandomCrop strictly disabled (ManiWAV compliance)."""

    def __init__(self, out_dim: int = 256) -> None:
        super().__init__()
        self.encoder = PretrainedSpatial2DEncoder(
            3,
            out_dim,
            label="ManiWAV.rgb",
            modality="rgb",
        )
        self.pretrained_source = self.encoder.pretrained_source

    def forward(self, rgb: torch.Tensor) -> torch.Tensor:
        return self.encoder(rgb)


class Twin26ManiWAVPolicy(nn.Module):
    """Faithful port of `ManiWAV` (`maniwav_joint8`):
    - Pretrained `>=224x224` multi-view spatial encoder (no `<224` random crop!)
    - Pretrained 200-column (`2.0 s`) causal Log-Mel spectrogram encoder + cross-modal fusion
    - 1D U-Net DDIM `H=8` + `ActionLayout` constant-channel protection (preventing A05 9mm gripper clipping!).
    """

    def __init__(
        self,
        *,
        state_dim: int,
        action_dim: int,
        action_layout: ActionLayout,
        hidden_dim: int = 256,
        chunk_size: int = CANONICAL_CHUNK_SIZE,
        state_mean: np.ndarray | None = None,
        state_std: np.ndarray | None = None,
    ) -> None:
        super().__init__()
        self.chunk_size = int(chunk_size)
        self.action_dim = int(action_dim)
        self.action_layout = action_layout
        s_mean = torch.zeros(state_dim) if state_mean is None else torch.as_tensor(state_mean, dtype=torch.float32)
        s_std = torch.ones(state_dim) if state_std is None else torch.as_tensor(state_std, dtype=torch.float32)
        self.register_buffer("state_mean", s_mean)
        self.register_buffer("state_std", s_std.clamp_min(1e-2))

        self.vit = _PatchViT224Encoder(out_dim=hidden_dim)
        self.cam_view_embed = nn.Embedding(5, hidden_dim)
        self.rgb_view_attn = nn.Linear(hidden_dim, 1)
        self.ast = _PatchASTEncoder(out_dim=hidden_dim)
        self.state_mlp = nn.Sequential(nn.Linear(state_dim * 2, hidden_dim // 2), nn.LayerNorm(hidden_dim // 2), nn.SiLU())
        self.fuse = nn.Sequential(
            nn.Linear(hidden_dim * 2 + hidden_dim // 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
        )
        self.schedule = _CosineDDIMSchedule(train_steps=100, infer_steps=10)
        self.denoiser = _HorizonConvUNet1D(action_dim, hidden_dim, width=128)

    def _cond(self, batch: Mapping[str, Any]) -> torch.Tensor:
        cam_names, frames = _canonical_camera_list(batch)
        B, V = int(frames[0].shape[0]), len(frames)
        v_feats = self.vit(torch.stack(frames, dim=1).reshape(B * V, *frames[0].shape[1:])).reshape(B, V, -1)
        slot_ids = torch.tensor([_CAM_SLOT_MAP.get(k, 4) for k in cam_names], device=v_feats.device, dtype=torch.long)
        v_toks = v_feats + self.cam_view_embed(slot_ids).unsqueeze(0)
        v = (F.softmax(self.rgb_view_attn(v_toks), dim=1) * v_toks).sum(dim=1)
        a = self.ast(batch["audio_mel_ast200"])
        st_cur = (batch["state"] - self.state_mean) / self.state_std
        st_vel = (
            ((batch["state_hist2"][:, 1] - batch["state_hist2"][:, 0]) / self.state_std)
            if "state_hist2" in batch
            else torch.zeros_like(st_cur)
        )
        s = self.state_mlp(torch.cat([st_cur, st_vel], dim=-1))
        return self.fuse(torch.cat([v, a, s], dim=-1))

    def compute_loss(self, batch: Mapping[str, Any]) -> dict[str, torch.Tensor]:
        cond = self._cond(batch)
        x0 = self.action_layout.normalize_torch(batch["actions"])
        B = int(x0.shape[0])
        noise = torch.randn_like(x0)
        t_idx = torch.randint(0, self.schedule.train_steps, (B,), device=x0.device, dtype=torch.long)
        xt = self.schedule.add_noise(x0, noise, t_idx)
        pred_eps = self.denoiser(xt, t_idx.to(x0.dtype) / float(self.schedule.train_steps), cond)
        loss = _masked_mse(pred_eps, noise, batch["is_pad"], self.action_layout, raw_actions=batch["actions"])
        return {"loss": loss, "mse": loss.detach()}

    @torch.no_grad()
    def predict_chunk(self, batch: Mapping[str, torch.Tensor], *, sample_seed: int = 0) -> torch.Tensor:
        was_training = self.training
        self.eval()
        try:
            cond = self._cond(batch)
            B = int(cond.shape[0])
            norm_pred = self.schedule.ddim_sample(
                lambda x, t_norm: self.denoiser(x, t_norm, cond),
                (B, self.chunk_size, self.action_dim),
                device=cond.device,
                dtype=cond.dtype,
                sample_seed=sample_seed,
            )
            return self.action_layout.denormalize_torch(norm_pred, clamp_range=True, restore_constants=True)
        finally:
            self.train(was_training)
