"""Training-only auxiliary heads for geometry, contact and audio."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from sensetwin.envs.sim2real_bench.collector_audio_mel import (
    MEL_BINS,
    MEL_SILENCE_LOG10,
)


class DecoupledSoftAlignHeads(nn.Module):
    """Training-only Pre-Fusion Stage-Gated SoftAlign heads stripped at deployment for 0x inference overhead.

    Implements SenseTwin's Stage-Gated Pre-Fusion SoftAlign:
    1. Attaches unimodal physical heads *prior* to cross-modal fusion (RGB+3D geometry/onset, bilateral tactile
       6D jaw contact force & deformation, causal acoustic spectral envelope) so modality-specific physical cues
       survive fusion instead of collapsing onto dominant free-space vision/proprioception.
    2. Applies duty-cycle normalized stage gating `w_g / max(mean(w_g), 0.05)` so transient contact/impact phases
       (~5-15% duty cycle) receive balanced gradient weight without fabricating targets during free-space reach.
    3. Restricts cross-modal contrastive InfoNCE strictly to active contact/acoustic frames, eliminating free-space
       silence collapse (`z_s == const`) that otherwise repels identical visual reach states.
    """

    def __init__(
        self,
        *,
        hidden_dim: int = 256,
        tactile_desc_dim: int = 16,
        state_dim: int = 8,
        temperature: float = 0.1,
    ) -> None:
        super().__init__()
        half = int(hidden_dim) // 2
        self.hidden_dim = int(hidden_dim)
        self.state_dim = int(state_dim)
        self.temperature = float(temperature)

        # Pre-fusion contrastive projections (active physical event frames only)
        self.proj_vis = nn.Sequential(nn.Linear(hidden_dim, 128), nn.SiLU(), nn.Linear(128, 64))
        self.proj_sens = nn.Sequential(nn.Linear(half + hidden_dim, 128), nn.SiLU(), nn.Linear(128, 64))
        self.legacy_tac_lift = nn.Linear(half, hidden_dim)

        # Pre-fusion unimodal physical heads
        self.pred_geom_delta = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.SiLU(),
            nn.Linear(hidden_dim // 2, self.state_dim),
        )
        self.pred_onset = nn.Linear(hidden_dim, 1)
        self.pred_jaw_force = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.SiLU(),
            nn.Linear(hidden_dim // 2, 6),
        )
        self.pred_next_tac = nn.Linear(hidden_dim, tactile_desc_dim)
        self.pred_next_mel = nn.Linear(half, MEL_BINS)

    @staticmethod
    def _duty_cycle_gated_l1(
        pred: torch.Tensor,
        target: torch.Tensor,
        gate: torch.Tensor,
        *,
        min_duty: float = 0.05,
    ) -> torch.Tensor:
        # gate: (B, 1) binary/continuous in [0, 1]
        g = gate.to(device=pred.device, dtype=pred.dtype).reshape(-1, 1)
        active_sum = g.sum()
        if float(active_sum.detach().item()) <= 1e-6:
            return pred.sum() * 0.0
        duty = g.mean().clamp_min(float(min_duty))
        norm_w = g / duty  # (B, 1), O(1) expected batch scale regardless of 5% vs 80% duty cycle
        per_row = F.smooth_l1_loss(pred, target, reduction="none").mean(dim=-1, keepdim=True)
        return (per_row * norm_w).mean()

    def compute_loss(
        self,
        *,
        vis_state_feat: torch.Tensor,
        event_summary: torch.Tensor,
        aud_last: torch.Tensor,
        tac_last: torch.Tensor,
        aux_next_mel: torch.Tensor,
        aux_next_tac: torch.Tensor,
        aux_onset: torch.Tensor,
        vis_geom_feat: torch.Tensor | None = None,
        tac_feat: torch.Tensor | None = None,
        aux_jaw_force_6d: torch.Tensor | None = None,
        aux_geom_delta: torch.Tensor | None = None,
        aux_gate_tac: torch.Tensor | None = None,
        aux_gate_aud: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        del event_summary  # Pre-fusion heads intentionally supervise unimodal branches BEFORE cross-modal fusion
        pre_vis = vis_geom_feat if vis_geom_feat is not None else vis_state_feat
        pre_tac = tac_feat if tac_feat is not None else self.legacy_tac_lift(tac_last)

        mel_pred = self.pred_next_mel(aud_last)
        tac_pred = self.pred_next_tac(pre_tac)
        onset_logit = self.pred_onset(pre_vis)

        if int(aux_next_tac.shape[-1]) != int(tac_pred.shape[-1]):
            raise ValueError(f"aux_next_tac dim {aux_next_tac.shape[-1]} != expected {tac_pred.shape[-1]}")

        # Derive stage gates from batch or physical thresholds so free-space silence is never forced to fit noise
        if aux_gate_tac is not None:
            w_tac = aux_gate_tac.to(device=pre_tac.device, dtype=pre_tac.dtype).reshape(-1, 1)
        else:
            w_tac = (aux_next_tac.abs().mean(dim=-1, keepdim=True) > 0.025).to(pre_tac.dtype)

        if aux_gate_aud is not None:
            w_aud = aux_gate_aud.to(device=aud_last.device, dtype=aud_last.dtype).reshape(-1, 1)
        else:
            mel_above = (aux_next_mel - MEL_SILENCE_LOG10).clamp_min(0.0).mean(dim=-1, keepdim=True)
            w_aud = (mel_above > 0.15).to(aud_last.dtype)

        loss_mel = self._duty_cycle_gated_l1(mel_pred, (aux_next_mel + 4.0) / 4.0, w_aud)
        loss_tac = self._duty_cycle_gated_l1(tac_pred, aux_next_tac, w_tac)
        if aux_jaw_force_6d is not None:
            force_pred = self.pred_jaw_force(pre_tac)
            loss_force = self._duty_cycle_gated_l1(force_pred, aux_jaw_force_6d, w_tac)
        else:
            loss_force = self.pred_jaw_force(pre_tac).sum() * 0.0

        if aux_geom_delta is not None and int(aux_geom_delta.shape[-1]) == self.state_dim:
            loss_geom = F.smooth_l1_loss(self.pred_geom_delta(pre_vis), aux_geom_delta)
        else:
            loss_geom = self.pred_geom_delta(pre_vis).sum() * 0.0

        loss_onset = F.binary_cross_entropy_with_logits(onset_logit, aux_onset)

        z_v_all = F.normalize(self.proj_vis(pre_vis), dim=-1)
        z_s_all = F.normalize(self.proj_sens(torch.cat([aud_last, pre_tac], dim=-1)), dim=-1)
        active_mask = (w_tac.squeeze(-1) > 0.5) | (w_aud.squeeze(-1) > 0.5)
        active_idx = torch.nonzero(active_mask, as_tuple=False).squeeze(-1)

        if active_idx.numel() >= 2:
            z_v = z_v_all[active_idx]
            z_s = z_s_all[active_idx]
            logits_v2s = (z_v @ z_s.T) / self.temperature
            logits_s2v = logits_v2s.T
            with torch.no_grad():
                eye_boost = torch.eye(z_v.shape[0], device=z_v.device, dtype=z_v.dtype) * 2.0
                sim_target = torch.softmax((z_s @ z_s.T) / 0.25 + eye_boost, dim=-1)
                sim_target_t = torch.softmax((z_v @ z_v.T) / 0.25 + eye_boost, dim=-1)
            loss_v2s = -(sim_target * F.log_softmax(logits_v2s, dim=-1)).sum(dim=-1).mean()
            loss_s2v = -(sim_target_t * F.log_softmax(logits_s2v, dim=-1)).sum(dim=-1).mean()
            loss_align = 0.5 * (loss_v2s + loss_s2v)
        elif active_idx.numel() == 1:
            loss_align = 1.0 - (z_v_all[active_idx] * z_s_all[active_idx]).sum(dim=-1).mean()
        else:
            # 100% free-space batch: zero contrastive repulsion!
            loss_align = (z_v_all.sum() + z_s_all.sum()) * 0.0

        loss_phys = loss_mel + loss_tac + loss_force + 0.5 * loss_geom
        total_aux = 0.10 * loss_align + 0.10 * loss_phys + 0.05 * loss_onset
        return {
            "aux_total": total_aux,
            "aux_align": loss_align.detach(),
            "aux_pred": loss_phys.detach(),
            "aux_onset": loss_onset.detach(),
        }
