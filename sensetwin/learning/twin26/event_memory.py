"""Proposed Twin26 Main Method: Causal 30Hz EventMemory (72-step EventBank) + Zero-Overhead Decoupled SoftAlign & Causal Interventions."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from sensetwin.envs.sim2real_bench.collector_audio_mel import MEL_BINS, MEL_SILENCE_LOG10
from sensetwin.learning.twin26.contracts import (
    ActionLayout,
    CANONICAL_CHUNK_SIZE,
    ImageContract,
    MIN_RESOLUTION_PX,
)

EVENT_MODES: tuple[str, ...] = (
    "short_67ms",
    "full_pool",
    "energy_peak",
    "cross_attn_event_query",
)

CAUSAL_INTERVENTIONS: tuple[str, ...] = (
    "clean",
    "mute_audio",
    "mask_touch",
    "swap_same",
    "swap_mismatch",
    "delay_audio_4",
    "delay_touch_4",
    "shuffle_history",
    "matched_energy_random",
)


def summarize_tactile_pads_to_descriptor(tactile_pads: torch.Tensor | np.ndarray) -> np.ndarray:
    """Computes compact ``(P * 8,)`` tactile deformation/energy descriptor from ``>=224x224`` tactile pad frames."""
    if isinstance(tactile_pads, torch.Tensor):
        arr = tactile_pads.detach().cpu().numpy()
    else:
        arr = np.asarray(tactile_pads)
    if arr.ndim != 4:
        raise ValueError(f"Expected 4D tactile pad array (P, H, W, 3) or (P, 3, H, W), got {arr.shape}")
    if arr.shape[1] == 3 and arr.shape[-1] != 3:
        arr = np.transpose(arr, (0, 2, 3, 1))
    ImageContract().validate_hw(arr.shape[1], arr.shape[2], source="EventBank.tactile_pads")
    if arr.dtype == np.uint8 or arr.max(initial=0.0) > 2.0:
        td = (arr.astype(np.float32) - 128.0) / 128.0
    else:
        td = (arr.astype(np.float32) - 0.5) * 2.0
    abs_td = np.abs(td)
    desc = np.concatenate(
        [
            td.mean(axis=(1, 2)),
            abs_td.max(axis=(1, 2)),
            abs_td.mean(axis=(1, 2, 3))[:, None],
            td.std(axis=(1, 2, 3))[:, None],
        ],
        axis=-1,
    )
    return desc.reshape(-1).astype(np.float32)


def intervene_raw_sensor_window(
    audio_seq: Sequence[np.ndarray],
    tactile_seq: Sequence[np.ndarray],
    *,
    intervention: str,
    window_limit: int,
    tactile_neutral_fn,
    rng: np.random.Generator,
    donor_audio: Sequence[np.ndarray] | None = None,
    donor_tactile: Sequence[np.ndarray] | None = None,
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Applies counterfactual interventions strictly inside the active causal window `[-window_limit:]`.

    Shared across `StreamingEventBank` AND `UnifiedTwin26PolicyAdapter` raw frame rings so every
    downstream feature path (Mel57, Mel200, tactile, tactile_raw, tactile_hist4, EventBank) sees
    the exact same intervened signal with zero bypass!
    """
    if intervention not in CAUSAL_INTERVENTIONS:
        raise ValueError(f"Unknown intervention {intervention!r}; expected {CAUSAL_INTERVENTIONS}")

    aud_win = [a.copy() for a in audio_seq[-window_limit:]]
    tac_win = [t.copy() for t in tactile_seq[-window_limit:]]
    span = len(aud_win)
    if span == 0 or intervention == "clean":
        return aud_win, tac_win

    sil_shape = aud_win[0].shape
    sil = np.full(sil_shape, MEL_SILENCE_LOG10, dtype=np.float32)

    if intervention == "mute_audio":
        aud_win = [sil.copy() for _ in range(span)]
    elif intervention == "mask_touch":
        tac_win = [tactile_neutral_fn(tac_win[0]) for _ in range(span)]
    elif intervention in ("swap_same", "swap_mismatch"):
        # Slice donor causally up to the recipient's current prefix length FIRST so future donor ticks never leak!
        recip_total = len(audio_seq)
        if donor_audio:
            d_prefix_aud = [donor_audio[min(k, len(donor_audio) - 1)] for k in range(recip_total)]
            d_aud = d_prefix_aud[-window_limit:]
            aud_win = [d_aud[min(i, len(d_aud) - 1)].reshape(sil_shape).copy() for i in range(span)]
        if donor_tactile:
            d_prefix_tac = [donor_tactile[min(k, len(donor_tactile) - 1)] for k in range(recip_total)]
            d_tac = d_prefix_tac[-window_limit:]
            if d_tac and d_tac[0].shape == tac_win[0].shape:
                tac_win = [d_tac[min(i, len(d_tac) - 1)].copy() for i in range(span)]
    elif intervention == "delay_audio_4":
        lag = min(4, span)
        aud_win = ([sil.copy() for _ in range(lag)] + aud_win)[:span]
    elif intervention == "delay_touch_4":
        lag = min(4, span)
        neut = tactile_neutral_fn(tac_win[0])
        tac_win = ([neut.copy() for _ in range(lag)] + tac_win)[:span]
    elif intervention == "shuffle_history" and span > 1:
        # Permute ONLY within the active <=72-step causal window (never resurrecting ancient steps outside H!)
        perm = rng.permutation(span)
        aud_win = [aud_win[int(p)] for p in perm]
        tac_win = [tac_win[int(p)] for p in perm]
    elif intervention == "matched_energy_random":
        new_aud = []
        for a in aud_win:
            mu, sd = float(a.mean()), float(a.std())
            new_aud.append((rng.standard_normal(a.shape) * max(sd, 1e-6) + mu).astype(np.float32))
        new_tac = []
        for t_item in tac_win:
            is_u8 = t_item.dtype == np.uint8
            tf = t_item.astype(np.float32)
            mu, sd = float(tf.mean()), float(tf.std())
            noisy = rng.standard_normal(tf.shape) * max(sd, 1e-6) + mu
            new_tac.append(
                np.clip(np.rint(noisy), 0.0, 255.0).astype(np.uint8) if is_u8 else noisy.astype(np.float32)
            )
        aud_win, tac_win = new_aud, new_tac

    return aud_win, tac_win


class StreamingEventBank:
    """Strictly causal 30 Hz raw sensor history ring (72 ticks = 2.4 s) ticked at EVERY control step."""

    def __init__(
        self,
        *,
        history_steps: int = 72,
        num_tactile_pads: int = 2,
        intervention: str = "clean",
        seed: int = 0,
    ) -> None:
        if intervention not in CAUSAL_INTERVENTIONS:
            raise ValueError(f"Unknown intervention {intervention!r}; expected one of {CAUSAL_INTERVENTIONS}")
        self.history_steps = int(history_steps)
        self.num_tactile_pads = int(num_tactile_pads)
        self.tactile_desc_dim = self.num_tactile_pads * 8
        self.intervention = intervention
        self._base_seed = int(seed)
        self.rng = np.random.default_rng(self._base_seed & 0xFFFFFFFF)

        self._audio_raw: list[np.ndarray] = []
        self._tactile_raw: list[np.ndarray] = []
        self._donor_audio: list[np.ndarray] | None = None
        self._donor_tactile: list[np.ndarray] | None = None

    def reset(self, *, seed: int | None = None) -> None:
        self._audio_raw.clear()
        self._tactile_raw.clear()
        self._donor_audio = None
        self._donor_tactile = None
        if seed is not None:
            self._base_seed = int(seed)
        self.rng = np.random.default_rng(self._base_seed & 0xFFFFFFFF)

    def clone(self, *, intervention: str | None = None, seed: int | None = None) -> "StreamingEventBank":
        """Forks the exact accumulated 30 Hz causal history at a contact handoff checkpoint."""
        eff_seed = self._base_seed if seed is None else int(seed)
        bank = StreamingEventBank(
            history_steps=self.history_steps,
            num_tactile_pads=self.num_tactile_pads,
            intervention=intervention or self.intervention,
            seed=eff_seed,
        )
        bank._audio_raw = [a.copy() for a in self._audio_raw]
        bank._tactile_raw = [t.copy() for t in self._tactile_raw]
        if self._donor_audio is not None:
            bank._donor_audio = [a.copy() for a in self._donor_audio]
        if self._donor_tactile is not None:
            bank._donor_tactile = [t.copy() for t in self._donor_tactile]
        return bank

    def attach_swap_donor(
        self,
        donor_audio_seq: Sequence[np.ndarray],
        donor_tactile_seq: Sequence[np.ndarray] | None = None,
    ) -> None:
        self._donor_audio = [np.asarray(a, dtype=np.float32).reshape(MEL_BINS, 16).copy() for a in donor_audio_seq]
        if donor_tactile_seq is not None:
            self._donor_tactile = [
                np.asarray(t, dtype=np.float32).reshape(self.tactile_desc_dim).copy() for t in donor_tactile_seq
            ]

    def push_tick(
        self,
        audio_mel: np.ndarray | None,
        tactile_pads_or_desc: np.ndarray | torch.Tensor | None,
    ) -> None:
        if audio_mel is None:
            mel = np.full((MEL_BINS, 16), MEL_SILENCE_LOG10, dtype=np.float32)
        else:
            arr_a = np.asarray(audio_mel, dtype=np.float32)
            if arr_a.ndim == 3 and arr_a.shape[-1] == 1:
                arr_a = arr_a[..., 0]
            elif arr_a.ndim == 3 and arr_a.shape[0] == 1:
                arr_a = arr_a[0]
            mel = arr_a.reshape(MEL_BINS, 16).copy()

        if tactile_pads_or_desc is None:
            tdesc = np.zeros((self.tactile_desc_dim,), dtype=np.float32)
        else:
            arr_t = (
                tactile_pads_or_desc.detach().cpu().numpy()
                if isinstance(tactile_pads_or_desc, torch.Tensor)
                else np.asarray(tactile_pads_or_desc)
            )
            if arr_t.ndim == 1:
                if arr_t.size != self.tactile_desc_dim:
                    raise ValueError(
                        f"Tactile descriptor width {arr_t.size} != expected {self.tactile_desc_dim} ({self.num_tactile_pads} pads)"
                    )
                tdesc = arr_t.astype(np.float32).copy()
            else:
                tdesc = summarize_tactile_pads_to_descriptor(arr_t)
                if tdesc.size != self.tactile_desc_dim:
                    raise ValueError(
                        f"Tactile pad count mismatch: got descriptor {tdesc.size}D, expected {self.tactile_desc_dim}D"
                    )

        self._audio_raw.append(mel)
        self._tactile_raw.append(tdesc)

    def export_window(self, *, device: torch.device | str = "cpu") -> dict[str, torch.Tensor]:
        """Applies the configured causal intervention strictly inside the active 72-step window."""
        H = self.history_steps
        local_rng = np.random.default_rng((self._base_seed * 131 + len(self._audio_raw)) & 0xFFFFFFFF)
        aud_win, tac_win = intervene_raw_sensor_window(
            self._audio_raw,
            self._tactile_raw,
            intervention=self.intervention,
            window_limit=H,
            tactile_neutral_fn=lambda ref: np.zeros_like(ref),
            rng=local_rng,
            donor_audio=self._donor_audio,
            donor_tactile=self._donor_tactile,
        )

        ev_audio = np.full((H, MEL_BINS, 16), MEL_SILENCE_LOG10, dtype=np.float32)
        ev_tac = np.zeros((H, self.tactile_desc_dim), dtype=np.float32)
        ev_valid = np.zeros((H,), dtype=bool)
        ev_age = np.ones((H,), dtype=np.float32)

        span = len(aud_win)
        if span > 0:
            ev_audio[H - span :] = np.stack(aud_win, axis=0)
            ev_tac[H - span :] = np.stack(tac_win, axis=0)
            ev_valid[H - span :] = True
            ev_age[H - span :] = np.arange(span - 1, -1, -1, dtype=np.float32) / max(1.0, float(H - 1))

        return {
            "event_audio_seq": torch.from_numpy(ev_audio).unsqueeze(0).to(device=device),
            "event_tactile_seq": torch.from_numpy(ev_tac).unsqueeze(0).to(device=device),
            "event_valid_mask": torch.from_numpy(ev_valid).unsqueeze(0).to(device=device),
            "event_rel_age": torch.from_numpy(ev_age).unsqueeze(0).to(device=device),
        }


def _reconstruct_batch_mel_from_event_seq(ev_aud: torch.Tensor, num_cols: int) -> torch.Tensor:
    """Derives causal ``(B, 64, num_cols)`` spectrogram directly from intervened ``event_audio_seq`` ``(B, H, 64, 16)``."""
    # Each tick's newly arrived non-overlapping 33.33 ms slice is columns [8:16]
    B, H = int(ev_aud.shape[0]), int(ev_aud.shape[1])
    new_cols = ev_aud[:, :, :, 8:].permute(0, 2, 1, 3).reshape(B, MEL_BINS, H * 8)  # (B, 64, 576)
    if new_cols.shape[-1] >= num_cols:
        return new_cols[:, :, -num_cols:].contiguous()
    pad = torch.full((B, MEL_BINS, num_cols - new_cols.shape[-1]), MEL_SILENCE_LOG10, dtype=ev_aud.dtype, device=ev_aud.device)
    return torch.cat([pad, new_cols], dim=-1)


def apply_batch_intervention(
    batch: Mapping[str, Any],
    intervention: str,
    *,
    seed: int = 0,
) -> dict[str, Any]:
    """Applies counterfactual interventions across ALL audio & tactile pathways in a batch with zero bypass."""
    if intervention not in CAUSAL_INTERVENTIONS:
        raise ValueError(f"Unknown intervention {intervention!r}; expected {CAUSAL_INTERVENTIONS}")
    out = dict(batch)
    if intervention == "clean":
        return out

    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(seed))

    if intervention == "mute_audio":
        for ak in ("audio_mel", "audio_mel_pibe57", "pibe_mel_seq4", "audio_mel_ast200", "event_audio_seq"):
            if ak in out:
                out[ak] = torch.full_like(out[ak], MEL_SILENCE_LOG10)
    elif intervention == "mask_touch":
        for tk in ("tactile", "tactile_raw", "tactile_hist4"):
            if tk in out:
                out[tk] = torch.full_like(out[tk], 0.5)
        if "event_tactile_seq" in out:
            out["event_tactile_seq"] = torch.zeros_like(out["event_tactile_seq"])
    elif intervention == "delay_audio_4":
        if "event_audio_seq" in out:
            seq = out["event_audio_seq"]
            pad = torch.full_like(seq[:, :4], MEL_SILENCE_LOG10)
            delayed = torch.cat([pad, seq[:, :-4]], dim=1)
            out["event_audio_seq"] = delayed
            if "audio_mel" in out:
                out["audio_mel"] = delayed[:, -1:].clone()
            if "audio_mel_pibe57" in out:
                out["audio_mel_pibe57"] = _reconstruct_batch_mel_from_event_seq(delayed, 57)
            if "pibe_mel_seq4" in out:
                out["pibe_mel_seq4"] = torch.cat(
                    [torch.full_like(out["pibe_mel_seq4"][:, :1], MEL_SILENCE_LOG10), out["pibe_mel_seq4"][:, :-1]],
                    dim=1,
                )
            if "audio_mel_ast200" in out:
                m480 = _reconstruct_batch_mel_from_event_seq(delayed, 480)
                out["audio_mel_ast200"] = F.interpolate(m480, size=200, mode="linear", align_corners=False)
    elif intervention == "delay_touch_4":
        if "event_tactile_seq" in out:
            seq = out["event_tactile_seq"]
            out["event_tactile_seq"] = torch.cat([torch.zeros_like(seq[:, :4]), seq[:, :-4]], dim=1)
        if "tactile_hist4" in out:
            # 4-tick lag pushes current tactile_hist4 [-3,-2,-1,0] completely before current window -> earliest causal frame
            oldest = out["tactile_hist4"][:, :1]
            out["tactile_hist4"] = torch.full_like(out["tactile_hist4"], 0.5)
            for tk in ("tactile", "tactile_raw"):
                if tk in out:
                    out[tk] = oldest[:, 0].clone() if not torch.allclose(oldest[:, 0], out[tk]) else torch.full_like(out[tk], 0.5)
    elif intervention in ("swap_same", "swap_mismatch"):
        shift = 1 if intervention == "swap_same" else max(1, out["state"].shape[0] // 2)
        for k in (
            "audio_mel",
            "audio_mel_pibe57",
            "pibe_mel_seq4",
            "audio_mel_ast200",
            "event_audio_seq",
            "tactile",
            "tactile_raw",
            "tactile_hist4",
            "event_tactile_seq",
        ):
            if k in out:
                t_val = out[k]
                out[k] = torch.roll(t_val, shifts=shift, dims=0) if t_val.shape[0] > 1 else torch.flip(t_val, dims=[-1])
    elif intervention == "shuffle_history":
        if "event_audio_seq" in out:
            H = int(out["event_audio_seq"].shape[1])
            perm = torch.randperm(H, generator=gen).to(out["event_audio_seq"].device)
            shuf_aud = out["event_audio_seq"][:, perm]
            out["event_audio_seq"] = shuf_aud
            if "audio_mel" in out:
                out["audio_mel"] = shuf_aud[:, -1:].clone()
            if "audio_mel_pibe57" in out:
                out["audio_mel_pibe57"] = _reconstruct_batch_mel_from_event_seq(shuf_aud, 57)
            if "pibe_mel_seq4" in out:
                p4 = torch.randperm(out["pibe_mel_seq4"].shape[1], generator=gen).to(out["pibe_mel_seq4"].device)
                out["pibe_mel_seq4"] = out["pibe_mel_seq4"][:, p4]
            if "audio_mel_ast200" in out:
                m480 = _reconstruct_batch_mel_from_event_seq(shuf_aud, 480)
                out["audio_mel_ast200"] = F.interpolate(m480, size=200, mode="linear", align_corners=False)
            if "event_tactile_seq" in out:
                out["event_tactile_seq"] = out["event_tactile_seq"][:, perm]
        if "tactile_hist4" in out:
            pt4 = torch.randperm(out["tactile_hist4"].shape[1], generator=gen).to(out["tactile_hist4"].device)
            out["tactile_hist4"] = out["tactile_hist4"][:, pt4]
            if "tactile" in out:
                out["tactile"] = out["tactile_hist4"][:, -1].clone()
            if "tactile_raw" in out:
                out["tactile_raw"] = out["tactile_hist4"][:, -1].clone()
    elif intervention == "matched_energy_random":
        for k in (
            "event_audio_seq",
            "audio_mel",
            "audio_mel_pibe57",
            "pibe_mel_seq4",
            "audio_mel_ast200",
            "event_tactile_seq",
            "tactile",
            "tactile_raw",
            "tactile_hist4",
        ):
            if k in out:
                x = out[k]
                dims = (-2, -1) if x.ndim >= 3 else (-1,)
                mu = x.mean(dim=dims, keepdim=True)
                sd = x.std(dim=dims, keepdim=True)
                noise = torch.randn(x.shape, generator=gen, dtype=x.dtype).to(x.device)
                val = mu + sd.clamp_min(1e-6) * noise
                out[k] = val.clamp(0.0, 1.0) if k.startswith("tactile") else val
    return out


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
        self.audio_tick_net = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(4, 16),
            nn.SiLU(),
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(4, 32),
            nn.SiLU(),
            nn.AdaptiveAvgPool2d((2, 2)),
            nn.Flatten(),
            nn.Linear(32 * 4, half),
            nn.LayerNorm(half),
            nn.SiLU(),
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


class DecoupledSoftAlignHeads(nn.Module):
    """Training-only symmetric contrastive & predictive alignment heads stripped at deployment for 0x inference overhead."""

    def __init__(self, *, hidden_dim: int = 256, tactile_desc_dim: int = 16, temperature: float = 0.1) -> None:
        super().__init__()
        half = int(hidden_dim) // 2
        self.temperature = float(temperature)
        self.proj_vis = nn.Sequential(nn.Linear(hidden_dim, 128), nn.SiLU(), nn.Linear(128, 64))
        self.proj_sens = nn.Sequential(nn.Linear(half * 2, 128), nn.SiLU(), nn.Linear(128, 64))
        self.pred_next_mel = nn.Linear(hidden_dim, MEL_BINS)
        self.pred_next_tac = nn.Linear(hidden_dim, tactile_desc_dim)
        self.pred_onset = nn.Linear(hidden_dim, 1)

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
    ) -> dict[str, torch.Tensor]:
        fused = vis_state_feat + event_summary
        mel_pred = self.pred_next_mel(fused)
        tac_pred = self.pred_next_tac(fused)
        onset_logit = self.pred_onset(fused)

        if int(aux_next_tac.shape[-1]) != int(tac_pred.shape[-1]):
            raise ValueError(f"aux_next_tac dim {aux_next_tac.shape[-1]} != expected {tac_pred.shape[-1]}")

        loss_mel = F.smooth_l1_loss(mel_pred, (aux_next_mel + 4.0) / 4.0)
        loss_tac = F.smooth_l1_loss(tac_pred, aux_next_tac)
        loss_onset = F.binary_cross_entropy_with_logits(onset_logit, aux_onset)

        z_v = F.normalize(self.proj_vis(vis_state_feat), dim=-1)
        z_s = F.normalize(self.proj_sens(torch.cat([aud_last, tac_last], dim=-1)), dim=-1)
        if z_v.shape[0] >= 2:
            logits_v2s = (z_v @ z_s.T) / self.temperature
            logits_s2v = logits_v2s.T
            with torch.no_grad():
                eye_boost = torch.eye(z_v.shape[0], device=z_v.device) * 2.0
                sim_target = torch.softmax((z_s @ z_s.T) / 0.25 + eye_boost, dim=-1)
                sim_target_t = torch.softmax((z_v @ z_v.T) / 0.25 + eye_boost, dim=-1)
            loss_v2s = -(sim_target * F.log_softmax(logits_v2s, dim=-1)).sum(dim=-1).mean()
            loss_s2v = -(sim_target_t * F.log_softmax(logits_s2v, dim=-1)).sum(dim=-1).mean()
            loss_align = 0.5 * (loss_v2s + loss_s2v)
        else:
            loss_align = 1.0 - (z_v * z_s).sum(dim=-1).mean()

        total_aux = 0.15 * loss_align + 0.10 * (loss_mel + loss_tac) + 0.05 * loss_onset
        return {
            "aux_total": total_aux,
            "aux_align": loss_align.detach(),
            "aux_pred": (loss_mel + loss_tac).detach(),
            "aux_onset": loss_onset.detach(),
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
    min_resolution_px: int = MIN_RESOLUTION_PX


class _CompactConv2dStem(nn.Module):
    def __init__(self, in_chans: int, out_dim: int, *, source_name: str) -> None:
        super().__init__()
        self.source_name = source_name
        self.contract = ImageContract()
        self.net = nn.Sequential(
            nn.Conv2d(in_chans, 32, kernel_size=5, stride=2, padding=2),
            nn.GroupNorm(4, 32),
            nn.SiLU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(8, 64),
            nn.SiLU(),
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(8, 128),
            nn.SiLU(),
            nn.Conv2d(128, 128, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(8, 128),
            nn.SiLU(),
            nn.AdaptiveAvgPool2d((2, 2)),
            nn.Flatten(),
            nn.Linear(128 * 4, out_dim),
            nn.LayerNorm(out_dim),
            nn.SiLU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self.contract.validate_array(x, source=self.source_name)
        return self.net(x)


class EventMemoryFMPolicy(nn.Module):
    """Proposed Twin26 Omni-Modal Policy: >=224x224 Vision/Tactile + 3D + 72-step EventMemory + Decoupled SoftAlign FM."""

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

        s_mean = torch.zeros(config.state_dim) if state_mean is None else torch.as_tensor(state_mean, dtype=torch.float32)
        s_std = torch.ones(config.state_dim) if state_std is None else torch.as_tensor(state_std, dtype=torch.float32)
        self.register_buffer("state_mean", s_mean)
        self.register_buffer("state_std", s_std.clamp_min(1e-2))

        self.state_mlp = nn.Sequential(nn.Linear(config.state_dim, d), nn.LayerNorm(d), nn.SiLU())
        self.rgb_stem = _CompactConv2dStem(3, d, source_name="EventMemoryFM.rgb")
        self.tactile_stem = _CompactConv2dStem(3, d, source_name="EventMemoryFM.tactile")
        self.pc_mlp = nn.Sequential(
            nn.Linear(6, 64),
            nn.LayerNorm(64),
            nn.SiLU(),
            nn.Linear(64, d),
            nn.LayerNorm(d),
        )
        self.vis_state_fuse = nn.Sequential(
            nn.Linear(d * 4, d),
            nn.LayerNorm(d),
            nn.SiLU(),
        )
        self.event_memory = EventMemoryAggregator(
            hidden_dim=d,
            tactile_desc_dim=config.num_tactile_pads * 8,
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
            DecoupledSoftAlignHeads(hidden_dim=d, tactile_desc_dim=config.num_tactile_pads * 8)
            if config.soft_align
            else None
        )

    def strip_soft_align_heads(self) -> None:
        self.soft_align_heads = None

    def export_inference_state_dict(self) -> dict[str, torch.Tensor]:
        return {k: v for k, v in self.state_dict().items() if not k.startswith("soft_align_heads.")}

    def _encode_context(self, batch: Mapping[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        st = (batch["state"] - self.state_mean) / self.state_std
        st_tok = self.state_mlp(st)
        rgb_tok = self.rgb_stem(batch["primary_rgb"])

        tac = batch["tactile"]
        B, P = int(tac.shape[0]), int(tac.shape[1])
        if P != self.config.num_tactile_pads:
            raise ValueError(f"Expected {self.config.num_tactile_pads} tactile pads, got {P}")
        tac_tok = self.tactile_stem(tac.reshape(B * P, *tac.shape[2:])).reshape(B, P, -1).mean(dim=1)

        pc = batch["pointcloud"]
        if pc.shape[-1] < 6:
            pc = F.pad(pc, (0, 6 - pc.shape[-1]))
        pc_tok = self.pc_mlp(pc[..., :6]).amax(dim=1)

        vis_state = self.vis_state_fuse(torch.cat([st_tok, rgb_tok, tac_tok, pc_tok], dim=-1))
        event_tokens, ev_info = self.event_memory(
            event_audio_seq=batch["event_audio_seq"],
            event_tactile_seq=batch["event_tactile_seq"],
            event_valid_mask=batch["event_valid_mask"],
            event_rel_age=batch["event_rel_age"],
            visual_proprio_query=vis_state,
        )
        base_tokens = torch.stack([st_tok, rgb_tok, tac_tok, pc_tok, vis_state], dim=1)
        memory = torch.cat([base_tokens, event_tokens], dim=1)
        return memory, vis_state, ev_info

    def _velocity(self, x_tau: torch.Tensor, tau: torch.Tensor, memory: torch.Tensor) -> torch.Tensor:
        t_emb = self.time_mlp(tau.view(-1, 1)).unsqueeze(1)
        tgt = self.act_in(x_tau) + self.act_pos + t_emb
        h = self.decoder(tgt, memory)
        return self.act_out(h)

    def compute_loss(self, batch: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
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

        valid_step = (~is_pad).unsqueeze(-1).to(pred_v.dtype)
        ch_weights = self.action_layout.active_loss_weights(device=pred_v.device, dtype=pred_v.dtype).view(1, 1, -1)
        weights = valid_step * ch_weights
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
