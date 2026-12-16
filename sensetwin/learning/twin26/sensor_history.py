"""Causal sensor windows and matched perturbations for training and rollouts."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from sensetwin.envs.sim2real_bench.collector_audio_mel import (
    MEL_BINS,
    MEL_SILENCE_LOG10,
)
from sensetwin.learning.twin26.contracts import (
    ImageContract,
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
