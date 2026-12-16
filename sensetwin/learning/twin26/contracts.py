"""Canonical Twin26 resolution (>=224x224), timing (8/4 @ 30Hz), embodiment, ActionLayout & StrictFAST contracts."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Sequence

import numpy as np
import scipy.fft
import torch

# Robotiq 2F-85 four-bar linkage geometry (identical to sensetwin/robots/robotiq.py, kept IsaacLab-free for train-only hosts)
_ROBOTIQ_ARM_Y, _ROBOTIQ_ARM_Z, _ROBOTIQ_OFFSET = 0.037, 0.044, 0.0057
_ROBOTIQ_RADIUS = math.hypot(_ROBOTIQ_ARM_Y, _ROBOTIQ_ARM_Z)
_ROBOTIQ_PHASE = math.atan2(_ROBOTIQ_ARM_Z, _ROBOTIQ_ARM_Y)


def angle_for_width(width: torch.Tensor | float) -> torch.Tensor | float:
    if isinstance(width, torch.Tensor):
        return (torch.acos(((width - _ROBOTIQ_OFFSET) / _ROBOTIQ_RADIUS).clamp(-1.0, 1.0)) - _ROBOTIQ_PHASE).clamp(
            0.0, 0.8
        )
    return min(
        0.8,
        max(0.0, math.acos(max(-1.0, min(1.0, (float(width) - _ROBOTIQ_OFFSET) / _ROBOTIQ_RADIUS))) - _ROBOTIQ_PHASE),
    )


def width_for_angle(angle: torch.Tensor | float) -> torch.Tensor | float:
    if isinstance(angle, torch.Tensor):
        return _ROBOTIQ_OFFSET + _ROBOTIQ_ARM_Y * torch.cos(angle) - _ROBOTIQ_ARM_Z * torch.sin(angle)
    return _ROBOTIQ_OFFSET + _ROBOTIQ_ARM_Y * math.cos(float(angle)) - _ROBOTIQ_ARM_Z * math.sin(float(angle))

MIN_RESOLUTION_PX: int = 224
CANONICAL_CHUNK_SIZE: int = 8
CANONICAL_EXECUTE_STEPS: int = 4
CANONICAL_CONTROL_HZ: int = 30
VALID_ACTION_DIMS: tuple[int, ...] = (8, 14)


class ResolutionContractError(ValueError):
    """Raised whenever any Twin26 RGB, depth, tactile image, or crop falls below 224x224."""


class TimingContractError(ValueError):
    """Raised whenever action horizon, execution prefix, control rate, or action space violates Twin26 rules."""


class ActionDecodeError(ValueError):
    """Raised when autoregressive/tokenized action decoding produces an incomplete or invalid chunk."""


class DatasetContractError(ValueError):
    """Raised when a Twin26 dataset archive violates resolution, modality, round-trip, or split contracts."""


@dataclass(frozen=True, slots=True)
class ImageContract:
    """Enforces the Twin26 hard law: ``min(height, width) >= 224`` across RGB, depth, and optical tactile streams."""

    min_hw: tuple[int, int] = (MIN_RESOLUTION_PX, MIN_RESOLUTION_PX)

    def __post_init__(self) -> None:
        h, w = int(self.min_hw[0]), int(self.min_hw[1])
        if h < MIN_RESOLUTION_PX or w < MIN_RESOLUTION_PX:
            raise ResolutionContractError(
                f"Twin26 ImageContract forbids min_hw < ({MIN_RESOLUTION_PX}, {MIN_RESOLUTION_PX}); got ({h}, {w})"
            )

    def validate_hw(self, height: int, width: int, *, source: str = "image") -> tuple[int, int]:
        h, w = int(height), int(width)
        if h < self.min_hw[0] or w < self.min_hw[1]:
            raise ResolutionContractError(
                f"[{source}] spatial resolution ({h}x{w}) violates Twin26 minimum "
                f"({self.min_hw[0]}x{self.min_hw[1]}) hard contract"
            )
        return h, w

    def validate_wh(self, size_wh: Sequence[int], *, source: str = "image_wh") -> tuple[int, int]:
        if len(size_wh) != 2:
            raise ResolutionContractError(f"[{source}] expected (width, height) pair; got {tuple(size_wh)}")
        w, h = int(size_wh[0]), int(size_wh[1])
        self.validate_hw(h, w, source=source)
        return w, h

    def infer_hw(self, shape: Sequence[int], *, source: str = "tensor") -> tuple[int, int]:
        dims = tuple(int(d) for d in shape)
        if len(dims) < 2:
            raise ResolutionContractError(f"[{source}] cannot infer image (H, W) from 1D shape {dims}")
        if len(dims) == 2:
            return dims[0], dims[1]
        # Channel-last: (..., H, W, C) where C is small channel count (1..16)
        if dims[-1] <= 16 and (len(dims) == 3 or dims[-3] > 16 or dims[-2] > 16):
            return dims[-3], dims[-2]
        # Channel-first: (..., C, H, W) where C is small channel count (1..16)
        if dims[-3] <= 16:
            return dims[-2], dims[-1]
        return dims[-2], dims[-1]

    def validate_array(self, arr: np.ndarray | torch.Tensor, *, source: str = "image") -> tuple[int, int]:
        h, w = self.infer_hw(tuple(arr.shape), source=source)
        return self.validate_hw(h, w, source=source)

    def validate_crop(
        self,
        input_hw: tuple[int, int],
        *,
        crop_hw: tuple[int, int] | None = None,
        crop_ratio: float | None = None,
        source: str = "crop_transform",
    ) -> tuple[int, int]:
        in_h, in_w = self.validate_hw(input_hw[0], input_hw[1], source=f"{source}.input")
        if crop_hw is not None:
            eff_h, eff_w = int(crop_hw[0]), int(crop_hw[1])
        elif crop_ratio is not None:
            eff_h = int(np.floor(in_h * float(crop_ratio)))
            eff_w = int(np.floor(in_w * float(crop_ratio)))
        else:
            eff_h, eff_w = in_h, in_w
        return self.validate_hw(eff_h, eff_w, source=source)


@dataclass(frozen=True, slots=True)
class ActionContract:
    """Enforces Twin26 unified 30 Hz joint-absolute ``chunk_size=8, execute_steps=4`` timing."""

    action_dim: int
    chunk_size: int = CANONICAL_CHUNK_SIZE
    execute_steps: int = CANONICAL_EXECUTE_STEPS
    control_hz: int = CANONICAL_CONTROL_HZ
    space: str = "joint"
    representation: str = "absolute"
    allow_timing_ablation: bool = False

    def __post_init__(self) -> None:
        if int(self.action_dim) not in VALID_ACTION_DIMS:
            raise TimingContractError(
                f"Twin26 action_dim must be in {VALID_ACTION_DIMS} (8D single-arm or 14D bimanual); got {self.action_dim}"
            )
        if self.space != "joint" or self.representation != "absolute":
            raise TimingContractError(
                f"Twin26 canonical contract requires space='joint', representation='absolute'; "
                f"got ({self.space!r}, {self.representation!r})"
            )
        if int(self.control_hz) != CANONICAL_CONTROL_HZ and not self.allow_timing_ablation:
            raise TimingContractError(
                f"Twin26 control_hz must be {CANONICAL_CONTROL_HZ} Hz; got {self.control_hz}"
            )
        if not self.allow_timing_ablation:
            if int(self.chunk_size) != CANONICAL_CHUNK_SIZE:
                raise TimingContractError(
                    f"Twin26 requires chunk_size={CANONICAL_CHUNK_SIZE}; got {self.chunk_size}"
                )
            if int(self.execute_steps) != CANONICAL_EXECUTE_STEPS:
                raise TimingContractError(
                    f"Twin26 requires execute_steps={CANONICAL_EXECUTE_STEPS}; got {self.execute_steps}"
                )
        if int(self.chunk_size) < 1 or int(self.execute_steps) < 1 or int(self.execute_steps) > int(self.chunk_size):
            raise TimingContractError(
                f"Invalid chunk/execute pair: chunk_size={self.chunk_size}, execute_steps={self.execute_steps}"
            )

    @property
    def replan_hz(self) -> float:
        return float(self.control_hz) / float(self.execute_steps)

    def validate_chunk(self, chunk: np.ndarray | torch.Tensor, *, batch_size: int | None = None) -> None:
        shape = tuple(int(s) for s in chunk.shape)
        if len(shape) == 2:
            if shape != (self.chunk_size, self.action_dim):
                raise TimingContractError(
                    f"Expected unbatched action chunk ({self.chunk_size}, {self.action_dim}), got {shape}"
                )
        elif len(shape) == 3:
            if shape[1:] != (self.chunk_size, self.action_dim):
                raise TimingContractError(
                    f"Expected batched action chunk (B, {self.chunk_size}, {self.action_dim}), got {shape}"
                )
            if batch_size is not None and shape[0] != int(batch_size):
                raise TimingContractError(f"Expected batch_size={batch_size}, got {shape[0]}")
        else:
            raise TimingContractError(f"Action chunk must be 2D or 3D, got shape {shape}")

        if isinstance(chunk, torch.Tensor):
            finite = bool(torch.isfinite(chunk).all().item())
        else:
            finite = bool(np.isfinite(chunk).all())
        if not finite:
            raise TimingContractError("Predicted action chunk contains NaN or Inf values")


@dataclass(frozen=True, slots=True)
class ActionLayout:
    """Normalization & constant-channel guard preserving immobile channels (e.g. A05 constant 9mm left gripper)."""

    mean: tuple[float, ...]
    std: tuple[float, ...]
    low: tuple[float, ...]
    high: tuple[float, ...]
    constant_mask: tuple[bool, ...]
    constant_values: tuple[float, ...]
    min_std: float = 1e-2

    @property
    def action_dim(self) -> int:
        return len(self.mean)

    @staticmethod
    def gripper_channel_indices(action_dim: int) -> tuple[int, ...]:
        if int(action_dim) == 8:
            return (7,)
        if int(action_dim) == 14:
            return (6, 13)
        return ()

    @classmethod
    def from_actions(
        cls,
        actions: np.ndarray,
        *,
        constant_eps: float = 1e-6,
        min_std: float = 1e-2,
        gripper_min_std: float = 1e-3,
    ) -> "ActionLayout":
        arr = np.asarray(actions, dtype=np.float64)
        if arr.ndim == 3:
            arr = arr.reshape(-1, arr.shape[-1])
        if arr.ndim != 2 or arr.shape[0] == 0:
            raise ValueError(f"ActionLayout.from_actions expects non-empty (N, D) array, got {arr.shape}")
        if not np.isfinite(arr).all():
            raise ValueError("Cannot fit ActionLayout on non-finite actions")
        mean = arr.mean(axis=0)
        raw_std = arr.std(axis=0)
        low = arr.min(axis=0)
        high = arr.max(axis=0)
        span = high - low
        const_mask = (raw_std <= float(constant_eps)) | (span <= float(constant_eps))
        floor_vec = np.full(arr.shape[1], float(min_std), dtype=np.float64)
        for g_idx in cls.gripper_channel_indices(arr.shape[1]):
            floor_vec[g_idx] = min(float(min_std), float(gripper_min_std))
        safe_std = np.where(const_mask, 1.0, np.maximum(raw_std, floor_vec))
        const_vals = np.where(const_mask, np.median(arr, axis=0), mean)
        return cls(
            mean=tuple(float(x) for x in mean),
            std=tuple(float(x) for x in safe_std),
            low=tuple(float(x) for x in low),
            high=tuple(float(x) for x in high),
            constant_mask=tuple(bool(x) for x in const_mask),
            constant_values=tuple(float(x) for x in const_vals),
            min_std=float(min_std),
        )

    def active_loss_weights(self, *, device: torch.device | str = "cpu", dtype: torch.dtype = torch.float32) -> torch.Tensor:
        """Returns ``(D,)`` loss weights: ``0.0`` on constant channels (or ``1.0`` fallback if every channel is constant)."""
        active = [0.0 if is_const else 1.0 for is_const in self.constant_mask]
        if sum(active) == 0.0:
            active = [1.0] * self.action_dim
        return torch.tensor(active, device=device, dtype=dtype)

    def step_channel_loss_weights(
        self,
        is_pad: torch.Tensor,
        *,
        raw_actions: torch.Tensor | None = None,
        gripper_edge_boost: float = 3.0,
        gripper_edge_thresh_m: float = 0.0015,
        dtype: torch.dtype = torch.float32,
    ) -> torch.Tensor:
        """Returns ``(B, H, D)`` loss weights masking padded steps & constant channels while boosting gripper edges."""
        dev = is_pad.device
        valid_step = (~is_pad).unsqueeze(-1).to(device=dev, dtype=dtype)  # (B, H, 1)
        ch_w = self.active_loss_weights(device=dev, dtype=dtype).view(1, 1, -1)  # (1, 1, D)
        weights = valid_step * ch_w
        g_indices = [idx for idx in self.gripper_channel_indices(self.action_dim) if not self.constant_mask[idx]]
        if raw_actions is not None and g_indices and raw_actions.ndim == 3 and raw_actions.shape[1] >= 2:
            boost = torch.ones_like(weights)
            for g_idx in g_indices:
                g_seq = raw_actions[:, :, g_idx]  # (B, H)
                step_delta = torch.zeros_like(g_seq)
                step_delta[:, 1:] = (g_seq[:, 1:] - g_seq[:, :-1]).abs()
                step_delta[:, 0] = step_delta[:, 1]
                chunk_span = (g_seq.amax(dim=1, keepdim=True) - g_seq.amin(dim=1, keepdim=True))
                is_edge = (step_delta > float(gripper_edge_thresh_m)) | (chunk_span > float(gripper_edge_thresh_m * 1.5))
                boost[:, :, g_idx] = torch.where(
                    is_edge,
                    torch.full_like(g_seq, float(gripper_edge_boost), dtype=dtype),
                    torch.ones_like(g_seq, dtype=dtype),
                )
            weights = weights * boost
        return weights

    def normalize_numpy(self, actions: np.ndarray) -> np.ndarray:
        arr = np.asarray(actions, dtype=np.float32)
        mean = np.asarray(self.mean, dtype=np.float32)
        std = np.asarray(self.std, dtype=np.float32)
        const_mask = np.asarray(self.constant_mask, dtype=bool)
        norm = (arr - mean) / std
        if const_mask.any():
            norm = norm.copy()
            norm[..., const_mask] = 0.0
        return norm

    def denormalize_numpy(
        self,
        norm_actions: np.ndarray,
        *,
        clamp_range: bool = True,
        restore_constants: bool = True,
    ) -> np.ndarray:
        arr = np.asarray(norm_actions, dtype=np.float32)
        mean = np.asarray(self.mean, dtype=np.float32)
        std = np.asarray(self.std, dtype=np.float32)
        out = arr * std + mean
        if clamp_range:
            low = np.asarray(self.low, dtype=np.float32)
            high = np.asarray(self.high, dtype=np.float32)
            out = np.clip(out, low, high)
        if restore_constants and any(self.constant_mask):
            out = out.copy()
            cmask = np.asarray(self.constant_mask, dtype=bool)
            cvals = np.asarray(self.constant_values, dtype=np.float32)
            out[..., cmask] = cvals[cmask]
        return out

    def normalize_torch(self, actions: torch.Tensor) -> torch.Tensor:
        dev, dt = actions.device, actions.dtype
        mean = torch.tensor(self.mean, device=dev, dtype=dt)
        std = torch.tensor(self.std, device=dev, dtype=dt)
        norm = (actions - mean) / std
        if any(self.constant_mask):
            cmask = torch.tensor(self.constant_mask, device=dev, dtype=torch.bool)
            norm = torch.where(cmask, torch.zeros_like(norm), norm)
        return norm

    def denormalize_torch(
        self,
        norm_actions: torch.Tensor,
        *,
        clamp_range: bool = True,
        restore_constants: bool = True,
    ) -> torch.Tensor:
        dev, dt = norm_actions.device, norm_actions.dtype
        mean = torch.tensor(self.mean, device=dev, dtype=dt)
        std = torch.tensor(self.std, device=dev, dtype=dt)
        out = norm_actions * std + mean
        if clamp_range:
            low = torch.tensor(self.low, device=dev, dtype=dt)
            high = torch.tensor(self.high, device=dev, dtype=dt)
            out = torch.clamp(out, low, high)
        if restore_constants and any(self.constant_mask):
            cmask = torch.tensor(self.constant_mask, device=dev, dtype=torch.bool)
            cvals = torch.tensor(self.constant_values, device=dev, dtype=dt)
            out = torch.where(cmask, cvals, out)
        return out

    def roundtrip_max_error(self, actions: np.ndarray) -> float:
        raw = np.asarray(actions, dtype=np.float32)
        rec = self.denormalize_numpy(self.normalize_numpy(raw), clamp_range=True, restore_constants=True)
        return float(np.max(np.abs(rec - raw)))

    def to_dict(self) -> dict[str, Any]:
        return {
            "mean": list(self.mean),
            "std": list(self.std),
            "low": list(self.low),
            "high": list(self.high),
            "constant_mask": list(self.constant_mask),
            "constant_values": list(self.constant_values),
            "min_std": float(self.min_std),
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "ActionLayout":
        return cls(
            mean=tuple(float(x) for x in payload["mean"]),
            std=tuple(float(x) for x in payload["std"]),
            low=tuple(float(x) for x in payload["low"]),
            high=tuple(float(x) for x in payload["high"]),
            constant_mask=tuple(bool(x) for x in payload["constant_mask"]),
            constant_values=tuple(float(x) for x in payload["constant_values"]),
            min_std=float(payload.get("min_std", 1e-2)),
        )


class StrictFASTDecoder:
    """Exact DCT-quantized FAST action codec for RoboOmni / VLA models with zero-fallback refusal.

    Enforces exact ``chunk_size * action_dim`` quantized DCT coefficients (64 for 8D, 112 for 14D)
    before permitting ``eos_token_id`` and raises :class:`ActionDecodeError` on truncated/invalid outputs.
    """

    def __init__(
        self,
        *,
        action_dim: int,
        chunk_size: int = CANONICAL_CHUNK_SIZE,
        scale: float = 10.0,
        num_bins: int = 2048,
        token_offset: int = 151665,
        eos_token_id: int = 151645,
        layout: ActionLayout | None = None,
    ) -> None:
        if action_dim not in VALID_ACTION_DIMS:
            raise TimingContractError(f"StrictFASTDecoder requires action_dim in {VALID_ACTION_DIMS}, got {action_dim}")
        if chunk_size < 1:
            raise TimingContractError(f"chunk_size must be positive, got {chunk_size}")
        if num_bins < 32:
            raise ValueError(f"num_bins must be >= 32; got {num_bins}")
        if int(token_offset) <= int(eos_token_id) < int(token_offset) + int(num_bins):
            raise ValueError(
                f"eos_token_id ({eos_token_id}) must not overlap FAST bin token range "
                f"[{token_offset}, {token_offset + num_bins})"
            )
        self.action_dim = int(action_dim)
        self.chunk_size = int(chunk_size)
        self.expected_coeffs = self.chunk_size * self.action_dim
        self.scale = float(scale)
        self.num_bins = int(num_bins)
        self.zero_bin = self.num_bins // 2
        self.max_pos_bin = (self.num_bins - 1) - self.zero_bin
        self.token_offset = int(token_offset)
        self.eos_token_id = int(eos_token_id)
        self.layout = layout

    @property
    def valid_token_range(self) -> tuple[int, int]:
        return self.token_offset, self.token_offset + self.num_bins

    def allowed_next_token_mask(self, generated_action_tokens: Sequence[int], vocab_size: int) -> np.ndarray:
        """Grammar constraint mask for autoregressive decoding: blocks EOS until all ``H*D`` coefficients arrive."""
        lo, hi = self.valid_token_range
        if vocab_size <= max(hi - 1, self.eos_token_id):
            raise ValueError(f"vocab_size={vocab_size} too small for FAST range [{lo}, {hi}) and EOS={self.eos_token_id}")
        mask = np.zeros((vocab_size,), dtype=bool)
        if len(generated_action_tokens) < self.expected_coeffs:
            mask[lo:hi] = True
        else:
            mask[self.eos_token_id] = True
        return mask

    def encode_chunk(self, chunk: np.ndarray, *, include_eos: bool = True) -> list[int]:
        arr = np.asarray(chunk, dtype=np.float32)
        if arr.shape != (self.chunk_size, self.action_dim):
            raise ActionDecodeError(f"Expected ({self.chunk_size}, {self.action_dim}) chunk, got {arr.shape}")
        if not np.isfinite(arr).all():
            raise ActionDecodeError("Cannot FAST-encode non-finite action chunk")
        norm = self.layout.normalize_numpy(arr) if self.layout is not None else arr
        coeffs = scipy.fft.dct(norm, type=2, norm="ortho", axis=0)
        quant = np.rint(coeffs * self.scale).astype(np.int64)
        quant = np.clip(quant, -self.zero_bin, self.max_pos_bin)
        tokens = (quant.reshape(-1) + self.zero_bin + self.token_offset).tolist()
        if include_eos:
            tokens.append(self.eos_token_id)
        return [int(t) for t in tokens]

    def decode_with_bpe_tokenizer(self, token_ids: Sequence[int], fast_tokenizer: Any) -> np.ndarray:
        """Decodes official `physical-intelligence/fast` BPE action tokens (`151665..153712`) with zero-fallback refusal."""
        seq = [int(t) for t in token_ids]
        if not seq or seq[-1] != self.eos_token_id:
            raise ActionDecodeError("BPE FAST token sequence missing terminal EOS token (truncated generation refused)")
        action_toks = seq[:-1]
        if not action_toks:
            raise ActionDecodeError("Empty BPE FAST action token sequence before EOS")
        lo, hi = self.valid_token_range
        arr_tok = np.asarray(action_toks, dtype=np.int64)
        if bool(((arr_tok < lo) | (arr_tok >= hi)).any()):
            bad = arr_tok[(arr_tok < lo) | (arr_tok >= hi)][:4].tolist()
            raise ActionDecodeError(f"Out-of-range RoboOmni FAST BPE token(s) {bad}; expected [{lo}, {hi})")
        shifted = (arr_tok - self.token_offset).tolist()
        decoded = np.asarray(
            fast_tokenizer.decode([shifted], time_horizon=self.chunk_size, action_dim=self.action_dim),
            dtype=np.float32,
        )
        if decoded.ndim == 3 and decoded.shape[0] == 1:
            decoded = decoded[0]
        if decoded.shape != (self.chunk_size, self.action_dim) or not np.isfinite(decoded).all():
            raise ActionDecodeError(
                f"FAST BPE decode returned invalid chunk shape {decoded.shape} (expected {(self.chunk_size, self.action_dim)})"
            )
        if self.layout is not None:
            return self.layout.denormalize_numpy(decoded, clamp_range=True, restore_constants=True)
        return decoded

    def decode_tokens(self, tokens: Sequence[int]) -> np.ndarray:
        seq = [int(t) for t in tokens]
        if seq and seq[-1] == self.eos_token_id:
            seq = seq[:-1]
        if len(seq) != self.expected_coeffs:
            raise ActionDecodeError(
                f"StrictFASTDecoder expected exact {self.expected_coeffs} DCT tokens "
                f"({self.chunk_size}x{self.action_dim}), got {len(seq)} (refusing zero-fill fallback)"
            )
        lo, hi = self.valid_token_range
        arr_tok = np.asarray(seq, dtype=np.int64)
        if bool(((arr_tok < lo) | (arr_tok >= hi)).any()):
            bad = arr_tok[(arr_tok < lo) | (arr_tok >= hi)][:4].tolist()
            raise ActionDecodeError(f"Out-of-range FAST token(s) {bad}; expected [{lo}, {hi})")
        quant = (arr_tok - self.token_offset - self.zero_bin).astype(np.float32)
        coeffs = (quant / self.scale).reshape(self.chunk_size, self.action_dim)
        norm_rec = scipy.fft.idct(coeffs, type=2, norm="ortho", axis=0).astype(np.float32)
        if self.layout is not None:
            return self.layout.denormalize_numpy(norm_rec, clamp_range=True, restore_constants=True)
        return norm_rec


@dataclass(frozen=True, slots=True)
class EmbodimentCodec:
    """Unified Sim <-> Policy <-> Real state/action & sensor topology codec."""

    name: str
    robot_mode: str
    state_dim: int
    sim_raw_state_dim: int
    action_dim: int
    cameras: tuple[str, ...]
    tactile_pads: tuple[str, ...]
    gripper_max_width_m: float
    n0_joint_delta_mask: tuple[bool, ...]

    def sim_state_to_policy_state(self, raw_state: np.ndarray | torch.Tensor) -> np.ndarray | torch.Tensor:
        raise NotImplementedError

    def policy_action_to_sim_target(self, policy_action: np.ndarray | torch.Tensor) -> np.ndarray | torch.Tensor:
        raise NotImplementedError


class FrankaFR3Codec(EmbodimentCodec):
    """Single-arm Franka FR3 (7-DoF) + Robotiq 2F-85 (`width_m` in `[0, 0.085]`) + D405 + Dual XenseWS."""

    def __init__(self) -> None:
        super().__init__(
            name="franka_fr3",
            robot_mode="franka_robotiq",
            state_dim=8,
            sim_raw_state_dim=22,
            action_dim=8,
            cameras=("scene", "wrist"),
            tactile_pads=("pad_left", "pad_right"),
            gripper_max_width_m=0.085,
            n0_joint_delta_mask=(True,) * 7 + (False,),
        )

    def sim_state_to_policy_state(self, raw_state: np.ndarray | torch.Tensor) -> np.ndarray | torch.Tensor:
        if isinstance(raw_state, torch.Tensor):
            if raw_state.shape[-1] == 8:
                return raw_state.clone()
            if raw_state.shape[-1] != 22:
                raise ValueError(f"Franka raw sim state expects 22D (or already-decoded 8D), got {tuple(raw_state.shape)}")
            out = raw_state[..., :8].clone()
            out[..., 7] = (width_for_angle(out[..., 7]) * 2.0).clamp(0.0, self.gripper_max_width_m)
            return out
        arr = np.asarray(raw_state, dtype=np.float32)
        if arr.shape[-1] == 8:
            return arr.copy()
        if arr.shape[-1] != 22:
            raise ValueError(f"Franka raw sim state expects 22D (or already-decoded 8D), got {arr.shape}")
        out = arr[..., :8].copy()
        angles = torch.as_tensor(out[..., 7], dtype=torch.float32)
        out[..., 7] = (width_for_angle(angles) * 2.0).clamp(0.0, self.gripper_max_width_m).numpy()
        return out

    def policy_action_to_sim_target(self, policy_action: np.ndarray | torch.Tensor) -> np.ndarray | torch.Tensor:
        if isinstance(policy_action, torch.Tensor):
            if policy_action.shape[-1] != 8:
                raise ValueError(f"Franka policy action expects 8D, got {tuple(policy_action.shape)}")
            out = policy_action.clone()
            half_w = (out[..., 7].clamp(0.0, self.gripper_max_width_m)) * 0.5
            out[..., 7] = angle_for_width(half_w)
            return out
        arr = np.asarray(policy_action, dtype=np.float32).copy()
        if arr.shape[-1] != 8:
            raise ValueError(f"Franka policy action expects 8D, got {arr.shape}")
        half_w = torch.as_tensor(np.clip(arr[..., 7], 0.0, self.gripper_max_width_m) * 0.5, dtype=torch.float32)
        arr[..., 7] = angle_for_width(half_w).numpy()
        return arr


class PiperBimanualCodec(EmbodimentCodec):
    """Bimanual AgileX PiPER / ALOHA-2 (`2 x (6-DoF + gripper) = 14D`) + Dual Wrist + Scene + Quad NeoteAI/Xense pads."""

    def __init__(self) -> None:
        super().__init__(
            name="piper_neote",
            robot_mode="aloha_bimanual",
            state_dim=14,
            sim_raw_state_dim=40,
            action_dim=14,
            cameras=("scene", "wrist_left", "wrist_right"),
            tactile_pads=("left_pad_left", "left_pad_right", "right_pad_left", "right_pad_right"),
            gripper_max_width_m=0.072,
            n0_joint_delta_mask=(True,) * 6 + (False,) + (True,) * 6 + (False,),
        )

    def sim_state_to_policy_state(self, raw_state: np.ndarray | torch.Tensor) -> np.ndarray | torch.Tensor:
        if isinstance(raw_state, torch.Tensor):
            if raw_state.shape[-1] == 14:
                return raw_state.clone()
            if raw_state.shape[-1] != 40:
                raise ValueError(f"Bimanual raw sim state expects 40D (or 14D), got {tuple(raw_state.shape)}")
            lead = raw_state.shape[:-1]
            return raw_state.reshape(*lead, 2, 20)[..., :, :7].reshape(*lead, 14).clone()
        arr = np.asarray(raw_state, dtype=np.float32)
        if arr.shape[-1] == 14:
            return arr.copy()
        if arr.shape[-1] != 40:
            raise ValueError(f"Bimanual raw sim state expects 40D (or 14D), got {arr.shape}")
        lead = arr.shape[:-1]
        return arr.reshape(*lead, 2, 20)[..., :, :7].reshape(*lead, 14).copy()

    def policy_action_to_sim_target(self, policy_action: np.ndarray | torch.Tensor) -> np.ndarray | torch.Tensor:
        if isinstance(policy_action, torch.Tensor):
            if policy_action.shape[-1] != 14:
                raise ValueError(f"Bimanual policy action expects 14D, got {tuple(policy_action.shape)}")
            return policy_action.clone()
        arr = np.asarray(policy_action, dtype=np.float32).copy()
        if arr.shape[-1] != 14:
            raise ValueError(f"Bimanual policy action expects 14D, got {arr.shape}")
        return arr


FRANKA_CODEC = FrankaFR3Codec()
PIPER_BIMANUAL_CODEC = PiperBimanualCodec()


def codec_for_robot_mode(robot_mode: str) -> EmbodimentCodec:
    key = str(robot_mode).lower().strip()
    if key in ("franka_robotiq", "franka", "franka_fr3", "single_arm"):
        return FRANKA_CODEC
    if key in ("aloha_bimanual", "aloha2", "aloha", "piper", "piper_neote", "bimanual"):
        return PIPER_BIMANUAL_CODEC
    raise ValueError(f"Unknown Twin26 robot_mode {robot_mode!r}")
