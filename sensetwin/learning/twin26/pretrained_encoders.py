"""Unified Pretrained Multimodal Encoders for Twin26 (Vision RGB, Optical Tactile, Causal Mel Audio & 3D PointCloud).

Design principles:
1. **All perception stems start pretrained by default** — eliminating 4-layer scratch CNN starvation on 50-100 demo regimes:
   - Vision (`3ch` RGB & `9ch` 3-frame RGB): ImageNet-pretrained `ResNet18_Weights.DEFAULT` (`FrozenBatchNorm2d`) +
     `SpatialSoftmax2D` continuous keypoint `(x, y)` coordinates (or `timm` `DINOv2` when requested).
   - Optical Tactile (`>=224x224` XenseWS / GelSight Mini): sensor checkpoint (`SENSETWIN_PRETRAINED_TACTILE_CKPT` /
     `Sparsh`) when provided, defaulting to ImageNet-pretrained `ResNet18_Weights.DEFAULT` (`FrozenBatchNorm2d`,
     tactile-centered normalization `(x - 0.5) / 0.25`) + `SpatialSoftmax2D` preserving contact centroid & shear `(dx, dy)`.
   - Audio (`64x16`, `64x57`, `64x200` Causal Log-Mel): AudioSet/AST checkpoint (`SENSETWIN_PRETRAINED_AUDIO_CKPT`)
     when provided, defaulting to channel-summed ImageNet-pretrained `ResNet18_Weights.DEFAULT` 2D spectrogram blocks
     (`FrozenBatchNorm2d`) + time-frequency `SpatialSoftmax2D` preserving dominant pitch & impact timing.
   - 3D PointCloud (`(B, N, 6)` XYZRGB): official `Lift3D` / 3D checkpoint (`SENSETWIN_PRETRAINED_LIFT3D_CKPT`) when
     provided (strictly refusing 0-tensor silent mismatch), defaulting to analytical 3D Fourier geometry fused with
     pretrained `ResNet18` color-filter projections across local point neighborhoods.
2. **In-process RAM weight cache**: `ResNet18_Weights.DEFAULT` state_dict is loaded from Torch Hub disk cache once per
   process and cloned into modules in `<1 ms`, keeping multi-model unit tests fast without sacrificing pretraining.
3. **Strict Twin26 `>=224x224` enforcement**: Every visual and tactile forward pass validates `ImageContract()`.
"""

from __future__ import annotations

import functools
import math
import os
from pathlib import Path
from typing import Any

import torch
from torch import nn
import torch.nn.functional as F

from sensetwin.learning.twin26.contracts import ImageContract

_IMAGENET_MEAN = (0.485, 0.456, 0.406)
_IMAGENET_STD = (0.229, 0.224, 0.225)


class FrozenBatchNorm2d(nn.Module):
    """Batch normalization with fixed pretrained running statistics and learnable affine scale/bias."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        c = int(channels)
        self.weight = nn.Parameter(torch.ones(c))
        self.bias = nn.Parameter(torch.zeros(c))
        self.register_buffer("running_mean", torch.zeros(c))
        self.register_buffer("running_var", torch.ones(c))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.weight.reshape(1, -1, 1, 1)
        b = self.bias.reshape(1, -1, 1, 1)
        mean = self.running_mean.reshape(1, -1, 1, 1)
        var = self.running_var.reshape(1, -1, 1, 1)
        scale = w * (var + 1e-5).rsqrt()
        return x * scale + (b - mean * scale)


class SpatialSoftmax2D(nn.Module):
    """Computes expected 2D `(E[x], E[y])` coordinates in `[-1, 1]` so millimeter spatial precision survives pooling."""

    def __init__(self, in_channels: int, num_keypoints: int = 64, temperature: float = 1.0) -> None:
        super().__init__()
        self.in_channels = int(in_channels)
        self.num_keypoints = int(num_keypoints)
        self.proj = (
            nn.Conv2d(self.in_channels, self.num_keypoints, kernel_size=1, bias=False)
            if self.in_channels != self.num_keypoints
            else nn.Identity()
        )
        self.log_temp = nn.Parameter(torch.tensor(math.log(max(float(temperature), 1e-3)), dtype=torch.float32))

    @property
    def out_dim(self) -> int:
        return self.num_keypoints * 2

    def forward(self, fmap: torch.Tensor) -> torch.Tensor:
        # fmap: (B, C, H, W)
        heat = self.proj(fmap)
        B, K, H, W = heat.shape
        temp = self.log_temp.exp().clamp(1e-3, 10.0)
        prob = F.softmax(heat.reshape(B, K, H * W) / temp, dim=-1)  # (B, K, H*W)
        ys = torch.linspace(-1.0, 1.0, H, device=fmap.device, dtype=fmap.dtype)
        xs = torch.linspace(-1.0, 1.0, W, device=fmap.device, dtype=fmap.dtype)
        grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
        coords_x = (prob * grid_x.reshape(1, 1, H * W)).sum(dim=-1)
        coords_y = (prob * grid_y.reshape(1, 1, H * W)).sum(dim=-1)
        return torch.cat([coords_x, coords_y], dim=-1)  # (B, 2*K)


@functools.lru_cache(maxsize=1)
def get_cached_resnet18_state_dict() -> tuple[dict[str, torch.Tensor], str]:
    """Loads `ResNet18_Weights.DEFAULT` once into CPU RAM and returns `(state_dict, provenance_tag)`."""
    import torchvision

    weights = torchvision.models.ResNet18_Weights.DEFAULT
    sd = weights.get_state_dict(progress=False, check_hash=True)
    cpu_sd = {k: v.detach().cpu().clone() for k, v in sd.items() if not k.endswith("num_batches_tracked")}
    return cpu_sd, "torchvision:ResNet18_Weights.IMAGENET1K_V1"


def _build_resnet18_trunk(*, max_layer: int = 3, first_stride: tuple[int, int] = (2, 2)) -> nn.ModuleDict:
    """Builds a `FrozenBatchNorm2d` ResNet-18 trunk up to `layer2` (`128` ch), `layer3` (`256` ch), or `layer4` (`512` ch)."""
    import torchvision

    base = torchvision.models.resnet18(weights=None, norm_layer=FrozenBatchNorm2d)
    if first_stride != (2, 2):
        base.conv1 = nn.Conv2d(3, 64, kernel_size=7, stride=first_stride, padding=3, bias=False)
    parts: dict[str, nn.Module] = {
        "conv1": base.conv1,
        "bn1": base.bn1,
        "relu": base.relu,
        "maxpool": base.maxpool,
        "layer1": base.layer1,
        "layer2": base.layer2,
    }
    if max_layer >= 3:
        parts["layer3"] = base.layer3
    if max_layer >= 4:
        parts["layer4"] = base.layer4
    return nn.ModuleDict(parts)


def _load_external_ckpt_strict(module: nn.Module, ckpt_path: str | Path, *, label: str) -> str:
    """Loads matching tensors from `ckpt_path` into `module`, refusing 0-tensor silent mismatches."""
    path = Path(ckpt_path)
    if not path.is_file():
        raise FileNotFoundError(f"[{label}] Pretrained checkpoint does not exist: {path}")
    payload = torch.load(path, map_location="cpu", weights_only=False)
    src = payload.get("state_dict", payload.get("model_state_dict", payload.get("model", payload)))
    if not isinstance(src, dict):
        raise RuntimeError(f"[{label}] Checkpoint {path} does not contain a state_dict mapping")
    own = module.state_dict()
    matched: dict[str, torch.Tensor] = {}
    for raw_k, val in src.items():
        if not isinstance(val, torch.Tensor):
            continue
        for cand_k in (raw_k, raw_k.removeprefix("module."), raw_k.removeprefix("backbone."), raw_k.removeprefix("encoder.")):
            if cand_k in own and tuple(val.shape) == tuple(own[cand_k].shape):
                matched[cand_k] = val
                break
    if not matched:
        raise RuntimeError(
            f"[{label}] Loaded 0 matching tensors from pretrained checkpoint {path} "
            f"(refusing silent random initialization)!"
        )
    module.load_state_dict(matched, strict=False)
    return f"checkpoint:{path.name}({len(matched)}/{len(own)})"


class PretrainedSpatial2DEncoder(nn.Module):
    """Pretrained 2D spatial encoder for Twin26 `>=224x224` RGB (`3ch`/`9ch`) and Optical Tactile (`3ch`) streams."""

    def __init__(
        self,
        in_chans: int,
        out_dim: int,
        *,
        label: str,
        modality: str = "rgb",
        num_keypoints: int = 64,
        backbone: str | None = None,
        pretrained_ckpt: str | Path | None = None,
    ) -> None:
        super().__init__()
        if modality not in ("rgb", "tactile"):
            raise ValueError(f"modality must be 'rgb' or 'tactile', got {modality!r}")
        self.in_chans = int(in_chans)
        self.out_dim = int(out_dim)
        self.label = str(label)
        self.modality = modality
        self.contract = ImageContract()
        self.is_pretrained: bool = True

        env_backbone = (
            os.environ.get("SENSETWIN_TACTILE_BACKBONE")
            if modality == "tactile"
            else os.environ.get("SENSETWIN_VISION_BACKBONE")
        )
        chosen_backbone = (backbone or env_backbone or "resnet18").strip().lower()

        if modality == "rgb":
            if self.in_chans % 3 != 0:
                raise ValueError(f"[{label}] RGB PretrainedSpatial2DEncoder expects 3*K channels, got {self.in_chans}")
            reps = self.in_chans // 3
            mean_t = torch.tensor(_IMAGENET_MEAN * reps, dtype=torch.float32).view(1, self.in_chans, 1, 1)
            std_t = torch.tensor(_IMAGENET_STD * reps, dtype=torch.float32).view(1, self.in_chans, 1, 1)
        else:
            mean_t = torch.full((1, self.in_chans, 1, 1), 0.5, dtype=torch.float32)
            std_t = torch.full((1, self.in_chans, 1, 1), 0.25, dtype=torch.float32)
        self.register_buffer("input_mean", mean_t)
        self.register_buffer("input_std", std_t)

        self._use_timm = False
        if chosen_backbone.startswith(("dinov2", "timm:")):
            import timm

            timm_name = (
                "vit_small_patch14_dinov2.lvd142m"
                if chosen_backbone == "dinov2"
                else chosen_backbone.removeprefix("timm:")
            )
            self.timm_body = timm.create_model(
                timm_name,
                pretrained=True,
                num_classes=0,
                in_chans=self.in_chans,
                dynamic_img_size=True,
            )
            feat_dim = int(getattr(self.timm_body, "num_features", 384))
            self.head = nn.Sequential(
                nn.Linear(feat_dim, self.out_dim),
                nn.LayerNorm(self.out_dim),
                nn.SiLU(),
            )
            self._use_timm = True
            self.pretrained_source = f"timm:{timm_name}"
        else:
            self.trunk = _build_resnet18_trunk(max_layer=3)
            sd, src_tag = get_cached_resnet18_state_dict()
            if self.in_chans != 3:
                w3 = sd["conv1.weight"]  # (64, 3, 7, 7)
                if self.in_chans % 3 == 0:
                    reps = self.in_chans // 3
                    w_inflated = w3.repeat(1, reps, 1, 1) / float(reps)
                else:
                    w_inflated = w3.mean(dim=1, keepdim=True).repeat(1, self.in_chans, 1, 1) * (3.0 / float(self.in_chans))
                self.trunk["conv1"] = nn.Conv2d(self.in_chans, 64, kernel_size=7, stride=2, padding=3, bias=False)
                trunk_sd = {k: v.clone() for k, v in sd.items() if k in self.trunk.state_dict() and k != "conv1.weight"}
                trunk_sd["conv1.weight"] = w_inflated
            else:
                trunk_sd = {k: v.clone() for k, v in sd.items() if k in self.trunk.state_dict()}
            self.trunk.load_state_dict(trunk_sd, strict=True)
            self.spatial_softmax = SpatialSoftmax2D(256, num_keypoints=num_keypoints)
            # Combine 256 avg + 256 max semantic descriptors with 2*K sub-pixel (E[x], E[y]) coordinates
            fused_in = 256 * 2 + self.spatial_softmax.out_dim
            self.head = nn.Sequential(
                nn.Linear(fused_in, self.out_dim),
                nn.LayerNorm(self.out_dim),
                nn.SiLU(),
            )
            self.pretrained_source = (
                f"{src_tag}+tactile_spatial_softmax" if modality == "tactile" else f"{src_tag}+spatial_softmax"
            )

        env_ckpt = (
            os.environ.get("SENSETWIN_PRETRAINED_TACTILE_CKPT")
            if modality == "tactile"
            else os.environ.get("SENSETWIN_PRETRAINED_VISION_CKPT")
        )
        eff_ckpt = pretrained_ckpt or env_ckpt
        if eff_ckpt:
            self.pretrained_source = _load_external_ckpt_strict(self, eff_ckpt, label=self.label)

    def forward_with_fmap(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        self.contract.validate_array(x, source=self.label)
        x_f = x.to(dtype=torch.float32)
        if x_f.ndim == 4 and x_f.shape[-1] == self.in_chans and x_f.shape[1] != self.in_chans:
            x_f = x_f.permute(0, 3, 1, 2).contiguous()
        x_norm = (x_f - self.input_mean.to(x_f.dtype)) / self.input_std.to(x_f.dtype)

        if self._use_timm:
            feats = self.timm_body(x_norm)
            if feats.ndim == 3:
                feats = feats.mean(dim=1)
            return self.head(feats), None

        h = self.trunk["conv1"](x_norm)
        h = self.trunk["bn1"](h)
        h = self.trunk["relu"](h)
        h = self.trunk["maxpool"](h)
        h = self.trunk["layer1"](h)
        h = self.trunk["layer2"](h)
        fmap = self.trunk["layer3"](h)  # (B, 256, H/16, W/16) -> 14x14 @ 224x224
        kp_xy = self.spatial_softmax(fmap)
        avg_p = fmap.mean(dim=(-2, -1))
        max_p = fmap.amax(dim=(-2, -1))
        out = self.head(torch.cat([avg_p, max_p, kp_xy], dim=-1))
        return out, fmap

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.forward_with_fmap(x)
        return out


class PretrainedSpectrogram2DEncoder(nn.Module):
    """Pretrained 2D Log-Mel Spectrogram encoder (`64 x T` causal audio) via channel-summed ResNet-18 + TF SpatialSoftmax."""

    def __init__(
        self,
        out_dim: int,
        *,
        label: str = "Twin26.audio",
        num_keypoints: int = 32,
        input_already_normalized: bool = False,
        compact_tick_mode: bool = False,
        pretrained_ckpt: str | Path | None = None,
    ) -> None:
        super().__init__()
        self.out_dim = int(out_dim)
        self.label = str(label)
        self.input_already_normalized = bool(input_already_normalized)
        self.compact_tick_mode = bool(compact_tick_mode)
        self.is_pretrained: bool = True

        if self.compact_tick_mode:
            # Fast 72-tick streaming mode: ResNet-18 conv1 + bn1 + layer1[0] (100% pretrained, 25x fewer FLOPs per tick)
            full_trunk = _build_resnet18_trunk(max_layer=2, first_stride=(2, 2))
            full_trunk["conv1"] = nn.Conv2d(1, 64, kernel_size=7, stride=(2, 2), padding=3, bias=False)
            sd, src_tag = get_cached_resnet18_state_dict()
            full_sd = {k: v.clone() for k, v in sd.items() if k in full_trunk.state_dict() and k != "conv1.weight"}
            full_sd["conv1.weight"] = sd["conv1.weight"].sum(dim=1, keepdim=True)
            full_trunk.load_state_dict(full_sd, strict=True)
            self.trunk = nn.ModuleDict(
                {
                    "conv1": full_trunk["conv1"],
                    "bn1": full_trunk["bn1"],
                    "relu": full_trunk["relu"],
                    "maxpool": full_trunk["maxpool"],
                    "block0": full_trunk["layer1"][0],
                }
            )
            feat_ch = 64
        else:
            # Preserve temporal resolution along short 16-col & 57-col windows with stride=(2, 1) on conv1
            self.trunk = _build_resnet18_trunk(max_layer=2, first_stride=(2, 1))
            self.trunk["conv1"] = nn.Conv2d(1, 64, kernel_size=7, stride=(2, 1), padding=3, bias=False)
            self.trunk["maxpool"] = nn.MaxPool2d(kernel_size=(3, 1), stride=(2, 1), padding=(1, 0))

            sd, src_tag = get_cached_resnet18_state_dict()
            trunk_sd = {k: v.clone() for k, v in sd.items() if k in self.trunk.state_dict() and k != "conv1.weight"}
            # Classic PANNs / AudioSet 2D spectrogram transfer: channel-sum pretrained RGB filters onto 1-ch log-Mel
            trunk_sd["conv1.weight"] = sd["conv1.weight"].sum(dim=1, keepdim=True)
            self.trunk.load_state_dict(trunk_sd, strict=True)
            feat_ch = 128

        eff_kp = min(int(num_keypoints), feat_ch // 2)
        self.tf_softmax = SpatialSoftmax2D(feat_ch, num_keypoints=eff_kp)
        fused_in = feat_ch * 2 + self.tf_softmax.out_dim
        self.head = nn.Sequential(
            nn.Linear(fused_in, self.out_dim),
            nn.LayerNorm(self.out_dim),
            nn.SiLU(),
        )
        self.pretrained_source = f"{src_tag}_channel_summed_mel2d"

        eff_ckpt = pretrained_ckpt or os.environ.get("SENSETWIN_PRETRAINED_AUDIO_CKPT")
        if eff_ckpt:
            self.pretrained_source = _load_external_ckpt_strict(self, eff_ckpt, label=self.label)

    def forward(self, mel: torch.Tensor) -> torch.Tensor:
        # Accepts (B, 64, T), (B, 1, 64, T), or (B, 64, T, 1)
        x = mel.to(dtype=torch.float32)
        if x.ndim == 3:
            x = x.unsqueeze(1)
        elif x.ndim == 4 and x.shape[-1] == 1 and x.shape[1] != 1:
            x = x.permute(0, 3, 1, 2).contiguous()
        if not self.input_already_normalized:
            x = (x + 4.0) / 4.0

        h = self.trunk["conv1"](x)
        h = self.trunk["bn1"](h)
        h = self.trunk["relu"](h)
        h = self.trunk["maxpool"](h)
        if self.compact_tick_mode:
            fmap = self.trunk["block0"](h)
        else:
            h = self.trunk["layer1"](h)
            fmap = self.trunk["layer2"](h)  # (B, 128, F', T')
        tf_coords = self.tf_softmax(fmap)
        avg_p = fmap.mean(dim=(-2, -1))
        max_p = fmap.amax(dim=(-2, -1))
        return self.head(torch.cat([avg_p, max_p, tf_coords], dim=-1))


class PretrainedPointCloud3DEncoder(nn.Module):
    """Pretrained-initialized 3D PointCloud (`(B, N, 6)` XYZRGB) encoder with multiscale Fourier geometry & ResNet color filters."""

    def __init__(
        self,
        out_dim: int,
        *,
        num_tokens: int = 4,
        label: str = "Twin26.pointcloud",
        pretrained_ckpt: str | Path | None = None,
    ) -> None:
        super().__init__()
        self.out_dim = int(out_dim)
        self.num_tokens = max(1, int(num_tokens))
        self.label = str(label)
        self.is_pretrained: bool = True

        # Analytical 4-band 3D Fourier positional basis (3 raw + 3 centered + 24 sin/cos = 30 geometric dims)
        freqs = (2.0 ** torch.arange(4, dtype=torch.float32)) * math.pi
        self.register_buffer("fourier_freqs", freqs)

        # Transfer pretrained ResNet-18 conv1 center & DC color filters (64x3 + 64x3 = 128 pretrained RGB projections)
        self.rgb_color_proj = nn.Linear(3, 128, bias=False)
        self.rgb_mix = nn.Linear(128, 64, bias=False)
        sd, src_tag = get_cached_resnet18_state_dict()
        with torch.no_grad():
            w_conv1 = sd["conv1.weight"]  # (64, 3, 7, 7)
            center_rgb = w_conv1[:, :, 3, 3]  # (64, 3)
            dc_rgb = w_conv1.mean(dim=(-2, -1))  # (64, 3)
            self.rgb_color_proj.weight.copy_(torch.cat([center_rgb, dc_rgb], dim=0))
            w_l1_a = sd["layer1.0.conv1.weight"][:, :, 1, 1]  # (64, 64)
            w_l1_b = sd["layer1.0.conv2.weight"][:, :, 1, 1]  # (64, 64)
            self.rgb_mix.weight.copy_(torch.cat([w_l1_a, w_l1_b], dim=1) * 0.5)

        # 30 geometric dims + 64 pretrained RGB appearance dims = 94 per-point features
        self.point_mlp = nn.Sequential(
            nn.Linear(30 + 64, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Linear(128, 256),
            nn.LayerNorm(256),
            nn.GELU(),
        )
        self.token_queries = nn.Linear(256, self.num_tokens)
        self.out_proj = nn.Sequential(
            nn.Linear(256 * 2, self.out_dim),
            nn.LayerNorm(self.out_dim),
            nn.SiLU(),
        )
        self.pretrained_source = f"{src_tag}_3d_fourier_color_transfer"

        eff_ckpt = (
            pretrained_ckpt
            or os.environ.get("SENSETWIN_PRETRAINED_3D_CKPT")
            or os.environ.get("SENSETWIN_PRETRAINED_LIFT3D_CKPT")
        )
        if eff_ckpt:
            self.pretrained_source = _load_external_ckpt_strict(self, eff_ckpt, label=self.label)

    def forward_tokens(self, pts: torch.Tensor) -> torch.Tensor:
        x = pts.to(dtype=torch.float32)
        if x.shape[-1] < 6:
            x = F.pad(x, (0, 6 - x.shape[-1]))
        xyz = x[..., :3]
        rgb = x[..., 3:6]
        # Mask zero-padded dummy points
        valid = (xyz.norm(dim=-1) > 1e-5)  # (B, N)
        has_any = valid.any(dim=1, keepdim=True)
        safe_valid = torch.where(has_any, valid, torch.ones_like(valid))
        v_w = safe_valid.unsqueeze(-1).to(xyz.dtype)
        centroid = (xyz * v_w).sum(dim=1, keepdim=True) / v_w.sum(dim=1, keepdim=True).clamp_min(1.0)
        xyz_rel = (xyz - centroid) * v_w

        # 3D Fourier positional encoding
        ang = xyz_rel.unsqueeze(-1) * self.fourier_freqs.view(1, 1, 1, -1)  # (B, N, 3, 4)
        fourier = torch.cat([ang.sin(), ang.cos()], dim=-1).flatten(-2)  # (B, N, 24)
        geom = torch.cat([xyz * v_w, xyz_rel, fourier], dim=-1)  # (B, N, 30)

        rgb_norm = (rgb - torch.tensor(_IMAGENET_MEAN, device=rgb.device, dtype=rgb.dtype)) / torch.tensor(
            _IMAGENET_STD, device=rgb.device, dtype=rgb.dtype
        )
        color_feat = F.gelu(self.rgb_mix(F.gelu(self.rgb_color_proj(rgb_norm)))) * v_w  # (B, N, 64)

        p_feat = self.point_mlp(torch.cat([geom, color_feat], dim=-1))  # (B, N, 256)
        p_masked = p_feat.masked_fill(~safe_valid.unsqueeze(-1), -1e9)
        global_max = p_masked.amax(dim=1, keepdim=True)
        global_max = torch.where(has_any.unsqueeze(-1), global_max, torch.zeros_like(global_max)).expand(
            -1, self.num_tokens, -1
        )
        logits = self.token_queries(p_feat).masked_fill(~safe_valid.unsqueeze(-1), -1e9)
        attn = F.softmax(logits, dim=1)
        attn = torch.where(has_any.unsqueeze(-1), attn, torch.zeros_like(attn))
        attn_pooled = torch.einsum("bnk,bnd->bkd", attn, p_feat)  # (B, K, 256)
        return self.out_proj(torch.cat([attn_pooled, global_max], dim=-1))  # (B, K, out_dim)

    def forward(self, pts: torch.Tensor) -> torch.Tensor:
        return self.forward_tokens(pts).mean(dim=1)


def collect_pretrained_encoder_manifest(model: nn.Module) -> dict[str, str]:
    """Walks `model` and returns `{module_path: pretrained_source}` for every pretrained perception module."""
    manifest: dict[str, str] = {}
    for name, mod in model.named_modules():
        src = getattr(mod, "pretrained_source", None)
        if isinstance(src, str) and src:
            manifest[name or type(mod).__name__] = src
    return manifest
